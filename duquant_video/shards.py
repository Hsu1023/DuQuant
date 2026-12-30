"""Convert and replay rank-local H3 and Wan2.2 projections on one device."""
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from .linear import DTYPE, Int4Linear, calibrate, reconstruct
from .rotation import BLOCK


class ShardedInt4Linear(nn.Module):
    def __init__(self, parallel, states, bias=None):
        super().__init__()
        if parallel not in ('row', 'column', 'qkv', 'gate_up') or not states or set(states) != set(range(len(states))):
            raise ValueError('Expected a known layout with consecutive ranks starting at 0')
        self.parallel = parallel
        self.shards = nn.ModuleList(Int4Linear(states[i]) for i in range(len(states)))
        first = self.shards[0]
        if any((m.in_features, m.out_features, m.bias is None) !=
               (first.in_features, first.out_features, first.bias is None) for m in self.shards):
            raise ValueError('Ranks must have the same projection shape and bias layout')
        self.groups = {'qkv': 3, 'gate_up': 2}.get(parallel, 1)
        if first.out_features % self.groups:
            raise ValueError('Each rank must have complete output groups')
        row = parallel == 'row'
        self.in_features = first.in_features * (len(states) if row else 1)
        self.out_features = first.out_features * (1 if row else len(states))
        if row and first.bias is not None:
            raise ValueError('Row projections take one shared bias after reduction')
        if bias is not None and (not row or bias.shape != (self.out_features,) or
                                 bias.dtype != DTYPE or not torch.isfinite(bias).all()):
            raise ValueError('Expected one finite BF16 row bias per output channel')
        self.register_buffer('bias', bias.detach() if bias is not None else None)

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(f'Expected input width {self.in_features}')
        if self.parallel != 'row':
            outputs = [rank(x).chunk(self.groups, dim=-1) for rank in self.shards]
            return torch.cat([part for group in zip(*outputs, strict=True) for part in group], dim=-1)
        parts = x.chunk(len(self.shards), dim=-1)
        y = sum(rank(part).float() for rank, part in zip(self.shards, parts)).to(DTYPE)
        return y if self.bias is None else y + self.bias


    def save(self, path):
        meta = dict(format="duquant-shards-v2", parallel=self.parallel, ranks=str(len(self.shards)))
        save_file(self.state_dict(), str(path), metadata=meta)

    @classmethod
    def load(cls, path, device="cpu"):
        with safe_open(str(path), framework="pt", device=str(device)) as f:
            meta = f.metadata() or {}
            if meta.get("format") != "duquant-shards-v2":
                raise ValueError("Unsupported projection format")
            states, bias = {}, None
            for name in f.keys():
                if name == "bias":
                    bias = f.get_tensor(name)
                    continue
                prefix, rank, key = name.split(".", 2)
                if prefix != "shards" or not rank.isdecimal() or str(int(rank)) != rank:
                    raise ValueError("Invalid shard key")
                states.setdefault(int(rank), {})[key] = f.get_tensor(name)
            if str(len(states)) != meta.get("ranks"):
                raise ValueError("Missing or unexpected shard")
            return cls(meta.get("parallel"), states, bias)


@torch.no_grad()
def convert_shards(layer, rows, maxima, config, parallel, parts):
    """Split BF16 weights before calibration. Each rank fits its own transforms."""
    if parallel not in ('row', 'column') or type(parts) is not int or parts < 1:
        raise ValueError('Expected row or column parallelism and a positive rank count')
    row = parallel == 'row'
    if layer.in_features % (BLOCK * (parts if row else 1)) or layer.out_features % (8 if row else 8 * parts):
        raise ValueError('Each rank needs input width divisible by 128 and output width divisible by 8')
    if layer.weight.dtype != DTYPE or rows.dtype != DTYPE:
        raise ValueError('Convert the layer and calibration rows to BF16 first')
    if rows.ndim != 2 or rows.shape[1] != layer.in_features or maxima.shape != (layer.in_features,):
        raise ValueError('Calibration data does not match the unsharded projection')
    generator = torch.Generator().manual_seed(config.seed)
    states = {}
    for i, weight in enumerate(layer.weight.chunk(parts, dim=int(row))):
        with torch.device('meta'):
            rank = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        rank.weight = nn.Parameter(weight, requires_grad=False)
        if not row and layer.bias is not None:
            rank.bias = nn.Parameter(layer.bias.chunk(parts)[i], requires_grad=False)
        x = rows.chunk(parts, -1)[i] if row else rows
        peak = maxima.chunk(parts)[i] if row else maxima
        states[i] = calibrate(rank, x, peak, config, generator).state_dict()
    return ShardedInt4Linear(parallel, states, layer.bias if row else None)


@torch.no_grad()
def fit_shards(weights, rows, layout, config):
    """Calibrate bias-free BF16 rank weights using paired input rows."""
    if not weights or rows.ndim != 2 or not rows.numel():
        raise ValueError("Expected rank weights and a nonempty matrix of input rows")
    chunks = rows.chunk(len(weights), dim=-1) if layout == "row" else [rows] * len(weights)
    states, errors = {}, []
    for weight, samples in zip(weights, chunks, strict=True):
        if weight.ndim != 2 or weight.dtype != DTYPE or samples.dtype != DTYPE:
            raise ValueError("Expected BF16 weight and calibration matrices")
        layer = nn.Linear(*reversed(weight.shape), bias=False, device="meta")
        layer.weight = nn.Parameter(weight, requires_grad=False)
        generator = torch.Generator().manual_seed(config.seed)
        parent = calibrate(layer, samples, samples.abs().amax(0), config, generator)
        fitted, error = reconstruct(layer, samples, parent)
        states[len(states)] = fitted.state_dict()
        errors.append(error)
    return ShardedInt4Linear(layout, states), errors
