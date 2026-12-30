"""Small, randomly initialized Wan-shaped blocks; no downloads or custom kernels."""
import torch
from torch import nn

from .experts import SIDES, collect, export_expert, install_expert, projections
from .linear import DTYPE, Int4Linear
from .wan import attention


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in "qkvo":
            setattr(self, name, nn.Linear(128, 128, bias=name != "k"))

    def forward(self, x, context):
        q = self.q(x).unflatten(-1, (2, 64))
        k = self.k(context).unflatten(-1, (2, 64))
        v = self.v(context).unflatten(-1, (2, 64))
        return self.o(attention(q, k, v).flatten(-2))


class TinyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        block = nn.Module()
        block.self_attn = TinyAttention()
        block.cross_attn = TinyAttention()
        block.ffn = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
        self.blocks = nn.ModuleList([block])

    def forward(self, x, context):
        for block in self.blocks:
            x = x + block.self_attn(x, x)
            x = x + block.cross_attn(x, context)
            x = x + block.ffn(x)
        return x


@torch.no_grad()
def run(output, device, config):
    if device == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for side in SIDES:
        expert = TinyExpert().eval().to(device=device, dtype=DTYPE)
        sample = output / f"{side}.safetensors"
        x = torch.randn(1, 17, 128, device=device, dtype=DTYPE)
        ctx = torch.randn(1, 11, 128, device=device, dtype=DTYPE)
        x[:, :, 37] *= 8
        with collect(expert, sample, config.rows_per_call):
            expert(x, ctx)
            expert(x, -ctx)
        parent = output / "calibrated" / side
        child = output / "reconstructed" / side
        export_expert(expert, side, [sample], parent, config)
        manifest = export_expert(expert, side, [sample], child, config, parent)
        held_out = torch.randn_like(x)
        target = expert(held_out, ctx).float()
        install_expert(expert, child, side)
        result = expert(held_out, ctx).float()
        if not torch.isfinite(result).all() or result.shape != target.shape:
            raise ValueError("Invalid smoke inference output")
        count = sum(isinstance(layer, Int4Linear) for _, layer in projections(expert))
        if count != 10 or not torch.equal(result, expert(held_out, ctx).float()):
            raise ValueError("Incomplete or non-repeatable smoke inference")
        records = list(manifest["layers"].values())
        if any(r["after_mse"] > r["before_mse"] for r in records):
            raise ValueError("Reconstruction worsened a calibration projection")
        summary[side] = dict(
            projections=count, shape=list(result.shape),
            calibration_improved=sum(r["after_mse"] < r["before_mse"] for r in records),
            relative_l2=float((result - target).norm() / target.norm()),
        )
    if device == "cuda":
        torch.cuda.synchronize()
    return summary
