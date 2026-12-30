"""Signed W4A4 projections: packed storage, integer products, BF16 output."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .rotation import BLOCK, calibrate_rotation, transform

DTYPE = torch.bfloat16


@dataclass(frozen=True)
class Config:
    seed: int = 2
    rotation_steps: int = 256
    rows_per_call: int = 32
    weight_clip: float = 0.8
    activation_clip: float = 0.9

    def __post_init__(self):
        if any(type(v) is not int for v in (self.seed, self.rotation_steps, self.rows_per_call)):
            raise ValueError("seed, rotation_steps and rows_per_call must be integers")
        if not 0 <= self.seed < 2**63:
            raise ValueError("Expected a nonnegative seed smaller than 2**63")
        if self.rotation_steps < 1 or self.rows_per_call < 1:
            raise ValueError("rotation_steps and rows_per_call must be positive")
        if not (0 < self.weight_clip <= 1 and 0 < self.activation_clip <= 1):
            raise ValueError("Clip ratios must be in (0, 1]")


def quantize(x, clip, bits=4):
    x = x.float()
    hi = (1 << (bits - 1)) - 1
    step = (x.abs().amax(-1, keepdim=True) * clip / hi).clamp_min(1e-6)
    return (x / step).round().clamp(-hi - 1, hi).to(torch.int8), step


def pack(q):
    """Store the even feature in the low nibble (signed two's complement)."""
    return ((q[..., 0::2] & 15) | (q[..., 1::2] << 4)).to(torch.uint8)


def unpack(packed):
    signed = packed.view(torch.int8)
    return torch.stack([(signed << 4) >> 4, signed >> 4], dim=-1).flatten(-2)


class Int4Linear(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.use_triton = False
        self.out_features, half = state["packed"].shape
        self.in_features = width = 2 * half
        if not width or width % BLOCK or not self.out_features or self.out_features % 8:
            raise ValueError("Expected input width divisible by 128 and output width divisible by 8")
        specs = {
            "packed": (torch.uint8, (self.out_features, half)),
            "weight_scale": (torch.float32, (self.out_features, 1)),
            "smoothing": (DTYPE, (width,)),
            "rotations": (DTYPE, (2, BLOCK, BLOCK)),
            "permutation": (torch.int64, (width,)),
            "activation_clip": (torch.float32, ()),
            "weight_clip": (torch.float32, ()),
        }
        if "bias" in state:
            specs["bias"] = (DTYPE, (self.out_features,))
        else:
            self.register_buffer("bias", None)
        if set(state) != set(specs):
            raise ValueError(f"Unexpected checkpoint keys: {set(state) ^ set(specs)}")
        for key, (dtype, shape) in specs.items():
            value = state[key]
            if value.dtype != dtype or value.shape != shape:
                raise ValueError(f"{key} must have dtype {dtype} and shape {shape}")
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"Non-finite {key}")
            self.register_buffer(key, value.detach().contiguous())
        expected = torch.arange(width, device=self.permutation.device)
        if not torch.equal(self.permutation.sort().values, expected):
            raise ValueError("Invalid channel permutation")
        if not ((self.weight_scale > 0).all() and (self.smoothing > 0).all()):
            raise ValueError("Scales must be positive")
        if not (0 < self.activation_clip <= 1 and 0 < self.weight_clip <= 1):
            raise ValueError("Invalid clip ratio")

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last dimension {self.in_features}, got {x.shape[-1]}")
        if not x.numel():
            return x.new_empty((*x.shape[:-1], self.out_features), dtype=DTYPE)
        with torch.autocast(x.device.type, enabled=False):
            rows = x.reshape(-1, self.in_features)
            w = None if self.use_triton else unpack(self.packed)
            # Bound transient float buffers for a full video sequence.
            chunks = []
            for chunk in rows.split(2048):
                z = transform(chunk.to(DTYPE) / self.smoothing, self.rotations, self.permutation)
                a, scale = quantize(z, self.activation_clip)
                if self.use_triton:
                    from .packed_mm import packed_mm
                    product = packed_mm(a, self.packed)
                else:
                    # CUDA _int_mm needs full 32-row tiles, including the last chunk.
                    a = F.pad(a, (0, 0, 0, -len(a) % 32))
                    product = torch._int_mm(a, w.T)[:len(chunk)]
                chunks.append((product.float() * scale * self.weight_scale.T).to(DTYPE))
            y = torch.cat(chunks)
            if self.bias is not None:
                y = y + self.bias
            return y.reshape(*x.shape[:-1], self.out_features)


def _smoothing(layer, rows, maxima, activation_clip):
    w = layer.weight
    reference = F.linear(rows, w).float()
    wmax = w.float().abs().amax(0).clamp_min(1e-8)
    amax = maxima.float().clamp_min(1e-8)

    def score(alpha):
        scale = (amax.pow(alpha) / wmax.pow(1 - alpha)).clamp(1e-4, 1e4).to(DTYPE)
        qw, sw = quantize(w * scale, 1.0, bits=8)
        qa, sa = quantize(rows / scale, activation_clip)
        estimate = F.linear((qa * sa).to(DTYPE), (qw * sw).to(DTYPE))
        return (estimate.float() - reference).square().mean().item(), scale

    return min((score(i / 10) for i in range(11)), key=lambda p: p[0])[1]


@torch.no_grad()
def calibrate(layer, rows, maxima, config, generator):
    if rows.ndim != 2 or rows.shape[1] != layer.in_features or maxima.shape != (layer.in_features,):
        raise ValueError("Calibration shapes do not match the projection")
    if not torch.isfinite(rows).all() or not torch.isfinite(maxima).all():
        raise ValueError("Non-finite calibration input")
    sm = _smoothing(layer, rows, maxima, config.activation_clip)
    rotations, permutation = calibrate_rotation(
        rows.float() / sm.float(), config.rotation_steps, generator
    )
    rotations = rotations.to(DTYPE)
    weight = transform(layer.weight * sm, rotations, permutation)
    q, step = quantize(weight, config.weight_clip)
    state = dict(
        packed=pack(q), weight_scale=step, smoothing=sm,
        rotations=rotations, permutation=permutation,
        weight_clip=rows.new_tensor(config.weight_clip, dtype=torch.float32),
        activation_clip=rows.new_tensor(config.activation_clip, dtype=torch.float32),
    )
    if layer.bias is not None:
        state["bias"] = layer.bias
    return Int4Linear(state)


@torch.no_grad()
def reconstruct(layer, rows, parent):
    """Search clip pairs against the BF16 teacher, always including the parent."""
    reference = layer(rows).float()

    def mse(module):
        return (module(rows).float() - reference).square().mean().item()

    before = best = mse(parent)
    winner = parent
    weight = transform(layer.weight * parent.smoothing, parent.rotations, parent.permutation)
    for wc in (0.8, 0.9, 1.0):
        q, scale = quantize(weight, wc)
        state = dict(parent.state_dict(), packed=pack(q), weight_scale=scale,
                     weight_clip=parent.weight_clip.new_tensor(wc))
        for ac in (0.8, 0.9, 1.0):
            state["activation_clip"] = parent.activation_clip.new_tensor(ac)
            candidate = Int4Linear(state)
            error = mse(candidate)
            if error < best:
                best, winner = error, candidate
    return winner, {"before_mse": before, "after_mse": best}
