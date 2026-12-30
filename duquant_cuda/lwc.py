import torch
import torch.nn.functional as F

from .backend import PROJS, _affine_quant_raw, _reg_bufs, transform
from .decoder import LlamaDecoderBlock, apply_rope, rms_ref, split_qkv


def ste_round(x):
    return (x.round() - x).detach() + x


def qdq_ste(x, low, high=None):
    codes, scale, zero = _affine_quant_raw(x, low, low if high is None else high, ste_round)
    return (codes - zero) * scale


class LWCLinear(torch.nn.Module):
    fused_weight_quant = False

    def __init__(self, w, rotations, init=4.0):
        super().__init__()
        with torch.no_grad():
            wt = transform(w, *rotations)
            _reg_bufs(self, weight=wt, xmin=wt.amin(-1, keepdim=True), xmax=wt.amax(-1, keepdim=True))
        _reg_bufs(self, **dict(zip(("r1", "perm", "r2"), rotations)))
        self.lower, self.upper = (torch.nn.Parameter(torch.full((w.shape[0], 1), init, device=w.device)) for _ in range(2))

    def bounds(self):
        return self.lower.sigmoid().half(), self.upper.sigmoid().half()

    def forward(self, x):
        x = qdq_ste(transform(x, self.r1, self.perm, self.r2), 0.9)
        if self.fused_weight_quant:
            from .lwc_quant import weight_qdq_ste
            weight = weight_qdq_ste(self.weight, self.xmin, self.xmax, *self.bounds())
        else:
            weight = qdq_ste(self.weight, *self.bounds())
        return F.linear(x, weight)


class LWCDecoder(torch.nn.Module):
    def __init__(self, weights, rotations, cfg):
        super().__init__()
        block = LlamaDecoderBlock(
            weights, {}, "fp16",
            eps=cfg["rms_norm_eps"],
            max_position=cfg["max_position_embeddings"],
            rope_theta=cfg.get("rope_theta", 10000.0),
        )
        for attr in ("h", "i", "heads", "eps", "kv_h", "kv_heads"):
            setattr(self, attr, getattr(block, attr))
        _reg_bufs(self, **{n: getattr(block, n) for n in ("norm1", "norm2", "cos", "sin", "hadamard")})
        for name in PROJS:
            setattr(self, name, LWCLinear(getattr(block, name).weight, rotations[name]))

    def norm(self, x, w):
        return rms_ref(x, w, self.eps)

    def forward(self, x):
        b, t, h = x.shape
        q, k, v = split_qkv(self.qkv(self.norm(x, self.norm1)), h, self.kv_h, self.heads, self.kv_heads)
        co, si = self.cos[:t], self.sin[:t]
        q = qdq_ste(apply_rope(q, co, si) @ self.hadamard, 0.9)
        k = qdq_ste(apply_rope(k, co, si) @ self.hadamard, 0.9)
        v = qdq_ste(v, 1.0)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.heads != self.kv_heads)
        residual = x + self.o(attn.transpose(1, 2).contiguous().view(b, t, h))
        gu = self.gate_up(self.norm(residual, self.norm2))
        return residual + self.down(F.silu(gu[..., : self.i]) * gu[..., self.i :])

    @torch.no_grad()
    def export_bounds(self):
        return {name: tuple(t.detach().cpu() for t in getattr(self, name).bounds()) for name in PROJS}
