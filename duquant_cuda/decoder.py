import json
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .backend import (
    C, F16, F32, MODES, PROJS, DuQuantLinearCUDA,
    _f16, _ld, _q_code, _q_params, _reg_bufs, _req, affine_quant, libdevice, transform,
)

REF_MODES = ("reference", "integer_reference")


def rms_reduction_width(n, h):
    return 0 if (h < 256 or h > 4096 or h & (h - 1)) else min(h // 4, 512 // min(16, 1 << (n.bit_length() - 1)))


@triton.jit
def _rms(X, W, Y, R, RESIDUAL, N: C, H: C, EPS: C, ADD: C, B: C, WIDTH: C = 0):
    base, j = tl.program_id(0) * H, tl.arange(0, B)
    mask = j < H
    x = _ld(X + base + j, mask)
    if ADD:
        x = _f16(x + _ld(RESIDUAL + base + j, mask))
        tl.store(R + base + j, x, mask)
    if WIDTH:
        # Match ATen Reduce.cuh 4-accumulator sequential sum to preserve FP16 tie roundings.
        lane, col = tl.arange(0, WIDTH), tl.arange(0, 4)
        accum = tl.full((WIDTH, 4), 0, tl.float32)
        for chunk in tl.static_range(H // (WIDTH * 4)):
            idx = (lane + chunk * WIDTH)[:, None] * 4 + col[None, :]
            val = tl.load(X + base + idx).to(tl.float32)
            if ADD:
                val = _f16(val + tl.load(RESIDUAL + base + idx).to(tl.float32))
            accum = accum + val * val
        even, odd = tl.split(accum.reshape((WIDTH, 2, 2)))
        v0, v2 = tl.split(even)
        v1, v3 = tl.split(odd)
        partial = ((v0 + v1) + v2) + v3
        for level in tl.static_range(0, 4):
            step = WIDTH >> (level + 1)
            if step >= 32:
                partial = partial + tl.gather(partial, (lane + step) % WIDTH, 0)
        for offset in tl.static_range(0, 5):
            partial = partial + tl.gather(partial, (lane + (1 << offset)) % WIDTH, 0)
        var = tl.sum(tl.where(lane == 0, partial, 0), 0) / H
    else:
        var = tl.sum(x * x, 0) / H
    tl.store(Y + base + j, _f16(x * tl.rsqrt(var + EPS)) * _ld(W + j, mask), mask)


def rms_triton(x, w, eps, residual=None):
    h, rows = w.shape[0], x.numel() // w.shape[0]
    y, r = torch.empty_like(x), torch.empty_like(x) if residual is not None else x
    _rms[(rows,)](
        x, w, y, r, residual, rows, h, eps, residual is not None,
        triton.next_power_of_2(h), rms_reduction_width(rows, h), enable_fp_fusion=False,
    )
    return y, r


def rms_ref(x, w, eps):
    return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).half() * w


def apply_rope(z, cos, sin):
    return z * cos + torch.cat((-z[..., 64:], z[..., :64]), -1) * sin


def split_qkv(packed, h, kv_h, heads, kv_heads):
    b, t, _ = packed.shape
    return [z.reshape(b, t, nh, 128).transpose(1, 2) for z, nh in zip(packed.split((h, kv_h, kv_h), -1), (heads, kv_heads, kv_heads))]


@triton.jit
def _silu_mul(X, Y, INTERMEDIATE: C, M: C, B: C):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    row, j = idx // INTERMEDIATE, idx % INTERMEDIATE
    rm, base = row < M, row * 2 * INTERMEDIATE + j
    gate = _ld(X + base, rm)
    tl.store(Y + idx, _f16(tl.div_rn(gate, 1.0 + libdevice.exp(-gate))) * _ld(X + base + INTERMEDIATE, rm), rm)


@triton.jit
def _fake_quant_rows(x, CLIP: C):
    s, z = _q_params(_f16(tl.min(x, 1) * CLIP), _f16(tl.max(x, 1) * CLIP))
    return _f16(_f16(_q_code(x, s[:, None], z[:, None]) - z[:, None]) * s[:, None])


@triton.jit
def _hadamard(x, BH: C):
    # Imported by carried kv4.py; matches dense Tensor Core accumulation order.
    d = tl.arange(0, 128)
    h = tl.where((libdevice.popc(d[:, None] & d[None, :]) & 1) == 0, 0.08837890625, -0.08837890625).to(tl.float16)
    return _f16(tl.dot(x.to(tl.float16), h))


@triton.jit
def _rope_load(X, src, pair, mask, sign, co, si):
    return _f16(_f16(_ld(X + src, mask) * co) + _f16(_ld(X + pair, mask) * sign * si))


@triton.jit
def _rope_cache(X, COS, SIN, Q, KC, VC, T: C, H: C, HEADS: C, BATCH: C, CAP: C, POS: C, QUANT: C, BH: C, KV_HEADS: C = 0):
    kv_heads: C = KV_HEADS if KV_HEADS else HEADS
    kv_h: C = kv_heads * 128
    row = tl.program_id(0) * BH + tl.arange(0, BH)
    b, t, head = row // (T * HEADS), row // HEADS % T, row % HEADS
    d = tl.arange(0, 128)[None, :]
    base = (b * T + t)[:, None] * (H + 2 * kv_h) + head[:, None] * 128
    src, pair = base + d, base + (d + 64) % 128
    qm = b[:, None] < BATCH
    kvm = qm & (head[:, None] < kv_heads)
    sign = tl.where(d < 64, -1.0, 1.0)
    cs = (POS + t[:, None]) * 128 + d
    co, si = _ld(COS + cs, qm), _ld(SIN + cs, qm)
    q = _rope_load(X, src, pair, qm, sign, co, si)
    k = _rope_load(X, src + H, pair + H, kvm, sign, co, si)
    v = _ld(X + src + H + kv_h, kvm)
    if QUANT:
        q, k, v = _fake_quant_rows(_hadamard(q, BH), 0.9), _fake_quant_rows(_hadamard(k, BH), 0.9), _fake_quant_rows(v, 1.0)
    tl.store(Q + ((b * HEADS + head) * T + t)[:, None] * 128 + d, q, qm)
    dst = ((b * kv_heads + head) * CAP + POS + t)[:, None] * 128 + d
    tl.store(KC + dst, k, kvm)
    tl.store(VC + dst, v, kvm)


def hadamard_matrix(device):
    h = torch.ones(1, 1, device=device)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (h / (128**0.5)).half()


def qdq(x, clip):
    q, s, z = affine_quant(x, clip)
    return (q.half() - z[..., None]) * s[..., None]


class _RefLinear(torch.nn.Module):
    def __init__(self, w, rotations, weight_clip=0.8, act_clip=0.9, quantized_weight=None):
        super().__init__()
        _reg_bufs(self, **dict(zip(("r1", "perm", "r2"), rotations)))
        self.act_clip = act_clip
        if quantized_weight is None:
            q, s, z = affine_quant(transform(w, *rotations), weight_clip)
        else:
            from .ptq import validate_weight
            q, s, z = validate_weight(quantized_weight, w)
        self._init_weight(w, q, s, z)

    def _rot(self, x):
        return transform(x, self.r1, self.perm, self.r2)


class FakeLinear(_RefLinear):
    def _init_weight(self, w, q, s, z):
        self.register_buffer("weight", (q.half() - z[:, None]) * s[:, None])

    def forward(self, x):
        return F.linear(qdq(self._rot(x), self.act_clip), self.weight)


class IntegerReferenceLinear(_RefLinear):
    def _init_weight(self, w, q, s, z):
        qf, zf = q.float(), z.float()
        _reg_bufs(self, codes=qf, scale=s.float(), zero=zf, correction=w.shape[1] * zf - qf.sum(-1))

    def forward(self, x):
        q, s, z = affine_quant(self._rot(x), self.act_clip)
        qf = q.float()
        c = F.linear(qf, self.codes) + z.float()[..., None] * self.correction - self.zero * qf.sum(-1, keepdim=True)
        return (c * s.float()[..., None] * self.scale).half()


class FloatLinear(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.register_buffer("weight", w)

    def forward(self, x):
        return F.linear(x, self.weight)


class KVCache:
    workspace_bytes = 0

    def __init__(self, batch, heads, capacity, device):
        self.k = torch.zeros(batch, heads, capacity, 128, device=device, dtype=F16)
        self.v, self.capacity = torch.zeros_like(self.k), capacity

    @property
    def storage_bytes(self):
        return 2 * self.k.numel() * self.k.element_size()


class LlamaDecoderBlock(torch.nn.Module):
    def __init__(
        self, weights, rotations, mode="cuda", eps=1.0e-5, max_position=4096,
        rope_theta=10000.0, weight_clips=None, kv_bits=None, quantization=None,
    ):
        super().__init__()
        _req(mode in MODES, mode)
        _req(kv_bits in (None, 4, 16) and not (mode == "fp16" and kv_bits == 4), "kv_bits must be None (legacy), 4, or 16; FP16 baseline requires KV16")
        _req(quantization is None or (kv_bits in (4, 16) and mode != "fp16"), "PTQ exports require explicit KV4/KV16 and a quantized mode")
        self.mode, self.kv_bits, self.eps = mode, kv_bits, eps
        self.k_clip, self.v_clip = quantization["kv_clips"] if quantization else (0.9, 1.0)
        _req(all(0 < c <= 1 for c in (self.k_clip, self.v_clip)), "Invalid KV clipping")
        qw, kw, vw = (weights[f"self_attn.{p}_proj.weight"] for p in ("q", "k", "v"))
        self.h, self.i = qw.shape[1], weights["mlp.up_proj.weight"].shape[0]
        _req(self.h % 128 == 0, "Only head_dim=128 is supported")
        self.heads, self.kv_h = self.h // 128, kw.shape[0]
        self.kv_heads = self.kv_h // 128
        _req(
            self.kv_h % 128 == 0 and self.kv_heads and self.heads % self.kv_heads == 0
            and vw.shape[0] == self.kv_h and qw.shape[0] == self.h,
            "Invalid MHA/GQA projection dimensions",
        )
        groups = {
            "qkv": torch.cat((qw, kw, vw)),
            "o": weights["self_attn.o_proj.weight"],
            "gate_up": torch.cat((weights["mlp.gate_proj.weight"], weights["mlp.up_proj.weight"])),
            "down": weights["mlp.down_proj.weight"],
        }
        ref_cls = {"reference": FakeLinear, "integer_reference": IntegerReferenceLinear}
        for name, w in groups.items():
            clip = weight_clips[name] if weight_clips is not None else 0.8
            opts = {} if quantization is None else {"quantized_weight": quantization["weights"][name], "act_clip": quantization["act_clips"][name]}
            lin = (
                DuQuantLinearCUDA(w, *rotations[name], weight_clip=clip, **opts) if mode == "cuda"
                else FloatLinear(w) if mode == "fp16"
                else ref_cls[mode](w, rotations[name], weight_clip=clip, **opts)
            )
            setattr(self, name, lin)
        n1 = weights["input_layernorm.weight"]
        dev = n1.device
        inv = 1.0 / (rope_theta ** (torch.arange(0, 128, 2, device=dev, dtype=F32) / 128))
        freq = torch.arange(max_position, device=dev, dtype=F32)[:, None] * inv[None, :]
        emb = torch.cat((freq, freq), -1)
        _reg_bufs(self, norm1=n1, norm2=weights["post_attention_layernorm.weight"], cos=emb.cos().half(), sin=emb.sin().half(), hadamard=hadamard_matrix(dev))

    def cache(self, batch, capacity):
        if self.kv_bits == 4 and self.mode == "cuda":
            from .kv4 import PackedKVCache
            return PackedKVCache(batch, self.kv_heads, self.heads, capacity, self.norm1.device, k_clip=self.k_clip, v_clip=self.v_clip)
        return KVCache(batch, self.kv_heads, capacity, self.norm1.device)

    def _norm(self, x, w, residual=None):
        if self.mode in REF_MODES:
            x = x if residual is None else x + residual
            return rms_ref(x, w, self.eps), x
        return rms_triton(x, w, self.eps, residual)

    def _qkv_reference(self, packed, cache, pos):
        t = packed.shape[1]
        q, k, v = split_qkv(packed, self.h, self.kv_h, self.heads, self.kv_heads)
        co, si = self.cos[pos : pos + t], self.sin[pos : pos + t]
        q, k = apply_rope(q, co, si), apply_rope(k, co, si)
        if self.kv_bits != 16:
            q, k = q @ self.hadamard, k @ self.hadamard
            if self.kv_bits is None:
                q = qdq(q, 0.9)
            k, v = qdq(k, self.k_clip), qdq(v, self.v_clip)
        cache.k[:, :, pos : pos + t].copy_(k)
        cache.v[:, :, pos : pos + t].copy_(v)
        return q

    def forward(self, x, cache, position=0):
        b, t, h = x.shape
        dev = x.device
        _req(x.dtype == F16 and h == self.h and x.is_contiguous(), "Expected contiguous FP16 [B,T,H]")
        _req(cache.k.device == dev and cache.k.shape[:2] == (b, self.kv_heads), "KV cache device/batch/head mismatch")
        _req(0 <= position and position + t <= cache.capacity and position + t <= len(self.cos), "Cache or RoPE position out of bounds")
        _req(not position or t == 1, "Only prefill from zero or single-token decode supported")
        ref, compressed = self.mode in REF_MODES, self.kv_bits == 4 and self.mode == "cuda"
        packed = self.qkv(self._norm(x, self.norm1)[0])
        if compressed:
            q, keys, values = cache.prepare(packed, self.cos, self.sin, position)
        elif ref:
            q = self._qkv_reference(packed, cache, position)
        else:
            q = torch.empty((b, self.heads, t, 128), device=dev, dtype=F16)
            _rope_cache[(triton.cdiv(b * t * self.heads, 16),)](
                packed, self.cos, self.sin, q, cache.k, cache.v,
                t, h, self.heads, b, cache.capacity, position,
                self.mode == "cuda" and self.kv_bits is None, 16,
                KV_HEADS=self.kv_heads, enable_fp_fusion=False,
            )
        gqa = self.heads != self.kv_heads
        if compressed and t == 1:
            attn = cache.decode(q, position + 1)
        else:
            ks = keys if compressed else cache.k[:, :, : position + t]
            vs = values if compressed else cache.v[:, :, : position + t]
            if self.kv_bits == 4 and t == 1 and ref:
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel(SDPBackend.MATH):
                    attn = F.scaled_dot_product_attention(q.float(), ks.float(), vs.float(), enable_gqa=gqa).to(F16)
            else:
                attn = F.scaled_dot_product_attention(q, ks, vs, is_causal=position == 0 and t > 1, enable_gqa=gqa)
        normalized, residual = self._norm(self.o(attn.transpose(1, 2).contiguous().view(b, t, h)), self.norm2, x)
        gu = self.gate_up(normalized)
        if ref:
            activated = F.silu(gu[..., : self.i]) * gu[..., self.i :]
        else:
            activated = torch.empty((b, t, self.i), device=dev, dtype=F16)
            _silu_mul[(triton.cdiv(b * t * self.i, 1024),)](gu, activated, self.i, b * t, 1024)
        return residual + self.down(activated)


def load_safetensors(model_path, keys=None, prefix="", device="cuda"):
    from safetensors import safe_open

    model_path = Path(model_path)
    index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    selected = keys if keys is not None else [k for k in index if k.startswith(prefix)]
    by_shard, out = {}, {}
    for k in selected:
        by_shard.setdefault(index[k], []).append(k)
    for shard, skeys in by_shard.items():
        with safe_open(str(model_path / shard), framework="pt", device="cpu") as f:
            for k in skeys:
                out[k[len(prefix) :]] = f.get_tensor(k).to(device=device, dtype=F16)
    return out


def load_layer_weights(model_path, layer=0, device="cuda"):
    model_path = Path(model_path)
    return (
        load_safetensors(model_path, prefix=f"model.layers.{layer}.", device=device),
        json.loads((model_path / "config.json").read_text()),
    )


def random_rotations(h, i, device):
    return {
        name: (
            (r := torch.linalg.qr(torch.randn(2, 128, 128, device=device))[0].half().contiguous())[0],
            torch.randperm(k, device=device),
            r[1],
        )
        for name, k in zip(PROJS, (h, h, h, i))
    }
