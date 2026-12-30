from ctypes import CDLL, c_float as CF, c_int as CI, c_longlong as CL, c_void_p as CP
import os
from pathlib import Path
import platform
import shutil
import subprocess

import torch
from torch import float16 as F16, float32 as F32, int8 as I8, int32 as I32, int64 as I64, uint8 as U8
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

C = tl.constexpr
PROJS = ("qkv", "o", "gate_up", "down")
MODES = ("cuda", "fp16", "reference", "integer_reference")

_LIBS = {}
_ROOT = Path(__file__).resolve().parent
_GEMM_ARGS = [CP] * 3 + [CI] * 3 + [CP, CI]
_FUSED_ARGS = _GEMM_ARGS + [CP] * 7
_SMALL_ARGS = (
    [CP] * 6 + [CI] * 3 + [CF, CP, CI] + [CP] * 11
    + [CI, CL, CP, CP] + [CP] * 3 + [CI, CP, CL]
)
_SMALL_FNS = (
    ("duquant_gemv_u4", _FUSED_ARGS),
    ("duquant_linear_small", _SMALL_ARGS),
    ("duquant_linear_small_plan", [CI] * 5 + [CP]),
)


def _req(cond, msg, exc=ValueError):
    if not cond:
        raise exc(msg)


def _reg_bufs(mod, persistent=True, **bufs):
    for name, val in bufs.items():
        mod.register_buffer(name, val, persistent=persistent)


def _ptrs(*ts):
    return [0 if t is None else t.data_ptr() for t in ts]


def _alloc_act(m, cols, a_dtype, dev):
    return (
        torch.empty((m, cols), device=dev, dtype=a_dtype),
        torch.empty(m, device=dev, dtype=F16),
        torch.empty(m, device=dev, dtype=F16),
        torch.empty(m, device=dev, dtype=I32),
    )


def _arch(device=None):
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


def _build(src, so, arch, deps=()):
    build = src.parent / "build"
    build.mkdir(exist_ok=True)
    if so.exists() and so.stat().st_mtime >= max(p.stat().st_mtime for p in (src, *deps)):
        return
    cutlass = os.environ.get("CUTLASS_PATH")
    _req(cutlass, "Set CUTLASS_PATH to a CUTLASS checkout (tested with 3.x).", RuntimeError)
    cuda = os.environ.get("CUDA_HOME")
    nvcc = str(Path(cuda) / "bin/nvcc") if cuda else (shutil.which("nvcc") or "/usr/local/cuda-12.4/bin/nvcc")
    log = build / f"{so.stem}_compile.log"
    res = subprocess.run(
        [
            nvcc, "-O3", "-std=c++17", "--expt-relaxed-constexpr", "-DNDEBUG",
            f"-arch={arch}", "--shared", "-Xcompiler=-fPIC",
            f"-I{Path(cutlass) / 'include'}", f"-I{Path(cutlass) / 'tools/util/include'}",
            str(src), "-o", f"{so}.tmp",
        ],
        capture_output=True, text=True,
    )
    log.write_text(res.stdout + res.stderr)
    _req(not res.returncode, f"CUDA compilation failed; see {log}", RuntimeError)
    os.replace(f"{so}.tmp", so)


def _load_lib(name, src, arch, deps, prefix="duquant_gemm", small=False, num_cfg=False):
    if name in _LIBS:
        return _LIBS[name]
    so = _ROOT / "build" / f"{name}.{platform.machine()}.so"
    _build(_ROOT / src, so, arch, tuple(_ROOT / d for d in deps))
    lib = CDLL(str(so))
    fns = [(prefix, _GEMM_ARGS), (f"{prefix}_fused", _FUSED_ARGS)]
    if num_cfg:
        fns.append((f"{prefix}_num_configs", None))
    if small:
        fns.extend(_SMALL_FNS)
    for fn_name, argtypes in fns:
        fn = getattr(lib, fn_name)
        if argtypes is not None:
            fn.argtypes = argtypes
        fn.restype = CI
    _LIBS[name] = lib
    return lib


def load_gemm():
    return _load_lib("gemm", "gemm.cu", "sm_89", ("fused_gemm.cuh",))


def load_gemm_sm90():
    return _load_lib(
        "gemm_sm90", "gemm_sm90.cu", "sm_90a", ("small_m.cuh", "linear_small.cuh"),
        prefix="duquant_sm90_gemm", small=True,
    )


def load_gemm_ampere(arch):
    return _load_lib(
        f"gemm_sm{arch}", "gemm_sm80.cu", f"sm_{arch}",
        ("gemm.cu", "fused_gemm.cuh", "small_m.cuh", "linear_small.cuh"),
        small=True, num_cfg=True,
    )


@triton.jit
def _f16(x):
    return x.to(tl.float16).to(tl.float32)


@triton.jit
def _ld(ptr, mask):
    return tl.load(ptr, mask, 0).to(tl.float32)


@triton.jit
def _clamp(x, lo, hi):
    return tl.minimum(tl.maximum(x, lo), hi)


@triton.jit
def _q_params(lo, hi):
    s = _f16(_clamp(_f16(_f16(hi - lo) / 15), 1.0e-5, 1.0e4))
    z = libdevice.nearbyint(_clamp(_f16(tl.div_rn(-lo, s)), -1.0e4, 1.0e4))
    return s, z


@triton.jit
def _q_code(x, s, z):
    return _clamp(_f16(_f16(libdevice.nearbyint(tl.div_rn(x, s))) + z), 0, 15)


@triton.jit
def _rotate(X, R, P, Y, M: C, K: C, PERM: C, BM: C, TRANS: C = False):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    block, kk = tl.program_id(1), tl.arange(0, 128)
    src = tl.load(P + block * 128 + kk) if PERM else block * 128 + kk
    mask = rows[:, None] < M
    x_off = rows[:, None] + src[None, :] * M if TRANS and PERM else rows[:, None] * K + src[None, :]
    y = tl.dot(tl.load(X + x_off, mask, 0), tl.load(R + kk[:, None] * 128 + kk[None, :])).to(tl.float16)
    dst = block * 128 + kk[None, :]
    y_off = rows[:, None] + dst * M if TRANS and not PERM else rows[:, None] * K + dst
    tl.store(Y + y_off, y, mask)


@triton.jit
def _quant(X, Q, S, Z, SUM, M: C, K: C, CLIP: C, B: C, UNPACKED: C = False):
    row, j = tl.program_id(0), tl.arange(0, B)
    mask = j < K
    x = _ld(X + row * K + j, mask)
    lo = _f16(tl.min(tl.where(mask, x, float("inf")), 0) * CLIP)
    hi = _f16(tl.max(tl.where(mask, x, -float("inf")), 0) * CLIP)
    s, z = _q_params(lo, hi)
    q = tl.where(mask, _q_code(x, s, z).to(tl.int32), 0)
    if UNPACKED:
        tl.store(Q + row * K + j, q.to(tl.int8), mask)
    else:
        lo4, hi4 = tl.split(tl.reshape(q, (B // 2, 2)))
        p = tl.arange(0, B // 2)
        tl.store(Q + row * (K // 2) + p, (lo4 | (hi4 << 4)).to(tl.uint8), p < K // 2)
    tl.store(S + row, s)
    tl.store(Z + row, z)
    tl.store(SUM + row, tl.sum(q, 0))


@triton.jit
def _gemv(A, AS, AZ, W, WS, WZ, WX, AX, BIAS, Y, N: C, K: C, HAS_BIAS: C, BN: C, BK: C):
    n, k = tl.program_id(0) * BN + tl.arange(0, BN), tl.arange(0, BK)
    hk = K // 2
    acc = tl.full((BN, BK), 0, tl.int32)
    for start in range(tl.cdiv(hk, BK)):
        idx = start * BK + k
        a = tl.load(A + idx, idx < hk, 0).to(tl.int32)
        w = tl.load(W + n[:, None] * hk + idx[None, :], (n[:, None] < N) & (idx[None, :] < hk), 0).to(tl.int32)
        acc += (w & 15) * (a[None, :] & 15) + (w >> 4) * (a[None, :] >> 4)
    c = tl.sum(acc, 1).to(tl.float32)
    az, ax = tl.load(AZ).to(tl.float32), tl.load(AX).to(tl.float32)
    nm = n < N
    wz, wx = _ld(WZ + n, nm), _ld(WX + n, nm)
    out = (c - az * wx - wz * ax + K * az * wz) * tl.load(AS).to(tl.float32) * _ld(WS + n, nm)
    if HAS_BIAS:
        out += _ld(BIAS + n, nm)
    tl.store(Y + n, out, nm)


def _affine_quant_raw(x, low, high, round_fn=torch.round):
    lo, hi = x.amin(-1, keepdim=True) * low, x.amax(-1, keepdim=True) * high
    scale = ((hi - lo) / 15).clamp(1.0e-5, 1.0e4)
    zp = (-lo / scale).clamp(-1.0e4, 1.0e4).round()
    q = (round_fn(x.float() / scale).half() + zp).clamp(0, 15)
    return q, scale, zp


@torch.no_grad()
def affine_quant(x, clip):
    low, high = clip if isinstance(clip, tuple) else (clip, clip)
    q, scale, zp = _affine_quant_raw(x, low, high)
    return q.to(U8), scale.squeeze(-1), zp.squeeze(-1)


def pack(q):
    return (q[..., ::2] | (q[..., 1::2] << 4)).contiguous()


def transform(x, r1, perm, r2):
    shape = x.shape
    z = (x.reshape(-1, 128) @ r1).reshape(-1, shape[-1])
    return (z[:, perm].reshape(-1, 128) @ r2).reshape(shape)


class DuQuantLinearCUDA(torch.nn.Module):
    gemm_config = small_gemv_config = small_trace = prefetch_next = None
    rotation_bm = rotation_warps = None
    fused_epilogue = transposed_rotation = True
    gemv_bn, gemv_bk = 16, 512

    @torch.no_grad()
    def __init__(
        self, weight, r1, perm, r2, bias=None,
        act_clip=0.9, weight_clip=0.8, quantized_weight=None,
    ):
        super().__init__()
        _req(weight.dtype == F16 and weight.is_cuda, "weight must be FP16 CUDA")
        self.n, self.k = weight.shape
        dev, dtype = weight.device, weight.dtype
        _req(self.k % 128 == 0 and self.n % 32 == 0, "K must be divisible by 128 and N by 32")
        def chk(t, shape, msg):
            _req((t.shape, t.dtype, t.device) == (shape, dtype, dev), msg)
        for r in (r1, r2):
            chk(r, (128, 128), "rotation must be FP16 [128,128] on weight device")
        _req(perm.shape == (self.k,) and perm.dtype in (I32, I64) and perm.device == dev, "permutation must be integer [K] on weight device")
        _req(torch.equal(perm.sort().values, torch.arange(self.k, device=dev)), "invalid permutation")
        _req(0 < act_clip <= 1, "clipping ratios must be in (0,1]")
        for b in (weight_clip if isinstance(weight_clip, tuple) else (weight_clip,)):
            if isinstance(b, torch.Tensor):
                chk(b, (self.n, 1), "Learned clipping bounds must be FP16 [N,1] on the weight device")
                _req(bool(((b > 0) & (b <= 1)).all()), "clipping ratios must be in (0,1]")
            else:
                _req(0 < b <= 1, "clipping ratios must be in (0,1]")
        if bias is not None:
            chk(bias, (self.n,), "bias must be FP16 [N] on weight device")
        self.act_clip = act_clip
        if quantized_weight is None:
            qw, sw, zw = affine_quant(transform(weight, r1, perm, r2), weight_clip)
        else:
            from .ptq import validate_weight
            qw, sw, zw = validate_weight(quantized_weight, weight)
        w_sum = qw.int().sum(-1).to(I32)
        _reg_bufs(
            self,
            r1=r1.contiguous(), r2=r2.contiguous(), perm=perm.contiguous(),
            bias=bias.contiguous() if bias is not None else None,
            weight=pack(qw), weight_scale=sw.contiguous(), weight_zero=zw.contiguous(),
            weight_sum=w_sum, weight_correction=self.k * zw.to(I32) - w_sum,
            epilogue_bias=bias.contiguous() if bias is not None else torch.zeros(self.n, device=dev, dtype=dtype),
        )
        self.arch = _arch(dev)
        self.hopper, self.ampere = self.arch == 90, self.arch in (80, 86, 87)
        self.gemm = load_gemm_sm90() if self.hopper else load_gemm_ampere(self.arch) if self.ampere else load_gemm()
        self.small_kernel = self.hopper or self.ampere
        self.small_m = 2 if self.ampere else (4 if self.small_kernel else 0)
        self._small_ok = {}
        self.prefetch_bytes = (0 if self.arch == 80 else 4 << 20) if self.ampere else 16 << 20
        self.next_weight_prefetch = (2 << 20) if (self.ampere and self.arch != 80) else 8 << 20
        if self.small_kernel:
            self.register_buffer("perm32", self.perm.to(I32).contiguous())
            _reg_bufs(
                self, persistent=False,
                r1t=F.pad(self.r1.t(), (0, 4)), r2t=F.pad(self.r2.t(), (0, 4)),
                small_counters=torch.zeros((3, 3, 2, 4), device=dev, dtype=I64),
            )

    def sm90_config(self, m):
        n, k = self.n, self.k
        if k >= 8192 and n <= 8192 and m <= 256:
            return 5 if m <= 16 else 6 if m <= 64 else 7 if m <= 128 else 8
        if m <= 16:
            return 0
        if m <= 64:
            return 0 if n <= 4096 else 1 if m <= 32 else 2
        if m <= 128:
            return 6 if n <= 4096 else 3
        if m <= 256:
            return 2 if n <= 4096 else 4 if n <= 16384 else 3
        return 3 if m <= 512 and n <= 4096 else 4

    def sm80_config(self, m):
        n, k = self.n, self.k
        if m <= 128:
            return (9 if m <= 32 else 8) if (m <= 64 and n <= 4096) else (5 if m > 64 and 4096 < n < 16384 else 6)
        if m <= 256:
            return 5 if k >= 8192 else 2
        return (1 if m <= 512 else 7 if m <= 2048 else 2) if n <= 4096 else 2

    def sm86_config(self, m):
        return 8 if m <= 128 else 7 if (m <= 256 and self.n <= 4096) else 4 if (m > 2048 and self.n > 4096) else 2

    @property
    def num_gemm_configs(self):
        return 9 if self.hopper else self.gemm.duquant_gemm_num_configs() if self.ampere else 3

    def use_small(self, m):
        return m <= self.small_m and (m <= 2 or self.n <= 8192) and self.small_fits(m)

    def small_config(self, m):
        if self.small_gemv_config is not None:
            return self.small_gemv_config
        if self.arch == 80:
            return (0 if self.n * self.k <= 4096 * 4096 else 1) if m <= 1 else 2
        if self.arch in (86, 87):
            return (2 if self.k >= 8192 else 1) if m <= 1 else 2
        return 1

    def small_fits(self, m):
        bucket = (max(m, 1) - 1).bit_length()
        if bucket not in self._small_ok:
            with torch.cuda.device(self.weight.device):
                self._small_ok[bucket] = (
                    self.gemm.duquant_linear_small_plan(m, self.n, self.k, self.small_config(m), 1, (CI * 4)()) == 0
                )
        return self._small_ok[bucket]

    def launch_config(self, m):
        bm = self.rotation_bm or (16 if m <= 32 else 32 if m <= 128 else 64)
        warps = self.rotation_warps or (4 if m == 1 else 8)
        gemm = self.gemm_config
        if gemm is None:
            gemm = (
                self.sm90_config(m) if self.hopper
                else self.sm80_config(m) if self.arch == 80
                else self.sm86_config(m) if self.arch in (86, 87)
                else (2 if m >= 256 or (m >= 64 and self.n >= 8192) else 1)
            )
        return bm, warps, gemm

    def _next_prefetch_args(self):
        nxt = self.prefetch_next
        if nxt is None or not getattr(nxt, "small_kernel", False):
            return (0, 0, 0, 0, 0, 0)
        return (*_ptrs(nxt.r1t, nxt.r2t, nxt.perm32), nxt.k, nxt.weight.data_ptr(), min(nxt.weight.numel(), self.next_weight_prefetch))

    def small_linear(self, x, y=None):
        m, dev = x.numel() // self.k, x.device
        part = torch.empty((3, m, self.k // 128), device=dev, dtype=F32)
        a, s, zero, sums = _alloc_act(m, self.k // 2, U8, dev)
        cfg, do_gemv = self.small_config(m), int(y is not None)
        ctr = self.small_counters[(max(m, 1) - 1).bit_length(), cfg, do_gemv]
        status = self.gemm.duquant_linear_small(
            *_ptrs(x, self.r1t, self.r2t, self.perm32, self.weight, y),
            m, self.n, self.k, float(self.act_clip),
            torch.cuda.current_stream().cuda_stream, cfg,
            *_ptrs(
                self.weight_scale, self.weight_zero, self.weight_correction, self.epilogue_bias,
                part[0], part[1], part[2], a, s, zero, sums,
            ),
            do_gemv, self.prefetch_bytes, *_ptrs(ctr, self.small_trace),
            *self._next_prefetch_args(),
        )
        _req(not status, f"small-M DuQuant kernel failed: {status}", RuntimeError)
        return a, s, zero, sums

    def activation(self, x, unpacked=None):
        m = x.numel() // self.k
        if unpacked is None and self.use_small(m):
            return self.small_linear(x)
        if unpacked is None:
            unpacked = self.hopper and m > 1
        t, z = torch.empty_like(x), torch.empty_like(x)
        bm, warps, _ = self.launch_config(m)
        grid, trans = (triton.cdiv(m, bm), self.k // 128), self.transposed_rotation and m > 1
        for src, rot, dst, perm in ((x, self.r1, t, False), (t, self.r2, z, True)):
            _rotate[grid](src, rot, self.perm, dst, m, self.k, perm, bm, trans, num_warps=warps)
        a, s, zero, sums = _alloc_act(m, self.k if unpacked else self.k // 2, I8 if unpacked else U8, x.device)
        _quant[(m,)](z, a, s, zero, sums, m, self.k, self.act_clip, triton.next_power_of_2(self.k), unpacked)
        return a, s, zero, sums

    def forward(self, x):
        _req(
            x.dtype == F16 and x.device == self.weight.device and x.is_contiguous() and x.shape[-1] == self.k,
            "input must be contiguous FP16 [...,K] on weight device",
        )
        m, out_shape = x.numel() // self.k, (*x.shape[:-1], self.n)
        if m == 0:
            return torch.empty(out_shape, device=x.device, dtype=F16)
        _, _, gemm_config = self.launch_config(m)
        with torch.cuda.device(x.device):
            y = torch.empty(out_shape, device=x.device, dtype=F16)
            if self.use_small(m):
                self.small_linear(x, y)
                return y
            a, s, z, sums = self.activation(x)
            if m == 1:
                _gemv[(triton.cdiv(self.n, self.gemv_bn),)](
                    a, s, z, self.weight, self.weight_scale, self.weight_zero,
                    self.weight_sum, sums, self.bias, y, self.n, self.k,
                    self.bias is not None, self.gemv_bn, self.gemv_bk,
                )
                return y
            prefix = "duquant_sm90_gemm" if self.hopper else "duquant_gemm"
            stream = torch.cuda.current_stream().cuda_stream
            out_buf = y if self.fused_epilogue else torch.empty((m, self.n), device=x.device, dtype=I32)
            extra = (
                _ptrs(s, z, sums, self.weight_scale, self.weight_zero, self.weight_correction, self.epilogue_bias)
                if self.fused_epilogue else ()
            )
            status = getattr(self.gemm, f"{prefix}_fused" if self.fused_epilogue else prefix)(
                *_ptrs(a, self.weight, out_buf), m, self.n, self.k, stream, gemm_config, *extra,
            )
            _req(not status, f"CUTLASS {'fused ' if self.fused_epilogue else ''}GEMM failed: {status}", RuntimeError)
            if self.fused_epilogue:
                return y
            out = (
                out_buf.float() + z[:, None].float() * self.weight_correction - self.weight_zero.float() * sums[:, None]
            ) * s[:, None].float() * self.weight_scale.float()
            return (out + self.bias.float() if self.bias is not None else out).half().view(out_shape)
