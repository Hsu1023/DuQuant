import torch
import triton
import triton.language as tl

from .backend import C, F16, U8, _clamp, _req, affine_quant, libdevice


def validate_weight(state, weight):
    q, s, z = state["codes"], state["scale"], state["zero"]
    n, k = weight.shape
    _req(
        (q.shape, q.dtype) == ((n, k), U8)
        and (s.shape, s.dtype) == ((n,), F16)
        and (z.shape, z.dtype) == ((n,), F16)
        and all(t.device == weight.device for t in (q, s, z)),
        "Invalid exported weight shape, dtype or device",
    )
    _req(
        bool((q <= 15).all()) and bool(torch.isfinite(s).all()) and bool((s > 0).all()) and bool((z == 8).all()),
        "Invalid symmetric INT4 codes/parameters",
    )
    return q, s, z


@torch.no_grad()
def symmetric_rtn(weight, ratios):
    n, dev = weight.shape[0], weight.device
    codes = torch.empty_like(weight, dtype=U8)
    scales = torch.empty(n, device=dev, dtype=F16)
    clips, errors = torch.empty(n, device=dev), torch.empty(n, device=dev)
    for start in range(0, n, 256):
        w = weight[start : start + 256].float()
        sl = slice(start, start + len(w))
        bound, best = w.abs().amax(1), torch.full((len(w),), float("inf"), device=dev)
        bs, bc = torch.empty(len(w), device=dev, dtype=F16), torch.empty(len(w), device=dev)
        for ratio in ratios:
            scale = (bound * ratio / 7).clamp(1.0e-5, 1.0e4).half()
            err = (w - (w / scale[:, None]).round().clamp(-8, 7) * scale[:, None]).square().mean(1)
            take = err < best
            best = torch.minimum(best, err)
            bs = torch.where(take, scale, bs)
            bc = torch.where(take, ratio, bc)
        scales[sl], clips[sl], errors[sl] = bs, bc, best
        codes[sl] = ((w / bs[:, None]).round().clamp(-8, 7) + 8).byte()
    return (
        {"codes": codes, "scale": scales, "zero": torch.full_like(scales, 8)},
        {
            "clip_min": clips.min().item(), "clip_mean": clips.mean().item(),
            "clip_max": clips.max().item(), "weight_mse": errors.mean().item(),
            "clips": clips.cpu(),
        },
    )


@torch.no_grad()
def search_activation(x, ratios):
    errors = []
    for ratio in ratios:
        total = 0.0
        for chunk in x.split(512):
            q, s, z = affine_quant(chunk, ratio)
            total += (((q.half() - z[:, None]) * s[:, None]).float() - chunk.float()).square().sum().item()
        errors.append(total / x.numel())
    chosen = ratios[min(range(len(errors)), key=errors.__getitem__)]
    return chosen, {"ratios": ratios, "mse": errors, "chosen": chosen, "rows": len(x)}


@triton.jit
def _gptq_block(W, HI, SCALE, CODES, ERROR, N: C, K: C, START: C, B: C, R: C):
    row, col = tl.program_id(0) * R + tl.arange(0, R), tl.arange(0, B)
    rm = row < N
    w = tl.load(W + row[:, None] * K + START + col[None, :], rm[:, None], 0)
    s = tl.load(SCALE + row, rm, 1).to(tl.float32)
    for i in range(B):
        wi = tl.sum(tl.where(col[None, :] == i, w, 0.0), 1)
        code = _clamp(libdevice.nearbyint(tl.div_rn(wi, s)), -8.0, 7.0)
        hi_row = (START + i) * K + START
        error = tl.div_rn(wi - code * s, tl.load(HI + hi_row + i))
        tl.store(CODES + row * K + START + i, (code + 8).to(tl.uint8), rm)
        tl.store(ERROR + row * B + i, error, rm)
        w = w - tl.where(col[None, :] >= i, error[:, None] * tl.load(HI + hi_row + col)[None, :], 0.0)


@torch.no_grad()
def gptq(weight, hessian, scale, damp=0.01, block=128):
    w, h = weight.float().clone(), hessian.float().clone()
    n, k = w.shape
    _req(k % block == 0, "GPTQ input width must be divisible by block size")
    dead = h.diag() == 0
    h[dead, dead] = 1
    w[:, dead] = 0
    diag = torch.arange(k, device=w.device)
    damping = damp * h.diag().mean()
    h[diag, diag] += damping
    inv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True).contiguous()
    codes, error = torch.empty_like(weight, dtype=U8), torch.empty((n, block), device=w.device)
    for start in range(0, k, block):
        _gptq_block[(triton.cdiv(n, 16),)](
            w, inv, scale, codes, error, n, k, start, block, 16, enable_fp_fusion=False, num_warps=4,
        )
        if start + block < k:
            w[:, start + block :] -= error @ inv[start : start + block, start + block :]
    return (
        {"codes": codes, "scale": scale, "zero": torch.full_like(scale, 8)},
        {"damping": damping.item(), "dead_columns": dead.sum().item(), "blocksize": block, "act_order": False},
    )
