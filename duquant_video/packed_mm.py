"""Optional signed-nibble weight products. Multiplication uses INT8, not INT4 MMA."""
import torch
import triton
import triton.language as tl


@triton.jit
def _packed_mm(a, w, out, m, n, k: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 32 + tl.arange(0, 32)
    acc = tl.zeros((32, 32), dtype=tl.int32)
    for block in range(0, k // 64):
        channel = block * 64 + tl.arange(0, 64)
        x = tl.load(a + row[:, None] * k + channel[None, :], row[:, None] < m, 0)
        byte = tl.load(w + col[None, :] * (k // 2) + channel[:, None] // 2,
                       col[None, :] < n, 0).to(tl.int32)
        code = (byte >> ((channel[:, None] % 2) * 4)) & 15
        y = ((code ^ 8) - 8).to(tl.int8)
        acc = tl.dot(x, y, acc, out_dtype=tl.int32)
    tl.store(out + row[:, None] * n + col[None, :], acc,
             (row[:, None] < m) & (col[None, :] < n))


def packed_mm(a, packed):
    if (a.ndim != 2 or packed.ndim != 2 or a.device != packed.device
            or a.dtype != torch.int8 or packed.dtype != torch.uint8
            or a.shape[1] != 2 * packed.shape[1] or a.shape[1] % 64):
        raise ValueError("Expected INT8 [M,K] and packed UINT8 [N,K/2] with K divisible by 64")
    m, k = a.shape
    n = packed.shape[0]
    out = torch.empty((m, n), device=a.device, dtype=torch.int32)
    if m and n:
        _packed_mm[(triton.cdiv(m, 32), triton.cdiv(n, 32))](
            a.contiguous(), packed.contiguous(), out, m, n, k
        )
    return out
