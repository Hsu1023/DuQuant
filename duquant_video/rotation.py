"""Two DuQuant block rotations separated by a channel-wise zigzag permutation."""
from functools import lru_cache

import torch

BLOCK = 128


def _swap(matrix, channel):
    indices = torch.arange(BLOCK, device=matrix.device)
    indices[0], indices[channel] = channel, 0
    return matrix.index_select(0, indices).index_select(1, indices)


@lru_cache(maxsize=1)
def _base():
    # Construct the Givens base in memory; no serialized rotation table required.
    r = torch.eye(BLOCK)
    for i in range(BLOCK - 1):
        c, s = (i + 2) ** -0.5, ((i + 1) / (i + 2)) ** 0.5
        step = torch.tensor([[c, -s], [s, c]])
        r[i:i + 2] = step @ r[i:i + 2]
    return _swap(r, BLOCK - 1)


def _search(rows, steps, generator):
    device = rows.device
    q = torch.eye(BLOCK, device=device)
    noise = torch.randn(BLOCK - 1, BLOCK - 1, generator=generator)
    q[1:, 1:] = torch.linalg.qr(noise.to(device)).Q
    basis = _base().to(device) @ q
    x = rows.reshape(-1, BLOCK)
    best = current = torch.eye(BLOCK, device=device)
    best_span = torch.max(x) - torch.min(x)
    for _ in range(steps):
        # The flattened maximum identifies a channel by its column, not its token.
        channel = x.abs().argmax().item() % BLOCK
        step = _swap(basis, channel)
        x = x @ step
        current = current @ step
        span = torch.max(x) - torch.min(x)
        if span < best_span:
            best_span, best = span, current
    return (rows.reshape(-1, BLOCK) @ best).reshape_as(rows), best


@torch.no_grad()
def calibrate_rotation(rows, steps, generator):
    if rows.ndim != 2 or not rows.numel() or rows.shape[1] % BLOCK:
        raise ValueError("Expected nonempty calibration rows with width divisible by 128")
    first, r1 = _search(rows.float(), steps, generator)
    order = first.abs().amax(0).argsort(descending=True, stable=True)
    grid = order.reshape(BLOCK, -1)
    grid[1::2] = grid[1::2].flip(1)
    permutation = grid.T.contiguous().flatten()
    _, r2 = _search(first.index_select(1, permutation), steps, generator)
    return torch.stack([r1, r2]), permutation


def transform(x, rotations, permutation):
    first = (x.reshape(-1, BLOCK) @ rotations[0]).reshape(-1, x.shape[-1])
    shuffled = first.index_select(1, permutation)
    return (shuffled.reshape(-1, BLOCK) @ rotations[1]).reshape_as(x)
