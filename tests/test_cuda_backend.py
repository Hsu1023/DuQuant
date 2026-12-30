"""Behavioral characterization tests for cuda-gemm-backend (public contract only)."""
from __future__ import annotations

from importlib.util import find_spec
from unittest import SkipTest

if find_spec("triton") is None:
    raise SkipTest("The packed CUDA backend requires Triton")

import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duquant_cuda import backend as backend_mod
from duquant_cuda.backend import DuQuantLinearCUDA, affine_quant, pack, transform
from duquant_cuda.ptq import gptq, search_activation, symmetric_rtn, validate_weight


def test_backend_affine_quant_pack_transform_and_linear_activation(monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(16, 256, device="cuda", dtype=torch.float16)
    q, s, z = affine_quant(x, 0.9)
    assert q.dtype == torch.uint8 and q.shape == x.shape
    assert int(q.min()) >= 0 and int(q.max()) <= 15
    assert s.shape == (16,) and z.shape == (16,)

    packed = pack(q)
    assert packed.shape == (16, 128) and packed.dtype == torch.uint8
    assert torch.equal(packed & 0xF, q[:, 0::2])
    assert torch.equal(packed >> 4, q[:, 1::2])

    r1 = torch.linalg.qr(torch.randn(128, 128, device="cuda"))[0].half().contiguous()
    r2 = torch.linalg.qr(torch.randn(128, 128, device="cuda"))[0].half().contiguous()
    perm = torch.randperm(256, device="cuda", dtype=torch.int32)
    ref = transform(x, r1, perm, r2)
    assert ref.shape == x.shape and torch.isfinite(ref).all()

    # Public DuQuantLinearCUDA activation quantization & dispatch config
    monkeypatch.setattr(backend_mod, "load_gemm_sm90", lambda: None)
    monkeypatch.setattr(backend_mod, "load_gemm", lambda: None)
    w = torch.randn(128, 256, device="cuda", dtype=torch.float16) * 0.1
    layer = DuQuantLinearCUDA(w, r1, perm, r2, weight_clip=0.8, act_clip=0.9)
    assert isinstance(layer.sm90_config(16), int)
    assert isinstance(layer.sm80_config(16), int)
    assert isinstance(layer.sm86_config(16), int)
    assert layer.num_gemm_configs >= 1
    assert isinstance(layer.launch_config(16), tuple)

    qa, sa, za, asum = layer.activation(x, unpacked=False)
    ref_q, ref_s, ref_z = affine_quant(ref, 0.9)
    assert qa.shape == (16, 128) and sa.shape == (16,) and za.shape == (16,) and asum.shape == (16,)
    assert torch.allclose(sa.float(), ref_s.float(), atol=5e-3, rtol=5e-2)
    assert torch.allclose(za.float(), ref_z.float(), atol=1.0)


def test_ptq_rtn_search_activation_and_gptq():
    torch.manual_seed(1)
    w = torch.randn(64, 256, device="cuda", dtype=torch.float16)
    state, stats = symmetric_rtn(w, [0.75, 0.85, 0.95, 1.0])
    q, s, z = validate_weight(state, w)
    assert q.shape == w.shape and (z == 8).all()
    assert 0.75 <= stats["clip_min"] <= stats["clip_max"] <= 1.0
    assert stats["weight_mse"] >= 0.0

    bad = dict(state, zero=torch.full_like(s, 7))
    with pytest.raises(ValueError):
        validate_weight(bad, w)

    x = torch.randn(32, 256, device="cuda", dtype=torch.float16)
    best_ratio, info = search_activation(x, [0.8, 0.9, 1.0])
    assert best_ratio in (0.8, 0.9, 1.0) and info["rows"] == 32

    hess = (x.float().T @ x.float()) / len(x) + 0.1 * torch.eye(256, device="cuda")
    gstate, ginfo = gptq(w, hess, s, damp=0.01, block=128)
    gq, gs, gz = validate_weight(gstate, w)
    assert gq.shape == w.shape and gs.shape == s.shape and gz.shape == z.shape
    assert ginfo["blocksize"] == 128 and ginfo["damping"] >= 0.0
