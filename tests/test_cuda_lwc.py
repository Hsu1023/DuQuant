from importlib.util import find_spec
from unittest import SkipTest

if find_spec("triton") is None:
    raise SkipTest("The packed CUDA backend requires Triton")

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duquant_cuda.decoder import random_rotations
from duquant_cuda.lwc import LWCDecoder, LWCLinear, qdq_ste, ste_round
from duquant_cuda.lwc_quant import weight_qdq_ste


def test_lwc_weight_qdq_ste_forward_and_backward_parity():
    torch.manual_seed(5)
    w = torch.randn(32, 256, device="cuda", dtype=torch.float16)
    xmin = w.amin(-1, keepdim=True)
    xmax = w.amax(-1, keepdim=True)
    lo1 = torch.full((32, 1), 0.8, device="cuda", dtype=torch.float16, requires_grad=True)
    hi1 = torch.full((32, 1), 0.85, device="cuda", dtype=torch.float16, requires_grad=True)
    lo2 = lo1.detach().clone().requires_grad_(True)
    hi2 = hi1.detach().clone().requires_grad_(True)

    y_fused = weight_qdq_ste(w, xmin, xmax, lo1, hi1)
    y_ref = qdq_ste(w, lo2, hi2)
    assert torch.allclose(y_fused.float(), y_ref.float(), atol=1e-2, rtol=1e-2)

    g = torch.randn_like(w)
    (y_fused * g).sum().backward()
    (y_ref * g).sum().backward()
    assert torch.allclose(lo1.grad.float(), lo2.grad.float(), atol=5e-2, rtol=5e-2)
    assert torch.allclose(hi1.grad.float(), hi2.grad.float(), atol=5e-2, rtol=5e-2)

    t = torch.tensor([1.2, 2.7, -0.6], requires_grad=True)
    r = ste_round(t)
    assert torch.equal(r.detach(), t.detach().round())
    r.sum().backward()
    assert torch.equal(t.grad, torch.ones_like(t))


def test_lwc_linear_and_decoder_export_bounds():
    torch.manual_seed(6)
    h, kv_h, inter = 256, 128, 256
    cfg = {
        "hidden_size": h,
        "intermediate_size": inter,
        "num_attention_heads": h // 128,
        "num_key_value_heads": kv_h // 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
    }
    weights = {
        "input_layernorm.weight": torch.ones(h, device="cuda", dtype=torch.float16),
        "post_attention_layernorm.weight": torch.ones(h, device="cuda", dtype=torch.float16),
        "self_attn.q_proj.weight": torch.randn(h, h, device="cuda", dtype=torch.float16) * 0.05,
        "self_attn.k_proj.weight": torch.randn(kv_h, h, device="cuda", dtype=torch.float16) * 0.05,
        "self_attn.v_proj.weight": torch.randn(kv_h, h, device="cuda", dtype=torch.float16) * 0.05,
        "self_attn.o_proj.weight": torch.randn(h, h, device="cuda", dtype=torch.float16) * 0.05,
        "mlp.gate_proj.weight": torch.randn(inter, h, device="cuda", dtype=torch.float16) * 0.05,
        "mlp.up_proj.weight": torch.randn(inter, h, device="cuda", dtype=torch.float16) * 0.05,
        "mlp.down_proj.weight": torch.randn(h, inter, device="cuda", dtype=torch.float16) * 0.05,
    }
    rots = random_rotations(h, inter, "cuda")
    lin = LWCLinear(weights["self_attn.q_proj.weight"], rots["qkv"])
    x = torch.randn(1, 4, h, device="cuda", dtype=torch.float16) * 0.2
    yl = lin(x)
    assert yl.shape == x.shape
    yl.float().sum().backward()
    assert lin.lower.grad is not None and lin.upper.grad is not None

    dec = LWCDecoder(weights, rots, cfg)
    yd = dec(x)
    assert yd.shape == x.shape and torch.isfinite(yd).all()
    bounds = dec.export_bounds()
    assert set(bounds.keys()) == {"qkv", "o", "gate_up", "down"}
    for lo, hi in bounds.values():
        assert (lo > 0).all() and (lo < 1).all() and (hi > 0).all() and (hi < 1).all()
