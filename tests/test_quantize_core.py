import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantize.const import CLIPMAX, CLIPMIN
from quantize.quantizer import UniformAffineQuantizer, round_ste
import utils


def test_utils_hadamard_exchange_and_rot():
    assert CLIPMIN == 1e-5 and CLIPMAX == 1e4
    h = utils.get_hadamard(16)
    assert h.shape == (16, 16)
    assert torch.allclose(h @ h.T, torch.eye(16), atol=1e-5)

    m = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    swapped = utils.exchange_row_col(m, 0, 2)
    assert swapped[0, 0] == m[2, 2] and swapped[2, 2] == m[0, 0]
    assert swapped[0, 1] == m[2, 1] and swapped[1, 0] == m[1, 2]

    p = torch.tensor([3.0, 4.0], requires_grad=True)
    (p.square().sum() * 0.5).backward()
    assert math.isclose(utils.ampscaler_get_grad_norm([p]).item(), 5.0, rel_tol=1e-5)
    assert utils.ampscaler_get_grad_norm([]).item() == 0.0


def test_rotation_base():
    pytest.importorskip("triton")
    from duquant_cuda.calibration import install_rotation_base

    install_rotation_base(128)
    assert 128 in utils.Rot and utils.Rot[128].shape == (128, 128)
    torch.manual_seed(0)
    r = utils.get_rot(128, device="cpu")
    assert r.shape == (128, 128)
    assert torch.allclose(r @ r.T, torch.eye(128), atol=1e-2)


def test_quantizer_fake_quant_and_duquant_calibration():
    torch.manual_seed(1)
    x = torch.randn(4, 8, requires_grad=True)
    y = round_ste(x)
    assert torch.equal(y.detach(), x.detach().round())
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))

    # Asymmetric & symmetric per-token calibration
    for sym in (False, True):
        q = UniformAffineQuantizer(
            n_bits=4, symmetric=sym, dynamic=True, dynamic_method="per_token",
            quant_method=None, lac=0.9,
        )
        t = torch.randn(6, 128, dtype=torch.float16)
        out = q(t)
        assert out.shape == t.shape
        assert torch.isfinite(out).all()
        assert q.scale.shape == (6, 1)

    # Hadamard rotation path (rotate=None)
    qh = UniformAffineQuantizer(
        n_bits=4, dynamic=True, dynamic_method="per_token",
        quant_method="duquant", block_size=64, rotate=None,
    )
    out_h = qh(torch.randn(4, 128))
    assert out_h.shape == (4, 128) and torch.isfinite(out_h).all()


def test_online_rotation_and_parameter_copy():
    pytest.importorskip("triton")
    from duquant_cuda.calibration import install_rotation_base

    install_rotation_base(128)
    torch.manual_seed(2)
    qd = UniformAffineQuantizer(
        n_bits=4, dynamic=True, dynamic_method="per_token",
        quant_method="duquant", block_size=128, rotate=True,
        max_rotation_step=8, permutation_times=1, lac=0.9,
    )
    w = torch.randn(16, 256)
    w_rot = qd.online_duquant_cali(w)
    assert w_rot.shape == w.shape
    assert qd.R.shape == (2, 128, 128)
    assert qd.permutation_list.shape == (1, 256)
    assert sorted(qd.permutation_list[0].tolist()) == list(range(256))
    assert qd.calculate_std(w) >= 0.0
    qd.init_duquant_params = torch.tensor(1)
    qd.register_duquant_params()
    qd2 = UniformAffineQuantizer(
        n_bits=4, dynamic=True, dynamic_method="per_token",
        quant_method="duquant", block_size=128, rotate=True,
    )
    qd2.copy_duquant_params(qd)
    assert torch.equal(qd2.R, qd.R)


@pytest.mark.parametrize("name", ["smooth_scales", "let_s"])
def test_fp32_scale_division_preserves_activation_dtype(name):
    q = UniformAffineQuantizer(n_bits=16)
    x = torch.arange(1, 129, dtype=torch.float16).view(1, 128)
    scales = torch.linspace(0.4, 1.6, 128, dtype=torch.float32)
    setattr(q, name, scales)
    expected = x.clone()
    with torch.autocast("cpu", dtype=torch.float16):
        expected /= scales
        actual = q(x)
    assert actual.dtype == x.dtype
    assert torch.equal(actual, expected)


def test_calibration_smoothing_and_calibrating_linear():
    pytest.importorskip("triton")
    from duquant_cuda.calibration import (
        CalibratingLinear, apply_smoothing, install_rotation_base, smoothing_scales,
    )

    torch.manual_seed(3)
    h, kv_h, inter = 256, 128, 256
    weights = {
        "input_layernorm.weight": torch.ones(h, dtype=torch.float16),
        "post_attention_layernorm.weight": torch.ones(h, dtype=torch.float16),
        "self_attn.q_proj.weight": torch.randn(h, h, dtype=torch.float16),
        "self_attn.k_proj.weight": torch.randn(kv_h, h, dtype=torch.float16),
        "self_attn.v_proj.weight": torch.randn(kv_h, h, dtype=torch.float16),
        "self_attn.o_proj.weight": torch.randn(h, h, dtype=torch.float16),
        "mlp.gate_proj.weight": torch.randn(inter, h, dtype=torch.float16),
        "mlp.up_proj.weight": torch.randn(inter, h, dtype=torch.float16),
        "mlp.down_proj.weight": torch.randn(h, inter, dtype=torch.float16),
    }
    maxima = {
        "qkv": torch.rand(h) + 0.5,
        "gate_up": torch.rand(h) + 0.5,
        "o": torch.rand(h) + 0.5,
        "down": torch.rand(inter) + 0.5,
    }
    scales = smoothing_scales(weights, maxima, alpha=0.5)
    assert set(scales.keys()) == {"qkv", "gate_up", "o", "down"}
    # GQA o-scales must be tied across groups (2 Q heads share 1 KV head)
    o_grouped = scales["o"].reshape(1, 2, 128)
    assert torch.equal(o_grouped[:, 0], o_grouped[:, 1])

    orig_q_prod = weights["input_layernorm.weight"].float() * weights["self_attn.q_proj.weight"].float()
    apply_smoothing(weights, scales)
    new_q_prod = weights["input_layernorm.weight"].float() * weights["self_attn.q_proj.weight"].float()
    assert torch.allclose(orig_q_prod, new_q_prod, atol=2e-2, rtol=2e-2)

    if not torch.cuda.is_available():
        pytest.skip("CalibratingLinear requires CUDA")
    install_rotation_base(128)
    torch.manual_seed(4)
    w = torch.randn(128, 256, device="cuda", dtype=torch.float16)
    cal = CalibratingLinear(w, steps=4)
    y = cal(torch.randn(1, 8, 256, device="cuda", dtype=torch.float16))
    assert y.shape == (1, 8, 128)
    assert cal.exported_rotations is not None
    r1, perm, r2 = cal.exported_rotations
    assert r1.shape == (128, 128) and perm.shape == (256,) and r2.shape == (128, 128)
