"""Characterization tests for quantize/{du_norm,int_linear,int_matmul,utils}.py."""
from types import SimpleNamespace
import pytest
import torch
import torch.nn as nn

from quantize.du_norm import DuLayerNorm, DuLlamaRMSNorm, DuMistralRMSNorm
from quantize.int_linear import QuantLinear
from quantize.int_matmul import QuantMatMul
from quantize import utils as qutils


def _wparams(lwc=True, quant_method="duquant"):
    return dict(
        n_bits=4,
        per_channel_axes=[0],
        symmetric=True,
        dynamic_method="per_channel",
        group_size=None,
        lwc=lwc,
        swc=None,
        quant_method=quant_method,
        block_size=16,
        max_rotation_step=4,
        permutation_times=1,
    )


def _aparams(quant_method="duquant"):
    return dict(
        n_bits=4,
        per_channel_axes=[],
        symmetric=False,
        lac=0.9,
        act_group_size=None,
        dynamic_method="per_token",
        quant_method=quant_method,
        block_size=16,
        max_rotation_step=4,
        permutation_times=1,
    )


def test_du_norms_forward_and_temp_params():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)
    ln = nn.LayerNorm(16)
    dln = DuLayerNorm(ln)
    assert torch.allclose(dln(x), ln(x), atol=1e-6)
    dln.set_quant_state(False, False)
    assert dln.use_act_quant is False
    dln.use_temporary_parameter = True
    dln.temp_weight = ln.weight * 2.0
    dln.temp_bias = ln.bias + 0.5
    ref_tmp = nn.functional.layer_norm(x, (16,), dln.temp_weight, dln.temp_bias, eps=ln.eps)
    assert torch.allclose(dln(x), ref_tmp, atol=1e-6)

    for Cls in (DuLlamaRMSNorm, DuMistralRMSNorm):
        ori = SimpleNamespace(weight=torch.linspace(0.5, 1.5, 16))
        rn = Cls(ori, eps=1e-5)
        out = rn(x)
        var = x.float().pow(2).mean(-1, keepdim=True)
        expected = (ori.weight * (x * torch.rsqrt(var + 1e-5))).to(x.dtype)
        assert torch.allclose(out, expected, atol=1e-6)
        rn.use_temporary_parameter = True
        rn.temp_weight = ori.weight * 0.5
        rn.temp_bias = torch.full((16,), 0.25)
        out_tmp = rn(x)
        expected_tmp = (rn.temp_weight * (x * torch.rsqrt(var + 1e-5)) + rn.temp_bias).to(x.dtype)
        assert torch.allclose(out_tmp, expected_tmp, atol=1e-6)


def test_quant_linear_and_matmul_states(tmp_path, monkeypatch):
    import pickle
    monkeypatch.chdir(tmp_path)
    with open(tmp_path / "Rot.pkl", "wb") as f:
        pickle.dump({16: torch.eye(16), 32: torch.eye(32)}, f)
    torch.manual_seed(1)
    lin1 = nn.Linear(32, 16, bias=True)
    lin2 = nn.Linear(32, 16, bias=False)
    ql1 = QuantLinear(lin1, _wparams(), _aparams())
    ql2 = QuantLinear(lin2, _wparams(), _aparams())
    x = torch.randn(1, 4, 32)

    # Default unquantized path matches nn.Linear exactly
    assert torch.allclose(ql1(x), lin1(x), atol=1e-6)
    assert int(ql1.init_duquant_params.item()) == 0

    # Enable weight+act quantization triggers DuQuant init and param copy
    ql1.set_quant_state(True, True)
    y1 = ql1(x)
    assert y1.numel() == 4 * 16
    assert torch.isfinite(y1).all()
    assert int(ql1.init_duquant_params.item()) == 1

    ql2.copy_quantizers_duquant_params(ql1)
    assert int(ql2.init_duquant_params.item()) == 1
    ql2.set_quant_state(True, True)
    assert torch.isfinite(ql2(x)).all()

    # Temporary parameter path
    ql1.use_temporary_parameter = True
    ql1.temp_weight = lin1.weight * 0.5
    ql1.temp_bias = lin1.bias * 0.0
    ql1.set_quant_state(False, False)
    assert torch.allclose(ql1(x), nn.functional.linear(x, ql1.temp_weight, ql1.temp_bias), atol=1e-6)

    # Disabled input quant path
    ql_no_act = QuantLinear(lin2, _wparams(quant_method=None), _aparams(quant_method=None), disable_input_quant=True)
    assert ql_no_act.act_quantizer is None
    assert int(ql_no_act.init_duquant_params.item()) == 1
    assert torch.allclose(ql_no_act(x), lin2(x), atol=1e-6)

    # QuantMatMul
    qmm = QuantMatMul(_aparams(quant_method=None), _aparams(quant_method=None), matmul_func=torch.matmul, rotate=None)
    a = torch.randn(2, 4, 16)
    b = torch.randn(2, 16, 4)
    assert torch.allclose(qmm.quant_x1(a), a)
    assert torch.allclose(qmm.quant_x2(b), b)
    qmm.set_quant_state(False, True)
    qa, qb = qmm.quant_x1(a), qmm.quant_x2(b)
    assert not torch.allclose(qa, a)
    assert torch.allclose(qmm(qa, qb), torch.matmul(qa, qb), atol=1e-6)


def test_quantize_utils_parameter_helpers_and_transforms():
    torch.manual_seed(2)
    t = torch.tensor([-0.001, 0.002, -0.5, 0.8], requires_grad=True)
    tr = qutils.truncate_number(t, threshold=1e-2)
    assert torch.allclose(tr.detach(), torch.tensor([-1e-2, 1e-2, -0.5, 0.8]))
    tr.sum().backward()
    assert torch.allclose(t.grad, torch.ones_like(t))

    # Build a minimal Llama-like block to exercise smooth/post/inplace helpers
    class MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            wp, ap = _wparams(lwc=True, quant_method=None), _aparams(quant_method=None)
            self.input_layernorm = DuLlamaRMSNorm(SimpleNamespace(weight=torch.ones(16)))
            self.post_attention_layernorm = DuLlamaRMSNorm(SimpleNamespace(weight=torch.ones(16)))
            self.self_attn = nn.Module()
            self.self_attn.q_proj = QuantLinear(nn.Linear(16, 16), wp, ap)
            self.self_attn.k_proj = QuantLinear(nn.Linear(16, 16), wp, ap)
            self.self_attn.v_proj = QuantLinear(nn.Linear(16, 16), wp, ap)
            self.self_attn.o_proj = QuantLinear(nn.Linear(16, 16), wp, ap)
            self.mlp = nn.Module()
            self.mlp.up_proj = QuantLinear(nn.Linear(16, 32), wp, ap)
            self.mlp.gate_proj = QuantLinear(nn.Linear(16, 32), wp, ap)
            self.mlp.down_proj = QuantLinear(nn.Linear(32, 16), wp, ap)
            self.qkv_smooth_scale = nn.Parameter(torch.full((16,), 1.2))
            self.qkv_smooth_shift = nn.Parameter(torch.zeros(16))
            self.fc1_smooth_scale = nn.Parameter(torch.full((16,), 1.1))
            self.fc1_smooth_shift = nn.Parameter(torch.zeros(16))
            self.down_smooth_scale = nn.Parameter(torch.full((32,), 0.9))
            self.down_smooth_shift = nn.Parameter(torch.zeros(32))
            self.out_smooth_scale = nn.Parameter(torch.full((16,), 1.05))
            self.out_smooth_shift = nn.Parameter(torch.zeros(16))
            self.qkt_smooth_scale = nn.Parameter(torch.full((16,), 1.0))
            self.qkv_post_scale = nn.Parameter(torch.full((16,), 1.05))
            self.fc1_post_scale = nn.Parameter(torch.full((16,), 1.05))
            self.down_post_scale = nn.Parameter(torch.full((32,), 1.05))
            self.out_post_scale = nn.Parameter(torch.full((16,), 1.05))

    blk = MiniBlock().float()
    for m in blk.modules():
        if isinstance(m, QuantLinear):
            m._buffers["weight"] = m.weight.detach().clone()
            if m.bias is not None:
                m._buffers["bias"] = m.bias.detach().clone()
    assert len(list(qutils.smooth_parameters(blk))) == 9
    assert len(list(qutils.let_parameters(blk))) == 4
    assert len(list(qutils.lwc_parameters(blk))) == 14
    assert len(list(qutils.get_duquant_parameters(blk, use_shift=True))) == 23
    assert len(list(qutils.get_duquant_parameters(blk, use_shift=False))) == 19
    assert len(list(qutils.get_post_parameters(blk))) == 18

    qutils.set_requires_grad(qutils.let_parameters(blk), False)
    assert all(not p.requires_grad for p in qutils.let_parameters(blk))
    qutils.set_requires_grad(qutils.let_parameters(blk), True)

    sd = qutils.duquant_state_dict(blk)
    assert "qkv_smooth_scale" in sd and "qkv_post_scale" in sd

    args = SimpleNamespace(smooth=True, let=True)
    qutils.smooth_and_quant_temporary(blk, args, isllama=True)
    assert blk.self_attn.q_proj.use_temporary_parameter is True
    assert hasattr(blk.self_attn.q_proj, "temp_weight")
    qutils.clear_temp_variable(blk)
    assert not hasattr(blk.self_attn.q_proj, "temp_weight")

    qutils.smooth_and_let_inplace(blk, args)
    assert blk.self_attn.q_proj.use_temporary_parameter is False

    qutils.post_rotate_quant_temporary(blk, args)
    assert blk.self_attn.q_proj.act_quantizer.let_s is blk.qkv_post_scale
    blk.qkv_post_scale.data.fill_(1e-4)
    qutils.post_quant_inplace(blk, args)
    assert torch.allclose(blk.qkv_post_scale.data, torch.full((16,), 1e-2))

    qutils.set_registered_x_none(blk)
    assert blk.self_attn.q_proj.act_quantizer.registered_x is None
    qutils.set_init_duquant_params_state(blk, False)
    assert bool(blk.self_attn.q_proj.init_duquant_params.item()) is False

    qutils.quant_soft_inplace(blk)
    qutils.quant_inplace(blk)
    qutils.register_scales_and_zeros(blk)
    assert hasattr(blk.self_attn.q_proj.weight_quantizer, "scales")
    qutils.set_quant_state(blk, weight_quant=True, act_quant=False)
    assert blk.self_attn.q_proj.use_weight_quant is True
    assert blk.self_attn.q_proj.use_act_quant is False
