"""Characterization tests for models/transformation.py, int_{llama,mistral}_layer.py, and quantize/duquant.py."""
import logging
from types import SimpleNamespace
import torch
import torch.nn as nn

from models import transformation as tr
from models.int_llama_layer import QuantLlamaMLP, QuantLlamaAttention, QuantLlamaDecoderLayer
from models.int_mistral_layer import QuantMistralMLP, QuantMistralAttention, QuantMistralDecoderLayer
from quantize.du_norm import DuLlamaRMSNorm
from quantize.int_linear import QuantLinear
from quantize.duquant import get_named_linears, add_new_module, duquant


class _DummyRotary(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x, seq_len=None):
        s = seq_len if seq_len is not None else x.shape[-2]
        cos = torch.ones(1, s, self.head_dim, device=x.device, dtype=x.dtype)
        sin = torch.zeros(1, s, self.head_dim, device=x.device, dtype=x.dtype)
        return cos, sin


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x):
        v = x.float().pow(2).mean(-1, keepdim=True)
        return (self.weight * (x * torch.rsqrt(v + self.variance_epsilon))).to(x.dtype)


class _MiniOriLayer(nn.Module):
    def __init__(self, hidden=32, inter=64, n_heads=4, n_kv_heads=2):
        super().__init__()
        head_dim = hidden // n_heads
        self.self_attn = nn.Module()
        self.self_attn.rotary_emb = _DummyRotary(head_dim)
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)
        self.input_layernorm = _MiniRMSNorm(hidden)
        self.post_attention_layernorm = _MiniRMSNorm(hidden)

    def forward(self, x, attention_mask=None, position_ids=None):
        return (x,)


def _make_args(net="llama-7b", epochs=0, smooth=True, let=True, lwc=True, save_dir=None, resume=None):
    wp = dict(
        n_bits=4, per_channel_axes=[0], symmetric=True, dynamic_method="per_channel",
        group_size=None, lwc=lwc, swc=None, quant_method="duquant",
        block_size=16, max_rotation_step=4, permutation_times=1,
    )
    ap = dict(
        n_bits=4, per_channel_axes=[], symmetric=False, lac=0.9, act_group_size=None,
        dynamic_method="per_token", quant_method="duquant",
        block_size=16, max_rotation_step=4, permutation_times=1,
    )
    args = SimpleNamespace(
        net=net, epochs=epochs, smooth_epochs=0, smooth=smooth, let=let, lwc=lwc,
        aug_loss=False, deactive_amp=False, abits=4, wbits=4, nsamples=2, batch_size=1,
        alpha=0.5, let_alpha=0.8, let_lr=1e-3, lwc_lr=1e-3, wd=0.0,
        quant_method="duquant", save_dir=save_dir, resume=resume,
        weight_quant_params=wp, act_quant_params=ap,
        q_quant_params=ap.copy(), k_quant_params=ap.copy(),
        v_quant_params=dict(n_bits=4, per_channel_axes=[], symmetric=False, dynamic_method="per_token"),
        p_quant_params=dict(n_bits=16, metric="fix0to1"),
    )
    for name in ("q", "k", "v", "gate", "up", "down", "o"):
        setattr(args, f"{name}_weight_quant_params", wp.copy())
        setattr(args, f"{name}_act_quant_params", ap.copy())
    return args


def _make_config(hidden=32, inter=64, n_heads=4, n_kv_heads=2):
    return SimpleNamespace(
        hidden_size=hidden, intermediate_size=inter, num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads, max_position_embeddings=64,
        hidden_act="silu", use_cache=False,
    )


def test_transformation_functions_exact():
    torch.manual_seed(3)
    x = torch.tensor([-1e-4, 1e-4, 0.5], requires_grad=True)
    y = tr.truncate_number(x, threshold=1e-2)
    assert torch.allclose(y.detach(), torch.tensor([-1e-2, 1e-2, 0.5]))
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))

    ln = DuLlamaRMSNorm(_MiniRMSNorm(16))
    wp = _make_args().weight_quant_params
    ap = _make_args().act_quant_params
    fc1 = QuantLinear(nn.Linear(16, 16, bias=True), wp, ap)
    fc2 = QuantLinear(nn.Linear(16, 16, bias=True), wp, ap)
    scales = torch.linspace(0.8, 1.4, 16)
    shifts = torch.linspace(-0.1, 0.1, 16)

    # Check equivalence of smooth_ln_fcs_temporary
    inp = torch.randn(2, 4, 16)
    ref_out = fc1(ln(inp))
    tr.smooth_ln_fcs_temporary(ln, [fc1], scales, shifts)
    tmp_out = fc1(ln(inp))
    assert torch.allclose(tmp_out, ref_out, atol=1e-5)

    # Check post_* temporary helpers
    tr.post_fcs_temporary(fc1, scales)
    assert fc1.act_quantizer.let_s is scales
    assert torch.allclose(fc1.weight_quantizer.let_s, 1.0 / scales)
    tr.post_fc_fc_temporary(fc1, fc2, scales)
    assert fc1.weight_quantizer.let_s.shape == (16, 1)
    assert fc2.weight_quantizer.let_s.shape == (1, 16)
    tr.post_q_k_temporary(fc1, fc2, scales)
    assert fc2.weight_quantizer.let_s.shape == (16, 1)

    # Check smooth_fc_fc_temporary & smooth_q_k_temporary
    tr.smooth_fc_fc_temporary(fc1, fc2, scales, shifts)
    assert fc1.use_temporary_parameter and fc2.use_temporary_parameter
    tr.smooth_q_k_temporary(fc1, fc2, scales)
    assert fc1.temp_weight.shape == (16, 16)

    # Check inplace equivalence (under no_grad, matching duquant.py)
    ln2 = DuLlamaRMSNorm(_MiniRMSNorm(16))
    fc3 = QuantLinear(nn.Linear(16, 16, bias=True), wp, ap)
    fc4 = QuantLinear(nn.Linear(16, 16, bias=True), wp, ap)
    with torch.no_grad():
        ref3 = fc3(ln2(inp))
        tr.smooth_ln_fcs_inplace(ln2, [fc3], scales, shifts)
        assert torch.allclose(fc3(ln2(inp)), ref3, atol=1e-5)
        tr.smooth_fc_fc_inplace(fc3, fc4, scales, shifts)
        tr.smooth_q_k_inplace(fc3, fc4, scales)
        tr.smooth_fc_inplace(fc4, scales)
    assert fc4.act_quantizer.smooth_scales.shape == (1, 16)


def test_quant_llama_and_mistral_decoder_layers(tmp_path, monkeypatch):
    import pickle
    monkeypatch.chdir(tmp_path)
    with open(tmp_path / "Rot.pkl", "wb") as f:
        pickle.dump({16: torch.eye(16), 32: torch.eye(32)}, f)
    torch.manual_seed(4)
    cfg = _make_config(hidden=32, inter=64, n_heads=4, n_kv_heads=4)
    args = _make_args()
    ori = _MiniOriLayer(hidden=32, inter=64, n_heads=4, n_kv_heads=4).half()
    x = torch.randn(1, 6, 32, dtype=torch.float16)

    for Cls, param_fn, sd_fn in (
        (QuantLlamaDecoderLayer, "duquant_parameters", "duquant_state_dict"),
        (QuantMistralDecoderLayer, "omni_parameters", "omni_state_dict"),
    ):
        ql = Cls(cfg, ori, args).half()
        ql.let = False
        ql.set_quant_state(True, True)
        # In transformers 5.5.0, 5th arg to apply_rotary_pos_emb is unsqueeze_dim=1
        out, attn_w, pkv = ql(x, position_ids=1, output_attentions=True, use_cache=True)
        assert out.shape == (1, 6, 32) and torch.isfinite(out).all()
        assert attn_w.shape == (1, 4, 6, 6)
        assert pkv[0].shape == (1, 4, 6, 8) and pkv[1].shape == (1, 4, 6, 8)

        # Register & state helpers
        ql.register_duquant_params()
        ql.register_scales_and_zeros()
        assert hasattr(ql.self_attn.q_proj.weight_quantizer, "scales")
        assert len(list(getattr(ql, param_fn)())) > 0
        sd = getattr(ql, sd_fn)()
        assert any("bound_factor" in k for k in sd)

        # Temporary smooth + clear + inplace
        for m in ql.modules():
            if isinstance(m, QuantLinear):
                m._buffers["weight"] = m.weight.detach().clone()
        ql.smooth_and_quant_temporary()
        assert hasattr(ql.self_attn.q_proj, "temp_weight")
        ql.clear_temp_variable()
        assert not hasattr(ql.self_attn.q_proj, "temp_weight")
        ql.smooth_and_quant_inplace()
        assert ql.self_attn.q_proj.use_temporary_parameter is False


def test_duquant_end_to_end_llama_and_mistral(tmp_path, monkeypatch):
    import pickle
    monkeypatch.chdir(tmp_path)
    with open(tmp_path / "Rot.pkl", "wb") as f:
        pickle.dump({16: torch.eye(16), 32: torch.eye(32)}, f)
    torch.manual_seed(5)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Test helpers get_named_linears and add_new_module
    root = nn.Module()
    root.sub = nn.ModuleList([nn.Linear(8, 8)])
    add_new_module("sub.0", root, QuantLinear(nn.Linear(8, 8), _make_args().weight_quant_params, _make_args().act_quant_params))
    assert "sub.0" in get_named_linears(root)

    class _MiniLM(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(64, cfg.hidden_size)
            self.model.layers = nn.ModuleList([
                _MiniOriLayer(cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads)
                for _ in range(2)
            ])
            self.model.norm = _MiniRMSNorm(cfg.hidden_size)

        def forward(self, input_ids):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h, attention_mask=None, position_ids=1)[0]
            return self.model.norm(h)

    logger = logging.getLogger("test_duquant")
    for net, epochs in (("llama-7b", 0), ("mistral-7b", 1)):
        cfg = _make_config(hidden=32, inter=64, n_heads=4, n_kv_heads=4)
        m = _MiniLM(cfg).half()
        lm = SimpleNamespace(model=m, device=dev, seqlen=6)
        dataloader = [(torch.randint(0, 64, (1, 6)), None) for _ in range(2)]
        act_scales = {}
        act_shifts = {}
        for i in range(2):
            for name, dim in (
                ("self_attn.q_proj", 32), ("self_attn.o_proj", 32),
                ("mlp.up_proj", 32), ("mlp.down_proj", 64),
            ):
                act_scales[f"model.layers.{i}.{name}"] = torch.ones(dim)
                act_shifts[f"model.layers.{i}.{name}"] = torch.zeros(dim)
        save_dir = str(tmp_path / f"save_{net}")
        import os
        os.makedirs(save_dir, exist_ok=True)
        args = _make_args(net=net, epochs=epochs, smooth=True, let=True, lwc=True, save_dir=save_dir)
        out_model = duquant(lm, args, dataloader, act_scales, act_shifts, logger=logger)
        assert isinstance(out_model.model.layers[0], QuantLlamaDecoderLayer if "llama" in net else QuantMistralDecoderLayer)
        ckpt = torch.load(os.path.join(save_dir, "duquant_parameters.pth"), weights_only=False)
        assert 0 in ckpt and 1 in ckpt
