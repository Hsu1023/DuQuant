from collections import OrderedDict
import torch

from models.transformation import (
    TruncateFunction,
    post_fcs_temporary,
    smooth_fc_fc_inplace,
    smooth_fc_fc_temporary,
    smooth_fc_inplace,
    smooth_ln_fcs_inplace,
    smooth_ln_fcs_temporary,
    smooth_q_k_inplace,
    smooth_q_k_temporary,
    truncate_number,
)
from quantize.int_linear import QuantLinear
from quantize.int_matmul import QuantMatMul


def _params_matching(model, *keys):
    return iter([m for n, m in model.named_parameters() if any(k in n for k in keys)])


def _iter_ql(model):
    return (m for m in model.modules() if isinstance(m, QuantLinear))


def smooth_parameters(model, use_shift=True):
    return _params_matching(model, "smooth")


def let_parameters(model, use_shift=True):
    return _params_matching(model, "post_scale")


def lwc_parameters(model):
    return _params_matching(model, "bound_factor")


def get_duquant_parameters(model, use_shift=True):
    return _params_matching(model, "bound_factor", "smooth" if use_shift else "smooth_scale")


def get_post_parameters(model):
    return _params_matching(model, "bound_factor", "post_scale")


def set_requires_grad(it, requires_grad):
    for p in it:
        p.requires_grad = requires_grad


def duquant_state_dict(model, destination=None, prefix="", keep_vars=False):
    if destination is None:
        destination = OrderedDict()
    for name, p in model.named_parameters():
        if any(k in name for k in ("smooth", "bound_factor", "trans", "post")):
            destination[prefix + name] = p if keep_vars else p.detach()
    for name, b in model.named_buffers():
        if any(k in name for k in ("init_duquant_params", "R", "permutation_list")):
            destination[prefix + name] = b if keep_vars else b.detach()
    return destination


def register_scales_and_zeros(model):
    for m in _iter_ql(model):
        m.weight_quantizer.register_scales_and_zeros()


def _truncate_named_params(model, substr):
    for name, p in model.named_parameters():
        if substr in name:
            p.data = truncate_number(p)


def post_rotate_quant_temporary(model, args):
    if args.let:
        with torch.no_grad():
            _truncate_named_params(model, "post_scale")
        post_fcs_temporary([model.self_attn.q_proj, model.self_attn.k_proj, model.self_attn.v_proj], model.qkv_post_scale)
        post_fcs_temporary([model.mlp.up_proj, model.mlp.gate_proj], model.fc1_post_scale)
        post_fcs_temporary(model.mlp.down_proj, model.down_post_scale)
        post_fcs_temporary(model.self_attn.o_proj, model.out_post_scale)


@torch.no_grad()
def post_quant_inplace(model, args):
    if args.let:
        # Recompute the reciprocal after the last optimizer step, also on resume.
        post_rotate_quant_temporary(model, args)


def clear_temp_variable(model):
    for m in _iter_ql(model):
        for attr in ("temp_weight", "temp_bias"):
            if hasattr(m, attr):
                delattr(m, attr)


def set_registered_x_none(model):
    for m in _iter_ql(model):
        m.weight_quantizer.registered_x = None
        m.act_quantizer.registered_x = None


@torch.no_grad()
def set_init_duquant_params_state(model, mode):
    if isinstance(mode, bool):
        mode = torch.tensor(mode)
    for m in model.modules():
        if hasattr(m, "init_duquant_params"):
            m.init_duquant_params = mode


def smooth_and_quant_temporary(model, args, isllama):
    if args.smooth:
        with torch.no_grad():
            _truncate_named_params(model, "smooth_scale")
        qkv = [model.self_attn.q_proj, model.self_attn.k_proj, model.self_attn.v_proj]
        if isllama:
            smooth_ln_fcs_temporary(model.input_layernorm, qkv, model.qkv_smooth_scale, model.qkv_smooth_shift)
            smooth_ln_fcs_temporary(model.post_attention_layernorm, [model.mlp.up_proj, model.mlp.gate_proj], model.fc1_smooth_scale, model.fc1_smooth_shift)
            smooth_fc_fc_temporary(model.mlp.up_proj, model.mlp.down_proj, model.down_smooth_scale, model.down_smooth_shift)
            smooth_fc_fc_temporary(model.self_attn.v_proj, model.self_attn.o_proj, model.out_smooth_scale, model.out_smooth_shift)
            smooth_q_k_temporary(model.self_attn.q_proj, model.self_attn.k_proj, model.qkt_smooth_scale)
            model.mlp.down_proj.temp_weight = model.mlp.down_proj.weight
        else:
            smooth_ln_fcs_temporary(model.self_attn_layer_norm, qkv, model.qkv_smooth_scale, model.qkv_smooth_shift)
            smooth_ln_fcs_temporary(model.final_layer_norm, [model.fc1], model.fc1_smooth_scale, model.fc1_smooth_shift)
            smooth_ln_fcs_temporary(model.self_attn.v_proj, model.self_attn.out_proj, model.out_smooth_scale, model.out_smooth_shift)
            smooth_q_k_temporary(model.self_attn.q_proj, model.self_attn.k_proj, model.qkt_smooth_scale)
            model.fc2.temp_weight = model.fc2.weight
    else:
        for m in _iter_ql(model):
            m.temp_weight = m.weight
    for m in _iter_ql(model):
        m.temp_weight = m.weight_quantizer(getattr(m, "temp_weight", m.weight))
        if not hasattr(m, "temp_bias"):
            m.temp_bias = m.bias
        m.use_temporary_parameter = True


@torch.no_grad()
def smooth_and_let_inplace(model, args):
    if args.smooth:
        _truncate_named_params(model, "smooth_scale")
        qkv = [model.self_attn.q_proj, model.self_attn.k_proj, model.self_attn.v_proj]
        smooth_ln_fcs_inplace(model.input_layernorm, qkv, model.qkv_smooth_scale, model.qkv_smooth_shift)
        smooth_ln_fcs_inplace(model.post_attention_layernorm, [model.mlp.up_proj, model.mlp.gate_proj], model.fc1_smooth_scale, model.fc1_smooth_shift)
        smooth_fc_fc_inplace(model.mlp.up_proj, model.mlp.down_proj, model.down_smooth_scale, model.down_smooth_shift)
        try:
            smooth_fc_fc_inplace(model.self_attn.v_proj, model.self_attn.o_proj, model.out_smooth_scale, model.out_smooth_shift)
            smooth_q_k_inplace(model.self_attn.q_proj, model.self_attn.k_proj, model.qkt_smooth_scale)
        except Exception:
            smooth_fc_inplace(model.self_attn.o_proj, model.out_smooth_scale)
            print("Detected GQA in o_proj")
    for m in _iter_ql(model):
        m.use_temporary_parameter = False


@torch.no_grad()
def quant_inplace(model):
    for m in _iter_ql(model):
        m.weight = m.weight_quantizer(m.weight, return_no_quant=False)


@torch.no_grad()
def quant_soft_inplace(model):
    for m in _iter_ql(model):
        m.weight = m.weight_quantizer(m.weight, return_no_quant=True)


def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
    self.use_weight_quant = weight_quant
    self.use_act_quant = act_quant
    for m in self.modules():
        if isinstance(m, (QuantLinear, QuantMatMul)):
            m.set_quant_state(weight_quant, act_quant)
