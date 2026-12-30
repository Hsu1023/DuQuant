from collections import OrderedDict
import copy
import inspect
import math
from typing import Optional, Tuple

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding, apply_rotary_pos_emb, repeat_kv

from models.transformation import (
    smooth_fc_fc_inplace,
    smooth_fc_fc_temporary,
    smooth_ln_fcs_inplace,
    smooth_ln_fcs_temporary,
    smooth_q_k_inplace,
    smooth_q_k_temporary,
    truncate_number,
)
from quantize.du_norm import DuLlamaRMSNorm
from quantize.int_linear import QuantLinear
from quantize.int_matmul import QuantMatMul


def _set_dotted(obj, key, value):
    parts = key.split(".")
    cur = obj
    for p in parts[:-1]:
        cur = getattr(cur, p)
    setattr(cur, parts[-1], value)


class QuantLlamaMLP(nn.Module):
    def __init__(self, org_module: nn.Module, hidden_size: int, intermediate_size: int, hidden_act: str, args=None):
        super().__init__()
        self.gate_proj = QuantLinear(org_module.gate_proj, args.gate_weight_quant_params, args.gate_act_quant_params)
        self.down_proj = QuantLinear(org_module.down_proj, args.down_weight_quant_params, args.down_act_quant_params)
        self.up_proj = QuantLinear(org_module.up_proj, args.up_weight_quant_params, args.up_act_quant_params)
        self.act_fn = ACT2FN[hidden_act]
        self.init_duquant_params = torch.tensor(0 if args.gate_weight_quant_params["quant_method"] == "duquant" else 1)

    def forward(self, x):
        if not self.init_duquant_params:
            self.init_duquant_params = torch.tensor(1)
            act = self.act_fn(self.gate_proj(x))
            self.up_proj.copy_quantizers_duquant_params(self.gate_proj)
            return self.down_proj(act * self.up_proj(x))
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class QuantLlamaAttention(nn.Module):
    _rotary_cls = LlamaRotaryEmbedding
    _apply_rotary = staticmethod(apply_rotary_pos_emb)
    _repeat_kv = staticmethod(repeat_kv)

    def __init__(self, org_module: nn.Module, config: LlamaConfig, args=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        if self.head_dim * self.num_heads != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size} and `num_heads`: {self.num_heads})."
            )
        self.layer_idx = getattr(org_module, "layer_idx", 0)
        # Newer HF models own RoPE at model level. PTQ also calls layers directly.
        self.rotary_emb = (copy.deepcopy(org_module.rotary_emb) if hasattr(org_module, "rotary_emb")
                           else self._rotary_cls(config=config))
        self._position_rope = "position_ids" in inspect.signature(self.rotary_emb.forward).parameters
        self.k_proj = QuantLinear(org_module.k_proj, args.k_weight_quant_params, args.k_act_quant_params)
        self.v_proj = QuantLinear(org_module.v_proj, args.v_weight_quant_params, args.v_act_quant_params)
        self.q_proj = QuantLinear(org_module.q_proj, args.q_weight_quant_params, args.q_act_quant_params)
        self.o_proj = QuantLinear(org_module.o_proj, args.o_weight_quant_params, args.o_act_quant_params)
        self.qkt_matmul = QuantMatMul(args.q_quant_params, args.k_quant_params, matmul_func=torch.matmul, rotate=None)
        self.pv_matmul = QuantMatMul(args.p_quant_params, args.v_quant_params, matmul_func=torch.matmul, rotate=None)
        self.use_weight_quant = self.use_act_quant = False
        self.init_duquant_params = torch.tensor(0 if args.gate_weight_quant_params["quant_method"] == "duquant" else 1)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def _mask(self, weights, mask, cache_position):
        q_len, kv_len = weights.shape[-2:]
        if mask is None or mask.ndim == 2:
            # SDPA may elide its causal mask; this attention implementation is eager.
            row = torch.arange(kv_len - q_len, kv_len, device=weights.device)[:, None]
            col = torch.arange(kv_len, device=weights.device)
            allowed = col <= row
            window = getattr(self.config, "sliding_window", None)
            if window:
                allowed &= col > row - window
            if mask is not None:
                allowed = allowed & mask[:, None, None, -kv_len:].bool()
            mask = allowed
        elif mask.ndim == 4:
            if mask.size(-2) > q_len:
                rows = cache_position if cache_position is not None else slice(0, q_len)
                mask = mask[:, :, rows, :]
            mask = mask[..., :kv_len]
        else:
            raise ValueError(f"Expected a 2D or 4D attention mask, got {mask.size()}")
        minimum = torch.finfo(weights.dtype).min
        if mask.dtype == torch.bool:
            return weights.masked_fill(~mask, minimum)
        return (weights + mask).clamp_min(minimum)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        position_embeddings=None,
        cache_position=None,
        past_key_values=None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        if not self.init_duquant_params:
            self.k_proj.copy_quantizers_duquant_params(self.q_proj)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if not self.init_duquant_params:
            self.v_proj.copy_quantizers_duquant_params(self.q_proj)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cache = past_key_values if past_key_values is not None else past_key_value
        if position_embeddings is not None or self._position_rope:
            if position_embeddings is None:
                position_embeddings = self.rotary_emb(value_states, position_ids=position_ids)
            cos, sin = position_embeddings
            query_states, key_states = self._apply_rotary(query_states, key_states, cos, sin)
        else:
            past = (cache.get_seq_length(self.layer_idx) if hasattr(cache, "get_seq_length")
                    else cache[0].shape[-2] if cache is not None else 0)
            cos, sin = self.rotary_emb(value_states, seq_len=past + q_len)
            if isinstance(position_ids, torch.Tensor):
                query_states, key_states = self._apply_rotary(query_states, key_states, cos, sin, position_ids)
            else:
                # Pre-indexed rotary modules used by standalone legacy layers.
                cos, sin = cos[..., -q_len:, :], sin[..., -q_len:, :]
                def rotate(x):
                    a, b = x.chunk(2, dim=-1)
                    return x * cos + torch.cat((-b, a), -1) * sin
                query_states, key_states = rotate(query_states), rotate(key_states)
        query_states = self.qkt_matmul.quant_x1(query_states)
        key_states = self.qkt_matmul.quant_x2(key_states)

        if hasattr(cache, "update"):
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx,
                                                    {"cos": cos, "sin": sin, "cache_position": cache_position})
        else:
            if cache is not None:
                key_states = torch.cat([cache[0], key_states], dim=2)
                value_states = torch.cat([cache[1], value_states], dim=2)
            cache = (key_states, value_states)
        past_key_value = cache if use_cache else None
        kv_seq_len = key_states.shape[-2]

        key_states = self._repeat_kv(key_states, self.num_key_value_groups)
        value_states = self._repeat_kv(value_states, self.num_key_value_groups)
        attn_weights = self.qkt_matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is {attn_weights.size()}")
        attn_weights = self._mask(attn_weights, attention_mask, cache_position)

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = self.pv_matmul.quant_x1(attn_weights)
        value_states = self.pv_matmul.quant_x2(value_states)
        attn_output = self.pv_matmul(attn_weights, value_states)
        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is {attn_output.size()}")
        attn_output = self.o_proj(attn_output.transpose(1, 2).reshape(bsz, q_len, self.hidden_size))
        self.init_duquant_params = torch.tensor(1)
        return attn_output, (attn_weights if output_attentions else None), past_key_value

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant, self.use_act_quant = weight_quant, act_quant
        for m in self.modules():
            if isinstance(m, (QuantLinear, QuantMatMul)):
                m.set_quant_state(weight_quant, act_quant)


class QuantLlamaDecoderLayer(nn.Module):
    _attn_cls = QuantLlamaAttention
    _mlp_cls = QuantLlamaMLP
    _norm_cls = DuLlamaRMSNorm
    _mlp_device_attr = "up_proj"

    def __init__(self, config: LlamaConfig, ori_layer, args):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = self._attn_cls(org_module=ori_layer.self_attn, config=config, args=args)
        self.mlp = self._mlp_cls(
            org_module=ori_layer.mlp,
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            args=args,
        )
        self.input_layernorm = self._norm_cls(ori_layer.input_layernorm, eps=ori_layer.input_layernorm.variance_epsilon)
        self.post_attention_layernorm = self._norm_cls(
            ori_layer.post_attention_layernorm, eps=ori_layer.post_attention_layernorm.variance_epsilon
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        position_embeddings=None,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        residual = hidden_states
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        residual = hidden_states = residual + hidden_states
        mlp_weight = getattr(self.mlp, self._mlp_device_attr).weight
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states).to(mlp_weight)).to(residual.device)
        if "past_key_values" in kwargs:
            # HF's plural Cache API returns a tensor, not the legacy layer tuple.
            return hidden_states
        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        return outputs

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant, self.use_act_quant = weight_quant, act_quant
        for _, m in self.named_modules():
            if isinstance(m, (QuantLinear, QuantMatMul)):
                m.set_quant_state(weight_quant, act_quant)

    def _qkv(self):
        return [self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj]

    def smooth_and_quant_temporary(self):
        if self.let:
            with torch.no_grad():
                for n, p in self.named_parameters():
                    if "smooth_scale" in n:
                        p.data = truncate_number(p)
            smooth_ln_fcs_temporary(self.input_layernorm, self._qkv(), self.qkv_smooth_scale, self.qkv_smooth_shift)
            smooth_ln_fcs_temporary(self.post_attention_layernorm, [self.mlp.up_proj, self.mlp.gate_proj], self.fc1_smooth_scale, self.fc1_smooth_shift)
            smooth_fc_fc_temporary(self.self_attn.v_proj, self.self_attn.o_proj, self.out_smooth_scale, self.out_smooth_shift)
            smooth_q_k_temporary(self.self_attn.q_proj, self.self_attn.k_proj, self.qkt_smooth_scale)
            self.mlp.down_proj.temp_weight = self.mlp.down_proj.weight
        else:
            for m in self.modules():
                if isinstance(m, QuantLinear):
                    m.temp_weight = m.weight
        for m in self.modules():
            if isinstance(m, QuantLinear):
                m.temp_weight = m.weight_quantizer(getattr(m, "temp_weight", m.weight))
                if not hasattr(m, "temp_bias"):
                    m.temp_bias = m.bias
                m.use_temporary_parameter = True

    def clear_temp_variable(self):
        for m in self.modules():
            if isinstance(m, QuantLinear):
                del m.temp_weight
                del m.temp_bias

    @torch.no_grad()
    def smooth_and_quant_inplace(self):
        if self.let:
            for n, p in self.named_parameters():
                if "smooth_scale" in n:
                    p.data = truncate_number(p)
            smooth_ln_fcs_inplace(self.input_layernorm, self._qkv(), self.qkv_smooth_scale, self.qkv_smooth_shift)
            smooth_ln_fcs_inplace(self.post_attention_layernorm, [self.mlp.up_proj, self.mlp.gate_proj], self.fc1_smooth_scale, self.fc1_smooth_shift)
            smooth_fc_fc_inplace(self.self_attn.v_proj, self.self_attn.o_proj, self.out_smooth_scale, self.out_smooth_shift)
            smooth_q_k_inplace(self.self_attn.q_proj, self.self_attn.k_proj, self.qkt_smooth_scale)
        for m in self.modules():
            if isinstance(m, QuantLinear):
                m.weight = m.weight_quantizer(m.weight)
                m.use_temporary_parameter = False

    def let_parameters(self, use_shift=True):
        key = "smooth" if use_shift else "smooth_scale"
        return iter([p for n, p in self.named_parameters() if key in n])

    def lwc_parameters(self):
        return iter([p for n, p in self.named_parameters() if "bound_factor" in n])

    def duquant_parameters(self, use_shift=True):
        key = "smooth" if use_shift else "smooth_scale"
        return iter([p for n, p in self.named_parameters() if "bound_factor" in n or key in n])

    def duquant_state_dict(self, destination=None, prefix="", keep_vars=False):
        if destination is None:
            destination = OrderedDict()
        for n, p in self.named_parameters():
            if "smooth" in n or "bound_factor" in n:
                destination[prefix + n] = p if keep_vars else p.detach()
        return destination

    def register_scales_and_zeros(self):
        for m in self.modules():
            if isinstance(m, QuantLinear):
                m.weight_quantizer.register_scales_and_zeros()

    def register_duquant_params(self):
        for m in self.modules():
            if isinstance(m, (self._mlp_cls, self._attn_cls)):
                delattr(m, "init_duquant_params")
                m.register_buffer("init_duquant_params", torch.tensor(1))
            if isinstance(m, QuantLinear):
                m.weight_quantizer.register_duquant_params()
                m.act_quantizer.register_duquant_params()

    def load_duquant_params(self, state_dict, device):
        for k, v in state_dict.items():
            if any(t in k for t in ("R", "permutation_list", "init_duquant_params")):
                _set_dotted(self, k, v.to(device))

    def load_smooth_params(self, state_dict, device):
        for k, v in state_dict.items():
            if "smooth" in k:
                self.register_parameter(k, nn.Parameter(v.to(device), requires_grad=False))

    def load_post_params(self, state_dict, device):
        for k, v in state_dict.items():
            if "post" in k:
                self.register_parameter(k, nn.Parameter(v.to(device), requires_grad=k.startswith(("qkt_", "down_"))))

    load_post_parameter = load_post_parameters = load_post_params

    def load_lwc_params(self, state_dict, device):
        for k, v in state_dict.items():
            if "bound_factor" in k:
                _set_dotted(self, k, nn.Parameter(v.to(device)))
