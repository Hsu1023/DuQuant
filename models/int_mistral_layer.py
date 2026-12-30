from transformers.models.mistral.configuration_mistral import MistralConfig
from transformers.models.mistral.modeling_mistral import (
    MistralRMSNorm,
    MistralRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)

from models.int_llama_layer import QuantLlamaAttention, QuantLlamaDecoderLayer, QuantLlamaMLP
from quantize.du_norm import DuMistralRMSNorm


class QuantMistralMLP(QuantLlamaMLP):
    pass


class QuantMistralAttention(QuantLlamaAttention):
    _rotary_cls = MistralRotaryEmbedding
    _apply_rotary = staticmethod(apply_rotary_pos_emb)
    _repeat_kv = staticmethod(repeat_kv)


class QuantMistralDecoderLayer(QuantLlamaDecoderLayer):
    _attn_cls = QuantMistralAttention
    _mlp_cls = QuantMistralMLP
    _norm_cls = DuMistralRMSNorm
    _mlp_device_attr = "gate_proj"

    omni_parameters = QuantLlamaDecoderLayer.duquant_parameters
    omni_state_dict = QuantLlamaDecoderLayer.duquant_state_dict
