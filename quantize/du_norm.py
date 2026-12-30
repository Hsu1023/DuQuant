import torch
import torch.nn as nn


class DuLayerNorm(nn.Module):
    def __init__(self, ori_layer_norm) -> None:
        super().__init__()
        self.use_act_quant = True
        self.register_buffer("weight", ori_layer_norm.weight)
        if ori_layer_norm.bias is not None:
            self.register_buffer("bias", ori_layer_norm.bias)
        else:
            self.bias = None
        self.eps = ori_layer_norm.eps
        self.norm_func = nn.functional.layer_norm
        self.normalized_shape = ori_layer_norm.normalized_shape
        self.use_temporary_parameter = False

    def forward(self, x):
        w, b = (self.temp_weight, self.temp_bias) if self.use_temporary_parameter else (self.weight, self.bias)
        return self.norm_func(x, self.normalized_shape, w, b, eps=self.eps)

    def set_quant_state(self, use_weight_quant, use_act_quant):
        self.use_act_quant = use_act_quant


class DuLlamaRMSNorm(nn.Module):
    def __init__(self, ori_norm, eps=1e-6):
        super().__init__()
        self.register_buffer("weight", ori_norm.weight)
        self.bias = None
        self.variance_epsilon = eps
        self.use_temporary_parameter = False

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        var = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(var + self.variance_epsilon)
        if self.use_temporary_parameter:
            w, b = self.temp_weight, self.temp_bias
        else:
            w, b = self.weight, getattr(self, "bias", None)
        out = w * hidden_states
        return (out + b).to(input_dtype) if b is not None else out.to(input_dtype)


class DuMistralRMSNorm(DuLlamaRMSNorm):
    pass
