import torch
import torch.nn as nn
from quantize.quantizer import UniformAffineQuantizer


class QuantMatMul(nn.Module):
    def __init__(
        self,
        x1_quant_params: dict = {},
        x2_quant_params: dict = {},
        disable_act_quant=False,
        matmul_func=torch.bmm,
        rotate=True,
    ):
        super().__init__()
        self.use_act_quant = False
        self.i_cluster_counts = None
        self.x1_quantizer = UniformAffineQuantizer(**x1_quant_params, rotate=rotate)
        self.x2_quantizer = UniformAffineQuantizer(**x2_quant_params, rotate=rotate)
        self.matmul_func = matmul_func
        self.disable_act_quant = disable_act_quant

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant

    def quant_x1(self, x1):
        return self.x1_quantizer(x1) if self.use_act_quant else x1

    def quant_x2(self, x2):
        return self.x2_quantizer(x2) if self.use_act_quant else x2

    def forward(self, x1, x2):
        return self.matmul_func(x1, x2)
