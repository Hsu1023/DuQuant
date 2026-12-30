import torch


class TruncateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, threshold):
        out = input.clone()
        mask = out.abs() < threshold
        out[mask] = out[mask].sign() * threshold
        return out

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone(), None


def truncate_number(number, threshold=1e-2):
    return TruncateFunction.apply(number, threshold)


def _as_list(fcs):
    return fcs if isinstance(fcs, list) else [fcs]


def _set_inplace_bias(mod, val):
    del mod.bias
    mod.register_buffer("bias", val)


def smooth_ln_fcs_temporary(ln, fcs, scales, shifts):
    ln.use_temporary_parameter = True
    ln.temp_bias = ((ln.bias - shifts) if getattr(ln, "bias", None) is not None else -shifts) / scales
    ln.temp_weight = ln.weight / scales
    for fc in _as_list(fcs):
        fc.use_temporary_parameter = True
        dev = fc.weight.device
        delta = fc.weight @ shifts.to(dev)
        fc.temp_bias = fc.bias + delta if getattr(fc, "bias", None) is not None else delta
        fc.temp_weight = fc.weight * scales.to(dev).view(1, -1)


def post_fcs_temporary(fcs, scales):
    inv = 1 / scales
    for fc in _as_list(fcs):
        fc.act_quantizer.let_s = scales
        fc.weight_quantizer.let_s = inv


def post_fc_fc_temporary(fc1, fc2, scales):
    fc1.weight_quantizer.let_s = scales.view(-1, 1)
    fc2.weight_quantizer.let_s = (1 / scales).view(1, -1)


def post_q_k_temporary(fc1, fc2, scales):
    fc1.weight_quantizer.let_s = scales.view(-1, 1)
    fc2.weight_quantizer.let_s = (1 / scales).view(-1, 1)


def smooth_fc_fc_temporary(fc1, fc2, scales, shifts=None):
    fc1.use_temporary_parameter = fc2.use_temporary_parameter = True
    if hasattr(fc1, "temp_weight"):
        fc1.temp_bias = (fc1.temp_bias - shifts) / scales.view(-1)
        fc1.temp_weight = fc1.temp_weight / scales.view(-1, 1)
    else:
        fc1.temp_bias = fc1.bias / scales.view(-1)
        fc1.temp_weight = fc1.weight / scales.view(-1, 1)
    delta = fc2.weight @ shifts
    fc2.temp_bias = fc2.bias + delta if getattr(fc2, "bias", None) is not None else delta
    fc2.temp_weight = fc2.weight * scales.view(1, -1)


def smooth_q_k_temporary(q_proj, k_proj, scales):
    q_proj.use_temporary_parameter = k_proj.use_temporary_parameter = True
    q_proj.temp_weight = q_proj.temp_weight / scales.view(-1, 1)
    q_proj.temp_bias = q_proj.temp_bias / scales.view(-1)
    k_proj.temp_weight = k_proj.temp_weight * scales.view(-1, 1)
    k_proj.temp_bias = k_proj.temp_bias * scales.view(-1)


def smooth_ln_fcs_inplace(ln, fcs, scales, shifts):
    ln.use_temporary_parameter = False
    if getattr(ln, "bias", None) is not None:
        ln.bias.sub_(shifts)
        ln.bias.div_(scales)
    else:
        _set_inplace_bias(ln, (-shifts) / scales)
    ln.weight.div_(scales)
    for fc in _as_list(fcs):
        fc.use_temporary_parameter = False
        dev = fc.weight.device
        delta = fc.weight @ shifts.to(dev)
        if getattr(fc, "bias", None) is not None:
            fc.bias.add_(delta)
        else:
            _set_inplace_bias(fc, delta)
        fc.weight.mul_(scales.to(dev).view(1, -1))


def smooth_fc_fc_inplace(fc1, fc2, scales, shifts=None):
    fc1.use_temporary_parameter = fc2.use_temporary_parameter = False
    d1, d2 = fc1.weight.device, fc2.weight.device
    fc1.bias.sub_(shifts.to(d1))
    fc1.bias.div_(scales.to(d1).view(-1))
    fc1.weight.div_(scales.to(d1).view(-1, 1))
    delta = fc2.weight @ shifts.to(d2)
    if getattr(fc2, "bias", None) is not None:
        fc2.bias.add_(delta)
    else:
        _set_inplace_bias(fc2, delta)
    fc2.weight.mul_(scales.to(d2).view(1, -1))


def smooth_q_k_inplace(q_proj, k_proj, scales):
    q_proj.use_temporary_parameter = k_proj.use_temporary_parameter = False
    dq, dk = q_proj.weight.device, k_proj.weight.device
    q_proj.weight.div_(scales.to(dq).view(-1, 1))
    q_proj.bias.div_(scales.to(dq).view(-1))
    k_proj.weight.mul_(scales.to(dk).view(-1, 1))
    k_proj.bias.mul_(scales.to(dk).view(-1))


def smooth_fc_inplace(fc, scales):
    fc.use_temporary_parameter = False
    fc.act_quantizer.smooth_scales = scales.view(1, -1)
    fc.weight.mul_(scales.view(1, -1).to(fc.weight.device))
