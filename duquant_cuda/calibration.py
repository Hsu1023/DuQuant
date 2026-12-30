import torch


@torch.no_grad()
def apply_smoothing(weights, scales):
    for norm, s, projs in (
        ("input_layernorm", scales["qkv"], ("self_attn.q", "self_attn.k", "self_attn.v")),
        ("post_attention_layernorm", scales["gate_up"], ("mlp.gate", "mlp.up")),
    ):
        weights[f"{norm}.weight"].div_(s)
        for proj in projs:
            weights[f"{proj}_proj.weight"].mul_(s[None])
    d, o = scales["down"], scales["o"]
    weights["mlp.up_proj.weight"].div_(d[:, None])
    weights["mlp.down_proj.weight"].mul_(d[None])
    v_weight = weights["self_attn.v_proj.weight"]
    kv_h = v_weight.shape[0]
    grouped_o = o.reshape(kv_h // 128, o.numel() // kv_h, 128)
    if not torch.equal(grouped_o, grouped_o[:, :1].expand_as(grouped_o)):
        raise ValueError("GQA output scales must be tied across repeated V heads")
    v_weight.div_(grouped_o[:, 0].reshape(-1, 1))
    weights["self_attn.o_proj.weight"].mul_(o[None])


def smoothing_scales(weights, maxima, alpha):
    sources = (
        ("qkv", "self_attn.q_proj.weight"),
        ("gate_up", "mlp.up_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("down", "mlp.down_proj.weight"),
    )
    result = {}
    for name, key in sources:
        act = maxima[name].half().clamp(min=1e-5)
        w = weights[key].abs().amax(0).clamp(min=1e-5)
        if name == "o":
            kv_heads = weights["self_attn.v_proj.weight"].shape[0] // 128
            groups = act.numel() // (kv_heads * 128)
            if groups > 1:
                act, w = (
                    t.reshape(kv_heads, groups, 128).amax(1, keepdim=True).expand(-1, groups, -1).reshape(-1)
                    for t in (act, w)
                )
        scale = (act.pow(alpha) / w.pow(1 - alpha)).clamp(min=0.01)
        if not torch.isfinite(scale).all():
            raise ValueError("Nonfinite smoothing scale")
        result[name] = scale
    return result


def install_rotation_base(n=128):
    import utils

    if not torch.cuda.is_available():
        from get_rot import rotation_base
        utils.Rot[n] = rotation_base(n)
        return
    r = torch.eye(n, device="cuda")
    for i in range(n - 1):
        step = torch.eye(n, device="cuda")
        c, s = (i + 2) ** -0.5, ((i + 1) / (i + 2)) ** 0.5
        step[i, i] = step[i + 1, i + 1] = c
        step[i, i + 1], step[i + 1, i] = -s, s
        r = step @ r
    utils.Rot[n] = utils.exchange_row_col(r, 0, n - 1).cpu()


class CalibratingLinear(torch.nn.Module):
    def __init__(self, weight, steps):
        super().__init__()
        self.register_buffer("weight", weight)
        self.steps = steps
        self.exported_rotations = None

    def forward(self, x):
        from quantize.quantizer import UniformAffineQuantizer
        from .decoder import FakeLinear

        if self.exported_rotations is not None:
            raise RuntimeError("Rotation calibration must run only once per projection")
        q = UniformAffineQuantizer(
            n_bits=4, quant_method="duquant", block_size=128,
            max_rotation_step=self.steps, permutation_times=1,
            dynamic_method="per_token", lac=0.9,
        )
        q.online_duquant_cali(x.reshape(-1, x.shape[-1]))
        self.exported_rotations = (q.R[0].contiguous(), q.permutation_list[0].to(x.device), q.R[1].contiguous())
        return FakeLinear(self.weight, self.exported_rotations)(x)
