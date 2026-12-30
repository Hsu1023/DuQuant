import math
import random

import torch
import torch.nn as nn

from quantize.const import CLIPMAX, CLIPMIN
from utils import exchange_row_col, get_hadamard, get_rot


def round_ste(x: torch.Tensor):
    return (x.round() - x).detach() + x


class UniformAffineQuantizer(nn.Module):
    def __init__(
        self, n_bits: int = 8, symmetric: bool = False, per_channel_axes=[],
        metric="minmax", dynamic=False, dynamic_method="per_cluster",
        group_size=None, shape=None, lwc=False, swc=None, lac=None,
        act_group_size=None, quant_method=None, block_size=128,
        rotate=True, max_rotation_step=1024, permutation_times=1,
    ):
        super().__init__()
        assert 2 <= n_bits <= 16, "bitwidth not supported"
        for name, val in list(locals().items()):
            if name not in ("self", "shape", "block_size", "__class__"):
                setattr(self, name, val)
        self.change_n_bits(n_bits)
        self.is_weight = shape is not None
        self.enable = True
        self.deficiency = 0
        self.cluster_counts = self.cluster_dim = self.scale = self.zero_point = None
        self.round_zero_point = self.cached_xmin = self.cached_xmax = None
        self.recorded_x_max = self.let_s = None
        self.sigmoid = nn.Sigmoid()

        if lwc:
            dim1 = shape[0]
            if group_size:
                dim1 = int(shape[0] * math.ceil(shape[1] / group_size))
                rem = shape[-1] % group_size
                if rem > 0:
                    self.deficiency = group_size - rem
                    assert self.symmetric
            self.upbound_factor = nn.Parameter(torch.full((dim1, 1), 4.0))
            self.lowbound_factor = nn.Parameter(torch.full((dim1, 1), 4.0))

        self.init_duquant_params = torch.tensor(1)
        self.block_size = 4096 if block_size == -1 else block_size
        if self.rotate is None:
            self.H = get_hadamard(self.block_size)
        elif self.quant_method == "duquant":
            self.R, self.permutation_list = [], None
            if self.rotate is not False:
                self.init_duquant_params = torch.tensor(0)

    def change_n_bits(self, n_bits):
        self.n_bits = n_bits
        self.qmin = 0
        self.qmax = 2**n_bits - 1

    def _pad(self, x):
        return torch.cat((x, x.new_zeros(x.shape[0], self.deficiency)), 1) if self.deficiency > 0 else x

    def _apply_rot(self, x, mat, shape=None):
        return (x.reshape(-1, self.block_size) @ mat.to(x)).reshape(x.shape if shape is None else shape)

    def fake_quant(self, x, scale, round_zero_point):
        x = self._pad(x)
        if self.group_size:
            assert x.ndim == 2, "only support linear layer now"
            shape = x.shape
            x = x.reshape(-1, self.group_size)
        x_int = round_ste(x.float() / scale).half()
        if round_zero_point is not None:
            x_int = x_int + round_zero_point
        x_int = x_int.clamp(self.qmin, self.qmax)
        if round_zero_point is not None:
            x_int = x_int - round_zero_point
        x_dequant = x_int * scale
        if self.group_size:
            x_dequant = x_dequant.reshape(shape)
        return x_dequant[:, : -self.deficiency] if self.deficiency > 0 else x_dequant

    def permutation_random(self, weight, other=None):
        indices = list(range(weight.shape[1]))
        random.shuffle(indices)
        half = len(indices) // 2
        perm = torch.empty(weight.shape[-1], dtype=torch.long)
        for a, b in zip(indices[:half], indices[half:]):
            perm[a], perm[b] = b, a
        return weight[:, perm], perm

    def permutation_zigzag(self, weight):
        n_blocks = weight.shape[-1] // self.block_size
        order = torch.argsort(weight.detach().abs().amax(0).cpu(), descending=True, stable=True)
        grid = order.reshape(self.block_size, n_blocks)
        grid[1::2] = grid[1::2].flip(1)
        perm = grid.t().reshape(-1)
        return weight.detach()[:, perm], perm

    def rotation(self, weight, max_rotation_step=None, other=None, score_func=None):
        steps = self.max_rotation_step if max_rotation_step is None else max_rotation_step
        bs = self.block_size
        hidden_dim = weight.shape[-1]
        w0 = weight.detach().reshape(-1, bs)
        o0 = None if other is None else other.detach().reshape(-1, bs)
        w, o = w0, o0
        rot = get_rot(bs, w.device)
        exchange_ids, peak_values = [], []

        def block_rot(eid):
            return exchange_row_col(rot, 0, eid % bs).to(w0)

        for step in range(steps + 1):
            if score_func is not None:
                w_max, o_max = w.abs().amax(0), o.abs().amax(0)
                eid = score_func(w_max, o_max).argmax().item()
                peak_values.append(score_func(w_max[eid], o_max[eid]).item())
            else:
                r, c = divmod(w.argmax().item(), bs)
                r2, c2 = divmod(w.argmin().item(), bs)
                hi, lo = w[r, c], w[r2, c2]
                peak_values.append((hi - lo).item())
                eid = r if hi.abs() > lo.abs() else r2
            if step < steps:
                exchange_ids.append(eid)
                R = block_rot(eid)
                w = w @ R
                if o is not None:
                    o = o @ R

        best = int(torch.tensor(peak_values).argmin())
        exchange_ids = exchange_ids[:best]
        R_ = torch.eye(bs).to(w0)
        for eid in exchange_ids:
            R_ = R_ @ block_rot(eid)
        w = (w0 @ R_).reshape(-1, hidden_dim)
        if o0 is None:
            return w, exchange_ids, R_
        return w, (o0 @ R_).reshape(-1, hidden_dim), exchange_ids, peak_values[best], R_

    def calculate_std(self, weight):
        col_max = weight.abs().amax(0)
        n = col_max.shape[0] // self.block_size
        return col_max[: n * self.block_size].reshape(n, self.block_size).mean(1).std(correction=0).item()

    def online_duquant_cali(self, weight):
        weight = weight.detach().clone()
        rotations, perms = [], []
        for _ in range(self.permutation_times):
            weight, _, R = self.rotation(weight)
            rotations.append(R)
            weight, perm = self.permutation_zigzag(weight)
            perms.append(perm)
        weight, _, R = self.rotation(weight)
        rotations.append(R)
        self.R = torch.stack(rotations, 0)
        self.permutation_list = torch.stack(perms, 0) if perms else None
        return weight

    def init_duquant(self, x: torch.Tensor):
        if self.quant_method is None:
            return x
        if self.rotate is None:
            return self._apply_rot(x, self.H)
        if self.quant_method != "duquant":
            raise NotImplementedError
        if not self.rotate:
            return x
        if not self.init_duquant_params:
            x = self.online_duquant_cali(x.reshape(-1, x.shape[-1])).reshape(x.shape)
            self.init_duquant_params = torch.tensor(1)
            return x

        if self.permutation_list is not None:
            for i, perm in enumerate(self.permutation_list):
                x = self._apply_rot(x, self.R[i])
                perm = perm.to(x.device)
                if perm.ndim == 2:
                    x[..., perm[0]], x[..., perm[1]] = x[..., perm[1]], x[..., perm[0]]
                else:
                    x = x[..., perm]
        if len(self.R) > 0:
            x = self._apply_rot(x, self.R[-1])
        return x

    def forward(self, x: torch.Tensor, return_no_quant=False):
        if hasattr(self, "smooth_scales"):
            x = (x / self.smooth_scales.to(x.device)).to(x.dtype)
        is_dynamic = self.dynamic_method in ("per_token", "per_channel")
        if is_dynamic:
            x = self.init_duquant(x)
        if return_no_quant:
            return x
        if self.recorded_x_max is None:
            self.recorded_x_max = x.abs().reshape(-1, x.shape[-1]).amax(0)
        if self.let_s is not None:
            x = (x / self.let_s.to(x.device)).to(x.dtype)
        if self.n_bits >= 16 or not self.enable:
            return x
        if self.metric == "fix0to1":
            return x.mul_(2**self.n_bits - 1).round_().div_(2**self.n_bits - 1)
        if not is_dynamic:
            raise NotImplementedError()
        self.per_token_dynamic_calibration(x)
        return self.fake_quant(x, self.scale, self.round_zero_point)

    def per_token_dynamic_calibration(self, x):
        if self.group_size:
            x = self._pad(x).reshape(-1, self.group_size)
        xmin, xmax = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
        if self.swc:
            xmin, xmax = self.swc * xmin, self.swc * xmax
        elif self.lwc:
            xmax = self.sigmoid(self.upbound_factor.to(x.device)) * xmax
            xmin = self.sigmoid(self.lowbound_factor.to(x.device)) * xmin
        elif self.lac:
            xmin, xmax = self.lac * xmin, self.lac * xmax

        if self.symmetric:
            qmax = 2 ** (self.n_bits - 1) - 1
            scale = torch.max(xmax.abs(), xmin.abs()) / qmax
        else:
            scale = (xmax - xmin) / (2**self.n_bits - 1)
        self.scale = scale.clamp(CLIPMIN, CLIPMAX)
        zero_point = qmax * torch.ones_like(self.scale) if self.symmetric else -xmin / self.scale
        self.round_zero_point = zero_point.clamp(-CLIPMAX, CLIPMAX).round()

    def register_scales_and_zeros(self):
        self.register_buffer("scales", self.scale)
        self.register_buffer("zeros", self.round_zero_point)
        del self.scale, self.round_zero_point

    def register_duquant_params(self):
        if self.rotate is not True:
            return
        for name, val in (
            ("permutation_list", self.permutation_list),
            ("R", self.R),
            ("init_duquant_params", torch.tensor(1)),
        ):
            delattr(self, name)
            self.register_buffer(name, val)

    def copy_duquant_params(self, quantizer_ref):
        if quantizer_ref.rotate is True:
            assert quantizer_ref.init_duquant_params == 1
            self.R = quantizer_ref.R.detach().clone()
            perm = quantizer_ref.permutation_list
            self.permutation_list = perm.detach().clone() if isinstance(perm, torch.Tensor) else perm
            self.init_duquant_params = torch.tensor(1)
