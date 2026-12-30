import logging
import math
import os
import pickle
import sys
import time

import torch
from termcolor import colored


@torch.no_grad()
def ampscaler_get_grad_norm(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    norm_type, device = float(norm_type), grads[0].device
    if norm_type == math.inf:
        return max(g.abs().max().to(device) for g in grads)
    return torch.norm(torch.stack([torch.norm(g, norm_type).to(device) for g in grads]), norm_type)


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.cuda.amp.GradScaler()

    def __call__(
        self, loss, optimizer, clip_grad=None, parameters=None,
        create_graph=False, update_grad=True, retain_graph=False,
    ):
        self._scaler.scale(loss).backward(create_graph=create_graph, retain_graph=retain_graph)
        if not update_grad:
            return None
        if clip_grad is not None:
            assert parameters is not None
        self._scaler.unscale_(optimizer)
        norm = (
            torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            if clip_grad is not None
            else ampscaler_get_grad_norm(parameters)
        )
        self._scaler.step(optimizer)
        self._scaler.update()
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def create_logger(output_dir, dist_rank=0, name=""):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    tail = ": %(levelname)s %(message)s"
    fmt = f"[%(asctime)s %(name)s] (%(filename)s %(lineno)d){tail}"
    color_fmt = colored("[%(asctime)s %(name)s]", "green") + colored("(%(filename)s %(lineno)d)", "yellow") + tail
    handlers = [(logging.StreamHandler(sys.stdout), color_fmt)] if dist_rank == 0 else []
    log_path = os.path.join(output_dir, f"log_rank{dist_rank}_{int(time.time())}.txt")
    handlers.append((logging.FileHandler(log_path, mode="a"), fmt))
    for handler, pattern in handlers:
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter(fmt=pattern, datefmt="%Y-%m-%d %H:%M:%S"))
        logger.addHandler(handler)
    return logger


def exchange_row_col(_tensor, i, j):
    assert isinstance(_tensor, torch.Tensor)
    tensor = _tensor.detach().clone()
    tensor[[i, j]] = tensor[[j, i]]
    tensor[:, [i, j]] = tensor[:, [j, i]]
    return tensor


Rot = {}


def get_rot(n, device="cpu"):
    if Rot.get(n) is None:
        try:
            with open("Rot.pkl", "rb") as f:
                Rot[n] = pickle.load(f)[n]
        except (FileNotFoundError, KeyError):
            from get_rot import rotation_base
            Rot[n] = rotation_base(n)
    rand = torch.randn(n - 1, n - 1).to(device)
    q = torch.eye(n, device=device, dtype=rand.dtype)
    q[1:, 1:] = torch.linalg.qr(rand)[0]
    return Rot[n].to(device) @ q


def get_hadamard(n):
    if n == 1:
        return torch.tensor([[1.0]], dtype=torch.float32)
    assert n % 1 == 0, "The size should be divided by 2."
    h = get_hadamard(n // 2)
    return torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0) / math.sqrt(2)
