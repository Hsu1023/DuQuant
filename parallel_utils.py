import os
import re
import subprocess
import time
from typing import List

import torch
import torch.nn as nn


def nvidia_smi_memory_info():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.split("\n")[:-1]
    res = []
    for line in out:
        gid, tot, used, free = map(int, re.split(r",\s", line))
        res.append({"id": gid, "total_memory": tot, "used_memory": used, "free_memory": free})
    return res


num_gpus = torch.cuda.device_count()


def get_gpu_memory():
    info = nvidia_smi_memory_info()
    try:
        idxs = [int(k) for k in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
    except KeyError:
        idxs = [x["id"] for x in info]
    return [(gid, info[i]["total_memory"], info[i]["used_memory"]) for gid, i in enumerate(idxs)]


def get_lowest_occupied_gpu(wait_memory=1000):
    lowest = 1e9
    while lowest > wait_memory:
        if lowest != 1e9:
            time.sleep(10)
        gid, _, lowest = min(get_gpu_memory(), key=lambda x: x[2])
    return gid


def sort_layers_by_params(layers: List[nn.Module]):
    return sorted(layers, key=lambda m: sum(p.numel() for p in m.parameters()), reverse=True)


def get_all_gpu_free_memory():
    return sum(tot - used for _, tot, used in get_gpu_memory())


def assign_layers_to_gpus(layers: List[nn.Module]):
    layer_gpu_map, prev_gpu_id = {}, None
    weight_mb = sum(m.weight.numel() for m in layers if hasattr(m, "weight")) * 2 / 1024**2
    while get_all_gpu_free_memory() < weight_mb * 1.3:
        time.sleep(10)

    for i, layer in enumerate(layers):
        if i == len(layers) - 1:
            layer_gpu_map[layer] = layer_gpu_map[layers[0]]
            layer.to(layers[0].device)
            layer.device = layers[0].device
            print(f"map last layer {i} to gpu {layer_gpu_map[layer]}")
            continue
        layer_mem = sum(p.element_size() * p.numel() for p in layer.parameters()) / 1024**2
        avail = get_gpu_memory()
        gpus = sorted(avail, key=lambda x: x[2])
        if prev_gpu_id is not None:
            gpus = [avail[prev_gpu_id]] + gpus
        for gid, tot, alloc in gpus:
            if (tot - alloc * 1.35) > layer_mem:
                layer_gpu_map[layer] = gid
                layer.to(f"cuda:{gid}")
                layer.device = f"cuda:{gid}"
                print(f"map layer {i} to gpu {gid}, {avail}")
                prev_gpu_id = gid
                break
        else:
            raise RuntimeError(f"memory not enough {avail}")
    return layer_gpu_map


def forward_hook_wrapper(gpu_id):
    dev = f"cuda:{gpu_id}"

    def forward_hook(module, inp, kwargs):
        return (
            tuple(t.to(dev) for t in inp),
            {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()},
        )

    return forward_hook


def add_forward_hooks(layer_gpu_map):
    for layer, gpu_id in layer_gpu_map.items():
        layer.register_forward_pre_hook(forward_hook_wrapper(gpu_id), with_kwargs=True)


def map_layers_to_multi_gpus(layers):
    add_forward_hooks(assign_layers_to_gpus(layers))


if __name__ == "__main__":
    print(get_gpu_memory())
