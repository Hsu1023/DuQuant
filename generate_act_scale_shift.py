import argparse
import functools
import os

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from datautils import get_loaders

try:
    from llava.model import *  # noqa: F401,F403
except ImportError:
    print("If want to quantize llave models, you should manually install llava from https://github.com/haotian-liu/LLaVA")


def _collect_linear_stats(model, dataloader, num_samples, update_fn):
    model.eval()
    device = next(model.parameters()).device
    stats = {}

    def hook(m, x, y, name):
        t = x[0] if isinstance(x, tuple) else x
        t = t.view(-1, t.shape[-1]).detach()
        update_fn(stats, name, t)

    hooks = [m.register_forward_hook(functools.partial(hook, name=n)) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    for i in tqdm(range(num_samples)):
        model(dataloader[i][0].to(device))
    for h in hooks:
        h.remove()
    return stats


def get_act_scales(model, dataloader, num_samples=128):
    def upd(stats, name, t):
        mx = t.abs().max(dim=0)[0].float().cpu()
        stats[name] = torch.max(stats[name], mx) if name in stats else mx

    return _collect_linear_stats(model, dataloader, num_samples, upd)


def get_act_shifts(model, dataloader, num_samples=128):
    def upd(stats, name, t):
        mid = (t.max(dim=0)[0].float().cpu() + t.min(dim=0)[0].float().cpu()) / 2
        stats[name] = 0.99 * stats[name] + 0.01 * mid if name in stats else mid

    return _collect_linear_stats(model, dataloader, num_samples, upd)


def build_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, legacy=False)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    return model, tokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face model ID or local model directory")
    p.add_argument("--scales-output-path", type=str, default="./act_scales/")
    p.add_argument("--shifts-output-path", type=str, default="./act_shifts/")
    p.add_argument("--calib_dataset", type=str, default="wikitext2", choices=["wikitext2", "ptb", "c4", "mix", "pile"])
    p.add_argument("--num-samples", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=2)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    model, _ = build_model_and_tokenizer(args.model)
    dataloader, _ = get_loaders(args.calib_dataset, nsamples=args.num_samples, seed=args.seed, model=args.model, seqlen=args.seq_len)
    args.net = args.model.split("/")[-1]
    for fn, out_dir in ((get_act_scales, args.scales_output_path), (get_act_shifts, args.shifts_output_path)):
        path = os.path.join(out_dir, f"{args.net}.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(fn(model, dataloader, args.num_samples), path)


if __name__ == "__main__":
    main()
