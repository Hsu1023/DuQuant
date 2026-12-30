import argparse
import os
from pathlib import Path
from pprint import pprint
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from categories import categories, subcategories
from datautils import get_loaders, _sample_windows
from models.LMClass import LMClass
from parallel_utils import get_lowest_occupied_gpu, map_layers_to_multi_gpus
from quantize.duquant import duquant
import utils

torch.backends.cudnn.benchmark = True

net_choices = [
    "llama-7b", "llama-13b", "llama-30b", "llama-65b",
    "Llama-2-7b", "Llama-2-13b", "Llama-2-70b",
    "Llama-3-8b", "Llama-3-70b",
    "Vicuna-1.5-7b", "Vicuna-1.5-13b", "mistral-7b",
]


def _task_evaluator():
    try:
        import lm_eval
        path = getattr(lm_eval, "__file__", None)
        if path and Path(path).resolve().parent != Path(__file__).resolve().parent / "lm_eval":
            raise RuntimeError(f"--tasks requires this repository's lm_eval/; found external package {path}")
        from lm_eval import evaluator
    except ImportError as exc:
        raise ImportError("Install requirements-llm.txt and keep the bundled lm_eval/ directory to use --tasks") from exc
    return evaluator


def _text_ids(lm, path):
    ids = lm.tokenizer(Path(path).read_text(encoding="utf8"), return_tensors="pt").input_ids
    if ids.shape[-1] < lm.seqlen:
        raise ValueError(f"{path} has fewer than {lm.seqlen} tokens")
    return ids


def _load_eval_cache(path):
    # Old WikiText caches contain Hugging Face BatchEncoding; new ones only need tensors.
    from transformers import BatchEncoding
    from tokenizers import Encoding
    with torch.serialization.safe_globals([BatchEncoding, Encoding]):
        return torch.load(path, map_location="cpu", weights_only=True)


def _perplexity(lm, tokens, limit):
    windows = tokens.numel() // lm.seqlen
    if limit >= 0:
        windows = min(windows, limit)
    if not windows:
        raise ValueError("Perplexity requires at least one complete sequence and a positive limit")
    use_cache = lm.model.config.use_cache
    lm.model.config.use_cache = False
    lm.model.eval()
    try:
        nlls = []
        for i in tqdm(range(windows)):
            sl = tokens[:, i * lm.seqlen : (i + 1) * lm.seqlen]
            logits = lm.model.lm_head(lm.model.model(sl.to(lm.device))[0])
            targets = sl[:, 1:].to(logits.device)
            nlls.append(nn.functional.cross_entropy(logits[:, :-1].float().flatten(0, 1), targets.flatten()))
        return torch.stack(nlls).mean().exp().item()
    finally:
        lm.model.config.use_cache = use_cache


@torch.no_grad()
def evaluate(lm, args, logger):
    results = {}
    if args.multigpu:
        map_layers_to_multi_gpus(lm.model.model.layers)
        in_dev, out_dev = lm.model.model.layers[0].device, lm.model.model.layers[-1].device
        assert in_dev == out_dev
        lm._device = in_dev
        lm.model.model.embed_tokens.to(in_dev)
        lm.model.model.norm.to(out_dev)
        lm.model.lm_head.to(out_dev)
    else:
        lm.model = lm.model.to(lm.device)

    if args.eval_mtbench:
        from gen_model_answer import reorg_answer_file, run_eval
        from fastchat.utils import str_to_torch_dtype

        model_id = f"{args.net}_w{args.wbits}a{args.abits}"
        print("model_id: ", model_id)
        if args.num_gpus_total // args.num_gpus_per_model > 1:
            import ray

            ray.init()
        qfile = f"data/{args.bench_name}/question.jsonl"
        afile = args.answer_file or f"data/{args.bench_name}/model_answer/{model_id}.jsonl"
        print(f"Output to {afile}")
        run_eval(
            lm.model, lm.tokenizer, model_id,
            question_file=qfile, question_begin=args.question_begin, question_end=args.question_end,
            answer_file=afile, max_new_token=args.max_new_token, num_choices=args.num_choices,
            num_gpus_per_model=args.num_gpus_per_model, num_gpus_total=args.num_gpus_total,
            max_gpu_memory=args.max_gpu_memory, dtype=str_to_torch_dtype(args.dtype), revision=args.revision,
        )
        reorg_answer_file(afile)
        results["mt_bench"] = afile

    if args.eval_ppl:
        local = getattr(args, "eval_text", None)
        for dataset in (("local",) if local else ("wikitext2", "c4")):
            cache_path = f"{args.cache_dir}/testloader_{args.model_family}_{dataset}_all.cache"
            if local:
                testloader = _text_ids(lm, local)
            elif os.path.exists(cache_path):
                testloader = _load_eval_cache(cache_path)
                logger.info(f"load calibration from {cache_path}")
            else:
                _, testloader = get_loaders(dataset, seed=args.seed, model=args.model, seqlen=lm.seqlen)
                torch.save(getattr(testloader, "input_ids", testloader), cache_path)
            testenc = getattr(testloader, "input_ids", testloader)
            results[dataset] = _perplexity(lm, testenc, args.limit)
            logger.info(f"{dataset} : {results[dataset]}")

    if args.eval_mmlu:
        from mmlu_eval import run_mmlu_eval

        for shots in (0, 5):
            run_mmlu_eval(lm.model, lm.tokenizer, args.net, shots, args.mmlu_data_dir, os.path.join(args.output_dir, "mmlu", f"{shots}-shot"))

    if args.tasks != "":
        evaluator = _task_evaluator()
        t_results = evaluator.simple_evaluate(lm, tasks=args.tasks, num_fewshot=args.num_fewshot, limit=None if args.limit == -1 else args.limit)
        results.update(t_results)
        logger.info(results)
        pprint(results)
        if "hendrycksTest" in args.tasks:
            all_cors = []
            cat_cors = {c: [] for c in categories}
            for key, val in t_results["results"].items():
                if "hendrycksTest" not in key:
                    continue
                cors = val["acc"]
                for subcat in subcategories[key.split("-")[-1]]:
                    for cat, members in categories.items():
                        if subcat in members:
                            cat_cors[cat].append(cors)
                    all_cors.append(cors)
            for cat, vals in cat_cors.items():
                if vals:
                    logger.info("Average accuracy {:.4f} - {}".format(np.mean(vals), cat))
            if all_cors:
                logger.info("Average accuracy: {:.4f}".format(np.mean(all_cors)))
    return results


def _build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str)
    p.add_argument("--cache_dir", default="./cache", type=str)
    p.add_argument("--output_dir", default="./log/", type=str)
    p.add_argument("--save_dir", default=None, type=str)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--calib_dataset", type=str, default="wikitext2", choices=["wikitext2", "ptb", "c4", "mix", "pile"])
    p.add_argument("--test_dataset", type=str, default="wikitext2")
    p.add_argument("--seqlen", type=int, default=2048, help="Calibration and perplexity window length")
    p.add_argument("--calib-text", help="Use a local UTF-8 calibration corpus instead of a named dataset")
    p.add_argument("--eval-text", help="With --eval_ppl, score a local UTF-8 corpus instead of WikiText2 and C4")
    p.add_argument("--nsamples", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--tasks", default="")
    p.add_argument("--eval_ppl", action="store_true")
    p.add_argument("--num_fewshot", type=int, default=0)
    p.add_argument("--wbits", type=int, default=4)
    p.add_argument("--abits", type=int, default=16)
    p.add_argument("--group_size", type=int, default=None)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--let_alpha", type=float, default=0.8)
    p.add_argument("--act_group_size", type=int, default=None)
    p.add_argument("--let_lr", type=float, default=5e-3)
    p.add_argument("--smooth_lr", type=float, default=1e-4)
    p.add_argument("--lwc_lr", type=float, default=1e-2)
    p.add_argument("--wd", type=float, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--smooth_epochs", type=int, default=0)
    p.add_argument("--smooth", default=False, action="store_true")
    p.add_argument("--let", default=False, action="store_true")
    p.add_argument("--lwc", default=False, action="store_true")
    p.add_argument("--aug_loss", default=False, action="store_true")
    p.add_argument("--symmetric", default=False, action="store_true")
    p.add_argument("--a_dynamic_method", type=str, default="per_token", choices=["per_token"])
    p.add_argument("--w_dynamic_method", type=str, default="per_channel", choices=["per_channel"])
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--multigpu", action="store_true")
    p.add_argument("--deactive_amp", action="store_true")
    p.add_argument("--attn_implementation", type=str, default="eager", choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument("--net", type=str, default=None, choices=net_choices)
    p.add_argument("--act-scales", type=str, default=None)
    p.add_argument("--act-shifts", type=str, default=None)
    p.add_argument("--max_rotation_step", type=int, default=256)
    p.add_argument("--permutation_times", type=int, default=1)
    p.add_argument("--lac", type=float, default=None)
    p.add_argument("--swc", type=float, default=None)
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--mmlu_data_dir", default="./mmlu/data", type=str)
    p.add_argument("--eval_mmlu", action="store_true")
    p.add_argument("--eval_mtbench", action="store_true")
    p.add_argument("--bench-name", type=str, default="mt_bench")
    p.add_argument("--question-begin", type=int)
    p.add_argument("--question-end", type=int)
    p.add_argument("--answer-file", type=str)
    p.add_argument("--max-new-token", type=int, default=1024)
    p.add_argument("--num-choices", type=int, default=1)
    p.add_argument("--num-gpus-per-model", type=int, default=1)
    p.add_argument("--num-gpus-total", type=int, default=1)
    p.add_argument("--max-gpu-memory", type=str)
    p.add_argument("--dtype", type=str, choices=["float32", "float16", "bfloat16"], default=None)
    p.add_argument("--revision", type=str, default="main")
    return p


def main():
    parser = _build_parser()
    args = parser.parse_args()
    if not args.model:
        parser.error("--model is required")
    if args.seqlen < 2 or args.batch_size < 1 or args.nsamples < 1:
        parser.error("use --seqlen >= 2, --batch_size >= 1 and --nsamples >= 1")
    if args.tasks:
        _task_evaluator()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    if args.epochs > 0 and (args.wbits < 16 or args.abits < 16) and not (args.lwc or args.let):
        parser.error("training requires --lwc or --let; pass --epochs 0 for calibration only")
    if 8 <= args.wbits < 16 or 8 <= args.abits < 16:
        args.deactive_amp = True
    args.quant_method = "duquant"

    args.output_dir = os.path.join(args.output_dir, f"{args.model.split('/')[-1]}_w{args.wbits}a{args.abits}")
    for d in (args.output_dir, args.cache_dir, args.save_dir):
        if d:
            Path(d).mkdir(parents=True, exist_ok=True)
    logger = utils.create_logger(Path(args.output_dir))
    logger.info(args)

    if args.net is None:
        args.net = args.model.split("/")[-1]
    args.model_family = args.net.split("-")[0]
    if args.seqlen != 2048:
        args.model_family += f"_{args.seqlen}"
    lm = LMClass(args)
    lm.seqlen = args.seqlen
    lm.model.eval()
    for p in lm.model.parameters():
        p.requires_grad = False

    rot_cfg = dict(quant_method=args.quant_method, block_size=args.block_size, max_rotation_step=args.max_rotation_step, permutation_times=args.permutation_times)
    base_act = dict(n_bits=args.abits, per_channel_axes=[], symmetric=False, dynamic_method=args.a_dynamic_method)
    args.weight_quant_params = dict(n_bits=args.wbits, per_channel_axes=[0], symmetric=args.symmetric, dynamic_method=args.w_dynamic_method, group_size=args.group_size, lwc=args.lwc, swc=args.swc, **rot_cfg)
    args.act_quant_params = dict(**base_act, lac=args.lac, act_group_size=args.act_group_size, **rot_cfg)
    args.q_quant_params = dict(**base_act, quant_method=args.quant_method, block_size=args.block_size, max_rotation_step=args.max_rotation_step)
    args.k_quant_params = dict(**base_act, quant_method=args.quant_method, block_size=args.block_size)
    args.v_quant_params = dict(**base_act)
    args.p_quant_params = dict(n_bits=16, metric="fix0to1")

    if args.multigpu:
        gpu_id = get_lowest_occupied_gpu(wait_memory=5000)
        lm._device = f"cuda:{gpu_id}"
        logger.info(f"set quantization in gpu {gpu_id}")

    args.act_scales = args.act_scales or f"./act_scales/{args.net}.pt"
    args.act_shifts = args.act_shifts or f"./act_shifts/{args.net}.pt"

    if args.wbits < 16 or args.abits < 16:
        logger.info("=== start quantization ===")
        tick = time.time()
        cache_dl = f"{args.cache_dir}/dataloader_{args.model_family}_{args.calib_dataset}_{args.nsamples}.cache"
        if args.calib_text:
            dataloader = _sample_windows(_text_ids(lm, args.calib_text), args.nsamples, lm.seqlen, args.seed)
        elif os.path.exists(cache_dl):
            dataloader = torch.load(cache_dl, map_location="cpu", weights_only=True)
            logger.info(f"load calibration from {cache_dl}")
        else:
            dataloader, _ = get_loaders(args.calib_dataset, nsamples=args.nsamples, seed=args.seed, model=args.model, seqlen=lm.seqlen)
            torch.save(dataloader, cache_dl)
        act_scales = torch.load(args.act_scales) if args.smooth else None
        act_shifts = torch.load(args.act_shifts) if args.smooth else None
        duquant(lm, args, dataloader, act_scales, act_shifts, logger)
        logger.info(time.time() - tick)
    evaluate(lm, args, logger)


if __name__ == "__main__":
    print(sys.argv)
    main()
