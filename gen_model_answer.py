import argparse
import json
import os
import random
import time

import torch
from tqdm import tqdm


def run_eval(
    model,
    tokenizer,
    model_id,
    question_file,
    question_begin,
    question_end,
    answer_file,
    max_new_token,
    num_choices,
    num_gpus_per_model,
    num_gpus_total,
    max_gpu_memory,
    dtype,
    revision,
):
    from fastchat.llm_judge.common import load_questions

    questions = load_questions(question_file, question_begin, question_end)
    if not questions:
        raise ValueError("No MT-Bench questions in the selected range")
    random.shuffle(questions)
    assert num_gpus_total % num_gpus_per_model == 0
    use_ray = num_gpus_total // num_gpus_per_model > 1
    if use_ray:
        import ray
    fn = ray.remote(num_gpus=num_gpus_per_model)(get_model_answers).remote if use_ray else get_model_answers
    chunk_size = max(1, len(questions) // (num_gpus_total // num_gpus_per_model))
    handles = [
        fn(model, tokenizer, model_id, questions[i : i + chunk_size], answer_file, max_new_token, num_choices, num_gpus_per_model, max_gpu_memory, dtype=dtype, revision=revision)
        for i in range(0, len(questions), chunk_size)
    ]
    if use_ray:
        ray.get(handles)


@torch.inference_mode()
def get_model_answers(
    model,
    tokenizer,
    model_id,
    questions,
    answer_file,
    max_new_token,
    num_choices,
    num_gpus_per_model,
    max_gpu_memory,
    dtype,
    revision,
):
    import shortuuid
    from fastchat.llm_judge.common import temperature_config
    from fastchat.model import get_conversation_template

    print(model.device)
    for question in tqdm(questions):
        temperature = temperature_config.get(question["category"], 0)
        choices = []
        for i in range(num_choices):
            torch.manual_seed(i)
            conv = get_conversation_template(model_id)
            turns = []
            for qs in question["turns"]:
                conv.append_message(conv.roles[0], qs)
                conv.append_message(conv.roles[1], None)
                input_ids = tokenizer([conv.get_prompt()]).input_ids
                try:
                    output_ids = model.generate(
                        torch.as_tensor(input_ids).to(model.device),
                        do_sample=temperature >= 1e-4,
                        temperature=temperature,
                        max_new_tokens=max_new_token,
                    )
                    output_ids = output_ids[0] if model.config.is_encoder_decoder else output_ids[0][len(input_ids[0]) :]
                    if conv.stop_token_ids:
                        stops = [idx for idx, tid in enumerate(output_ids) if tid in conv.stop_token_ids]
                        if stops:
                            output_ids = output_ids[: stops[0]]
                    output = tokenizer.decode(output_ids, spaces_between_special_tokens=False)
                    if conv.stop_str:
                        strs = conv.stop_str if isinstance(conv.stop_str, list) else [conv.stop_str]
                        idxs = sorted(output.find(s) for s in strs if output.find(s) >= 0)
                        if idxs:
                            output = output[: idxs[0]]
                    for tok in tokenizer.special_tokens_map.values():
                        for t in (tok if isinstance(tok, list) else [tok]):
                            output = output.replace(t, "")
                    output = output.strip()
                    if conv.name == "xgen" and output.startswith("Assistant:"):
                        output = output.replace("Assistant:", "", 1).strip()
                except RuntimeError:
                    print("ERROR question ID: ", question["question_id"])
                    output = "ERROR"
                conv.update_last_message(output)
                turns.append(output)
            choices.append({"index": i, "turns": turns})

        os.makedirs(os.path.dirname(os.path.expanduser(answer_file)) or ".", exist_ok=True)
        with open(os.path.expanduser(answer_file), "a") as fout:
            fout.write(
                json.dumps(
                    {
                        "question_id": question["question_id"],
                        "answer_id": shortuuid.uuid(),
                        "model_id": model_id,
                        "choices": choices,
                        "tstamp": time.time(),
                    }
                )
                + "\n"
            )


def reorg_answer_file(answer_file):
    answer_file = os.path.expanduser(answer_file)
    with open(answer_file, "r") as fin:
        answers = {json.loads(l)["question_id"]: l for l in fin}
    with open(answer_file, "w") as fout:
        for qid in sorted(answers):
            fout.write(answers[qid])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", type=str, required=True)
    p.add_argument("--model-id", type=str, required=True)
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
    args = p.parse_args()
    from fastchat.model import load_model
    from fastchat.utils import str_to_torch_dtype

    if args.num_gpus_total // args.num_gpus_per_model > 1:
        import ray

        ray.init()
    qfile = f"data/{args.bench_name}/question.jsonl"
    afile = args.answer_file or f"data/{args.bench_name}/model_answer/{args.model_id}.jsonl"
    print(f"Output to {afile}")
    model, tokenizer = load_model(
        args.model_path, device="cuda" if torch.cuda.is_available() else "cpu",
        num_gpus=args.num_gpus_per_model, max_gpu_memory=args.max_gpu_memory,
        dtype=str_to_torch_dtype(args.dtype), revision=args.revision,
    )
    run_eval(
        model=model,
        tokenizer=tokenizer,
        model_id=args.model_id,
        question_file=qfile,
        question_begin=args.question_begin,
        question_end=args.question_end,
        answer_file=afile,
        max_new_token=args.max_new_token,
        num_choices=args.num_choices,
        num_gpus_per_model=args.num_gpus_per_model,
        num_gpus_total=args.num_gpus_total,
        max_gpu_memory=args.max_gpu_memory,
        dtype=str_to_torch_dtype(args.dtype),
        revision=args.revision,
    )
    reorg_answer_file(afile)
