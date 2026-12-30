import json
import os
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from categories import categories, subcategories

choices = ["A", "B", "C", "D"]


def format_subject(subject):
    return "".join(f" {e}" for e in subject.split("_"))


def format_example(df, idx, include_answer=True):
    k = df.shape[1] - 2
    prompt = df.iloc[idx, 0] + "".join(f"\n{choices[j]}. {df.iloc[idx, j + 1]}" for j in range(k)) + "\nAnswer:"
    return prompt + f" {df.iloc[idx, k + 1]}\n\n" if include_answer else prompt


def gen_prompt(train_df, subject, k=-1):
    if k == -1:
        k = train_df.shape[0]
    header = f"The following are multiple choice questions (with answers) about {format_subject(subject)}.\n\n"
    return header + "".join(format_example(train_df, i) for i in range(k))


@torch.no_grad()
def eval(fewshot_number, subject, model, tokenizer, dev_df, test_df):
    cors, all_probs = [], []
    choice_ids = [tokenizer(c).input_ids[-1] for c in choices]
    for i in tqdm(range(test_df.shape[0])):
        k = min(fewshot_number, len(dev_df))
        prompt_end = format_example(test_df, i, include_answer=False)
        input_ids = tokenizer(gen_prompt(dev_df, subject, k) + prompt_end, return_tensors="pt").input_ids.to(model.device)
        while input_ids.shape[-1] > 2048:
            if not k:
                raise ValueError(f"{subject}: question {i} exceeds 2048 tokens even without examples")
            k -= 1
            input_ids = tokenizer(gen_prompt(dev_df, subject, k) + prompt_end, return_tensors="pt").input_ids.to(model.device)
        logits = model(input_ids=input_ids).logits[0, -1]
        probs = torch.softmax(torch.tensor([logits[cid] for cid in choice_ids]).float(), dim=0).detach().cpu().numpy()
        cors.append(choices[int(np.argmax(probs))] == test_df.iloc[i, test_df.shape[1] - 1])
        all_probs.append(probs)
    cors, all_probs = np.array(cors), np.array(all_probs)
    acc = float(np.mean(cors))
    print(f"Average {fewshot_number}-shot accuracy {acc:.4f} - {subject}")
    return cors, acc, all_probs


def run_mmlu_eval(model, tokenizer, model_name, fewshot_number, data_dir, save_dir):
    model.eval()
    subjects = sorted(f.split("_test.csv")[0] for f in os.listdir(os.path.join(data_dir, "test")) if "_test.csv" in f)
    res_dir = os.path.join(save_dir, f"results_{model_name}")
    os.makedirs(res_dir, exist_ok=True)

    all_cors = []
    subcat_cors = {s: [] for sl in subcategories.values() for s in sl}
    cat_cors = {c: [] for c in categories}
    start = time.time()

    for i, subject in enumerate(subjects):
        print(f'Evaluating subject "{subject}" ({i}/{len(subjects)}) ...')
        dev_df = pd.read_csv(os.path.join(data_dir, "dev", f"{subject}_dev.csv"), header=None)[:fewshot_number]
        test_df = pd.read_csv(os.path.join(data_dir, "test", f"{subject}_test.csv"), header=None)
        cors, _, probs = eval(fewshot_number, subject, model, tokenizer, dev_df, test_df)
        for subcat in subcategories[subject]:
            subcat_cors[subcat].append(cors)
            for cat, members in categories.items():
                if subcat in members:
                    cat_cors[cat].append(cors)
        all_cors.append(cors)
        test_df[f"{model_name}_correct"] = cors
        for j in range(probs.shape[1]):
            test_df[f"{model_name}_choice{choices[j]}_probs"] = probs[:, j]
        test_df.to_csv(os.path.join(res_dir, f"{subject}.csv"), index=None)

    results = {"subcategories": {}, "categories": {}}
    print(f"***** {fewshot_number}-shot *****")
    for label, key, bucket in (("subcategories", "subcategories", subcat_cors), ("categories", "categories", cat_cors)):
        print(f"***** MMLU_eval {label} metrics *****")
        for k, arrs in bucket.items():
            if not arrs:
                continue
            acc = float(np.mean(np.concatenate(arrs)))
            results[key][k] = acc
            print(f"Average accuracy {acc:.4f} - {k}")
    weighted_acc = float(np.mean(np.concatenate(all_cors)))
    results["weighted_accuracy"] = weighted_acc
    print(f"***** MMLU_eval average metrics *****\nAverage accuracy: {weighted_acc:.4f}")
    print(f"Evaluation took {(time.time() - start) / 60:.2f}mins")
    with open(os.path.join(save_dir, f"accuracies_{model_name}.json"), "w") as f:
        json.dump(results, f)
