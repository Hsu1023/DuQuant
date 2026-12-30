import os
import random
import numpy as np
import torch
from transformers import AutoTokenizer


def load_dataset(*args, **kwargs):
    from datasets import load_dataset as load
    return load(*args, **kwargs)


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)


def _sample_windows(input_ids, nsamples, seqlen, seed):
    random.seed(seed)
    loader = []
    if input_ids.shape[1] < seqlen:
        raise ValueError(f"Need at least {seqlen} tokens for calibration")
    max_i = max(0, input_ids.shape[1] - seqlen - 1)
    for _ in range(nsamples):
        i = random.randint(0, max_i)
        inp = input_ids[:, i : i + seqlen]
        tar = inp.clone()
        tar[:, :-1] = -100
        loader.append((inp, tar))
    return loader


def _sample_c4_train(traindata, tok, nsamples, seqlen, seed):
    random.seed(seed)
    loader = []
    for _ in range(nsamples):
        while True:
            enc = tok(traindata[random.randint(0, len(traindata) - 1)]["text"], return_tensors="pt")
            if enc.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, max(0, enc.input_ids.shape[1] - seqlen - 1))
        inp = enc.input_ids[:, i : i + seqlen]
        tar = inp.clone()
        tar[:, :-1] = -100
        loader.append((inp, tar))
    return loader


def get_pile(nsamples, seed, seqlen, model):
    print("get_pile")
    path = os.environ.get("DUQUANT_PILE_FILE", "val.jsonl.zst")
    traindata = load_dataset("json", data_files=path, split="train")
    tok = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainenc = tok("\n\n".join(traindata["text"][:1000]), return_tensors="pt")
    return _sample_windows(trainenc.input_ids, nsamples, seqlen, seed), None


def get_wikitext2(nsamples, seed, seqlen, model):
    print("get_wikitext2")
    traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    tok = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainenc = tok("\n\n".join(traindata["text"]), return_tensors="pt")
    testenc = tok("\n\n".join(testdata["text"]), return_tensors="pt")
    return _sample_windows(trainenc.input_ids, nsamples, seqlen, seed), testenc


def get_ptb(nsamples, seed, seqlen, model):
    print("get_ptb")
    traindata = load_dataset("ptb_text_only", "penn_treebank", split="train")
    valdata = load_dataset("ptb_text_only", "penn_treebank", split="validation")
    tok = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainenc = tok("\n\n".join(traindata["sentence"]), return_tensors="pt")
    testenc = tok("\n\n".join(valdata["sentence"]), return_tensors="pt")
    return _sample_windows(trainenc.input_ids, nsamples, seqlen, seed), testenc


def get_c4(nsamples, seed, seqlen, model):
    traindata = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train")
    valdata = load_dataset("allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"}, split="validation")
    tok = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainloader = _sample_c4_train(traindata, tok, nsamples, seqlen, seed)
    random.seed(20)
    valenc = []
    for _ in range(256):
        while True:
            tmp = tok(valdata[random.randint(0, len(valdata) - 1)]["text"], return_tensors="pt")
            if tmp.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, max(0, tmp.input_ids.shape[1] - seqlen - 1))
        valenc.append(tmp.input_ids[:, i : i + seqlen])
    return trainloader, torch.hstack(valenc)


def get_ptb_new(nsamples, seed, seqlen, model):
    print("get_ptb_new")
    traindata = load_dataset("ptb_text_only", "penn_treebank", split="train")
    testdata = load_dataset("ptb_text_only", "penn_treebank", split="test")
    tok = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainenc = tok(" ".join(traindata["sentence"]), return_tensors="pt")
    testenc = tok(" ".join(testdata["sentence"]), return_tensors="pt")
    return _sample_windows(trainenc.input_ids, nsamples, seqlen, seed), testenc


def get_c4_new(nsamples, seed, seqlen, model):
    print("get_c4_new")
    traindata = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train")
    valdata = load_dataset("allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"}, split="validation")
    tok = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainloader = _sample_c4_train(traindata, tok, nsamples, seqlen, seed)
    valenc = tok(" ".join(valdata[:1100]["text"]), return_tensors="pt").input_ids[:, : (256 * seqlen)]
    return trainloader, valenc


def get_loaders(name, nsamples=128, seed=0, seqlen=2048, model=""):
    if "wikitext2" in name:
        return get_wikitext2(nsamples, seed, seqlen, model)
    if "pile" in name:
        return get_pile(nsamples, seed, seqlen, model)
    if "ptb" in name:
        return (get_ptb_new if "new" in name else get_ptb)(nsamples, seed, seqlen, model)
    if "c4" in name:
        return (get_c4_new if "new" in name else get_c4)(nsamples, seed, seqlen, model)
    if "mix" in name:
        w, _ = get_wikitext2(nsamples // 3, seed, seqlen, model)
        p, _ = get_ptb(nsamples // 3, seed, seqlen, model)
        c, _ = get_c4(nsamples - 2 * (nsamples // 3), seed, seqlen, model)
        return w + p + c, None
