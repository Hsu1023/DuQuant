"""Characterization tests for datautils, generate_act_scale_shift, mtbench_generate, parallel_utils, categories, mmlu_eval, gen_model_answer, get_rot, main."""
import importlib
import json
import logging
import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import categories
import mmlu_eval
import parallel_utils


def _install_mock_module(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_datautils_all_loaders(monkeypatch):
    def fake_load_dataset(name, *args, **kwargs):
        if "ptb" in name:
            return {"sentence": ["hello world " * 20] * 10}
        if "c4" in name:
            return [{"text": "hello world " * 30} for _ in range(1200)]
        return {"text": ["hello world " * 30] * 20}

    class _FakeTok:
        def __call__(self, text, return_tensors="pt"):
            n = max(64, min(200, len(text.split())))
            return SimpleNamespace(input_ids=torch.arange(n, dtype=torch.long).unsqueeze(0))

    _install_mock_module(monkeypatch, "datasets", load_dataset=fake_load_dataset)
    sys.modules.pop("datautils", None)
    import datautils
    datautils.set_seed(7)

    with patch.object(datautils.AutoTokenizer, "from_pretrained", return_value=_FakeTok()):
        for ds in ("wikitext2", "ptb", "ptb-new", "c4", "pile", "mix"):
            tr_loader, te = datautils.get_loaders(ds, nsamples=3, seed=42, seqlen=8, model="dummy")
            assert len(tr_loader) == 3
            inp, tar = tr_loader[0]
            assert inp.shape == (1, 8) and tar.shape == (1, 8)
            assert (tar[:, :-1] == -100).all()
            if ds == "c4":
                assert te.shape == (1, 256 * 8)


def test_generate_act_scale_shift_and_mtbench_generate(monkeypatch):
    _install_mock_module(monkeypatch, "datasets", load_dataset=lambda *a, **k: None)
    sys.modules.pop("datautils", None)
    sys.modules.pop("generate_act_scale_shift", None)
    sys.modules.pop("mtbench_generate", None)
    import generate_act_scale_shift as gass
    import mtbench_generate as mtg

    torch.manual_seed(0)
    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 4)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    m = _ToyModel()
    dl = [(torch.randn(2, 8), None) for _ in range(3)]
    for mod in (gass, mtg):
        scales = mod.get_act_scales(m, dl, num_samples=3)
        shifts = mod.get_act_shifts(m, dl, num_samples=3)
        assert set(scales.keys()) == {"fc1", "fc2"}
        assert set(shifts.keys()) == {"fc1", "fc2"}
        assert scales["fc1"].shape == (8,) and (scales["fc1"] >= 0).all()
        assert shifts["fc1"].shape == (8,)


def test_parallel_utils_helpers(monkeypatch):
    fake_stdout = "0, 10000, 1000, 9000\n1, 10000, 500, 9500\n"
    monkeypatch.setattr(parallel_utils.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=fake_stdout))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    info = parallel_utils.nvidia_smi_memory_info()
    assert len(info) == 2 and info[1]["used_memory"] == 500
    assert parallel_utils.get_gpu_memory() == [(0, 10000, 1000), (1, 10000, 500)]
    assert parallel_utils.get_lowest_occupied_gpu(wait_memory=2000) == 1
    assert parallel_utils.get_all_gpu_free_memory() == 18500

    l1, l2 = nn.Linear(4, 4), nn.Linear(16, 16)
    sorted_layers = parallel_utils.sort_layers_by_params([l1, l2])
    assert sorted_layers[0] is l2

    # Test forward_hook_wrapper & add_forward_hooks on CPU via mocked .to
    hook = parallel_utils.forward_hook_wrapper(0)
    assert callable(hook)
    parallel_utils.add_forward_hooks({l1: 0})
    assert len(l1._forward_pre_hooks) >= 1


def test_categories_and_mmlu_eval(tmp_path, monkeypatch):
    assert "abstract_algebra" in categories.subcategories
    assert set(categories.categories.keys()) == {"STEM", "humanities", "social sciences", "other (business, health, misc.)"}
    assert mmlu_eval.format_subject("abstract_algebra") == " abstract algebra"

    dev_df = pd.DataFrame([["1+1=?", "1", "2", "3", "4", "B"]])
    test_df = pd.DataFrame([["2+2=?", "2", "3", "4", "5", "C"]])
    prompt = mmlu_eval.gen_prompt(dev_df, "abstract_algebra", k=1)
    assert "abstract algebra" in prompt and "Answer: B" in prompt

    class _FakeTok:
        _map = {"A": 1, "B": 2, "C": 3, "D": 4}

        def __call__(self, text, return_tensors=None):
            if text in self._map:
                return SimpleNamespace(input_ids=[self._map[text]])
            return SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")

        def forward(self, input_ids):
            logits = torch.zeros(1, input_ids.shape[1], 10)
            logits[0, -1, 3] = 10.0  # Predict "C"
            return SimpleNamespace(logits=logits)

    cors, acc, probs = mmlu_eval.eval(1, "abstract_algebra", _FakeModel(), _FakeTok(), dev_df, test_df)
    assert acc == 1.0 and cors.tolist() == [True] and probs.shape == (1, 4)

    # Full run_mmlu_eval with one subject directory
    monkeypatch.setattr(mmlu_eval, "subcategories", {"abstract_algebra": ["math"]})
    monkeypatch.setattr(mmlu_eval, "categories", {"STEM": ["math"]})
    data_dir = tmp_path / "mmlu"
    (data_dir / "dev").mkdir(parents=True)
    (data_dir / "test").mkdir(parents=True)
    dev_df.to_csv(data_dir / "dev" / "abstract_algebra_dev.csv", index=False, header=False)
    test_df.to_csv(data_dir / "test" / "abstract_algebra_test.csv", index=False, header=False)
    save_dir = tmp_path / "out"
    mmlu_eval.run_mmlu_eval(_FakeModel(), _FakeTok(), "toy", 1, str(data_dir), str(save_dir))
    acc_file = save_dir / "accuracies_toy.json"
    assert acc_file.is_file()
    res = json.loads(acc_file.read_text())
    assert res["weighted_accuracy"] == 1.0


def test_gen_model_answer_and_reorg(monkeypatch, tmp_path):
    class _Conv:
        name = "vicuna"
        roles = ("USER", "ASSISTANT")
        stop_token_ids = [99]
        stop_str = "STOP"

        def __init__(self):
            self.msgs = []

        def append_message(self, role, msg):
            self.msgs.append([role, msg])

        def update_last_message(self, msg):
            self.msgs[-1][1] = msg

        def get_prompt(self):
            return "prompt"

    _install_mock_module(monkeypatch, "shortuuid", uuid=lambda: "uid123")
    _install_mock_module(monkeypatch, "fastchat")
    _install_mock_module(monkeypatch, "fastchat.llm_judge")
    _install_mock_module(
        monkeypatch, "fastchat.llm_judge.common",
        load_questions=lambda path, b, e: [{"question_id": 2, "category": "coding", "turns": ["hi"]}, {"question_id": 1, "category": "other", "turns": ["yo"]}],
        temperature_config={"coding": 0.0},
    )
    _install_mock_module(monkeypatch, "fastchat.model", load_model=None, get_conversation_template=lambda mid: _Conv())
    _install_mock_module(monkeypatch, "fastchat.utils", str_to_torch_dtype=lambda s: torch.float16)

    sys.modules.pop("gen_model_answer", None)
    import gen_model_answer as gma

    class _Tok:
        special_tokens_map = {"eos": "<eos>"}

        def __call__(self, prompts):
            return SimpleNamespace(input_ids=[[1, 2]])

        def decode(self, ids, spaces_between_special_tokens=False):
            return "hello<eos>STOPignored"

    class _Mod:
        device = torch.device("cpu")
        config = SimpleNamespace(is_encoder_decoder=False)

        def generate(self, inp, do_sample, temperature, max_new_tokens):
            return torch.tensor([[1, 2, 3, 4, 99, 5]])

    ans_file = str(tmp_path / "answers.jsonl")
    gma.run_eval(_Mod(), _Tok(), "toy", "q.jsonl", None, None, ans_file, 16, 1, 1, 1, None, torch.float16, "main")
    gma.reorg_answer_file(ans_file)
    lines = [json.loads(l) for l in open(ans_file)]
    assert [l["question_id"] for l in lines] == [1, 2]
    assert lines[0]["choices"][0]["turns"] == ["hello"]


def test_main_evaluate_ppl_and_tasks(monkeypatch, tmp_path):
    _install_mock_module(monkeypatch, "datasets", load_dataset=lambda *a, **k: None)
    _install_mock_module(
        monkeypatch, "lm_eval",
        evaluator=SimpleNamespace(
            simple_evaluate=lambda lm, tasks, num_fewshot, limit: {
                "results": {"hendrycksTest-abstract_algebra": {"acc": 0.75, "acc_norm": 0.8}}
            }
        ),
    )
    sys.modules.pop("datautils", None)
    sys.modules.pop("main", None)
    import main as main_mod

    class _FakeInner(nn.Module):
        def forward(self, x):
            return (torch.zeros(x.shape[0], x.shape[1], 8, device=x.device),)

    class _FakeCausal(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.model = _FakeInner()
            self.lm_head = nn.Linear(8, 16, bias=False)

    lm = SimpleNamespace(model=_FakeCausal(), device=torch.device("cpu"), seqlen=4)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(
        main_mod,
        "get_loaders",
        lambda ds, seed, model, seqlen: (
            None,
            torch.randint(0, 16, (1, 8)) if "c4" in ds else SimpleNamespace(input_ids=torch.randint(0, 16, (1, 8))),
        ),
    )
    monkeypatch.setattr(main_mod.torch, "save", lambda obj, path: None)

    args = SimpleNamespace(
        multigpu=False, eval_mtbench=False, eval_ppl=True, eval_mmlu=False,
        cache_dir=str(cache_dir), model_family="llama", seed=0, model="dummy",
        limit=-1, tasks="hendrycksTest-abstract_algebra", num_fewshot=0,
    )
    res = main_mod.evaluate(lm, args, logging.getLogger("test_main"))
    assert "wikitext2" in res and "c4" in res and res["wikitext2"] > 0
    assert "results" in res
