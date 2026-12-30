"""Deterministic output fingerprint across the full DuQuant LLM pipeline."""
import json
import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from quantize.du_norm import DuLayerNorm, DuLlamaRMSNorm, DuMistralRMSNorm
from quantize.int_linear import QuantLinear
from quantize.int_matmul import QuantMatMul
from quantize import utils as qutils
from models import transformation as tr
from models import models_utils as mu
from models.int_llama_layer import QuantLlamaDecoderLayer
from models.int_mistral_layer import QuantMistralDecoderLayer
import categories
import mmlu_eval


def main():
    torch.manual_seed(123)
    np.random.seed(123)

    x = torch.randn(2, 4, 16)
    dln = DuLayerNorm(nn.LayerNorm(16))
    rn_l = DuLlamaRMSNorm(SimpleNamespace(weight=torch.linspace(0.5, 1.5, 16)))
    rn_m = DuMistralRMSNorm(SimpleNamespace(weight=torch.linspace(0.5, 1.5, 16)))

    wp = dict(
        n_bits=4, per_channel_axes=[0], symmetric=True, dynamic_method="per_channel",
        group_size=None, lwc=True, swc=None, quant_method="duquant",
        block_size=16, max_rotation_step=4, permutation_times=1,
    )
    ap = dict(
        n_bits=4, per_channel_axes=[], symmetric=False, lac=0.9, act_group_size=None,
        dynamic_method="per_token", quant_method="duquant",
        block_size=16, max_rotation_step=4, permutation_times=1,
    )
    ql = QuantLinear(nn.Linear(16, 16, bias=True), wp, ap, rotate=False)
    ql.set_quant_state(True, True)
    ql_out = ql(x)

    qmm = QuantMatMul(
        dict(n_bits=4, per_channel_axes=[], symmetric=False, dynamic_method="per_token"),
        dict(n_bits=4, per_channel_axes=[], symmetric=False, dynamic_method="per_token"),
        matmul_func=torch.matmul, rotate=None,
    )
    qmm.set_quant_state(False, True)
    qmm_out = qmm(qmm.quant_x1(x), qmm.quant_x2(x.transpose(1, 2)))

    tr_val = tr.truncate_number(torch.tensor([-1e-4, 1e-4, 0.5]), threshold=1e-2)
    qu_val = qutils.truncate_number(torch.tensor([-1e-4, 1e-4, 0.5]), threshold=1e-2)
    mu_val = mu.truncate_number(torch.tensor([-1e-4, 1e-4, 0.5]), threshold=1e-3)

    ro = mu.Reorderer(["bb", "a", "ccc", "a"], lambda s: len(s))
    wins = list(mu.get_rolling_token_windows([1, 2, 3, 4, 5], 0, 3, 1))

    df = pd.DataFrame([["1+1=?", "1", "2", "3", "4", "B"]])
    mmlu_prompt = mmlu_eval.gen_prompt(df, "abstract_algebra", k=1)

    report = {
        "dln_sum": round(float(dln(x).detach().sum()), 5),
        "rn_diff": round(float((rn_l(x) - rn_m(x)).abs().max()), 7),
        "ql_sum": round(float(ql_out.detach().sum()), 4),
        "ql_std": round(float(ql_out.detach().std()), 4),
        "qmm_sum": round(float(qmm_out.sum()), 4),
        "tr_vals": [round(float(v), 5) for v in tr_val],
        "qu_vals": [round(float(v), 5) for v in qu_val],
        "mu_vals": [round(float(v), 5) for v in mu_val],
        "reorder": ro.get_original([10, 20, 30]),
        "wins_len": len(wins),
        "n_subcats": len(categories.subcategories),
        "mmlu_prompt_len": len(mmlu_prompt),
    }
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
