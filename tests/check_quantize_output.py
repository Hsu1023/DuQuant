"""Deterministic compare=output behavioral fingerprint for quantize-core."""
import json
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

import torch
import utils
from duquant_cuda.calibration import install_rotation_base

install_rotation_base(128)
r = utils.get_rot(128, "cpu")
orth_ok = bool(float((r @ r.T - torch.eye(128)).abs().max()) < 1e-2)
print(json.dumps({"shape": list(r.shape), "orth_ok": orth_ok, "norm_ok": abs(float(r.norm()) - 128 ** 0.5) < 1e-1}))
