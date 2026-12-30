"""Shared test setup for standalone LLM DuQuant + CUDA/Triton tests."""
import os
from pathlib import Path
import sys

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
if "TRITON_PTXAS_PATH" not in os.environ:
    cand = Path(sys.executable).resolve().parent.parent / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages/triton/backends/nvidia/bin/ptxas"
    if cand.is_file():
        os.environ["TRITON_PTXAS_PATH"] = str(cand)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(autouse=True)
def isolate_torch_grad_mode():
    """Do not leak a decoder test's no-grad setting into a training test."""
    with torch.enable_grad():
        yield
