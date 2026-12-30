"""Calibrate and replay the four sharded projections of an H3 video block."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.functional import linear

from .linear import Config, DTYPE
from .shards import ShardedInt4Linear, fit_shards


@dataclass(frozen=True)
class Geometry:
    hidden: int
    heads: int
    head_dim: int
    intermediate: int
    ranks: int = 4

    def __post_init__(self):
        if self.ranks != 4 or min(self.hidden, self.heads, self.head_dim, self.intermediate) <= 0:
            raise ValueError("Expected four ranks and positive dimensions")
        if self.hidden % 128 or self.heads % 4 or self.width % 512 or self.intermediate % 512:
            raise ValueError("Each rank needs whole attention heads and complete rotation blocks")

    @property
    def width(self):
        return self.heads * self.head_dim

    def shapes(self):
        d, f = self.hidden, self.intermediate
        return {"attn.qkv_proj": (3 * self.width, d, "qkv"), "attn.out_proj": (d, self.width, "row"),
                "mlp.fc1": (2 * f, d, "gate_up"), "mlp.fc2": (d, f, "row")}

    def split(self, name, weight):
        out, width, layout = self.shapes()[name]
        if weight.shape != (out, width):
            raise ValueError(f"{name} expected weight shape {(out, width)}")
        if layout == "qkv":
            # The BF16 checkpoint stores Q, K, V together for each head.
            weight = weight.reshape(self.heads, 3, self.head_dim, width).transpose(0, 1).reshape(out, width)
        if layout == "row":
            return weight.chunk(4, dim=1), weight
        grouped = weight.reshape(3 if layout == "qkv" else 2, 4, -1, width)
        return [part.reshape(-1, width) for part in grouped.unbind(1)], weight


@torch.no_grad()
def run(config, output, device, inputs=None, triton=False):
    options = json.loads(config.read_text())
    geometry = Geometry(**options["geometry"])
    recipe = Config(**options["calibration"])
    if inputs is None and max(geometry.hidden, geometry.width, geometry.intermediate) > 512:
        raise ValueError("Supply local weights and captured rows for full-width projections")
    if triton and device != "cuda":
        raise ValueError("The packed inference option requires CUDA")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(recipe.seed)
    result = {}
    for name, (out, width, layout) in geometry.shapes().items():
        if inputs is None:
            weight = torch.randn(out, width, device=device, dtype=DTYPE) / width**0.5
            rows = torch.randn(recipe.rows_per_call, width, device=device, dtype=DTYPE)
            probe = torch.randn(17, width, device=device, dtype=DTYPE)
        else:
            data = load_file(str(inputs / f"{name}.safetensors"), device=device)
            weight, rows, probe = data["weight"], data["calibration"], data["probe"]
            if set(data) != {"weight", "calibration", "probe"}:
                raise ValueError("Supply bias-free weight, calibration and probe only")
        if probe.ndim != 2 or not probe.numel() or probe.shape[1] != width or probe.dtype != DTYPE:
            raise ValueError(f"Expected nonempty BF16 probe rows of width {width}")
        parts, reference = geometry.split(name, weight)
        module, errors = fit_shards(parts, rows, layout, recipe)
        path = output / f"{name}.safetensors"
        module.save(path)
        reloaded = ShardedInt4Linear.load(path, device)
        for part in reloaded.shards:
            part.use_triton = triton
        y = reloaded(probe)
        torch.testing.assert_close(y, module(probe), rtol=0, atol=0)
        target = linear(probe, reference).float()
        if y.shape != target.shape or not torch.isfinite(y).all() or not torch.isfinite(target).all():
            raise ValueError(f"Invalid output for {name}")
        result[name] = dict(shape=list(y.shape), shard_errors=errors, exact_reload=True,
                            relative_l2=float((y.float() - target).norm() / target.norm().clamp_min(1e-12)))
    report = dict(synthetic=inputs is None, config=options, device=device, triton=triton, projections=result)
    text = json.dumps(report, indent=2, allow_nan=False)
    (output / "report.json").write_text(text + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, help="One bias-free BF16 safetensors file per projection")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--triton", action="store_true", help="Compare packed CUDA inference with torch._int_mm")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
