"""Capture, export and install Wan self-attention, cross-attention and FFN projections."""
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .linear import DTYPE, Config, Int4Linear, calibrate, reconstruct

SIDES = ("high", "low")
SUFFIXES = tuple(f"{kind}.{name}" for kind in ("self_attn", "cross_attn")
                 for name in "qkvo") + ("ffn.0", "ffn.2")
FORMAT = "duquant-wan-w4a4-v1"


def projections(expert):
    for i, block in enumerate(expert.blocks):
        for suffix in SUFFIXES:
            yield f"blocks.{i}.{suffix}", block.get_submodule(suffix)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, state, metadata=None):
    temp = path.with_suffix(".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, temp, metadata)
    temp.replace(path)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


@contextmanager
def collect(expert, path, rows_per_call, target=None):
    """Sample one CFG pair; the target selects an expert's diffusion timestep."""
    handles, samples, stats = [], {}, {}
    active = False

    def choose(_, args, kwargs):
        nonlocal active
        active = target is None or kwargs["t"].item() == target

    def hook(name):
        def record(layer, args):
            if not active:
                return
            rows = args[0].reshape(-1, layer.in_features)
            idx = torch.linspace(0, len(rows) - 1, rows_per_call, device=rows.device).long()
            sample = rows.index_select(0, idx).to("cpu", DTYPE)
            samples.setdefault(name, []).append(sample)
            peak = torch.maximum(rows.amin(0).abs(), rows.amax(0).abs()).float().cpu()
            key = name + ".max"
            stats[key] = torch.maximum(stats.get(key, peak), peak)
        return record

    try:
        handles.append(expert.register_forward_pre_hook(choose, with_kwargs=True))
        for name, layer in projections(expert):
            handles.append(layer.register_forward_pre_hook(hook(name)))
        yield
    finally:
        for h in handles:
            h.remove()
    for name, _ in projections(expert):
        if len(samples.get(name, ())) != 2:
            raise ValueError(f"Expected one conditional + unconditional pair for {name}")
        stats[name + ".rows"] = torch.cat(samples[name])
    save(path, stats)


def _read_rows(inputs, name, device):
    rows, maxima = [], []
    for path in inputs:
        with safe_open(path, framework="pt") as f:
            rows.append(f.get_tensor(name + ".rows"))
            maxima.append(f.get_tensor(name + ".max"))
    return torch.cat(rows).to(device), torch.stack(maxima).amax(0).to(device)


def read_manifest(folder, expert, side):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["format"] != FORMAT or manifest["side"] != side:
        raise ValueError(f"Wrong checkpoint version or expert: {folder}")
    names = {name for name, _ in projections(expert)}
    if not names or set(manifest["layers"]) != names:
        raise ValueError(f"Incomplete or incompatible expert: {folder}")
    return manifest


def read_layer(folder, manifest, name, layer):
    path = folder / f"{name}.safetensors"
    if digest(path) != manifest["layers"][name]["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    module = Int4Linear(load_file(path))
    if (module.in_features, module.out_features, module.bias is None) != (
        layer.in_features, layer.out_features, layer.bias is None
    ):
        raise ValueError(f"Projection mismatch: {name}")
    return module.to(layer.weight.device)


@torch.no_grad()
def export_expert(expert, side, inputs, output, config: Config, parent=None):
    if not inputs or side not in SIDES:
        raise ValueError("Expected calibration data for a high or low noise expert")
    source = read_manifest(parent, expert, side) if parent else None
    input_hashes = [digest(path) for path in inputs]
    if source and (source["inputs"] != input_hashes or source["config"] != asdict(config)):
        raise ValueError("Reconstruction must use the parent's calibration data and configuration")
    output.mkdir(parents=True, exist_ok=False)
    generator = torch.Generator().manual_seed(config.seed)
    layers = {}
    for name, layer in projections(expert):
        rows, maxima = _read_rows(inputs, name, layer.weight.device)
        layer.bfloat16()
        if parent:
            original = read_layer(parent, source, name, layer)
            module, record = reconstruct(layer, rows, original)
        else:
            module = calibrate(layer, rows, maxima, config, generator)
            record = {}
        path = output / f"{name}.safetensors"
        save(path, module.state_dict())
        layers[name] = dict(record, sha256=digest(path))
        loaded = read_layer(output, {"layers": layers}, name, layer)
        y = module(rows[:17])
        if not torch.isfinite(y).all() or not torch.equal(y, loaded(rows[:17])):
            raise ValueError(f"Non-finite or inexact reload: {name}")
    if not layers:
        raise ValueError("Empty expert")
    manifest = dict(format=FORMAT, side=side, config=asdict(config), inputs=input_hashes,
                    stage="reconstructed" if parent else "calibrated", layers=layers)
    write_json(output / "manifest.json", manifest)
    return manifest


def install_expert(expert, folder, side):
    manifest = read_manifest(folder, expert, side)
    # Validate the whole expert before replacing the first layer.
    loaded = {name: read_layer(folder, manifest, name, layer) for name, layer in projections(expert)}
    for name, module in loaded.items():
        expert.set_submodule(name, module)
