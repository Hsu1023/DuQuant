"""Single-device adapter for the external Wan2.2-T2V-A14B repository."""
from contextlib import ExitStack
import hashlib
import json

import torch
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from .experts import SIDES, collect, export_expert, install_expert, projections, save, write_json
from .linear import DTYPE


def attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if q.shape[0] != 1 or window_size != (-1, -1):
        raise ValueError("Only batch-one full Wan attention is supported")
    if k_lens is not None:
        n = int(k_lens[0])
        if not 0 < n <= k.shape[1]:
            raise ValueError("Invalid context length")
        k, v = k[:, :n], v[:, :n]
    dtype = v.dtype if v.dtype in (torch.float16, DTYPE) else DTYPE
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = scaled_dot_product_attention(*(x.to(dtype).transpose(1, 2) for x in (q, k, v)))
    return result.transpose(1, 2).to(q.dtype)


def _model(checkpoint):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Full Wan commands need a BF16-capable CUDA device")
    for side in SIDES:
        subdir = checkpoint / f"{side}_noise_model"
        if not subdir.is_dir():
            raise FileNotFoundError(subdir)
    from wan.modules import model

    model.flash_attention = attention
    return model.WanModel


def _pipeline(checkpoint, weights=None):
    _model(checkpoint)
    from wan.configs import WAN_CONFIGS
    from wan.text2video import WanT2V

    cfg = WAN_CONFIGS["t2v-A14B"]
    pipe = WanT2V(cfg, str(checkpoint), init_on_cpu=True, convert_model_dtype=False)
    for side in SIDES:
        expert = getattr(pipe, f"{side}_noise_model")
        if weights is None:
            for _, layer in projections(expert):
                layer.bfloat16()
        else:
            install_expert(expert, weights / side, side)
    return cfg, pipe


def _settings(cfg, seed):
    return dict(size=(832, 480), frame_num=81, sampling_steps=50, sample_solver="unipc",
                shift=cfg.sample_shift, guide_scale=cfg.sample_guide_scale,
                offload_model=True, seed=seed)


@torch.no_grad()
def capture(checkpoint, prompts, output, config):
    lines = [line.strip() for line in prompts.read_text().splitlines() if line.strip()]
    if not lines:
        raise ValueError("Supply at least one calibration prompt")
    cfg, pipe = _pipeline(checkpoint)
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=cfg.num_train_timesteps, shift=1, use_dynamic_shifting=False
    )
    scheduler.set_timesteps(50, device=pipe.device, shift=cfg.sample_shift)
    steps = scheduler.timesteps.cpu().tolist()
    boundary = cfg.num_train_timesteps * cfg.boundary
    groups = {"high": [s for s in steps if s >= boundary], "low": [s for s in steps if s < boundary]}
    output.mkdir(parents=True, exist_ok=False)
    for i, prompt in enumerate(lines):
        with ExitStack() as stack:
            for side, subset in groups.items():
                index = round(i * (len(subset) - 1) / max(1, len(lines) - 1))
                expert = getattr(pipe, f"{side}_noise_model")
                path = output / f"{side}-{i:03d}.safetensors"
                stack.enter_context(collect(expert, path, config.rows_per_call, subset[index]))
            pipe.generate(prompt, **_settings(cfg, config.seed))
    write_json(output / "capture.json", dict(cases=len(lines), seed=config.seed,
                                             rows_per_call=config.rows_per_call))


def export(args, config):
    receipt = json.loads((args.inputs / "capture.json").read_text())
    if (receipt["rows_per_call"], receipt["seed"]) != (config.rows_per_call, config.seed):
        raise ValueError("Capture and export configurations disagree")
    files = [args.inputs / f"{args.side}-{i:03d}.safetensors" for i in range(receipt["cases"])]
    model = _model(args.checkpoint)
    expert = model.from_pretrained(
        str(args.checkpoint), subfolder=f"{args.side}_noise_model", local_files_only=True
    ).eval()
    for _, layer in projections(expert):
        layer.bfloat16()
    if len(expert.blocks) != 40:
        raise ValueError("Expected 40 blocks per A14B expert")
    parent = args.parent / args.side if args.command == "reconstruct" else None
    export_expert(expert.cuda(), args.side, files, args.output / args.side, config, parent)


@torch.no_grad()
def generate(checkpoint, weights, prompt, seed, output):
    if output.suffix != ".safetensors" or output.exists():
        raise ValueError("Provide a new .safetensors video output path")
    if seed < 0:
        raise ValueError("A fixed nonnegative seed is required")
    cfg, pipe = _pipeline(checkpoint, weights)
    settings = _settings(cfg, seed)
    latent = []

    def record(_, args):
        if not latent:
            x = args[0][0].detach().contiguous().cpu().view(torch.uint8)
            latent.append(hashlib.sha256(x.numpy().tobytes()).hexdigest())

    with ExitStack() as stack:
        for side in SIDES:
            expert = getattr(pipe, f"{side}_noise_model")
            stack.enter_context(expert.register_forward_pre_hook(record))
        video = pipe.generate(prompt, **settings)
    if video.shape != (3, 81, 480, 832) or not torch.isfinite(video).all() or not latent:
        raise ValueError("Invalid generated video or missing initial latent")
    output.parent.mkdir(exist_ok=True, parents=True)
    save(output, {"video": video}, dict(
        arm="w4a4" if weights else "bf16", prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        settings=json.dumps(settings, sort_keys=True), latent_sha256=latent[0],
    ))


def evaluate(reference, candidate):
    def read(path, arm):
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("arm") != arm:
                raise ValueError(f"Expected a {arm} video")
            return f.get_tensor("video"), meta

    ref, left = read(reference, "bf16")
    test, right = read(candidate, "w4a4")
    for key in ("settings", "prompt_sha256", "latent_sha256"):
        if not left.get(key) or left[key] != right.get(key):
            raise ValueError(f"Video pair mismatch: {key}")
    if ref.shape != test.shape or ref.ndim != 4 or ref.shape[0] != 3 or not ref.numel():
        raise ValueError("Expected matching RGB tensors in C,T,H,W order")
    diff = ref.float() - test.float()
    if not torch.isfinite(diff).all():
        raise ValueError("Non-finite video difference")
    return dict(frames=ref.shape[1], rmse=diff.square().mean().sqrt().item(),
                max_abs=diff.abs().max().item())
