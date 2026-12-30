# Wan2.2 W4A4 calibration and generation

`duquant_video` calibrates, packs, and runs W4A4 linear projections for [Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) (`capture`, `calibrate`, `reconstruct`, `generate`, `evaluate`) and provides offline checks (`smoke`). `Int4Linear` packs two signed INT4 weights per byte and stores quantized activations in INT8 for `torch._int_mm` with INT32 accumulation. For MiniMax H3 sharded blocks, see [h3.md](h3.md). For the RTX A6000 benchmark, see [report.md](report.md).

## Install

On Linux x86-64, create a Python 3.11 virtual environment from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

For CUDA 12.8, install `torch==2.8.0` from `https://download.pytorch.org/whl/cu128` instead, which also installs `triton==3.4.0` on Linux x86-64. Neither install requires `nvcc`. Full Wan2.2 generation requires a GPU with BF16 and PyTorch Flash SDPA support.

## Offline verification

Run the synthetic two-expert Wan2.2 check and unit tests on CPU:

```bash
export RUN="$(mktemp -d)"
CUDA_VISIBLE_DEVICES='' python -B -m duquant_video smoke   --config examples/wan22/smoke.json --device cpu --output "$RUN/smoke"
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -v
```

Each expert (`high` and `low`) quantizes ten projections and returns shape `[1, 17, 128]`. Reload an exported expert into a model with `install_expert`:

```bash
CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os
from pathlib import Path
import torch
from duquant_video import install_expert
from duquant_video.smoke import TinyExpert

torch.set_num_threads(1)
model = TinyExpert().bfloat16().eval()
install_expert(model, Path(os.environ["RUN"]) / "smoke/reconstructed/high", "high")
with torch.no_grad():
    y = model(torch.ones(1, 17, 128).bfloat16(), torch.ones(1, 11, 128).bfloat16())
assert y.shape == (1, 17, 128) and torch.isfinite(y).all()
print(y.shape, y.dtype)
PY
```

In PyTorch 2.8, CUDA `torch._int_mm` requires `M > 16` and positive `K` and `N` divisible by 8. `Int4Linear` processes up to 2,048 rows per chunk, pads the final chunk to a multiple of 32 rows, and slices the output back to the original row count before rescaling.

## Prepare Wan2.2-T2V-A14B

Install [Wan2.2](https://github.com/Wan-Video/Wan2.2) and download the native [Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) checkpoint (`high_noise_model/`, `low_noise_model/`, text encoder, tokenizer, VAE, and configs). Diffusers checkpoints use a different directory layout. Set `WAN_SOURCE`, `CKPT`, and `GPU` consistently across capture, calibration, and generation:

```bash
set -eu
: "${WAN_SOURCE:?Set WAN_SOURCE to the Wan2.2 source root}"
: "${CKPT:?Set CKPT to the local Wan2.2-T2V-A14B root}"
: "${GPU:?Set GPU to the CUDA device index}"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$WAN_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export RUN="$(mktemp -d)"
CFG=examples/wan22/a14b.json
test -d "$CKPT/high_noise_model" && test -d "$CKPT/low_noise_model"
python -c 'import torch; from wan.text2video import WanT2V; from wan.modules.model import WanModel; assert torch.cuda.is_bf16_supported()'
printf '%s
' 'A sailboat crosses a still lake.' 'A train passes a field of sunflowers.' > "$RUN/calibration.txt"
```

Put one calibration prompt per line in `calibration.txt` and keep evaluation prompts disjoint.

## Capture and calibrate

```bash
python -B -m duquant_video capture --checkpoint "$CKPT" --config "$CFG"   --prompts "$RUN/calibration.txt" --output "$RUN/inputs"
for side in high low; do
  python -B -m duquant_video calibrate --checkpoint "$CKPT" --config "$CFG"     --inputs "$RUN/inputs" --output "$RUN/calibrated" --side "$side"
done
```

For each prompt, `capture` samples one scheduled timestep per expert, records both classifier-free guidance (CFG) branches, and saves per-channel maxima plus evenly spaced activation rows across all 40 blocks (`q`, `k`, `v`, and `o` in self- and cross-attention, plus `ffn.0` and `ffn.2`).

[`examples/wan22/a14b.json`](../examples/wan22/a14b.json) sets `seed: 2`, `rows_per_call: 32`, `rotation_steps: 256`, `weight_clip: 0.8`, and `activation_clip: 0.9` ([`smoke.json`](../examples/wan22/smoke.json) uses 8 rows and 8 steps). `calibrate` searches 11 smoothing exponents in `[0, 1]` under a W8A4 proxy, fits greedy Givens steps on the largest activation channel within 128-channel blocks around a zigzag permutation, and packs one expert at a time.

## Reconstruct and export format

```bash
for side in high low; do
  python -B -m duquant_video reconstruct --checkpoint "$CKPT" --config "$CFG"     --inputs "$RUN/inputs" --parent "$RUN/calibrated"     --output "$RUN/reconstructed" --side "$side"
done
```

`reconstruct` tests all nine `(weight_clip, activation_clip)` pairs in `{0.8, 0.9, 1.0}` per projection on captured rows while holding smoothing scales, rotations, and permutations fixed, and retains the calibrated layer if none reduces MSE (see [report.md](report.md#quantization-setup) for the 15-epoch block reconstruction used in the VBench tables).

Each stage writes `<output>/<side>/manifest.json` after every layer passes an exact save-and-reload check. Each `blocks.<index>.<suffix>.safetensors` file stores packed UINT8 weights (even channel in the low nibble), FP32 weight scales and clip ratios, BF16 smoothing scales and rotations, an INT64 permutation, and an optional BF16 bias. Input width must be divisible by 128 and output width by 8. `install_expert` verifies the `duquant-wan-w4a4-v1` schema, expert side, shapes, and SHA-256 digests before replacing the 400 projections of that expert on top of the base checkpoint.

## Convert one sharded projection

For custom row- or column-sharded `torch.nn.Linear` layers, call `convert_shards(layer, rows, maxima, config, parallel, parts)` with BF16 calibration rows and per-input-channel absolute maxima. Set `parallel` to `"column"` (output split, concatenated in rank order) or `"row"` (input split, summed in FP32 before the BF16 cast and shared bias). Every shard requires equal splits with input width divisible by 128 and output width divisible by 8. Split before calibration so each rank fits its own rotation and scales.

Reload shards for `TP=1` execution via `ShardedInt4Linear(parallel, states, result.bias)`, where `states` maps zero-based rank indices to `shard.state_dict()` from `result.shards` (see [`tests/test_shards.py`](../tests/test_shards.py)).

## Generate and compare

```bash
PROMPT='A paper kite moves above green hills.'
python -B -m duquant_video generate --checkpoint "$CKPT" --prompt "$PROMPT"   --seed 42 --output "$RUN/bf16.safetensors"
python -B -m duquant_video generate --checkpoint "$CKPT" --prompt "$PROMPT"   --seed 42 --weights "$RUN/reconstructed" --output "$RUN/w4a4.safetensors"
python -B -m duquant_video evaluate "$RUN/bf16.safetensors" "$RUN/w4a4.safetensors"
```

Omit `--weights` for BF16 or pass `$RUN/calibrated` to skip `reconstruct`. `generate` runs batch size 1 with Flash SDPA, CPU offload, 50 UniPC steps, 832 × 480 resolution, and 81 frames, and writes the raw `video` tensor in `[C, T, H, W]` order. `evaluate` checks matching run settings, prompt hashes, and initial latent hashes, then prints pixel RMSE and maximum absolute difference.

## Troubleshooting

- If the packed-kernel test skips on CPU, install Triton and run `TRITON_INTERPRET=1 python -B -m unittest discover -s tests -v`.
- If `torch._int_mm` or Flash SDPA fails, verify PyTorch CUDA support and BF16 device capability.
- If `capture.json` or `manifest.json` is missing, an earlier run exited early. Rerun with a new `--output` directory.
- If `capture` raises a CFG pair error, the adapter did not observe two forward calls at the scheduled timestep. Check the `Wan2.2` source revision and sampler settings.

## License

Code in this repository is released under the [MIT License](../LICENSE). External models and dependencies, including [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [Wan2.2](https://github.com/Wan-Video/Wan2.2), remain under their respective licenses.
