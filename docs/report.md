# RTX A6000 evaluation reference

[Technical report (PDF)](../reports/DuQuant-Video.pdf) · [Headline tables](../README.md#minimax-h3-w4a4-evaluation) · [MiniMax H3 guide](h3.md) · [Wan2.2 guide](video.md)

The main `TP=1` benchmarks shard prompts across NVIDIA RTX A6000 (48 GiB) GPUs with seed 42, while the 16-prompt ablation runs at `TP=4` across four RTX A6000 GPUs. VBench scores use a 0 to 100 scale, and score differences are computed before rounding.

## Quantization setup

Both models initialize weight clipping at `0.8` and activation clipping at `0.9` with 128-channel block rotations. Block reconstruction freezes the rotations and zigzag permutation and minimizes block-output MSE against the BF16 block for 15 epochs using batch size 4 and cosine-decayed initial learning rates of `0.005` for channel scales and `0.05` for clipping thresholds.

## MiniMax H3

Headline latency, memory, and 8-dimension VBench tables for the 251-prompt `TP=1` T2VA run appear in [`README.md`](../README.md#minimax-h3-w4a4-evaluation). Keeping the 260 quantized DiT layers on the GPU during denoising (while offloading the 350-layer quantized Qwen3-VL text encoder after prompt encoding) with SageAttention2 cuts the median of the 19 logged step intervals per video from `23.80 s` to `16.81 s` (`1.416×` step speedup, `1.387×` end-to-end).

- [`h3-results.json`](h3-results.json) contains the unrounded 251-prompt `TP=1` VBench scores and 8-dimension means, where `"v5"` denotes `DuQuant W4A4 + Sage2`.
- [`h3-tp4.json`](h3-tp4.json) contains summary estimates and 10,000-replicate paired bootstrap intervals for the 16-prompt `TP=4` ablation on four RTX A6000 GPUs comparing BF16, calibrated W4A4 (`parent`), and reconstructed W4A4 (`reconstructed`).
- [`h3-paired-scores.json`](h3-paired-scores.json) contains per-prompt VBench and CLAP scores, per-arm median request and denoiser times, and peak rank-0 memory for that 16-prompt `TP=4` run.

## Wan2.2-T2V-A14B

Headline five-way VBench, latency, and memory results across the 165 evaluation prompts appear in [`README.md`](../README.md#wan22-t2v-a14b-w4a4-evaluation). VBench evaluates 72 videos for subject consistency and a shared 93-video subset for aesthetic quality and imaging quality (default longer-side resize). Dividing median denoising time by 50 UniPC steps gives `40.54 s` per step for BF16 + Flash, `39.53 s` for reconstructed W4A4 + Flash, and `35.79 s` for reconstructed W4A4 + Sage2.

- [`wan-results.json`](wan-results.json) contains the unrounded VBench scores and per-stage latency and peak-memory statistics for all five RTX A6000 runs.
