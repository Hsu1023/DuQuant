# DuQuant: Distributing Outliers via Dual Transformation for Video Generation

<h5 align="center">

[![arXiv](https://img.shields.io/badge/DuQuant-2406.01721-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2406.01721)
[![Website](https://img.shields.io/badge/🎤%20Project-Website-blue)](https://duquant.github.io)
[![License](https://img.shields.io/badge/⚖️%20Code%20License-MIT-yellow)](https://github.com/Hsu1023/DuQuant/blob/main/LICENSE)
 <br>

</h5>

[DuQuant++: Fine-grained Rotation Enhances Microscaling FP4 Quantization](https://arxiv.org/abs/2604.17789) is a new version of DuQuant that uses MXFP4 quantization format.

We extend "[DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs **(NeurIPS 2024, Oral)**](https://arxiv.org/abs/2406.01721)" to W4A4 video generation on [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B).

🔍 For more details, please refer to the project page: [https://duquant.github.io/](https://duquant.github.io/).

Branches: [`video-quantization`](https://github.com/Hsu1023/DuQuant/tree/video-quantization) (MiniMax H3 and Wan2.2) · [`main`](https://github.com/Hsu1023/DuQuant/tree/main) (LLMs) · [`legacy`](https://github.com/Hsu1023/DuQuant/tree/legacy) (pre-refactor LLMs)


## 📰 News
* [2026/12/30] 🎬 We release DuQuant W4A4 quantization for MiniMax H3 and Wan2.2-T2V-A14B along with the [technical report](reports/DuQuant-Video.pdf)!
* [2026/11/25] ⚡ Real INT4 W4A4KV4 CUDA inference backends for LLMs on Ampere, Ada, and Hopper are available on [`main`](https://github.com/Hsu1023/DuQuant/tree/main).
* [2026/04/21] 🚀 We release [DuQuant++](https://github.com/Hsu1023/DuQuant-v2) for MXFP4 quantization!
* [2024/09/26] 🌟 Our DuQuant paper has been accepted for an Oral presentation at NeurIPS 2024 (only top 1% out of 15,671 submissions)!


## 👀 Introduction
![duquant](imgs/duquant.png)

- DuQuant smooths input channels and applies two 128-channel orthogonal rotations separated by a zigzag permutation. Weights are quantized per output channel and activations are quantized dynamically per token in signed INT4.
- Optional block reconstruction keeps the rotations and permutation fixed and trains channel scales and clipping thresholds for 15 epochs per block against BF16 block outputs.
- Sharded and expert linear adapters pack INT4 weights for `TP=1` inference without tensor parallelism on MiniMax H3 and Wan2.2-T2V-A14B.

The benchmark tables below report the full SM86 evaluation pipeline with `[-7, 7]` dynamic INT4 activations, `[-8, 7]` per-channel INT4 weights, 15-epoch AdamW block reconstruction, a fused H3 MLP gate, and SageAttention2 (`INT8` `QK^T` and `FP16` `PV`). The `duquant_video` package on this branch provides standalone `[-8, 7]` W4A4 reference adapters (`torch._int_mm` and Triton), 4-projection H3 block sharding, and a training-free 9-pair projection clipping search (`duquant_video reconstruct`).


## MiniMax H3 W4A4 evaluation

We evaluate the MiniMax H3 FL2VA checkpoint in text-to-video-and-audio (T2VA) mode without frame conditioning on NVIDIA RTX A6000 (48 GiB) GPUs at `TP=1` (sharded data-parallel across prompts). We repack the four tensor-parallel shards for `TP=1` execution without tensor parallelism, quantize 610 linear layers (260 in the DiT and 350 in the Qwen3-VL text encoder) with block reconstruction, and fuse the DiT MLP gate. Each of the 251 prompts generates one 4 s, 16:9 video (768-pixel short side, seed 42) on a 20-step schedule with 19 logged denoising steps.

| Method | Denoising ↓ | End-to-end time ↓ | Speedup ↑ | DiT weights ↓ | Peak GPU memory ↓ |
|---|---:|---:|---:|---:|---:|
| BF16 + Flash | 422.35 s | 480.94 s | 1.000× | 61.73 GiB | 15.13 GiB |
| DuQuant W4A4 + Sage2 | 315.47 s | 346.67 s | **1.387×** | 15.70 GiB (**3.93×**) | 39.38 GiB |

Flash and Sage2 denote FlashAttention and SageAttention2. Latency and peak allocated GPU memory are medians per video across both benchmarks below. Because the 61.73 GiB BF16 DiT exceeds the 48 GiB card limit, BF16 uses layerwise CPU offload. Compressing the DiT to 15.70 GiB keeps the 260 quantized DiT layers on the GPU during denoising (while the quantized text encoder is offloaded after prompt encoding) and lowers median step latency from 23.80 s to 16.81 s.

| VBench dimension | Videos | BF16 + Flash ↑ | DuQuant W4A4 + Sage2 ↑ | Change |
|---|---:|---:|---:|---:|
| Subject consistency | 72 | 93.48 | 92.81 | −0.67 |
| Background consistency | 86 | 92.73 | 92.13 | −0.60 |
| Motion smoothness | 72 | 98.97 | 98.75 | −0.22 |
| Dynamic degree | 72 | 97.22 | 97.22 | 0.00 |
| Aesthetic quality | 93 | 61.79 | 58.59 | −3.20 |
| Imaging quality | 93 | 64.71 | 58.67 | −6.04 |
| Overall consistency | 93 | 25.85 | 24.47 | −1.38 |
| Scene | 86 | 10.10 | 5.81 | −4.29 |
| **Unweighted mean** | — | **68.11** | **66.06** | **−2.05** |

MiniMax H3 weights use the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/LICENSE).

[VBench scores](docs/h3-results.json) · [H3 guide](docs/h3.md) · [Technical report](reports/DuQuant-Video.pdf)


## Wan2.2-T2V-A14B W4A4 evaluation

We calibrate the high- and low-noise 14B experts on 8 held-out prompts and quantize 10 linear projections in each of the 40 blocks per expert (800 linear layers in total). All five runs use model CPU offload on NVIDIA RTX A6000 (48 GiB) GPUs at `TP=1` across the same 165 evaluation prompts and initial noise (seed 42). Each prompt generates 81 frames at 832 × 480 and 16 fps over 50 UniPC steps with shift 12 and guidance scales of 3 (low-noise) and 4 (high-noise).

| Method | Recon. | Active expert weights ↓ | Denoising (s) ↓ | End-to-end (s) ↓ | Speedup ↑ | Peak GPU memory ↓ | S.C. ↑ | A.Q. ↑ | I.Q. ↑ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 + Flash | — | 26.62 GiB | 2027.19 | 2066.26 | 1.000× | 42.33 GiB | 93.96 | 66.17 | 68.59 |
| DuQuant W4A4 + Flash | No | 7.48 GiB | 1979.91 | 2005.36 | 1.030× | 22.75 GiB | 93.78 | 63.89 | 68.58 |
| DuQuant W4A4 + Sage2 | No | 7.48 GiB | 1790.14 | 1816.26 | **1.138×** | 22.75 GiB | 93.69 | 63.79 | 68.39 |
| DuQuant W4A4 + Flash | Yes | 7.48 GiB | 1976.29 | 2003.32 | 1.031× | 22.75 GiB | **94.27** | 64.68 | 68.47 |
| DuQuant W4A4 + Sage2 | Yes | 7.48 GiB | **1789.74** | **1816.07** | **1.138×** | 22.75 GiB | 94.17 | 64.60 | **68.70** |

Active expert weights include quantization metadata, and end-to-end time covers the complete generation pipeline plus MP4 encoding. W4A4 compresses each active expert by **3.56×** and cuts peak GPU memory by **46.24%**. S.C., A.Q., and I.Q. denote VBench subject consistency, aesthetic quality, and imaging quality, with differences computed before rounding. Block reconstruction (`Recon.`) gains 0.49 S.C. and 0.78 A.Q. points under Flash, and 0.48 S.C. and 0.82 A.Q. points under Sage2.

[Detailed metrics](docs/wan-results.json) · [Wan2.2 guide](docs/video.md) · [Evaluation reference](docs/report.md) · [Technical report](reports/DuQuant-Video.pdf)


## 🔧 Installation
```bash
conda create -n duquant-video python=3.11 -y
conda activate duquant-video
pip install torch==2.8.0
pip install -r requirements.txt
```

## ⚙️ Usage
### 1. Quick verification
Run the offline H3 and Wan2.2 checks on CPU with synthetic weights and run the unit test suite:

```bash
python -m duquant_video smoke --config examples/h3/smoke.json --device cpu --output ./outputs/h3_smoke
python -m duquant_video smoke --config examples/wan22/smoke.json --device cpu --output ./outputs/wan22_smoke
python -m unittest discover -s tests -v
```

### 2. MiniMax H3 block conversion
Set `CAPTURES` to a directory containing the captured BF16 weights and activations for one H3 block (`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, and `mlp.fc2`), then pack all four tensor-parallel ranks:

```bash
python -m duquant_video.h3 --config examples/h3/dit.json --inputs "$CAPTURES" --output ./outputs/h3_block
```

Load a packed projection in Python with `ShardedInt4Linear`:

```python
import torch
from duquant_video import ShardedInt4Linear

qkv = ShardedInt4Linear.load("./outputs/h3_block/attn.qkv_proj.safetensors")
x = torch.randn(17, qkv.in_features, dtype=torch.bfloat16)
q, k, v = qkv(x).chunk(3, dim=-1)
```

See [docs/h3.md](docs/h3.md) for capture tensor shapes and CUDA packed-kernel verification.

### 3. Wan2.2 calibration and generation
Capture calibration activations from a local `Wan2.2-T2V-A14B` checkpoint, export both W4A4 noise experts, and generate a video tensor:

```bash
python -m duquant_video capture --checkpoint "$CKPT" --config examples/wan22/a14b.json --prompts calibration.txt --output ./outputs/inputs
python -m duquant_video calibrate --checkpoint "$CKPT" --config examples/wan22/a14b.json --inputs ./outputs/inputs --output ./outputs/calibrated --side high
python -m duquant_video calibrate --checkpoint "$CKPT" --config examples/wan22/a14b.json --inputs ./outputs/inputs --output ./outputs/calibrated --side low
python -m duquant_video generate --checkpoint "$CKPT" --weights ./outputs/calibrated --prompt "A sailboat crosses a still lake." --seed 42 --output ./outputs/w4a4.safetensors
```

See [docs/video.md](docs/video.md) for `WAN_SOURCE` setup, projection clipping search (`reconstruct`), and `ShardedInt4Linear` utilities.

## 📂 Contact
For immediate queries or further information, please open an issue or contact <xuhb20@mails.tsinghua.edu.cn> or <haokun.lin@cripac.ia.ac.cn>.

## 🙏 Acknowledgement
This repo is built upon the following projects:

* [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
* [Wan2.2](https://github.com/Wan-Video/Wan2.2)
* [FlashAttention](https://github.com/Dao-AILab/flash-attention)
* [SageAttention2](https://github.com/thu-ml/SageAttention)
* [VBench](https://github.com/Vchitect/VBench)
* [OmniQuant](https://github.com/OpenGVLab/OmniQuant)

We thank the authors for their code.

## 📝 Citation
We kindly request that you cite our work if you utilize the code or reference our findings in your research:
<!-- Please cite our work if you use our code or discuss our findings in your own research: -->
```
@article{lin2024duquant,
  title={DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs},
  author={Lin, Haokun and Xu, Haobo and Wu, Yichen and Cui, Jingzhi and Zhang, Yingtao and Mou, Linzhan and Song, Linqi and Sun, Zhenan and Wei, Ying},
  journal={arXiv preprint arXiv:2406.01721},
  year={2024}
}

@article{lin2026duquant++,
  title={DuQuant++: Fine-grained Rotation Enhances Microscaling FP4 Quantization},
  author={Lin, Haokun and Jia, Xinle and Xu, Haobo and Yao, Bingchen and Guo, Xianglong and Wu, Yichen and Lu, Zhichao and Wei, Ying and Zhang, Qingfu and Sun, Zhenan},
  journal={arXiv preprint arXiv:2604.17789},
  year={2026}
}
```
