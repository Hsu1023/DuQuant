# DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs

<h5 align="center">

[![arXiv](https://img.shields.io/badge/DuQuant-2406.01721-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2406.01721)
[![Website](https://img.shields.io/badge/🎤%20Project-Website-blue)](https://duquant.github.io)
[![License](https://img.shields.io/badge/⚖️%20Code%20License-MIT-yellow)](https://github.com/Hsu1023/DuQuant/blob/main/LICENSE)
 <br>

</h5>

[DuQuant++: Fine-grained Rotation Enhances Microscaling FP4 Quantization](https://arxiv.org/abs/2604.17789) is a new version of DuQuant that uses MXFP4 quantization format.

Welcome to the official code repository for "[DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs **(NeurIPS 2024, Oral)**](https://arxiv.org/abs/2406.01721)".

🔍 For more details, please refer to the project page: [https://duquant.github.io/](https://duquant.github.io/).

Branches: [`main`](https://github.com/Hsu1023/DuQuant/tree/main) (LLMs) · [`video-quantization`](https://github.com/Hsu1023/DuQuant/tree/video-quantization) (MiniMax H3 and Wan2.2) · [`legacy`](https://github.com/Hsu1023/DuQuant/tree/legacy) (pre-refactor LLMs)


## 📰 News
* [2026/12/30] 🎬 We release DuQuant W4A4 video quantization for MiniMax H3 and Wan2.2-T2V-A14B! See [Video generation quantization](#video-generation-quantization), the [technical report](reports/DuQuant-Video.pdf), and [`video-quantization`](https://github.com/Hsu1023/DuQuant/tree/video-quantization).
* [2026/12/30] 🛠️ We refactor the LLM codebase with [nanolize](https://github.com/NVlabs/nanolize) (**33.7%** fewer lines across 38 core files)! See [Codebase refactoring](#codebase-refactoring) and [`legacy`](https://github.com/Hsu1023/DuQuant/tree/legacy).
* [2026/11/25] ⚡ We release real INT4 CUDA inference backends for DuQuant on Ampere (A100/A40), Ada (RTX 4090) and Hopper (GH200): W4A4KV4 with packed INT4 weights and KV cache, up to **2.68×** end-to-end speedup and **~70%** lower peak memory on LLaMA-2-7B! See [Ampere](#ampere-int4-inference), [Ada](#ada-int4-inference) and [Hopper](#hopper-int4-inference).
* [2026/04/21] 🚀 We Release [DuQuant++](https://github.com/Hsu1023/DuQuant-v2) for MXFP4 quantization!
* [2024/09/26] 🌟 Our DuQuant paper has been accepted for a Oral presentation at NeurIPS 2024 (only top 1% out of 15,671 submissions)! 🎉 Cheers!
* [2024/09/06] 🔥 We release the code!
* [2024/06/03] 🚀 Our paper is available on arXiv!


## 👀 Introduction
![duquant](imgs/duquant.png)

- We firstly identify **Massive Outliers** existence at the **down_proj** layer of FFN module in recent LLMs.
- DuQuant proposes to use **Rotation transformation** and **Permutation transformation** to effectively eliminate both massive and normal outliers.
- DuQuant establishs new **state-of-the-art** baselines for 4-bit weight-activation quantization across various model types and downstream tasks.


## Video generation quantization

We extend DuQuant W4A4 with 15-epoch block reconstruction to [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B). On MiniMax H3, we repack the four tensor-parallel shards for `TP=1` inference, quantize 610 linear layers (260 in the DiT and 350 in the text encoder), and fuse the DiT MLP gate. On Wan2.2, we quantize 800 linear layers across the high- and low-noise 14B experts.

| Model | Method | Weights ↓ | End-to-end time ↓ | Peak GPU memory ↓ | VBench ↑ |
|---|---|---:|---:|---:|---:|
| MiniMax H3 | BF16 + Flash | 61.73 GiB | 480.94 s | 15.13 GiB | 68.11 |
| | DuQuant W4A4 + Sage2 | 15.70 GiB (**3.93×**) | 346.67 s (**1.39×**) | 39.38 GiB | 66.06 |
| Wan2.2-T2V-A14B | BF16 + Flash | 26.62 GiB | 2066.26 s | 42.33 GiB | 93.96 / 66.17 / 68.59 |
| | DuQuant W4A4 + Flash | 7.48 GiB (**3.56×**) | 2003.32 s | 22.75 GiB (**−46.2%**) | 94.27 / 64.68 / 68.47 |
| | DuQuant W4A4 + Sage2 | 7.48 GiB (**3.56×**) | 1816.07 s (**1.14×**) | 22.75 GiB (**−46.2%**) | 94.17 / 64.60 / 68.70 |

Measured on NVIDIA RTX A6000 (48 GiB) GPUs at `TP=1` with FlashAttention (Flash) or SageAttention2 (Sage2). Latency and peak allocated memory are medians per video. On H3, BF16 uses layerwise CPU offload while the 260 quantized DiT layers stay on the GPU during denoising, and all Wan2.2 runs use model CPU offload with Weights counting one active expert. H3 reports the unweighted mean of eight VBench dimensions across 72 to 93 video subsets from 251 prompts, and Wan2.2 reports subject consistency (72 videos) plus aesthetic and imaging quality (93 videos) from 165 prompts. MiniMax H3 weights use the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/LICENSE).

[Technical report](reports/DuQuant-Video.pdf) · [Video quantization branch](https://github.com/Hsu1023/DuQuant/tree/video-quantization).


## Ada INT4 inference

We implement an Ada (SM89) CUDA backend for DuQuant, including calibrated dual rotations and permutations, packed INT4 GEMM/GEMV, fused activation quantization/dequantization, and full-model inference. The transforms are loaded from calibrated checkpoints. Packed asymmetric KV4 stores two values per byte and reads the compressed cache directly during decoding.

| LLaMA-2-7B | End-to-end time ↓ | Speedup ↑ | Model storage ↓ | Peak allocated GPU memory ↓ | Peak memory reduction ↑ |
|---|---:|---:|---:|---:|---:|
| FP16 | 552.13 ms | 1.00× | 12.55 GiB | 13.23 GiB | — |
| DuQuant RTN W4A4KV4 | 207.62 ms | **2.66×** | 3.54 GiB | 3.90 GiB | **70.5%** |

Measured on one NVIDIA GeForce RTX 4090 (Ada), batch size 1, 1024-token prompt and 32 generated tokens, including all 32 decoder layers and the LM head. Values are medians of 10 repetitions with CUDA Graphs for both FP16 and INT4. Model loading, compilation and graph capture are excluded; output transfer is included. Peak memory includes capture/warmup allocation, including the graph pool. This measures the new RTN checkpoint used below. Model tensor storage is reduced by **71.8%**.

[Measurements and memory accounting](benchmarks/llama_reconstruct/performance/summary.json) · [Generation benchmark](benchmarks/bench_llama_reconstruct.py). The standalone backend is separate from the original `main.py` workflow.

## Hopper INT4 inference

We add a Hopper (SM90) backend behind the same interface and checkpoint format, selected automatically. Hopper has no INT4 Tensor Cores, so packed INT4 weights are widened to INT8 in registers for an INT8 `wgmma` GEMM with a fused dequantization epilogue. Decoding runs each linear (rotations, permutation, A4 quantization and INT4 GEMV) as a single kernel.

| LLaMA-2-7B | End-to-end time ↓ | Speedup ↑ | Model storage ↓ | Peak allocated GPU memory ↓ | Peak memory reduction ↑ |
|---|---:|---:|---:|---:|---:|
| FP16 | 180.25 ms | 1.00× | 12.55 GiB | 13.28 GiB | — |
| DuQuant RTN W4A4KV4 | 140.73 ms | **1.28×** | 3.55 GiB | 3.98 GiB | **70.1%** |

Measured on one NVIDIA GH200 120GB with the same protocol as the Ada table above.

[Measurements and memory accounting](benchmarks/hopper/performance/summary.json) · [Hopper backend details](duquant_cuda/HOPPER.md).

## Ampere INT4 inference

We add an Ampere backend (A100 sm_80, A40 sm_86) behind the same interface and checkpoint format, selected automatically. Ampere has INT4 Tensor Cores, so prefill uses the packed INT4 GEMM, with tile tables tuned separately for A100 and A40. Decoding runs each linear as a single kernel (rotations, permutation, A4 quantization and INT4 GEMV). Its shared-memory layout adapts to the GPU, so it also fits the A40 (84 SMs, 99 KB shared memory per block).

| LLaMA-2-7B | GPU | End-to-end time ↓ | Speedup ↑ | Model storage ↓ | Peak allocated GPU memory ↓ | Peak memory reduction ↑ |
|---|---|---:|---:|---:|---:|---:|
| FP16 | A100 | 424.68 ms | 1.00× | 12.55 GiB | 13.24 GiB | — |
| DuQuant RTN W4A4KV4 | A100 | 230.50 ms | **1.84×** | 3.55 GiB | 3.95 GiB | **70.2%** |
| FP16 | A40 | 933.05 ms | 1.00× | 12.55 GiB | 13.24 GiB | — |
| DuQuant RTN W4A4KV4 | A40 | 347.72 ms | **2.68×** | 3.55 GiB | 3.95 GiB | **70.2%** |

Measured on one NVIDIA A100-SXM4-40GB and one NVIDIA A40 with the same protocol as the Ada table above, using the same checkpoint as the Hopper table. Generated tokens match FP16 on both GPUs. WikiText-2 PPL is 5.824 (RTN) and 5.797 (GPTQ) on both GPUs, and the integer-reference check is exact.

[Measurements and memory accounting](benchmarks/ampere) · [Ampere backend details](duquant_cuda/AMPERE.md).

## W4A4KV4 evaluation

We align the quantization configuration with the comparison methods: symmetric per-channel W4, asymmetric per-token A4, Q16, and asymmetric KV4 with group size 128. We add layerwise reconstruction to learn foldable channel scales and W/A/K/V clipping while keeping DuQuant rotations and permutations fixed. The channel scales fold into existing weights. Both RTN and GPTQ exports use the learned clipping. Reconstruction uses 128 × 2048 WikiText-2 training tokens and 15 epochs per layer; evaluation data are not used for parameter selection.

All quantized rows below use real INT4 kernels and the same evaluation protocol. Only the new DuQuant checkpoints are shown. **PPL** is WikiText-2 test perplexity at sequence length 2048; all QA tasks are full zero-shot evaluations. **Avg.** is the unweighted mean of the seven QA columns.

| Model | Method | PPL ↓ | PIQA ↑ | ARC-E ↑ | ARC-C ↑ | BoolQ ↑ | HellaSwag ↑ | WinoGrande ↑ | LAMBADA ↑ | Avg. ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLaMA-2-7B | FP16 | 5.472 | 78.40 | 69.32 | 40.61 | 71.10 | 72.95 | 67.09 | 73.92 | 67.63 |
|  | QuaRot | 6.430 | 74.97 | 67.42 | 38.74 | 68.44 | 68.35 | 63.61 | 70.83 | 64.62 |
|  | SpinQuant | 6.666 | 74.48 | 65.57 | 37.80 | 69.57 | 66.95 | 62.35 | 69.92 | 63.81 |
|  | FlatQuant | 5.774 | 77.37 | 69.02 | 38.31 | 68.90 | 70.78 | 65.90 | 72.91 | 66.17 |
|  | **DuQuant (RTN)** | 5.818 | 77.26 | 68.64 | 38.99 | 71.53 | 70.80 | 66.22 | 71.61 | 66.44 |
|  | **DuQuant (GPTQ)** | 5.791 | 76.71 | 67.97 | 38.74 | 71.10 | 70.70 | 66.30 | 71.96 | 66.21 |
| Qwen3-1.7B-Base | FP16 | 9.388 | 75.90 | 73.78 | 45.05 | 79.08 | 66.52 | 64.17 | 63.77 | 66.90 |
|  | QuaRot | 15.200 | 68.61 | 64.39 | 37.80 | 65.96 | 55.86 | 53.83 | 48.11 | 56.36 |
|  | SpinQuant | 14.180 | 68.61 | 67.63 | 38.99 | 66.88 | 55.40 | 56.35 | 48.55 | 57.49 |
|  | FlatQuant | 11.547 | 71.55 | 69.32 | 40.61 | 70.34 | 63.05 | 60.06 | 57.31 | 61.75 |
|  | **DuQuant (RTN)** | 10.700 | 72.36 | 71.89 | 43.00 | 75.11 | 62.09 | 62.27 | 57.66 | 63.48 |
|  | **DuQuant (GPTQ)** | 10.820 | 72.14 | 70.71 | 42.15 | 71.80 | 61.71 | 60.93 | 59.09 | 62.65 |

Accuracy values are percentages. ARC-C and HellaSwag use normalized accuracy; other tasks use accuracy. See the [shared evaluation protocol](benchmarks/qa_compare/README.md).

Quantization formats and scoring are matched; transform-learning procedures and budgets are method-specific. LLaMA-2 uses released SpinQuant/FlatQuant transforms, while Qwen3 uses local adaptations. FlatQuant uses its learned transforms with our common clipping-search/GPTQ pipeline, rather than its native quantizer defaults.

Both new DuQuant exports on both models match the independent integer reference exactly on 32 full-model likelihood requests. This checks the prefill path; [cached-decode rounding diagnostics](duquant_cuda/CALIBRATED.md#kv-modes) are reported separately. Full results and paired-bootstrap intervals: [experiment report](benchmarks/duquant_reconstruction_comparison.md). Reproduction: [CUDA backend](duquant_cuda/README.md), [LLaMA-2](benchmarks/llama_reconstruct/README.md), [Qwen3](benchmarks/qwen3_compare/duquant_reconstruct/README.md).

## Codebase refactoring

We refactor the Python LLM modules with [nanolize](https://github.com/NVlabs/nanolize). We retain all 58 original `main.py` CLI options (adding `--seqlen`, `--calib-text`, and `--eval-text`), all 272 original public callable names, and byte-identical copies of the 6 CUDA `.cu` and `.cuh` files and 2 standalone Triton kernel modules (`kv4.py` and `lwc_quant.py`).

| Core files | Tokens ↓ | Lines of code ↓ |
|---|---:|---:|
| 30 Python files | 62,336 → 43,562 (**−30.1%**) | 6,863 → 4,042 (**−41.1%**) |
| 8 preserved kernel files (6 CUDA, 2 Triton) | 23,410 (unchanged) | 1,510 (unchanged) |
| **38 files in total** | 85,746 → 66,972 (**−21.9%**) | 8,373 → 5,552 (**−33.7%**) |

Learnable Equivalent Transformation (LET) now refreshes its reciprocal scale after the final optimizer step and on `--resume`, and applies initialized or resumed scales under `--let --epochs 0`. For exact pre-refactor reproduction, use [`legacy`](https://github.com/Hsu1023/DuQuant/tree/legacy) (`ed1dd69`).

## 🔧 Installation
```bash
conda create -n duquant python=3.10 -y
conda activate duquant
git clone https://github.com/Hsu1023/DuQuant.git
pip install --upgrade pip 
pip install -r requirements.txt
```

For a pinned Python 3.11 LLM evaluation environment (`torch==2.6.0`), see [`requirements-llm.txt`](requirements-llm.txt). Packed decoding in `duquant_cuda` requires a separate environment with `triton>=3.3.0`, such as `torch>=2.8.0`.

## ⚙️ Usage
### 1. Preprocessing
```bash
python get_rot.py # need to be run only once for all models
python generate_act_scale_shift.py --model PATH_OF_MODEL # need to be run only once for each model (path can be hugging-face hub path or relative path)
```

### 2. Quantization
The bash script for `DuQuant` can be found in `run.sh`. You can choose the model to be quantized by providing model path after `--model` order. To evaluate `DuQuant + lwc` method, you can run `run_lwc.sh` script. In addition, you can add `--save_dir` to save the quantized models, and use `--resume` to reload the saved models. 


#### Explanation of arguments:
- `--model`: the local model path or huggingface format.
- `--wbits`: weight quantization bits.
- `--abits`: activation quantization bits.
- `--block_size`: the block size of rotation matrices.
- `--max_rotation_step`: the max greedy search steps of rotation transformation.
- `--permutation_times`: the time of permutation transformation.
- `--swc`: the ratio of weight clipping (enable without LWC operation).
- `--lac`: the ratio of activation clipping.
- `--lwc`: activate the Learnable Weight Clipping (LWC).
- `--epochs`: the training epochs of LWC.
- `--resume`: loading pre-trained DuQuant parameters.
- `--multigpu`: to inference larger network on multiple GPUs.
- `--save_dir`: saving the quantization model for further exploration.
- `--eval_ppl`: evaluating the perplexity of quantized models.
- `--tasks`: evaluating on the zero-shot tasks.
- `--eval_mmlu`: evaluating on the MMLU benchmarks.
- `--mmlu_data_dir`: data path of the MMLU benchmarks.
- `--eval_mtbench`: evaluating on the MT-Bench.
- `--calib-text`: local UTF-8 text file for calibration.
- `--eval-text`: local UTF-8 text file for perplexity evaluation with `--eval_ppl`.
- `--seqlen`: sequence length for calibration and perplexity evaluation (default 2048).


### 3. Model Zoo

Currently, we support LLaMA series (LLaMA 1, 2 and 3), Vicuna series, and Mistral models. 

| Models      | 7B/8B | 13B  | 30B  | 65B/70B |
| ----------- | ----- | ---- | ---- | ------- |
| LLaMA1      | ✅     | ✅    | ✅    | ✅       |
| LLaMA2      | ✅     | ✅    | ---  | ✅       |
| LLaMA3      | ✅     | ---  | ---  | ✅       |
| Vicuna-v1.5 | ✅     | ✅    | ---  | ---     |
| Mistral     | ✅     | ---  | ---  | ---     |

## 📜 Result

- DuQuant achieves SoTA performance in PPL evaluation under W4A4 quantization.
![ppl](imgs/ppl.png)

- DuQuant showcases robustness towards LLaMA3-8B quantization.
![llama3](imgs/llama3.png)


## 📂 Contact
For immediate queries or further information, please open an issue or contact <xuhb20@mails.tsinghua.edu.cn> or <haokun.lin@cripac.ia.ac.cn>.

## 🙏 Acknowledgement
This repo is built upon the following projects:

* [OmniQuant](https://github.com/OpenGVLab/OmniQuant)
* [IntactKV](https://github.com/ruikangliu/IntactKV)
* [EAGLE](https://github.com/SafeAILab/EAGLE)
* [FastChat](https://github.com/lm-sys/FastChat)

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
