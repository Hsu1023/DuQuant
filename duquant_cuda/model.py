import gc
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .backend import MODES, PROJS, DuQuantLinearCUDA, _reg_bufs, _req
from .decoder import LlamaDecoderBlock, load_layer_weights, load_safetensors, random_rotations, rms_triton


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LlamaInferenceModel(torch.nn.Module):
    def __init__(self, blocks, embedding, final_norm, lm_head, eps):
        super().__init__()
        self.blocks = torch.nn.ModuleList(blocks)
        _reg_bufs(self, embedding=embedding, final_norm=final_norm, lm_head=lm_head)
        self.h, self.eps = embedding.shape[1], eps
        chain = [
            lin for block in self.blocks for name in PROJS
            if isinstance((lin := getattr(block, name, None)), DuQuantLinearCUDA)
        ]
        for cur, nxt in zip(chain, chain[1:]):
            object.__setattr__(cur, "prefetch_next", nxt)

    def caches(self, batch, capacity):
        return [block.cache(batch, capacity) for block in self.blocks]

    def forward(self, token_ids, caches, position=0, last_token_only=True):
        _req(len(caches) == len(self.blocks), "One KV cache per layer is required")
        x = F.embedding(token_ids, self.embedding)
        for block, cache in zip(self.blocks, caches):
            x = block(x, cache, position)
        if last_token_only:
            x = x[:, -1:].contiguous()
        normalized, _ = rms_triton(x, self.final_norm, self.eps)
        return F.linear(normalized[:, 0] if last_token_only else normalized, self.lm_head)

    @classmethod
    @torch.inference_mode()
    def from_pretrained(cls, path, mode="cuda", seed=42, calibration=None, kv_bits=None):
        _req(mode in MODES, "Unsupported inference/reference mode")
        path = Path(path)
        cfg, cal_info = json.loads((path / "config.json").read_text()), None
        n_layers = cfg["num_hidden_layers"]
        if calibration is not None:
            from .calibration import apply_smoothing

            calibration = Path(calibration)
            raw = (calibration / "manifest.json").read_bytes()
            cal_info = json.loads(raw)
            _req(mode != "fp16", "Use the original FP16 checkpoint as baseline")
            _req(
                cal_info["status"] == "complete"
                and cal_info["format_version"] == 1
                and len(cal_info["layers"]) == n_layers
                and cal_info["config_sha256"] == _sha256(path / "config.json")
                and Path(cal_info["model"]).resolve() == path.resolve(),
                "Calibration is incomplete or belongs to a different model",
            )
            cal_info["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        for cond, msg in (
            (cfg.get("model_type") in ("llama", "mistral"), "Only LLaMA and Mistral decoder layouts are supported"),
            (cfg["hidden_size"] // cfg["num_attention_heads"] == 128, "Only head_dim=128 is supported"),
            (not (cfg.get("rope_scaling") or cfg.get("sliding_window")), "Scaled RoPE and sliding-window attention are not supported"),
            (not (cfg.get("attention_bias", False) or cfg.get("mlp_bias", False)), "Biased projections are not supported"),
        ):
            _req(cond, msg)
        torch.manual_seed(seed)
        blocks = []
        for idx in range(n_layers):
            weights, _ = load_layer_weights(path, idx)
            weight_clips = quantization = None
            if cal_info is not None:
                entry = cal_info["layers"][idx]
                fn = calibration / entry["file"]
                _req(entry["index"] == idx and _sha256(fn) == entry["sha256"], "Calibration layer integrity check failed")
                state = torch.load(fn, map_location="cuda", weights_only=True)
                apply_smoothing(weights, state["scales"])
                rotations = state["rotations"]
                weight_clips = state["weight_clips"] if cal_info.get("lwc_epochs", 0) > 0 else None
                quantization = state["quantization"] if cal_info.get("ptq") else None
                del state
            else:
                rotations = {} if mode == "fp16" else random_rotations(cfg["hidden_size"], cfg["intermediate_size"], "cuda")
            block = LlamaDecoderBlock(
                weights, rotations, mode,
                eps=cfg["rms_norm_eps"], max_position=cfg["max_position_embeddings"],
                rope_theta=cfg.get("rope_theta", 10000.0),
                weight_clips=weight_clips, kv_bits=kv_bits, quantization=quantization,
            )
            _req(block.kv_heads == cfg.get("num_key_value_heads", block.heads), "KV projection shape differs from model configuration")
            if blocks:
                block.cos, block.sin, block.hadamard = blocks[0].cos, blocks[0].sin, blocks[0].hadamard
            blocks.append(block)
            del weights, rotations, block
            if idx % 8 == 7:
                print(f"Loaded {idx + 1}/{n_layers} layers ({mode})", flush=True)
        extra_keys = ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")
        loaded = load_safetensors(path, keys=extra_keys, device="cuda")
        model = cls(blocks, *(loaded[k] for k in extra_keys), cfg["rms_norm_eps"]).eval()
        model.calibration_info = cal_info
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return model


class GenerationSession:
    prefill_graph = decode_graph = None

    def __init__(self, model, prompt_ids, new_tokens):
        _req(prompt_ids.ndim == 2 and prompt_ids.shape[1] >= 1 and new_tokens >= 1, "Nonempty prompt and generation required")
        self.model, self.prompt = model, prompt_ids.clone()
        self.prompt_length, self.new_tokens = prompt_ids.shape[1], new_tokens
        capacity = self.prompt_length + new_tokens - 1
        _req(capacity <= model.blocks[0].cos.shape[0], "Request exceeds RoPE context limit")
        self.caches = model.caches(prompt_ids.shape[0], capacity)
        self.generated = torch.empty((prompt_ids.shape[0], new_tokens), device=prompt_ids.device, dtype=torch.long)

    def prefill(self):
        logits = self.model(self.prompt, self.caches)
        self.generated[:, 0].copy_(logits.argmax(-1))
        return logits

    def decode(self):
        for step in range(1, self.new_tokens):
            logits = self.model(self.generated[:, step - 1 : step], self.caches, self.prompt_length + step - 1)
            self.generated[:, step].copy_(logits.argmax(-1))

    @torch.inference_mode()
    def eager(self):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            self.prefill()
            self.decode()
        return self.generated

    @torch.inference_mode()
    def capture(self):
        expected = self.eager().clone()
        torch.cuda.synchronize()
        stream, pool = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
        stream.wait_stream(torch.cuda.current_stream())
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for attr, fn in (("prefill_graph", self.prefill), ("decode_graph", self.decode)):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    fn()
                setattr(self, attr, graph)
        torch.cuda.current_stream().wait_stream(stream)
        self.replay()
        torch.cuda.synchronize()
        _req(torch.equal(expected, self.generated), "Captured generation differs from eager generation", AssertionError)
        del expected
        gc.collect()
        torch.cuda.empty_cache()

    def replay(self):
        _req(self.prefill_graph is not None, "Capture first", RuntimeError)
        self.prefill_graph.replay()
        self.decode_graph.replay()
        return self.generated

    @property
    def kv_bytes(self):
        return sum(c.storage_bytes for c in self.caches)

    @property
    def kv_workspace_bytes(self):
        return sum(c.workspace_bytes for c in self.caches)


def model_storage_bytes(model):
    seen, total = set(), 0
    for t in (*model.buffers(), *model.parameters()):
        s = t.untyped_storage()
        key = (str(t.device), s.data_ptr())
        if key not in seen:
            seen.add(key)
            total += s.nbytes()
    return total
