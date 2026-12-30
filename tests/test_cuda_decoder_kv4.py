from importlib.util import find_spec
from unittest import SkipTest

if find_spec("triton") is None:
    raise SkipTest("The packed CUDA backend requires Triton")

from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duquant_cuda.decoder import (
    FakeLinear,
    FloatLinear,
    IntegerReferenceLinear,
    KVCache,
    LlamaDecoderBlock,
    hadamard_matrix,
    qdq,
    random_rotations,
    rms_reduction_width,
)
from duquant_cuda.kv4 import PackedKVCache
from duquant_cuda.model import LlamaInferenceModel, model_storage_bytes


def _make_block_weights(h=256, kv_h=128, inter=256, device="cuda"):
    torch.manual_seed(7)
    return {
        "input_layernorm.weight": torch.ones(h, device=device, dtype=torch.float16),
        "post_attention_layernorm.weight": torch.ones(h, device=device, dtype=torch.float16),
        "self_attn.q_proj.weight": torch.randn(h, h, device=device, dtype=torch.float16) * 0.05,
        "self_attn.k_proj.weight": torch.randn(kv_h, h, device=device, dtype=torch.float16) * 0.05,
        "self_attn.v_proj.weight": torch.randn(kv_h, h, device=device, dtype=torch.float16) * 0.05,
        "self_attn.o_proj.weight": torch.randn(h, h, device=device, dtype=torch.float16) * 0.05,
        "mlp.gate_proj.weight": torch.randn(inter, h, device=device, dtype=torch.float16) * 0.05,
        "mlp.up_proj.weight": torch.randn(inter, h, device=device, dtype=torch.float16) * 0.05,
        "mlp.down_proj.weight": torch.randn(h, inter, device=device, dtype=torch.float16) * 0.05,
    }


def test_decoder_primitives_and_reference_parity():
    assert rms_reduction_width(1, 256) == 64
    assert rms_reduction_width(1, 4096) >= 64
    h128 = hadamard_matrix("cuda")
    assert h128.shape == (128, 128)
    assert torch.allclose(h128.float() @ h128.float().T, torch.eye(128, device="cuda"), atol=1e-2)

    torch.manual_seed(0)
    x = torch.randn(4, 256, device="cuda", dtype=torch.float16)
    xq = qdq(x, 0.9)
    assert xq.shape == x.shape and torch.isfinite(xq).all()

    w = torch.randn(128, 256, device="cuda", dtype=torch.float16) * 0.1
    r1 = torch.linalg.qr(torch.randn(128, 128, device="cuda"))[0].half()
    r2 = torch.linalg.qr(torch.randn(128, 128, device="cuda"))[0].half()
    perm = torch.randperm(256, device="cuda", dtype=torch.int32)
    fake = FakeLinear(w, (r1, perm, r2))
    iref = IntegerReferenceLinear(w, (r1, perm, r2))
    flt = FloatLinear(w)
    yf, yi, y0 = fake(x), iref(x), flt(x)
    assert torch.allclose(yf.float(), yi.float(), atol=1e-2, rtol=2e-2)
    assert y0.shape == yf.shape


def test_packed_kv4_cache_mha_and_gqa():
    torch.manual_seed(11)
    for q_heads, kv_heads in ((2, 2), (4, 2)):
        cap, length = 32, 12
        cache = PackedKVCache(1, kv_heads, q_heads, cap, device="cuda")
        assert cache.storage_bytes > 0 and cache.workspace_bytes > 0
        cos = torch.ones((cap, 64), device="cuda", dtype=torch.float16)
        sin = torch.zeros((cap, 64), device="cuda", dtype=torch.float16)
        packed = torch.randn((1, length, (q_heads + 2 * kv_heads) * 128), device="cuda", dtype=torch.float16) * 0.2
        q_rot, kt, vt = cache.prepare(packed, cos, sin, position=0)
        assert q_rot.shape == (1, q_heads, length, 128)
        assert kt.shape == (1, kv_heads, length, 128) and vt.shape == kt.shape
        ku, vu = cache.unpack(length)
        assert ku.shape == (1, kv_heads, length, 128) and vu.shape == ku.shape
        q_dec = torch.randn((1, q_heads, 1, 128), device="cuda", dtype=torch.float16) * 0.2
        out = cache.decode(q_dec, length)
        # Compare against dense FP32 SDPA on unpacked KV4
        k_exp = ku.repeat_interleave(q_heads // kv_heads, dim=1).float()
        v_exp = vu.repeat_interleave(q_heads // kv_heads, dim=1).float()
        ref = F.scaled_dot_product_attention(q_dec.float(), k_exp, v_exp)
        assert torch.allclose(out.float(), ref, atol=2e-2, rtol=5e-2)


def test_llama_decoder_block_and_model_forward():
    h, kv_h, inter = 256, 128, 256
    cfg = {
        "hidden_size": h,
        "intermediate_size": inter,
        "num_attention_heads": h // 128,
        "num_key_value_heads": kv_h // 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
    }
    weights = _make_block_weights(h, kv_h, inter)
    rots = random_rotations(h, inter, "cuda")
    x = torch.randn(1, 6, h, device="cuda", dtype=torch.float16) * 0.2

    blk_ref = LlamaDecoderBlock(weights, rots, mode="reference", eps=1e-5, max_position=64, rope_theta=10000.0, kv_bits=16)
    blk_int = LlamaDecoderBlock(weights, rots, mode="integer_reference", eps=1e-5, max_position=64, rope_theta=10000.0, kv_bits=16)
    blk_fp16 = LlamaDecoderBlock(weights, rots, mode="fp16", eps=1e-5, max_position=64, rope_theta=10000.0, kv_bits=16)

    c1, c2, c3 = (KVCache(1, kv_h // 128, 32, "cuda") for _ in range(3))
    y_ref = blk_ref(x, c1, position=0)
    y_int = blk_int(x, c2, position=0)
    y_fp16 = blk_fp16(x, c3, position=0)
    assert y_ref.shape == x.shape and y_fp16.shape == x.shape
    assert torch.allclose(y_ref.float(), y_int.float(), atol=0.15, rtol=0.05)

    # Synthetic 1-layer LlamaInferenceModel
    vocab = 64
    emb = torch.randn(vocab, h, device="cuda", dtype=torch.float16) * 0.1
    fnorm = torch.ones(h, device="cuda", dtype=torch.float16)
    lm = torch.randn(vocab, h, device="cuda", dtype=torch.float16) * 0.1
    model = LlamaInferenceModel([blk_fp16], emb, fnorm, lm, eps=1e-5)
    assert model_storage_bytes(model) > 0
    caches = model.caches(batch=1, capacity=32)
    logits = model(torch.tensor([[1, 2, 3, 4]], device="cuda"), caches, position=0)
    assert logits.shape == (1, vocab) and torch.isfinite(logits).all()
