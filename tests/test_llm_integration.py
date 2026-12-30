"""Offline HF integration: no model, dataset or tokenizer downloads."""
import copy
import logging
import math
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM

from models.int_llama_layer import QuantLlamaDecoderLayer
from models.int_mistral_layer import QuantMistralDecoderLayer
from quantize.duquant import duquant
from quantize.quantizer import UniformAffineQuantizer
from quantize.utils import set_init_duquant_params_state


FAMILIES = {
    "llama": (LlamaConfig, LlamaForCausalLM, QuantLlamaDecoderLayer),
    "mistral": (MistralConfig, MistralForCausalLM, QuantMistralDecoderLayer),
}


def tiny_model(family, attention="eager"):
    config_cls, model_cls, _ = FAMILIES[family]
    torch.manual_seed(41)
    config = config_cls(vocab_size=64, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=256, pad_token_id=0, bos_token_id=1,
                        eos_token_id=2, attn_implementation=attention)
    return model_cls(config).eval().requires_grad_(False)


def calibration_args(family, tmp_path):
    rot = dict(quant_method="duquant", block_size=8, max_rotation_step=2, permutation_times=1)
    w = dict(n_bits=4, dynamic_method="per_channel", lwc=True, **rot)
    a = dict(n_bits=4, dynamic_method="per_token", **rot)
    args = SimpleNamespace(
        net=family, epochs=1, smooth_epochs=0, smooth=False, let=True, lwc=True,
        aug_loss=False, deactive_amp=True, abits=4, wbits=4, nsamples=3, batch_size=2,
        alpha=0.5, let_alpha=0.8, let_lr=1e-3, lwc_lr=1e-3, wd=0.0,
        quant_method="duquant", save_dir=str(tmp_path), resume=None,
        weight_quant_params=w, act_quant_params=a, q_quant_params=a, k_quant_params=a,
        v_quant_params=dict(n_bits=4, dynamic_method="per_token"),
        p_quant_params=dict(n_bits=16, metric="fix0to1"),
    )
    for name in ("q", "k", "v", "gate", "up", "down", "o"):
        setattr(args, f"{name}_weight_quant_params", w.copy())
        setattr(args, f"{name}_act_quant_params", a.copy())
    return args


def test_batch_rotation_preserves_tokens_and_channels():
    q = UniformAffineQuantizer(n_bits=16, quant_method="duquant", dynamic_method="per_token", block_size=8)
    q.R = torch.eye(8).repeat(2, 1, 1)
    q.permutation_list = torch.arange(15, -1, -1)[None]
    q.init_duquant_params = torch.tensor(1)
    x = torch.arange(2 * 3 * 16, dtype=torch.float32).reshape(2, 3, 16)
    torch.testing.assert_close(q(x), x.flip(-1))
    torch.testing.assert_close(q(x[:, :1]), x[:, :1].flip(-1))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.no_grad()
def test_hf_mask_positions_cache_and_decode(family, attention, tmp_path):
    model = tiny_model(family, attention)
    ids = torch.tensor([[0, 3, 4, 5, 6], [7, 8, 9, 10, 11]])
    mask = ids.ne(0).long()
    positions = mask.cumsum(-1).sub(1).clamp_min(0)
    reference = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    unpadded = model(ids[1:], use_cache=False).logits
    args = calibration_args(family, tmp_path)
    for i, layer in enumerate(model.model.layers):
        wrapped = FAMILIES[family][2](model.config, layer, args)
        set_init_duquant_params_state(wrapped, True)
        model.model.layers[i] = wrapped
    actual = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    torch.testing.assert_close(actual[mask.bool()], reference[mask.bool()], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(model(ids[1:], use_cache=False).logits, unpadded, rtol=1e-4, atol=1e-5)
    pref = model(ids[:, :-1], attention_mask=mask[:, :-1], position_ids=positions[:, :-1], use_cache=True)
    decoded = model(ids[:, -1:], attention_mask=mask, position_ids=positions[:, -1:],
                    past_key_values=pref.past_key_values, use_cache=True)
    torch.testing.assert_close(decoded.logits[:, 0], reference[:, -1], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("family", FAMILIES)
def test_post_parameter_compatibility(family, tmp_path):
    model = tiny_model(family)
    layer = FAMILIES[family][2](model.config, model.model.layers[0], calibration_args(family, tmp_path))
    state = {"down_post_scale": torch.ones(64), "qkv_post_scale": torch.ones(32)}
    for name in ("load_post_params", "load_post_parameter", "load_post_parameters"):
        getattr(layer, name)(state, "cpu")
        torch.testing.assert_close(layer.down_post_scale, state["down_post_scale"])


@pytest.mark.parametrize("family", FAMILIES)
def test_real_batched_ptq_resume_and_perplexity(family, tmp_path):
    if torch.cuda.is_available():
        from duquant_cuda.calibration import install_rotation_base
        install_rotation_base(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original = tiny_model(family).half()
    args = calibration_args(family, tmp_path)
    ids = torch.randint(3, 64, (3, 8))
    batches = [(ids[:2], None), (ids[2:], None)]

    def calibrate():
        lm = SimpleNamespace(model=copy.deepcopy(original), device=device, seqlen=8)
        quantized = duquant(lm, args, batches, None, None, logging.getLogger("ptq"))
        assert quantized.config.use_cache
        quantized.to(device).eval()
        with torch.no_grad():
            tokens = ids[:2].to(device)
            logits = quantized(tokens, use_cache=False).logits.float()
            prefix = quantized(tokens[:, :-1], use_cache=True)
            last = quantized(tokens[:, -1:], past_key_values=prefix.past_key_values, use_cache=True)
            torch.testing.assert_close(last.logits[:, 0].float(), logits[:, -1], rtol=0.01, atol=0.002)
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
            assert math.isfinite(loss.exp().item())
            print(f"{family}: PPL={loss.exp().item():.5f} on {tokens.numel() - len(tokens)} synthetic targets")
            return logits

    saved = calibrate()
    state = torch.load(tmp_path/"duquant_parameters.pth", weights_only=True, map_location="cpu")
    assert set(state) == {0, 1}
    for layer in state.values():
        for part in ("post_scale", "bound_factor", "permutation_list", ".R"):
            assert any(part in key for key in layer)
    args.epochs, args.resume, args.save_dir = 0, str(tmp_path), None
    restored = calibrate()
    torch.testing.assert_close(restored, saved, atol=0, rtol=0)


@torch.no_grad()
def test_perplexity_limit_and_cache_restoration():
    from main import _perplexity

    model = tiny_model("llama")
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]])
    lm = SimpleNamespace(model=model, seqlen=4, device="cpu")
    expected = model(ids[:, :4], labels=ids[:, :4]).loss.exp().item()
    assert _perplexity(lm, ids, 1) == pytest.approx(expected)
    assert model.config.use_cache
    with pytest.raises(ValueError):
        _perplexity(lm, ids[:, :3], -1)


def test_smoothed_lwc_without_permutations(tmp_path):
    from generate_act_scale_shift import get_act_scales, get_act_shifts

    model = tiny_model("mistral").half()
    args = calibration_args("mistral", tmp_path)
    args.let, args.smooth = False, True
    args.weight_quant_params["permutation_times"] = args.act_quant_params["permutation_times"] = 0
    batches = [(torch.randint(3, 64, (1, 8)), None) for _ in range(args.nsamples)]
    scales = get_act_scales(model, batches, args.nsamples)
    shifts = get_act_shifts(model, batches, args.nsamples)

    def predict():
        lm = SimpleNamespace(model=copy.deepcopy(model), device=torch.device("cpu"), seqlen=8)
        calibrated = duquant(lm, args, batches, scales, shifts)
        with torch.no_grad():
            return calibrated(batches[0][0]).logits

    expected = predict()
    args.epochs, args.resume, args.save_dir = 0, str(tmp_path), None
    torch.testing.assert_close(predict(), expected, rtol=0, atol=0)
