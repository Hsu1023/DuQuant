from contextlib import nullcontext
import copy
import gc
import logging
import math
import os
import torch
import torch.nn as nn

from models.int_llama_layer import QuantLlamaDecoderLayer
from models.int_mistral_layer import QuantMistralDecoderLayer
from quantize.const import CLIPMIN
from quantize.int_linear import QuantLinear
from quantize.utils import (
    clear_temp_variable,
    duquant_state_dict,
    get_post_parameters,
    let_parameters,
    lwc_parameters,
    post_quant_inplace,
    post_rotate_quant_temporary,
    quant_inplace,
    register_scales_and_zeros,
    set_init_duquant_params_state,
    set_quant_state,
    set_registered_x_none,
    set_requires_grad,
    smooth_and_let_inplace,
    smooth_and_quant_temporary,
    smooth_parameters,
)
import utils


def get_named_linears(module):
    return {name: m for name, m in module.named_modules() if isinstance(m, QuantLinear)}


def add_new_module(name, original_module, added_module):
    levels = name.split(".")
    mod = original_module
    for lv in levels[:-1]:
        mod = mod[int(lv)] if lv.isdigit() else getattr(mod, lv)
    setattr(mod, levels[-1], added_module)


def _has_nan(module):
    return any(torch.isnan(p).any() for p in module.parameters())


def duquant(lm, args, dataloader, act_scales, act_shifts, logger=None):
    use_cache = lm.model.config.use_cache
    lm.model.config.use_cache = False
    try:
        return _calibrate(lm, args, dataloader, act_scales, act_shifts, logger or logging.getLogger(__name__))
    finally:
        lm.model.config.use_cache = use_cache


def _calibrate(lm, args, dataloader, act_scales, act_shifts, logger):
    logger.info("Starting ...")
    model, dev = lm.model, lm.device
    if args.batch_size < 1 or args.nsamples < 1:
        raise ValueError("batch_size and nsamples must be positive")

    net_l = args.net.lower()
    if any(k in net_l for k in ("llama", "vicuna")):
        DecoderLayer = QuantLlamaDecoderLayer
    elif "mistral" in net_l:
        DecoderLayer = QuantMistralDecoderLayer
    else:
        raise ValueError("Only support for llama/Llama-2/Llama-3/Vicuna/Mistral now")

    is_llama = True
    pairs = {"q_proj": "qkv", "o_proj": "out", "up_proj": "fc1", "down_proj": "down"}
    layer_name_prefix = "model.layers"
    layers = model.model.layers
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    layers[0] = layers[0].to(dev)

    use_fp32 = (args.deactive_amp or torch.device(dev).type == "cpu") and (args.epochs > 0 or args.smooth_epochs > 0)
    dtype = torch.float if use_fp32 else torch.float16
    traincast = nullcontext if use_fp32 else torch.cuda.amp.autocast

    inps = torch.zeros((args.nsamples, lm.seqlen, model.config.hidden_size), dtype=dtype, device=dev)
    cache = {"i": 0}

    class InputsCaptured(Exception):
        pass

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            self.is_llama = is_llama

        def forward(self, inp, **kwargs):
            start = cache["i"]
            count = min(inp.size(0), args.nsamples - start)
            inps[start:start + count] = inp[:count]
            cache["i"] += count
            # Calibration uses contiguous, unpadded windows with the same positions.
            mask = kwargs.get("attention_mask")
            cache["attention_mask"] = None if mask is None else mask[:1]
            positions = kwargs.get("position_ids")
            cache["position_ids"] = positions[:1] if torch.is_tensor(positions) else positions
            raise InputsCaptured

    layers[0] = Catcher(layers[0])
    rotary = getattr(model.model, "rotary_emb", None)
    try:
        if rotary is not None:
            rotary.to(dev)
        with torch.no_grad():
            for batch in dataloader:
                if cache["i"] >= args.nsamples:
                    break
                try:
                    model(batch[0].to(dev))
                except InputsCaptured:
                    pass
    finally:
        layers[0] = layers[0].module.cpu()
        model.model.embed_tokens.cpu()
        model.model.norm.cpu()
        if rotary is not None:
            rotary.cpu()
    if cache["i"] < args.nsamples:
        raise ValueError(f"Expected {args.nsamples} calibration samples, got {cache['i']}")
    torch.cuda.empty_cache()

    quant_inps = inps
    rotate_inps = copy.copy(inps).mean(dim=0)
    fp_inps = copy.deepcopy(inps)
    fp_inps_2 = copy.deepcopy(inps) if args.aug_loss else None

    attention_mask = cache["attention_mask"]
    loss_func = nn.MSELoss()
    position_ids = cache["position_ids"] if is_llama else None
    duquant_parameters = torch.load(os.path.join(args.resume, "duquant_parameters.pth"),
                                    map_location="cpu", weights_only=True) if args.resume else {}

    for i, layer in enumerate(layers):
        for name in ("q", "k", "v", "gate", "up", "down", "o"):
            setattr(args, f"{name}_weight_quant_params", copy.copy(args.weight_quant_params))
            setattr(args, f"{name}_act_quant_params", copy.copy(args.act_quant_params))
        args.q_quant_params = copy.copy(args.act_quant_params)
        args.k_quant_params = copy.copy(args.act_quant_params)

        logger.info(f"=== Start quantize layer {i} ===")
        qlayer = DecoderLayer(lm.model.config, layer, args).to(dev)
        if getattr(args, "multigpu", False) and torch.cuda.device_count() > 1:
            qlayer.mlp.to("cuda:1")
        if args.quant_method == "duquant":
            set_init_duquant_params_state(qlayer, True)
        set_quant_state(qlayer, weight_quant=False, act_quant=False)

        if args.epochs > 0 or args.smooth_epochs > 0:
            with torch.no_grad(), torch.cuda.amp.autocast():
                for j in range(args.nsamples):
                    fp_inps[j] = qlayer(fp_inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
                    if args.aug_loss:
                        fp_inps_2[j] = qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        set_quant_state(qlayer, weight_quant=False, act_quant=True)
        qlayer.let = args.let
        use_shift = not (is_llama or args.abits == 16)

        if i in duquant_parameters:
            qlayer.load_state_dict(duquant_parameters[i], strict=False)

        if args.smooth:
            if duquant_parameters.get(i):
                qlayer.load_smooth_params(duquant_parameters[i], dev)
            else:
                qlayer.register_parameter(
                    "qkt_smooth_scale",
                    nn.Parameter(torch.ones(layer.self_attn.q_proj.out_features, device=dev, dtype=dtype), requires_grad=False),
                )
                for name, mod in qlayer.named_modules():
                    if isinstance(mod, QuantLinear):
                        for key, alias in pairs.items():
                            if key in name:
                                act = act_scales[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=dtype).clamp(min=CLIPMIN)
                                weight = mod.weight.abs().max(dim=0)[0].clamp(min=CLIPMIN)
                                scale = (act.pow(args.alpha) / weight.to(act.device).pow(1 - args.alpha)).clamp(min=CLIPMIN)
                                shift = act_shifts[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=dtype) if (use_shift and not is_llama) else torch.zeros_like(scale)
                                rg = key != "down_proj" and args.smooth_epochs > 0
                                qlayer.register_parameter(f"{alias}_smooth_shift", nn.Parameter(shift, requires_grad=rg))
                                qlayer.register_parameter(f"{alias}_smooth_scale", nn.Parameter(scale, requires_grad=rg))

        if args.smooth_epochs > 0:
            assert args.smooth
            with torch.no_grad():
                qlayer.float()
            optimizer = torch.optim.AdamW([{"params": smooth_parameters(qlayer, use_shift), "lr": args.let_lr}], weight_decay=args.wd)
            set_requires_grad(get_post_parameters(qlayer), False)
            loss_scaler = utils.NativeScalerWithGradNormCount()
            for _ in range(args.smooth_epochs):
                print(qlayer.qkt_smooth_scale)
                for j in range(0, args.nsamples, args.batch_size):
                    idx = slice(j, j + args.batch_size)
                    with traincast():
                        smooth_and_quant_temporary(qlayer, args, is_llama)
                        quant_out = qlayer(quant_inps[idx], attention_mask=attention_mask, position_ids=position_ids)[0]
                        loss = loss_func(fp_inps[idx], quant_out) + (loss_func(fp_inps_2[idx], quant_out) if args.aug_loss else 0)
                    if not math.isfinite(loss.item()):
                        logger.info("Loss is NAN, stopping training")
                        break
                    optimizer.zero_grad()
                    loss_scaler(loss, optimizer, parameters=smooth_parameters(qlayer))
            clear_temp_variable(qlayer)
            set_requires_grad(get_post_parameters(qlayer), True)
            del optimizer

        qlayer.half()
        if hasattr(qlayer, "qkt_smooth_scale"):
            with torch.no_grad():
                qlayer.qkt_smooth_scale.clamp_(min=0.5)
        smooth_and_let_inplace(qlayer, args)

        if args.quant_method == "duquant":
            set_init_duquant_params_state(qlayer, False)
            set_quant_state(qlayer, weight_quant=True, act_quant=True)
            if duquant_parameters.get(i):
                qlayer.load_duquant_params(duquant_parameters[i], dev)
            else:
                with torch.no_grad(), torch.cuda.amp.autocast():
                    set_registered_x_none(qlayer)
                    rotate_inps = qlayer(rotate_inps.unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0][0]
            qlayer.register_duquant_params()
            set_init_duquant_params_state(qlayer, True)

        if args.let:
            set_quant_state(qlayer, weight_quant=True, act_quant=True)
            if duquant_parameters.get(i):
                qlayer.load_post_params(duquant_parameters[i], dev)
            else:
                qlayer.register_parameter("qkt_post_scale", nn.Parameter(torch.ones(layer.self_attn.q_proj.out_features, device=dev, dtype=dtype)))
                for name, mod in qlayer.named_modules():
                    if isinstance(mod, QuantLinear):
                        for key, alias in pairs.items():
                            if key in name:
                                act = mod.act_quantizer.recorded_x_max.clamp(min=CLIPMIN)
                                weight = mod.weight_quantizer.recorded_x_max.clamp(min=CLIPMIN)
                                scale = (act.pow(args.let_alpha) / weight.to(act.device).pow(1 - args.let_alpha)).clamp(min=0.8)
                                qlayer.register_parameter(f"{alias}_post_scale", nn.Parameter(scale, requires_grad=(key == "down_proj")))

        if duquant_parameters.get(i) and args.lwc:
            qlayer.load_lwc_params(duquant_parameters[i], dev)

        if args.epochs > 0:
            with torch.no_grad():
                qlayer.float()
            optimizer = torch.optim.AdamW(
                [{"params": let_parameters(qlayer, use_shift), "lr": args.let_lr}, {"params": lwc_parameters(qlayer), "lr": args.lwc_lr}],
                weight_decay=args.wd,
            )
            loss_scaler = utils.NativeScalerWithGradNormCount()
            for ep in range(args.epochs):
                orig_params = [p.clone() for p in get_post_parameters(qlayer)]
                for j in range(0, args.nsamples, args.batch_size):
                    idx = slice(j, j + args.batch_size)
                    with traincast():
                        post_rotate_quant_temporary(qlayer, args)
                        quant_out = qlayer(quant_inps[idx], attention_mask=attention_mask, position_ids=position_ids)[0]
                        loss = loss_func(fp_inps[idx], quant_out) + (loss_func(fp_inps_2[idx], quant_out) if args.aug_loss else 0)
                    if not math.isfinite(loss.item()):
                        logger.info("Loss is NAN, stopping training")
                        break
                    optimizer.zero_grad()
                    loss_scaler(loss, optimizer, parameters=get_post_parameters(qlayer))
                if _has_nan(qlayer):
                    print("detect NaN", ep)
                    loss.backward()
                    optimizer.zero_grad()
                    with torch.no_grad():
                        for p, op in zip(get_post_parameters(qlayer), orig_params):
                            p.copy_(op)
                torch.cuda.empty_cache()
            clear_temp_variable(qlayer)
            del optimizer

        qlayer.half()
        post_quant_inplace(qlayer, args)
        quant_inplace(qlayer)
        set_quant_state(qlayer, weight_quant=False, act_quant=True)

        if args.epochs > 0:
            with torch.no_grad(), torch.cuda.amp.autocast():
                for j in range(args.nsamples):
                    quant_inps[j] = qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        register_scales_and_zeros(qlayer)
        layers[i] = qlayer.to("cpu")
        duquant_parameters[i] = duquant_state_dict(qlayer)
        if args.save_dir:
            torch.save(duquant_parameters, os.path.join(args.save_dir, "duquant_parameters.pth"))
        del layer
        torch.cuda.empty_cache()

    del inps, quant_inps, fp_inps, fp_inps_2
    torch.cuda.empty_cache()
    gc.collect()
    return model
