"""Build a Qwen4ForConditionalGeneration from our ComfyUI-layout single file (W4A8
linears + expert banks, int8 embeddings) or from the HF layout (bf16 shards).

The config is the published Qwen4-35B-A3B constants with every structural field
re-derived from the tensor shapes in the file."""

import copy
import json
import os
import re
import struct
from typing import Callable, Dict, Optional, Tuple

import torch
from safetensors import safe_open

from toolkit.print import print_acc

from .qwen38_load import _list_source_files
from .qwen4_model import Qwen4ForConditionalGeneration, SparseMoeBlock, build_config

LM = "model.language_model."

QWEN4_BASE_CONFIG = {
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "eos_token_ids": [248046, 248044],
    "text_config": {
        "attention_bias": False,
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "moe_intermediate_size": 512,
        "ngram_size": 3,
        "norm_topk_prob": True,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "shared_expert_intermediate_size": 512,
        "vocab_size": 248320,
    },
    "vision_config": {
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2048,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
}

NGRAM_SHARD_RE = re.compile(r"^(?P<prefix>.*\.ple_embedding\.ngram_embedding)\.shard_(?P<idx>\d+)\.weight$")
BANK_RE = re.compile(r"^(?P<bank>.*\.mlp\.experts)\.(?P<proj>gate_up_proj|down_proj)(?P<rest>(\.\w+)?)$")
NGRAM_TABLE_SUFFIX = ".ple_embedding.ngram_embedding"


def read_tensor_index(files) -> Dict[str, Tuple[str, str, list]]:
    """key -> (file, safetensors dtype, shape) from the file headers only."""
    index = {}
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for k, v in header.items():
            if k != "__metadata__":
                index[k] = (f, v["dtype"], v["shape"])
    return index


def derive_config_dict(index: Dict[str, Tuple[str, str, list]]) -> dict:
    """Base constants with the structure read off the tensor shapes."""
    cfg = copy.deepcopy(QWEN4_BASE_CONFIG)
    text = cfg["text_config"]

    def shape(key):
        return index[key][2] if key in index else None

    layer_ids = {int(m.group(1)) for k in index for m in [re.match(rf"^{re.escape(LM)}layers\.(\d+)\.", k)] if m}
    n_layers = max(layer_ids) + 1
    text["num_hidden_layers"] = n_layers
    text["layer_types"] = [
        "linear_attention" if f"{LM}layers.{i}.linear_attn.A_log" in index else "full_attention" for i in range(n_layers)
    ]
    emb = shape(f"{LM}embed_tokens.weight")
    text["vocab_size"], text["hidden_size"] = emb[0], emb[1]
    hidden = emb[1]
    # [E, 2I, H] float, or [E, 2I, H / 2] packed
    bank = shape(f"{LM}layers.0.mlp.experts.gate_up_proj") or shape(f"{LM}layers.0.mlp.experts.gate_up_proj.weight")
    text["num_experts"] = bank[0]
    text["moe_intermediate_size"] = bank[1] // 2
    text["shared_expert_intermediate_size"] = shape(f"{LM}layers.0.mlp.shared_expert.gate_proj.weight")[0]
    text["hc_count"] = shape(f"{LM}layers.0.attn_hyper_connection.block_inject_weight.weight")[0]
    text["hc_lowrank"] = shape(f"{LM}layers.0.attn_hyper_connection.input_mix_weight_down.weight")[0]
    ple_layers = sorted(i for i in range(n_layers) if f"{LM}layers.{i}.ple.conv1d.weight" in index)
    text["ple_layer_ids"] = [i + 1 for i in ple_layers]
    rows = []
    for i in ple_layers:
        table = f"{LM}layers.{i}.ple{NGRAM_TABLE_SUFFIX}"
        if f"{table}.weight" in index:
            rows.append(index[f"{table}.weight"][2][0])
        else:
            rows.append(sum(v[2][0] for k, v in index.items() if k.startswith(f"{table}.shard_")))
        heads = shape(f"{LM}layers.{i}.ple.ple_embedding.ngram_heads_offsets")[0]
        text["ngram_size"] = shape(f"{LM}layers.{i}.ple.ple_embedding.layer_multipliers")[0]
        text["heads_per_ngram"] = heads // (text["ngram_size"] - 1)
        text["ple_conv_kernel_size"] = shape(f"{LM}layers.{i}.ple.conv1d.weight")[2]
    text["ple_rows"] = rows
    vision = cfg["vision_config"]
    vision["depth"] = 1 + max(int(m.group(1)) for k in index for m in [re.match(r"^model\.visual\.blocks\.(\d+)\.", k)] if m)
    vision["hidden_size"] = shape("model.visual.pos_embed.weight")[1]
    vision["num_position_embeddings"] = shape("model.visual.pos_embed.weight")[0]
    vision["intermediate_size"] = shape("model.visual.blocks.0.mlp.linear_fc1.weight")[0]
    vision["out_hidden_size"] = hidden
    return cfg


def _attach_banks(model, sd: dict):
    """Pop the expert bank entries out of sd and attach them (quantized or float)."""
    from toolkit.util.comfy_quant_import import parse_comfy_quant_blob

    groups: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    for k in list(sd):
        m = BANK_RE.match(k)
        if m is None:
            continue
        groups.setdefault(m.group("bank"), {}).setdefault(m.group("proj"), {})[m.group("rest").lstrip(".")] = sd.pop(k)
    n_quant = 0
    for bank_name, projs in groups.items():
        bank = model.get_submodule(bank_name)
        gu, dn = projs["gate_up_proj"], projs["down_proj"]
        if "comfy_quant" not in gu:
            # HF: bare parameter; unquantized single file: .weight
            sd[f"{bank_name}.gate_up_proj"] = gu[""] if "" in gu else gu["weight"]
            sd[f"{bank_name}.down_proj"] = dn[""] if "" in dn else dn["weight"]
            continue
        conf_gu = parse_comfy_quant_blob(gu["comfy_quant"])
        conf_dn = parse_comfy_quant_blob(dn["comfy_quant"])
        if conf_gu.get("format") != "asym_w4a8_int8" or conf_gu.get("group_size", 16) != 16:
            raise ValueError(f"{bank_name}: unsupported expert bank format {conf_gu}")
        bank.attach_quantized(
            (gu["weight"], gu["weight_s_rel"], gu["weight_s_channel"]),
            (dn["weight"], dn["weight_s_rel"], dn["weight_s_channel"]),
            gu["weight_codebook"], conf_gu.get("convrot_groupsize", 1), conf_dn.get("convrot_groupsize", 1),
        )
        n_quant += 1
    return n_quant


@torch.no_grad()
def load_qwen4(
    source: str,
    dtype: torch.dtype,
    device,
    status_fn: Optional[Callable[[str], None]] = None,
    ngram_device=None,
):
    """Returns (model on `device`, config, is_prequantized). ngram_device: where the
    n-gram table lives (default: `device` for the int8 table, cpu for a float one)."""
    from accelerate import init_empty_weights

    from toolkit.util.comfy_quant_import import import_comfy_quantized_layers

    files, _ = _list_source_files(source)
    index = read_tensor_index(files)
    cfg_dict = derive_config_dict(index)
    config = build_config(cfg_dict)
    config.eos_token_ids = cfg_dict["eos_token_ids"]
    with_mtp = any(k.startswith("mtp.") for k in index)
    prequantized = any(k.endswith(".comfy_quant") for k in index)
    config.vision_config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = Qwen4ForConditionalGeneration(config, with_mtp=with_mtp)
    model.eval()

    def is_table(k: str) -> bool:
        return NGRAM_TABLE_SUFFIX + "." in k

    if status_fn is not None:
        status_fn(f"Reading {len(files)} weight file(s) onto {device}")
    sd = {}
    dev = str(device)
    for f in files:
        with safe_open(f, "pt", device=dev) as sf:
            for k in sf.keys():
                if not is_table(k):
                    sd[k] = sf.get_tensor(k)

    # n-gram tables: the one tensor too large to treat like the rest
    table_dev = ngram_device
    table_keys = [k for k in index if is_table(k)]
    table_prefixes = sorted({k[: k.index(NGRAM_TABLE_SUFFIX) + len(NGRAM_TABLE_SUFFIX)] for k in table_keys})
    for prefix in table_prefixes:
        emb = model.get_submodule(prefix[: -len(".ngram_embedding")])
        quant_key = f"{prefix}.comfy_quant"
        if quant_key in index:
            tdev = str(table_dev if table_dev is not None else device)
            with safe_open(index[f"{prefix}.weight"][0], "pt", device=tdev) as sf:
                emb.attach_quantized(sf.get_tensor(f"{prefix}.weight"), sf.get_tensor(f"{prefix}.weight_scale").to(dtype))
            continue
        tdev = str(table_dev if table_dev is not None else "cpu")
        if f"{prefix}.weight" in index:
            with safe_open(index[f"{prefix}.weight"][0], "pt", device=tdev) as sf:
                table = sf.get_tensor(f"{prefix}.weight").to(dtype)
        else:
            shards = sorted((int(NGRAM_SHARD_RE.match(k).group("idx")), k) for k in table_keys if k.startswith(prefix + ".shard_"))
            rows = sum(index[k][2][0] for _, k in shards)
            table = torch.empty(rows, index[shards[0][1]][2][1], dtype=dtype, device=tdev)
            at = 0
            for _, k in shards:
                with safe_open(index[k][0], "pt", device=tdev) as sf:
                    part = sf.get_tensor(k)
                table[at : at + part.shape[0]].copy_(part)
                at += part.shape[0]
        sd[f"{prefix}.weight"] = table

    n_banks = _attach_banks(model, sd)
    if prequantized:
        sd, n = import_comfy_quantized_layers(model, sd, orig_dtype=dtype, rotated_embedding_rows=True)
        n_shared = 0
        for module in model.modules():
            if isinstance(module, SparseMoeBlock):
                se = module.shared_expert
                n_shared += bool(module.experts.attach_shared(se.gate_proj, se.up_proj, se.down_proj))
        print_acc(f"Attached {n} pre-quantized layers and {n_banks} expert banks ({n_shared} with the shared expert fused in)")
    sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    result = model.load_state_dict(sd, assign=True, strict=False)
    allowed = set()
    for name, module in model.named_modules():
        if hasattr(module, "ostris_quantizer"):
            allowed.add(f"{name}.weight")
            allowed.add(f"{name}.bias")
    missing = [k for k in result.missing_keys if k not in allowed]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"Qwen4 checkpoint mismatch. missing: {missing[:8]} unexpected: {result.unexpected_keys[:8]}")
    leftover = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if leftover:
        raise RuntimeError(f"Params never loaded: {leftover[:8]}")
    # everything but a float n-gram table (kept where it was read) goes to the device
    tables = {id(m.ngram_embedding) for m in model.modules() if getattr(m, "ngram_embedding", None) is not None}
    for module in model.modules():
        if id(module) in tables or hasattr(module, "ostris_quantizer"):
            continue
        for prm in module.parameters(recurse=False):
            if prm.is_floating_point() and prm.dtype != dtype:
                prm.data = prm.data.to(dtype)
            if prm.device != torch.device(device):
                prm.data = prm.data.to(device)
        for bname, buf in list(module.named_buffers(recurse=False)):
            if buf is not None and buf.device != torch.device(device):
                module._buffers[bname] = buf.to(device)
    return model, config, prequantized
