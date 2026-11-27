# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical dense decoder and vision parameters with checkpoint-calibrated projections."""

from dataclasses import dataclass, replace

import torch

from ignition.preparation.persistent import allocated_tensor_bytes

from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
from hyperflare_recipes.components.weights import DirectWeightLoader, quantize_bf16_linear_as_mxfp8

from .config import ModelConfig, TEXT_PREFIX


def _tensor_fp8_groupable(loader, parts, *, row_ranges=None):
    if not parts or not all(loader.linear_format(part) == "tensor_fp8" for part in parts):
        return False
    unique_parts = tuple(dict.fromkeys(parts))
    for part in unique_parts:
        for suffix in ("weight", "weight_scale", "input_scale"):
            tensor = loader._sources.get(f"{part}.{suffix}")
            if tensor is None or (suffix != "weight" and tensor.is_meta):
                return False
    input_scale = loader._tensor_fp8_input_scale(unique_parts[0])
    if any(loader._tensor_fp8_input_scale(part) != input_scale for part in unique_parts[1:]):
        return False
    calibration = loader._tensor_fp8_calibration(unique_parts[0])
    if all(loader._tensor_fp8_calibration(part) == calibration for part in unique_parts[1:]):
        return True
    ranges = (None,) * len(parts) if row_ranges is None else row_ranges
    for part, row_range in zip(parts, ranges, strict=True):
        shape = loader._sources[f"{part}.weight"].shape
        if len(shape) != 2 or shape[1] % 128:
            return False
        rows = shape[0] if row_range is None else row_range[1] - row_range[0]
        if rows <= 0 or rows % 128:
            return False
    return True


def _gdn_projection_groups(config, loader):
    groups = {}
    packed_inputs = config.pack_gdn_inputs
    for index, kind in enumerate(config.layers):
        if kind != "linear_attention":
            continue
        prefix = f"layers.{index}.linear_attn.in_proj_"
        qkvz = tuple(TEXT_PREFIX + "." + prefix + field for field in ("qkv", "z"))
        ba = tuple(TEXT_PREFIX + "." + prefix + field for field in ("b", "a"))
        if packed_inputs:
            groups[prefix + "qkvzba"] = (*qkvz, *ba)
        else:
            groups[prefix + "ba"] = ba
            if all(loader.linear_format(part) == "mxfp8" for part in qkvz) or _tensor_fp8_groupable(loader, qkvz):
                groups[prefix + "qkvz"] = qkvz
    return groups


def _tensor_fp8_attention_groups(config, loader):
    groups = {}
    heads, dim = config.text["num_attention_heads"], config.text["head_dim"]
    q_ranges = tuple((head * 2 * dim, head * 2 * dim + dim) for head in range(heads))
    gate_ranges = tuple((head * 2 * dim + dim, (head + 1) * 2 * dim) for head in range(heads))
    for index, kind in enumerate(config.layers):
        if kind != "full_attention":
            continue
        prefix = f"layers.{index}.self_attn."
        q_part, k_part, v_part = (TEXT_PREFIX + "." + prefix + field for field in ("q_proj", "k_proj", "v_proj"))
        q_source = loader._sources.get(f"{q_part}.weight")
        qgkv_parts = (q_part,) * (2 * heads) + (k_part, v_part)
        qgkv_ranges = (*q_ranges, *gate_ranges, None, None)
        if (q_source is not None and tuple(q_source.shape) == (2 * heads * dim, config.hidden)
                and _tensor_fp8_groupable(loader, qgkv_parts, row_ranges=qgkv_ranges)):
            groups[prefix + "qgkv_proj"] = (qgkv_parts, qgkv_ranges)
        elif _tensor_fp8_groupable(loader, (k_part, v_part)):
            groups[prefix + "kv_proj"] = ((k_part, v_part), None)
    return groups


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    tree: torch.nn.Module
    projections: dict
    head: object
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    draft: object = None
    draft_head: object = None
    vision: object = None

    @classmethod
    def load(cls, manifest, device, *, progress=None, mtp=False, draft_snapshot=None,
             online_mxfp8=False, draft_head_quantization=None, draft_body_quantization=None,
             lm_head_quantization=None, vision=False):
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        config = ModelConfig.load(manifest.snapshot, vision=vision)
        if draft_head_quantization is not None and "lm_head" in config.quantization:
            raise ValueError("draft head conversion requires BF16 checkpoint vocabulary weights")
        if draft_body_quantization not in (None, "mxfp8", "nvfp4"):
            raise ValueError("draft body quantization must be mxfp8 or nvfp4")
        if draft_body_quantization is not None and not mtp:
            raise ValueError("draft body quantization requires DFlash2")
        if mtp:
            from .draft_config import load as load_draft_config
            config = replace(config, draft=load_draft_config(draft_snapshot, config))
        tree = canonical_tree(Qwen3_5TextModel, Qwen3_5TextConfig.from_dict(config.text))
        projections = {}
        before = allocated_tensor_bytes(device)
        with DirectWeightLoader(manifest, device, prefixes=(TEXT_PREFIX + ".", "lm_head."),
                                progress=progress) as loader:
            mlp_groups = {
                f"layers.{index}.mlp.": tuple(TEXT_PREFIX + f".layers.{index}.mlp." + field
                                            for field in ("gate_proj", "up_proj"))
                for index in range(len(tree.layers))
                if all(loader.linear_format(TEXT_PREFIX + f".layers.{index}.mlp." + field) == "nvfp4"
                       for field in ("gate_proj", "up_proj"))
                and loader._nvfp4_calibration(TEXT_PREFIX + f".layers.{index}.mlp.gate_proj")
                    == loader._nvfp4_calibration(TEXT_PREFIX + f".layers.{index}.mlp.up_proj")
            }
            grouped_names = {part.removeprefix(TEXT_PREFIX + ".") + ".weight"
                             for parts in mlp_groups.values() for part in parts}
            attention_groups = {
                f"layers.{index}.self_attn.": tuple(TEXT_PREFIX + f".layers.{index}.self_attn." + field
                                                  for field in ("k_proj", "v_proj"))
                for index, layer in enumerate(tree.layers)
                if online_mxfp8 and layer.block_type == "full_attention"
                and all(loader.linear_format(TEXT_PREFIX + f".layers.{index}.self_attn." + field) == "bfloat16"
                        for field in ("k_proj", "v_proj"))
            }
            attention_groups = {
                prefix: ((TEXT_PREFIX + "." + prefix + "q_proj", *parts)
                         if loader.linear_format(TEXT_PREFIX + "." + prefix + "q_proj") == "bfloat16" else parts)
                for prefix, parts in attention_groups.items()
            }
            tensor_fp8_attention_groups = _tensor_fp8_attention_groups(config, loader)
            attention_names = (
                {part.removeprefix(TEXT_PREFIX + ".") + ".weight"
                 for parts in attention_groups.values() for part in parts}
                | {part.removeprefix(TEXT_PREFIX + ".") + ".weight"
                   for parts, _ in tensor_fp8_attention_groups.values() for part in parts}
            )
            gdn_groups = _gdn_projection_groups(config, loader)
            gdn_names = {part.removeprefix(TEXT_PREFIX + ".") + ".weight": part
                         for parts in gdn_groups.values() for part in parts}
            for name, parameter in tree.named_parameters():
                if name in gdn_names:
                    part = gdn_names[name]
                    stored = manifest.tensors[part + ".weight"].shape
                    fmt = loader.linear_format(part)
                    if fmt in ("iq2_xxs", "q8_0"):
                        from b12x._lib.quant.block_codec import block_codec

                        codec = block_codec(fmt)
                        logical = ((stored[0], stored[1] * codec.block_weights)
                                   if len(stored) == 3 and stored[2] == codec.block_bytes else None)
                    else:
                        logical = ((stored[0], stored[1] * (2 if fmt in ("nvfp4", "mxfp4") else 1))
                                   if len(stored) == 2 else None)
                    if logical != tuple(parameter.shape):
                        raise ValueError(f"{part}: checkpoint projection shape differs from the model")
                    continue
                if name in attention_names:
                    if tuple(manifest.tensors[TEXT_PREFIX + "." + name].shape) != tuple(parameter.shape):
                        raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                    continue
                if name in grouped_names:
                    stored = manifest.tensors[TEXT_PREFIX + "." + name].shape
                    if len(stored) != 2 or (stored[0], 2 * stored[1]) != tuple(parameter.shape):
                        raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                    continue
                prefix = TEXT_PREFIX + "." + name.removesuffix(".weight")
                if name.endswith(".weight") and prefix in config.quantization:
                    weight = loader.load_linear(prefix)
                    packed = weight.packed if isinstance(weight, TensorFP8Weight) else weight
                    if (packed.out_features, packed.in_features) != tuple(parameter.shape):
                        raise ValueError(f"{prefix}: checkpoint projection shape differs from the model")
                    projections[name.removesuffix(".weight")] = weight
                    continue
                parent, _, field = name.rpartition(".")
                convert = (online_mxfp8 and field == "weight"
                           and isinstance(tree.get_submodule(parent), torch.nn.Linear)
                           and manifest.tensors[TEXT_PREFIX + "." + name].dtype == "BF16")
                tensor = loader.load_tensor(TEXT_PREFIX + "." + name, temporary=convert)
                if tensor.shape != parameter.shape:
                    raise ValueError(f"{name}: checkpoint parameter shape differs from the model")
                if field == "weight" and isinstance(tree.get_submodule(parent), torch.nn.Linear):
                    convert = online_mxfp8 and tensor.dtype == torch.bfloat16
                    projections[parent] = quantize_bf16_linear_as_mxfp8(tensor) if convert else tensor
                    if convert:
                        continue
                setattr(tree.get_submodule(parent), field, torch.nn.Parameter(tensor, requires_grad=False))
            for prefix, parts in mlp_groups.items():
                combined = loader.load_linear_group(parts)
                expected = (2 * config.text["intermediate_size"], config.hidden)
                if (combined.out_features, combined.in_features) != expected:
                    raise ValueError(f"{prefix}gate_up: checkpoint projection shape differs from the model")
                projections[prefix + "gate_up"] = combined
            for prefix, parts in attention_groups.items():
                combined = loader.load_linear_group(parts, temporary=True)
                field = "kv_proj"
                if len(parts) == 3:
                    heads, dim = config.text["num_attention_heads"], config.text["head_dim"]
                    query, gate = combined[:2 * heads * dim].view(heads, 2, dim, config.hidden).unbind(1)
                    combined = torch.cat((query.reshape(-1, config.hidden), gate.reshape(-1, config.hidden),
                                          combined[2 * heads * dim:]))
                    del query, gate
                    field = "qgkv_proj"
                projections[prefix + field] = quantize_bf16_linear_as_mxfp8(combined)
                del combined
            for name, (parts, row_ranges) in tensor_fp8_attention_groups.items():
                combined = loader.load_linear_group(parts, row_ranges=row_ranges, epilogue_scales=True)
                unique_parts = tuple(dict.fromkeys(parts))
                expected_rows = sum(
                    tree.get_submodule(part.removeprefix(TEXT_PREFIX + ".")).out_features
                    for part in unique_parts
                )
                if (combined.out_features, combined.in_features) != (expected_rows, config.hidden):
                    raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                projections[name] = combined
            head = loader.load_linear("lm_head")
            head_shape = tuple(head.shape) if isinstance(head, torch.Tensor) else (head.out_features, head.in_features)
            if head_shape != (config.vocabulary, config.hidden):
                raise ValueError("Qwen vocabulary projection shape differs from the model")
            for name, parts in gdn_groups.items():
                modules = [tree.get_submodule(part.removeprefix(TEXT_PREFIX + ".")) for part in parts]
                first_format = loader.linear_format(parts[0])
                combined = loader.load_linear_group(
                    parts,
                    temporary=online_mxfp8 and first_format == "bfloat16",
                    **({"epilogue_scales": True} if first_format == "tensor_fp8" and name.endswith("in_proj_qkvz") else {}),
                )
                shape = tuple(combined.shape) if isinstance(combined, torch.Tensor) else (
                    combined.out_features, combined.in_features)
                if shape != (sum(module.out_features for module in modules), config.hidden):
                    raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                if isinstance(combined, torch.Tensor):
                    if online_mxfp8:
                        combined = quantize_bf16_linear_as_mxfp8(combined)
                    else:
                        for module, tensor in zip(modules, combined.split(
                                [module.out_features for module in modules]), strict=True):
                            module.weight = torch.nn.Parameter(tensor, requires_grad=False)
                projections[name] = combined
        vision_weights = None
        if vision:
            if not any(name.startswith("model.visual.") for name in manifest.tensors):
                raise ValueError("image slots requested but the checkpoint has no model.visual.* weights")
            from transformers import Qwen3_5VisionConfig, Qwen3_5VisionModel
            from hyperflare_recipes.recipes.qwen38.vision import VisionWeights

            with torch.device("meta"):
                module = Qwen3_5VisionModel(Qwen3_5VisionConfig.from_dict(config.vision))
            module.eval().requires_grad_(False)
            with DirectWeightLoader(manifest, device, prefixes=("model.visual.",),
                                    progress=progress) as loader:
                vision_weights = VisionWeights.load(module, loader)
        draft = None
        draft_head = None
        if mtp:
            from hyperflare_recipes.components.dflash2_weights import DraftWeights
            draft = DraftWeights.load(draft_snapshot, config.draft, device, TensorParallelShard(0, 1),
                                      progress=progress, online_mxfp8=online_mxfp8,
                                      body_quantization=draft_body_quantization)
            if draft_head_quantization is not None:
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

                if not isinstance(head, torch.Tensor) or head.dtype != torch.bfloat16:
                    raise ValueError("draft head conversion requires BF16 checkpoint vocabulary weights")
                converters = {"mxfp8": mxfp8_draft_head, "nvfp4": nvfp4_draft_head}
                draft_head = converters[draft_head_quantization](head)
        if lm_head_quantization == "int8-block32":
            from hyperflare_recipes.components.int8_projection import int8_block32_lm_head

            if not isinstance(head, torch.Tensor) or head.dtype != torch.bfloat16:
                raise ValueError("INT8 block-32 LM head conversion requires BF16 checkpoint vocabulary weights")
            head = int8_block32_lm_head(head)
        return cls(config, tree, projections, head, allocated_tensor_bytes(device) - before,
                   draft=draft, draft_head=draft_head, vision=vision_weights)
