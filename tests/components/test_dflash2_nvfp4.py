# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for online NVFP4 DFlash2 body quantization and weight packing."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dflash2 import _draft_activation_mode
from hyperflare_recipes.components.dflash2_weights import DraftWeights
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    _NVFP4_E2M1_BOUNDS,
    _NVFP4_E2M1_VALUES,
    _quantize_bf16_to_nvfp4_tensors,
    quantize_bf16_linear_as_nvfp4,
)


def _dequantize_nvfp4(values: torch.Tensor, scales: torch.Tensor, gain: torch.Tensor, columns: int) -> torch.Tensor:
    lut = torch.tensor(_NVFP4_E2M1_VALUES, dtype=torch.float32, device=values.device)
    low = values & 0x0F
    high = (values >> 4) & 0x0F
    nibbles = torch.stack((low, high), dim=-1).reshape(values.shape[0], -1)
    mags = lut[(nibbles & 0x07).long()]
    signs = torch.where((nibbles & 0x08) != 0, -1.0, 1.0)
    unpacked = (mags * signs).reshape(values.shape[0], -1, 16)
    reconstructed = unpacked * (scales.float() * gain.float()).unsqueeze(-1)
    return reconstructed.reshape(values.shape[0], -1)[:, :columns]


def _pure_six_block_l1_error(weight: torch.Tensor) -> torch.Tensor:
    rows, columns = weight.shape
    global_scale = (6.0 * 448.0) / weight.abs().amax().float().clamp_min(1e-8)
    gain = 1.0 / global_scale
    block = weight.float().reshape(rows, columns // 16, 16)
    scale6 = (block.abs().amax(dim=-1) * (global_scale / 6.0)).clamp(max=448.0).to(torch.float8_e4m3fn)
    effective = scale6.float() * gain
    inv = torch.where(effective > 0, 1.0 / effective, torch.zeros_like(effective))
    scaled = block * inv.unsqueeze(-1)
    bounds = torch.tensor(_NVFP4_E2M1_BOUNDS, dtype=torch.float32)
    lut = torch.tensor(_NVFP4_E2M1_VALUES, dtype=torch.float32)
    abs_s = scaled.abs()
    mag = torch.bucketize(abs_s, bounds)
    mag = mag + ((abs_s == 0.75) | (abs_s == 1.75) | (abs_s == 3.5)).to(mag.dtype)
    rec = torch.where(scaled < 0, -lut[mag], lut[mag]) * effective.unsqueeze(-1)
    return (rec - block).abs().sum(dim=-1)


@pytest.mark.parametrize("shape", [(64, 128), (96, 144), (32, 256)])
def test_nvfp4_quantizer_packing_shapes_dtypes_padding_and_four_six_accuracy(shape):
    torch.manual_seed(1234 + shape[1])
    rows, cols = shape
    weight = (torch.randn(shape) * 0.25).bfloat16()
    weight[0].zero_()
    values, scales, gain, logical_k = _quantize_bf16_to_nvfp4_tensors(
        weight, rows_per_chunk=32, allocate=torch.empty,
    )
    padded = (cols + 127) // 128 * 128
    assert logical_k == cols
    assert values.dtype == torch.uint8 and tuple(values.shape) == (rows, padded // 2)
    assert scales.dtype == torch.float8_e4m3fn and tuple(scales.shape) == (rows, padded // 16)
    assert gain.dtype == torch.float32 and tuple(gain.shape) == (1,)
    assert torch.isfinite(gain).all() and float(gain.item()) > 0.0
    if padded > cols:
        assert not values[:, cols // 2:].any()
        assert not scales[:, cols // 16:].float().any()

    reconstructed = _dequantize_nvfp4(values, scales, gain, cols)
    assert not reconstructed[0].any()
    rel_l2 = (reconstructed - weight.float()).norm() / weight.float().norm()
    assert rel_l2 < 0.10

    # Every 16-element block must achieve L1 error <= pure-6.0 RTN quantization.
    four_six_err = (reconstructed - weight.float()).abs().reshape(rows, cols // 16, 16).sum(dim=-1)
    pure_six_err = _pure_six_block_l1_error(weight)
    assert (four_six_err <= pure_six_err + 1e-6).all()
    assert four_six_err.sum() < pure_six_err.sum()


def test_nvfp4_quantizer_handles_all_zero_matrix():
    weight = torch.zeros((32, 128), dtype=torch.bfloat16)
    values, scales, gain, logical_k = _quantize_bf16_to_nvfp4_tensors(weight, allocate=torch.empty)
    assert logical_k == 128
    assert not values.any()
    assert not scales.float().any()
    assert torch.isfinite(gain).all() and float(gain.item()) > 0.0


def test_nvfp4_quantizer_validation_errors():
    with pytest.raises(ValueError, match="BF16 CUDA matrix"):
        quantize_bf16_linear_as_nvfp4(torch.zeros((32, 128), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="16-aligned"):
        _quantize_bf16_to_nvfp4_tensors(torch.zeros((32, 24), dtype=torch.bfloat16), allocate=torch.empty)
    with pytest.raises(ValueError, match="BF16 matrix"):
        _quantize_bf16_to_nvfp4_tensors(torch.zeros((32, 128), dtype=torch.float32), allocate=torch.empty)
    with pytest.raises(ValueError, match="positive chunk size"):
        _quantize_bf16_to_nvfp4_tensors(
            torch.zeros((32, 128), dtype=torch.bfloat16), rows_per_chunk=0, allocate=torch.empty,
        )
    bad = torch.zeros((32, 128), dtype=torch.bfloat16)
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite BF16 weights"):
        _quantize_bf16_to_nvfp4_tensors(bad, allocate=torch.empty)


def test_draft_activation_mode_uses_a16_only_for_weight_only_nvfp4():
    from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight

    weight_only = NVFP4LinearWeight(
        values=torch.empty((128, 64), dtype=torch.uint8),
        scale_mma=torch.empty((128, 8), dtype=torch.uint8),
        global_scale=torch.ones(1, dtype=torch.float32),
        global_scale_kind="multiplier",
        in_features=128,
        out_features=128,
        activation_global_scale=None,
    )
    calibrated = replace(weight_only, activation_global_scale=torch.ones(1, dtype=torch.float32))
    assert _draft_activation_mode(weight_only) == "a16"
    assert _draft_activation_mode(calibrated) == "auto"
    assert _draft_activation_mode(torch.empty((128, 128), dtype=torch.bfloat16)) == "auto"


@pytest.mark.parametrize("online_mxfp8,body_quantization,expected_fmt", [
    (False, None, None),
    (True, None, "mxfp8"),
    (False, "mxfp8", "mxfp8"),
    (False, "nvfp4", "nvfp4"),
    (True, "nvfp4", "nvfp4"),
])
def test_dflash2_draft_weights_load_converts_only_body_linears(
    monkeypatch, online_mxfp8, body_quantization, expected_fmt,
):
    from hyperflare_recipes.components import dflash2_weights

    hidden, inter, heads, kv_heads, head_dim = 128, 256, 4, 2, 32
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
    dflash_cfg = {
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 16,
    }
    config = SimpleNamespace(
        layers=1,
        target_layers=(0, 1),
        text={
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "vocab_size": 64,
            "dflash_config": dflash_cfg,
        },
        attention=SimpleNamespace(heads=heads, kv_heads=kv_heads, key_dim=head_dim),
        validate_shard=lambda shard: None,
    )
    shapes = {
        "fc.weight": (hidden, hidden * 2),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
        "candidate_selector.hidden_projection.weight": (16, hidden),
        "candidate_selector.predecessor_codebook": (64, 16),
        "candidate_selector.successor_codebook": (64, 16),
        "layers.0.self_attn.q_proj.weight": (q_dim, hidden),
        "layers.0.self_attn.k_proj.weight": (kv_dim, hidden),
        "layers.0.self_attn.v_proj.weight": (kv_dim, hidden),
        "layers.0.self_attn.o_proj.weight": (hidden, q_dim),
        "layers.0.self_attn.q_norm.weight": (head_dim,),
        "layers.0.self_attn.k_norm.weight": (head_dim,),
        "layers.0.input_layernorm.weight": (hidden,),
        "layers.0.post_attention_layernorm.weight": (hidden,),
        "layers.0.mlp.gate_proj.weight": (inter, hidden),
        "layers.0.mlp.up_proj.weight": (inter, hidden),
        "layers.0.mlp.down_proj.weight": (hidden, inter),
        "layers.0.attention_conv.base_kernel": (2, 2, hidden),
        "layers.0.attention_conv.kernel_projection.weight": (2 * 2 * (hidden // 16), hidden),
        "layers.0.mlp_conv.base_kernel": (2, 2, hidden),
        "layers.0.mlp_conv.kernel_projection.weight": (2 * 2 * (hidden // 16), hidden),
    }
    sources = {name: torch.ones(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}
    manifest = SimpleNamespace(
        tensors={name: SimpleNamespace(shape=shape, dtype="BF16") for name, shape in shapes.items()},
    )
    monkeypatch.setattr(dflash2_weights, "inspect_indexed_checkpoint", lambda snapshot: manifest)

    def enter(loader):
        loader._sources = sources
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)
    monkeypatch.setattr(dflash2_weights, "persistent_cat", lambda tensors: torch.cat(tensors))

    converted = []

    def make_stub(tag):
        def stub(tensor):
            converted.append((tag, tuple(tensor.shape)))
            return SimpleNamespace(tag=tag, out_features=tensor.shape[0], in_features=tensor.shape[1])
        return stub

    monkeypatch.setattr(dflash2_weights, "quantize_bf16_linear_as_mxfp8", make_stub("mxfp8"))
    monkeypatch.setattr(dflash2_weights, "quantize_bf16_linear_as_nvfp4", make_stub("nvfp4"))

    loaded = DraftWeights.load(
        "unused", config, "cpu", TensorParallelShard(0, 1),
        online_mxfp8=online_mxfp8, body_quantization=body_quantization,
    )
    layer = loaded.layers[0]
    body_linears = (
        loaded.projection, loaded.context_kv, layer.qkv, layer.output, layer.mlp.gate_up, layer.mlp.down,
    )
    if expected_fmt is None:
        assert converted == []
        assert all(isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 for w in body_linears)
    else:
        assert len(converted) == 6
        assert all(tag == expected_fmt for tag, _ in converted)
        assert all(getattr(w, "tag", None) == expected_fmt for w in body_linears)

    # Norms, convolutions, and candidate selector always remain BF16 tensors.
    for tensor in (
        loaded.hidden_norm, loaded.norm, layer.query_norm, layer.key_norm,
        layer.input_norm, layer.post_attention_norm,
        layer.attention_conv["base"], layer.attention_conv["projection"],
        layer.mlp_conv["base"], layer.mlp_conv["projection"],
        loaded.selector["projection"], loaded.selector["predecessor"], loaded.selector["successor"],
    ):
        assert isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16


def test_dflash2_draft_weights_load_rejects_unknown_body_quantization():
    with pytest.raises(ValueError, match="DFlash2 body quantization"):
        DraftWeights.load("unused", SimpleNamespace(), "cpu", TensorParallelShard(0, 1), body_quantization="fp8")
