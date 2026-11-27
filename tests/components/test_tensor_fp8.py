# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for per-block Tensor-FP8 fusion and NVFP4 scale unswizzling."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import block_fp8, sm103, tensor_fp8
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight
from hyperflare_recipes.components.weights import DirectWeightLoader


def _mock_loader(monkeypatch, sources, quantization):
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._linear import TensorFP8LinearWeight
    from ignition.preparation import persistent, provenance

    def fake_pack_weight(values, scale, *, recipe=None, allocate=None, **kwargs):
        assert recipe == "tensor_fp8"
        out_features, in_features = map(int, values.shape)
        padded_in = ((in_features + 127) // 128) * 128
        return TensorFP8LinearWeight(
            values=values,
            scale_mma=torch.full((out_features // 128, padded_in // 128, 32, 4, 4), 127, dtype=torch.uint8),
            block_scale=torch.ones((out_features // 128, padded_in // 128), dtype=torch.float32),
            output_scale=scale.reshape(1).contiguous(),
            in_features=in_features,
            padded_in_features=padded_in,
            out_features=out_features,
        )

    monkeypatch.setattr(blockscaled, "pack_weight", fake_pack_weight)
    monkeypatch.setattr(persistent, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))
    monkeypatch.setattr(persistent, "persistent_copy", lambda tensor: tensor.clone())
    monkeypatch.setattr("hyperflare_recipes.components.weights.persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))
    monkeypatch.setattr("hyperflare_recipes.components.weights.persistent_copy", lambda tensor: tensor.clone())
    monkeypatch.setattr(provenance, "record_sources", lambda *args, **kwargs: None)

    loader = DirectWeightLoader(SimpleNamespace(tensors={}), "cpu")
    loader.quantization = quantization
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
    return loader


def test_load_tensor_fp8_group_preserves_exact_weights_for_distinct_weight_scales(monkeypatch):
    g = torch.Generator().manual_seed(27)
    w_qkv = torch.randn((256, 256), generator=g).mul(10).to(torch.float8_e4m3fn)
    w_z = torch.randn((128, 256), generator=g).mul(10).to(torch.float8_e4m3fn)
    input_scale = torch.tensor(0.11216518, dtype=torch.float32)
    ws_qkv = torch.tensor(0.0009722, dtype=torch.float32)
    ws_z = torch.tensor(0.0005318, dtype=torch.float32)
    sources = {
        "qkv.weight": w_qkv, "qkv.weight_scale": ws_qkv, "qkv.input_scale": input_scale,
        "z.weight": w_z, "z.weight_scale": ws_z, "z.input_scale": input_scale.clone(),
    }
    quant = {"qkv": {"quant_algo": "FP8"}, "z": {"quant_algo": "FP8"}}
    loader = _mock_loader(monkeypatch, sources, quant)

    weight = loader._load_tensor_fp8_group(("qkv", "z"))
    assert isinstance(weight, TensorFP8Weight)
    assert weight.per_block_scale is True
    assert (weight.out_features, weight.in_features) == (384, 256)
    # Weights must be copied bit-for-bit without rescaling or requantization.
    assert torch.equal(weight.packed.values[:256].view(torch.uint8), w_qkv.view(torch.uint8))
    assert torch.equal(weight.packed.values[256:].view(torch.uint8), w_z.view(torch.uint8))
    assert float(weight.packed.output_scale.item()) == 1.0
    assert torch.equal(weight.input_scale, input_scale)
    assert weight.packed.block_scale.shape == (3, 2)
    torch.testing.assert_close(weight.packed.block_scale[:2], torch.full((2, 2), float(ws_qkv * input_scale)))
    torch.testing.assert_close(weight.packed.block_scale[2:], torch.full((1, 2), float(ws_z * input_scale)))


def test_load_tensor_fp8_group_scalar_path_and_rejection_guards(monkeypatch):
    w_a = torch.ones((128, 256), dtype=torch.float8_e4m3fn)
    w_b = torch.ones((128, 256), dtype=torch.float8_e4m3fn)
    sources = {
        "a.weight": w_a, "a.weight_scale": torch.tensor(0.02), "a.input_scale": torch.tensor(0.05),
        "b.weight": w_b, "b.weight_scale": torch.tensor(0.02), "b.input_scale": torch.tensor(0.05),
        "c.weight": w_b, "c.weight_scale": torch.tensor(0.04), "c.input_scale": torch.tensor(0.06),
        "d.weight": torch.ones((64, 256), dtype=torch.float8_e4m3fn),
        "d.weight_scale": torch.tensor(0.04), "d.input_scale": torch.tensor(0.05),
    }
    quant = {k: {"quant_algo": "FP8"} for k in ("a", "b", "c", "d")}
    loader = _mock_loader(monkeypatch, sources, quant)

    same = loader._load_tensor_fp8_group(("a", "b"))
    assert same.per_block_scale is False
    torch.testing.assert_close(same.packed.output_scale, torch.tensor([0.001]))

    with pytest.raises(ValueError, match="bitwise-identical activation scales"):
        loader._load_tensor_fp8_group(("a", "c"))
    with pytest.raises(ValueError, match="128-aligned rows and columns"):
        loader._load_tensor_fp8_group(("a", "d"))


@pytest.mark.parametrize("rows", [8, 128])
@pytest.mark.parametrize("functional", [False, True])
def test_tensor_fp8_projection_per_block_scale_dispatches_rowwise_and_block_fp8(monkeypatch, rows, functional):
    from b12x.gemm.blockscaled._linear import TensorFP8LinearWeight

    monkeypatch.setattr(tensor_fp8, "persistent_copy", lambda tensor: tensor.clone())
    monkeypatch.setattr(tensor_fp8, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(tensor_fp8, "declare", lambda session, requests: None)
    monkeypatch.setattr(tensor_fp8, "register_finalizer", lambda session, fn: fn())
    monkeypatch.setattr(sm103, "is_sm103", lambda device: False)

    planned = []

    def fake_plan(query):
        planned.append(query)
        return SimpleNamespace(handle=99, request=lambda **kwargs: SimpleNamespace(**kwargs))

    monkeypatch.setattr(tensor_fp8.blockscaled, "plan", fake_plan)
    monkeypatch.setattr(block_fp8, "_workspace_bytes", lambda plan: 0)

    scaled_mm_calls = []
    block_fp8_calls = []

    def fake_scaled_mm(source, weight, unit_scale, output_scale, out):
        scaled_mm_calls.append((source.clone(), weight, unit_scale.clone(), output_scale.clone()))
        out.copy_((source.float() @ weight.float().T) * output_scale)

    def fake_block_fp8(quantized, act_scales, values, weight_scales, out, workspace, handle):
        block_fp8_calls.append((quantized.clone(), act_scales.clone(), weight_scales.clone(), handle))
        row_scale = weight_scales[:, 0].repeat_interleave(128).unsqueeze(0)
        out.copy_((quantized.float() @ values.float().T) * row_scale)

    monkeypatch.setattr(tensor_fp8, "_scaled_mm_out", fake_scaled_mm)
    monkeypatch.setattr(block_fp8, "_project_out", fake_block_fp8)

    g = torch.Generator().manual_seed(314)
    w = torch.randn((256, 256), generator=g).mul(4).to(torch.float8_e4m3fn)
    input_scale = torch.tensor(0.25, dtype=torch.float32)
    block_scale = torch.empty((2, 2), dtype=torch.float32)
    block_scale[0] = 0.01 * 0.25
    block_scale[1] = 0.03 * 0.25
    packed = TensorFP8LinearWeight(
        values=w,
        scale_mma=torch.full((2, 2, 32, 4, 4), 127, dtype=torch.uint8),
        block_scale=block_scale,
        output_scale=torch.ones((1,), dtype=torch.float32),
        in_features=256,
        padded_in_features=256,
        out_features=256,
    )
    weight = TensorFP8Weight(packed, input_scale, per_block_scale=True)
    source = torch.randn((rows, 256), generator=g, dtype=torch.bfloat16)
    output = torch.empty((rows, 256), dtype=torch.bfloat16)
    proj = TensorFP8Projection(source, weight, output, session=None, name="test.per_block")
    if functional:
        proj.functional(session=None)

    actual = proj(source)
    quantized = (source.float() / input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    expected = torch.cat((
        (quantized.float() @ w[:128].float().T) * (0.01 * 0.25),
        (quantized.float() @ w[128:].float().T) * (0.03 * 0.25),
    ), dim=-1).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    if rows >= 128:
        assert proj.use_scaled_mm is True
        assert len(scaled_mm_calls) == 1 and not block_fp8_calls
        assert scaled_mm_calls[0][2].shape == (rows, 1)
        assert scaled_mm_calls[0][3].shape == (1, 256)
        assert not planned
    else:
        assert proj.use_scaled_mm is False
        assert len(block_fp8_calls) == 1 and not scaled_mm_calls
        assert len(planned) == 1 and planned[0].recipe == "block_fp8"
        assert block_fp8_calls[0][1].shape == (rows, 2)
        assert block_fp8_calls[0][3] == 99


def test_dflash2_decoded_nvfp4_unswizzles_6d_cute_scale_mma():
    from b12x._lib.intrinsics.reference import as_grouped_scale_view, swizzle_block_scale
    from tests.components.test_dflash2_nvfp4_cuda import decoded_nvfp4

    g = torch.Generator().manual_seed(77)
    n, k = 192, 256
    # Encode +1.0 in every E2M1 nibble (code 2 -> magnitude 1.0, sign +1 -> byte 0x22).
    packed_values = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
    raw_scales = (torch.rand((n, k // 16), generator=g) * 3.5 + 0.25).to(torch.float8_e4m3fn)
    swizzled = swizzle_block_scale(raw_scales)
    scale_mma = as_grouped_scale_view(swizzled.view(1, -1), n, k)
    assert scale_mma.ndim == 6
    gain = torch.tensor(0.5, dtype=torch.float32)

    fake_weight = SimpleNamespace(
        values=packed_values,
        scale_mma=scale_mma,
        global_scale=gain,
        in_features=k,
    )
    decoded = decoded_nvfp4(fake_weight)
    expected = (raw_scales.float() * 0.5).repeat_interleave(16, dim=-1).bfloat16()
    assert torch.equal(decoded, expected)
