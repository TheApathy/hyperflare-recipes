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


def test_load_tensor_fp8_group_epilogue_scales_uses_scalar_path_and_preserves_exact_bits(monkeypatch):
    g = torch.Generator().manual_seed(42)
    w_qkv = torch.randn((256, 256), generator=g).mul(10).to(torch.float8_e4m3fn)
    w_z = torch.randn((128, 256), generator=g).mul(10).to(torch.float8_e4m3fn)
    w_q = torch.randn((512, 256), generator=g).mul(10).to(torch.float8_e4m3fn)
    w_k = torch.randn((128, 256), generator=g).mul(10).to(torch.float8_e4m3fn)
    w_v = torch.randn((128, 256), generator=g).mul(10).to(torch.float8_e4m3fn)
    input_scale = torch.tensor(0.11216518, dtype=torch.float32)
    ws_qkv = torch.tensor(0.0009722, dtype=torch.float32)
    ws_z = torch.tensor(0.0005318, dtype=torch.float32)
    ws_q = torch.tensor(0.0007000, dtype=torch.float32)
    ws_k = torch.tensor(0.0005000, dtype=torch.float32)
    ws_v = torch.tensor(0.0014000, dtype=torch.float32)
    sources = {
        "qkv.weight": w_qkv, "qkv.weight_scale": ws_qkv, "qkv.input_scale": input_scale,
        "z.weight": w_z, "z.weight_scale": ws_z, "z.input_scale": input_scale.clone(),
        "q.weight": w_q, "q.weight_scale": ws_q, "q.input_scale": input_scale.clone(),
        "k.weight": w_k, "k.weight_scale": ws_k, "k.input_scale": input_scale.clone(),
        "v.weight": w_v, "v.weight_scale": ws_v, "v.input_scale": input_scale.clone(),
    }
    quant = {k: {"quant_algo": "FP8"} for k in ("qkv", "z", "q", "k", "v")}
    loader = _mock_loader(monkeypatch, sources, quant)

    qkvz = loader.load_linear_group(("qkv", "z"), epilogue_scales=True)
    assert isinstance(qkvz, TensorFP8Weight)
    assert qkvz.per_block_scale is False
    assert qkvz.partition_scale_ratios is not None
    assert len(qkvz.partition_scale_ratios) == 2
    assert qkvz.partition_scale_ratios[0] == 1.0
    assert qkvz.partition_scale_ratios[1] == pytest.approx(float((ws_z / ws_qkv).item()), rel=1e-6)
    assert torch.equal(qkvz.packed.values[:256].view(torch.uint8), w_qkv.view(torch.uint8))
    assert torch.equal(qkvz.packed.values[256:].view(torch.uint8), w_z.view(torch.uint8))
    torch.testing.assert_close(qkvz.packed.output_scale, (ws_qkv * input_scale).reshape(1))

    qgkv_parts = ("q", "q", "q", "q", "k", "v")
    qgkv_ranges = ((0, 128), (256, 384), (128, 256), (384, 512), None, None)
    qgkv = loader.load_linear_group(qgkv_parts, row_ranges=qgkv_ranges, epilogue_scales=True)
    assert isinstance(qgkv, TensorFP8Weight)
    assert qgkv.per_block_scale is False
    assert qgkv.partition_scale_ratios is not None
    assert qgkv.partition_scale_ratios[:4] == (1.0, 1.0, 1.0, 1.0)
    assert qgkv.partition_scale_ratios[4] == pytest.approx(float((ws_k / ws_q).item()), rel=1e-6)
    assert qgkv.partition_scale_ratios[5] == pytest.approx(float((ws_v / ws_q).item()), rel=1e-6)
    torch.testing.assert_close(qgkv.packed.output_scale, (ws_q * input_scale).reshape(1))
    assert torch.equal(qgkv.packed.values[:128].view(torch.uint8), w_q[0:128].view(torch.uint8))
    assert torch.equal(qgkv.packed.values[128:256].view(torch.uint8), w_q[256:384].view(torch.uint8))
    assert torch.equal(qgkv.packed.values[512:640].view(torch.uint8), w_k.view(torch.uint8))
    assert torch.equal(qgkv.packed.values[640:].view(torch.uint8), w_v.view(torch.uint8))


@pytest.mark.parametrize("ratio", [0.1, 9.0])
def test_load_tensor_fp8_group_epilogue_scales_falls_back_to_per_block_outside_safe_range(monkeypatch, ratio):
    g = torch.Generator().manual_seed(99)
    w_a = torch.randn((128, 256), generator=g).mul(6).to(torch.float8_e4m3fn)
    w_b = torch.randn((128, 256), generator=g).mul(6).to(torch.float8_e4m3fn)
    w_short = torch.randn((64, 256), generator=g).mul(6).to(torch.float8_e4m3fn)
    input_scale = torch.tensor(0.05, dtype=torch.float32)
    ws_a = torch.tensor(0.01, dtype=torch.float32)
    ws_b = torch.tensor(0.01 * ratio, dtype=torch.float32)
    sources = {
        "a.weight": w_a, "a.weight_scale": ws_a, "a.input_scale": input_scale,
        "b.weight": w_b, "b.weight_scale": ws_b, "b.input_scale": input_scale.clone(),
        "s.weight": w_short, "s.weight_scale": ws_b, "s.input_scale": input_scale.clone(),
    }
    quant = {k: {"quant_algo": "FP8"} for k in ("a", "b", "s")}
    loader = _mock_loader(monkeypatch, sources, quant)

    weight = loader.load_linear_group(("a", "b"), epilogue_scales=True)
    assert weight.per_block_scale is True
    assert weight.partition_scale_ratios is None
    assert float(weight.packed.output_scale.item()) == 1.0
    torch.testing.assert_close(weight.packed.block_scale[:1], torch.full((1, 2), float(ws_a * input_scale)))
    torch.testing.assert_close(weight.packed.block_scale[1:], torch.full((1, 2), float(ws_b * input_scale)))

    with pytest.raises(ValueError, match="128-aligned rows and columns"):
        loader.load_linear_group(("a", "s"), epilogue_scales=True)


@pytest.mark.parametrize("rows", [8, 128])
@pytest.mark.parametrize("functional", [False, True])
def test_tensor_fp8_projection_epilogue_scales_dispatches_scalar_mm_and_plain_tensor_fp8(monkeypatch, rows, functional):
    from b12x.gemm.blockscaled._linear import TensorFP8LinearWeight

    monkeypatch.setattr(tensor_fp8, "persistent_copy", lambda tensor: tensor.clone())
    monkeypatch.setattr(tensor_fp8, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(tensor_fp8, "declare", lambda session, requests: None)

    planned = []
    mm_calls = []
    scaled_mm_calls = []

    def fake_query_from_call(quantized, packed):
        return SimpleNamespace(recipe="tensor_fp8", rows=quantized.shape[0], out_features=packed.out_features)

    def fake_plan(query):
        planned.append(query)
        return SimpleNamespace(handle=55, request=lambda **kwargs: SimpleNamespace(**kwargs))

    def fake_mm(quantized, packed, *, plan=None):
        mm_calls.append((quantized.clone(), packed.output_scale.clone(), plan.handle))
        return ((quantized.float() @ packed.values.float().T) * packed.output_scale).bfloat16()

    def fake_scaled_mm(source, weight, unit_scale, output_scale, out):
        scaled_mm_calls.append((source.clone(), weight, unit_scale.clone(), output_scale.clone()))
        out.copy_((source.float() @ weight.float().T) * output_scale)

    monkeypatch.setattr(tensor_fp8.blockscaled, "query_from_call", fake_query_from_call)
    monkeypatch.setattr(tensor_fp8.blockscaled, "plan", fake_plan)
    monkeypatch.setattr(tensor_fp8.blockscaled, "mm", fake_mm)
    monkeypatch.setattr(tensor_fp8, "_scaled_mm_out", fake_scaled_mm)

    g = torch.Generator().manual_seed(777)
    w = torch.randn((256, 256), generator=g).mul(4).to(torch.float8_e4m3fn)
    input_scale = torch.tensor(0.25, dtype=torch.float32)
    ws_a, ws_b = 0.01, 0.025
    ratio_b = ws_b / ws_a
    packed = TensorFP8LinearWeight(
        values=w,
        scale_mma=torch.full((2, 2, 32, 4, 4), 127, dtype=torch.uint8),
        block_scale=torch.ones((2, 2), dtype=torch.float32),
        output_scale=torch.tensor([ws_a * 0.25], dtype=torch.float32),
        in_features=256,
        padded_in_features=256,
        out_features=256,
    )
    weight = TensorFP8Weight(packed, input_scale, per_block_scale=False, partition_scale_ratios=(1.0, ratio_b))
    source = torch.randn((rows, 256), generator=g, dtype=torch.bfloat16)
    output = torch.empty((rows, 256), dtype=torch.bfloat16)
    proj = TensorFP8Projection(source, weight, output, session=None, name="test.epilogue")
    if functional:
        proj.functional(session=None)

    assert proj.per_block_scale is False
    actual = proj(source)
    part_a, part_b = actual.split((128, 128), dim=-1)
    scaled_actual = torch.cat((part_a, (part_b.float() * ratio_b).bfloat16()), dim=-1)

    quantized = (source.float() / input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    expected = torch.cat((
        ((quantized.float() @ w[:128].float().T) * (ws_a * 0.25)).bfloat16(),
        (((quantized.float() @ w[128:].float().T) * (ws_a * 0.25)).bfloat16().float() * ratio_b).bfloat16(),
    ), dim=-1)
    torch.testing.assert_close(scaled_actual, expected, rtol=0, atol=0)

    if rows >= 128:
        assert proj.use_scaled_mm is True
        assert len(scaled_mm_calls) == 1 and not mm_calls and not planned
        assert scaled_mm_calls[0][2].shape == (1,)
        assert scaled_mm_calls[0][3].shape == (1,)
    else:
        assert proj.use_scaled_mm is False
        assert len(mm_calls) == 1 and not scaled_mm_calls
        assert len(planned) == 1 and planned[0].recipe == "tensor_fp8"


def test_tensor_fp8_weight_and_epilogue_scale_validation_and_single_specialization(monkeypatch):
    from hyperflare_recipes.components import gated_norm, gdn_recovery
    from hyperflare_recipes.components.head_norm_rope import qk_head_norm_rope_kv_write

    dummy_packed = SimpleNamespace(in_features=128, out_features=128)
    scale = torch.tensor(0.1, dtype=torch.float32)
    with pytest.raises(ValueError, match="cannot combine per_block_scale"):
        TensorFP8Weight(dummy_packed, scale, per_block_scale=True, partition_scale_ratios=(1.0, 2.0))
    for bad in ((), (0.0,), (-1.0,), (float("nan"),), (float("inf"),), (True,)):
        with pytest.raises(ValueError, match="partition_scale_ratios"):
            TensorFP8Weight(dummy_packed, scale, partition_scale_ratios=bad)

    # PreparedGatedRMSNorm: distinct non-unit z_scale values produce identical Triton specialization options.
    gn_warmups = []
    monkeypatch.setattr(gated_norm, "warmup_triton", lambda kernel, args, grid, **opts: gn_warmups.append((kernel, args, opts)) or object())
    h = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
    g = torch.zeros_like(h)
    w = torch.ones((128,), dtype=torch.bfloat16)
    out = torch.zeros_like(h)
    live = torch.tensor([4], dtype=torch.int32)
    n1 = gated_norm.PreparedGatedRMSNorm(h, g, w, out, live, eps=1e-6, activation="silu", z_scale=0.53)
    n2 = gated_norm.PreparedGatedRMSNorm(h, g, w, out, live, eps=1e-6, activation="silu", z_scale=1.97)
    assert gn_warmups[0][2] == gn_warmups[1][2]
    assert gn_warmups[0][2]["HAS_GATE_SCALE"] is True
    assert gn_warmups[0][1][6].shape == (1,) and gn_warmups[0][1][6].dtype == torch.float32
    assert float(gn_warmups[0][1][6].item()) == pytest.approx(0.53)
    assert float(gn_warmups[1][1][6].item()) == pytest.approx(1.97)
    n1.functional()
    assert n1.gate_scale.shape == (1,) and float(n1.gate_scale.item()) == pytest.approx(0.53)
    with pytest.raises(ValueError, match="z_scale"):
        gated_norm.PreparedGatedRMSNorm(h, g, w, out, live, eps=1e-6, z_scale=0.0)
    with pytest.raises(ValueError, match="z_scale"):
        gated_norm.PreparedGatedRMSNorm(h, g, w, out, live, eps=1e-6, z_scale=torch.ones((2,), dtype=torch.float32))

    # PreparedRecoveredRecurrence: distinct non-unit z_scale values share identical _verify_gated options.
    rec_warmups = []
    monkeypatch.setattr(gdn_recovery, "warmup_triton", lambda kernel, args, grid, **opts: rec_warmups.append((kernel, args, opts)) or object())
    state = torch.empty((2, 3, 128, 128), dtype=torch.float32)
    base = dict(
        mixed_qkv=torch.empty((4, 5 * 128), dtype=torch.bfloat16),
        a=torch.empty((4, 3), dtype=torch.bfloat16),
        b=torch.empty((4, 3), dtype=torch.bfloat16),
        A_log=torch.zeros(3), dt_bias=torch.zeros(3), state=state,
        metadata=SimpleNamespace(
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            state_indices=torch.tensor([[1, 0, 0, 0]], dtype=torch.int64),
            num_seqs=torch.tensor([1], dtype=torch.int32),
            num_tokens=torch.tensor([4], dtype=torch.int32),
        ),
        output=torch.empty((4, 3 * 128), dtype=torch.bfloat16),
        records=None, key_heads=1, value_heads=3,
    )
    z = torch.empty((4, 3 * 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="z_scale requires fused GDN output norm"):
        gdn_recovery.PreparedRecoveredRecurrence(**base, z_scale=1.5)
    r1 = gdn_recovery.PreparedRecoveredRecurrence(**base, z=z, norm_weight=w, norm_eps=1e-6, z_scale=0.53)
    r2 = gdn_recovery.PreparedRecoveredRecurrence(**base, z=z, norm_weight=w, norm_eps=1e-6, z_scale=1.97)
    assert rec_warmups[0][2] == rec_warmups[1][2]
    assert rec_warmups[0][2]["HAS_GATE_SCALE"] is True
    assert rec_warmups[0][1][24].shape == (1,) and rec_warmups[0][1][24].dtype == torch.float32
    assert float(rec_warmups[0][1][24].item()) == pytest.approx(0.53)
    assert float(rec_warmups[1][1][24].item()) == pytest.approx(1.97)
    r1.functional()
    assert float(r1.persistent[-1].item()) == pytest.approx(0.53)

    # qk_head_norm_rope_kv_write rejects invalid k_scale / v_scale.
    q = torch.zeros((4, 4, 16), dtype=torch.bfloat16)
    k = torch.zeros((4, 2, 16), dtype=torch.bfloat16)
    v = torch.zeros((4, 2, 16), dtype=torch.bfloat16)
    qw = torch.zeros((16,), dtype=torch.bfloat16)
    kw = torch.zeros((16,), dtype=torch.bfloat16)
    cos = torch.zeros((4, 8), dtype=torch.bfloat16)
    sin = torch.zeros((4, 8), dtype=torch.bfloat16)
    slots = torch.zeros((4,), dtype=torch.int64)
    q_out = torch.zeros((4, 4, 16), dtype=torch.bfloat16)
    kc = torch.zeros((2, 16, 2, 16), dtype=torch.float8_e4m3fn)
    vc = torch.zeros((2, 16, 2, 16), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="k_scale"):
        qk_head_norm_rope_kv_write(q, k, v, qw, kw, cos, sin, slots, q_out, kc, vc, eps=1e-6, k_scale=-0.5)
    with pytest.raises(ValueError, match="v_scale"):
        qk_head_norm_rope_kv_write(None, k, v, None, kw, cos, sin, slots, None, kc, vc, eps=1e-6, v_scale=float("nan"))
    with pytest.raises(ValueError, match="k_scale"):
        qk_head_norm_rope_kv_write(q, k, v, qw, kw, cos, sin, slots, q_out, kc, vc, eps=1e-6,
                                   k_scale=torch.ones((1,), dtype=torch.bfloat16))

    # Non-speculative gdn_decode functional and bound paths scale z when _z_scale_tensor is set.
    from hyperflare_recipes.components import gated_delta

    decode_calls = []
    monkeypatch.setattr(gated_delta, "gdn_decode_out", lambda *args: decode_calls.append(args[3].clone()))
    owner = object.__new__(gated_delta.PreparedGDN)
    owner.tokens, owner.key_heads, owner.value_heads = 2, 1, 3
    owner.mode = "decode"
    owner.module = SimpleNamespace(
        conv_dim=5 * 128, A_log=torch.zeros(3), dt_bias=torch.zeros(3),
        norm=SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-6),
    )
    owner.state = SimpleNamespace(convolution=None, recurrent=None)
    owner.conv_plan = None
    owner.recovered = None
    owner.chunked = None
    owner.recurrent_plan = SimpleNamespace(handle=1)
    owner._z_scale_tensor = torch.tensor([2.5], dtype=torch.float32)
    owner.metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        accepted_tokens=torch.tensor([1], dtype=torch.int32),
        state_indices=torch.tensor([[1]], dtype=torch.int64),
        num_seqs=torch.tensor([1], dtype=torch.int32),
        num_tokens=torch.tensor([2], dtype=torch.int32),
    )
    z_in = torch.full((2, 3 * 128), 0.5, dtype=torch.bfloat16)
    owner._functional_sequence(
        torch.zeros((2, 5 * 128), dtype=torch.bfloat16), z_in,
        torch.zeros((2, 3), dtype=torch.bfloat16), torch.zeros((2, 3), dtype=torch.bfloat16),
    )
    assert len(decode_calls) == 1
    torch.testing.assert_close(decode_calls[0], torch.full((2, 3, 128), 1.25, dtype=torch.bfloat16), rtol=0, atol=0)
    # Functional path must not mutate the caller's z tensor in place.
    torch.testing.assert_close(z_in, torch.full((2, 3 * 128), 0.5, dtype=torch.bfloat16), rtol=0, atol=0)

    # FullAttention.write_cache forwards _k_scale and _v_scale on both full and cache_only paths.
    from hyperflare_recipes.recipes.qwen38_dense import decoder as dense_decoder

    write_calls = []
    monkeypatch.setattr(
        dense_decoder, "qk_head_norm_rope_kv_write",
        lambda *args, **kwargs: write_calls.append((args[0] is None, kwargs["k_scale"], kwargs["v_scale"])),
    )
    for cache_only in (False, True):
        attn = object.__new__(dense_decoder.FullAttention)
        attn.packed = True
        attn.cache_only = cache_only
        attn.tokens, attn.heads, attn.kv_heads, attn.dim = 2, 2, 1, 16
        attn.query_dtype = torch.bfloat16
        attn._qk_norm_zero_centered = True
        attn._k_scale = torch.tensor([0.75], dtype=torch.float32)
        attn._v_scale = torch.tensor([1.5], dtype=torch.float32)
        attn.input_projections = ("qgkv_proj",)
        attn.projections = {"qgkv_proj": lambda x: torch.zeros((2, 2 * 32 + 2 * 16), dtype=torch.bfloat16)}
        attn.canonical = SimpleNamespace(
            q_norm=SimpleNamespace(weight=torch.ones(16), eps=1e-6),
            k_norm=SimpleNamespace(weight=torch.ones(16), eps=1e-6),
        )
        attn.key_cache = torch.zeros((1, 16, 1, 16), dtype=torch.float8_e4m3fn)
        attn.value_cache = torch.zeros_like(attn.key_cache)
        attn.write_cache(
            torch.zeros((2, 16), dtype=torch.bfloat16),
            (torch.zeros((2, 8), dtype=torch.bfloat16), torch.zeros((2, 8), dtype=torch.bfloat16)),
            SimpleNamespace(lengths=torch.tensor([2]), starts=torch.tensor([0])),
            slots=torch.tensor([0, 1], dtype=torch.int64),
            lengths=torch.tensor([2]),
        )
    assert len(write_calls) == 2
    assert write_calls[0][0] is False and float(write_calls[0][1].item()) == 0.75 and float(write_calls[0][2].item()) == 1.5
    assert write_calls[1][0] is True and float(write_calls[1][1].item()) == 0.75 and float(write_calls[1][2].item()) == 1.5
