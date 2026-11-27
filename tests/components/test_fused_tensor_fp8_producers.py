# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU structural and validation tests for fused Tensor-FP8 activation producers."""

from __future__ import annotations

import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

from hyperflare_recipes.components import (
    block_fp8,
    gated_delta,
    gated_norm,
    gdn_recovery,
    head_gate,
    rms_norm,
    sm103,
    tensor_fp8,
)
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight
from hyperflare_recipes.recipes.qwen38_dense import decoder as dense_decoder


def _make_tensor_fp8_weight(out_features=256, in_features=256, *, input_scale=0.25, per_block_scale=False, seed=11):
    from b12x.gemm.blockscaled._linear import TensorFP8LinearWeight

    g = torch.Generator().manual_seed(seed)
    w = torch.randn((out_features, in_features), generator=g).mul(4).to(torch.float8_e4m3fn)
    block_scale = torch.full((out_features // 128, in_features // 128), 0.02 * input_scale, dtype=torch.float32)
    packed = TensorFP8LinearWeight(
        values=w,
        scale_mma=torch.full((out_features // 128, in_features // 128, 32, 4, 4), 127, dtype=torch.uint8),
        block_scale=block_scale,
        output_scale=torch.tensor([1.0 if per_block_scale else 0.02 * input_scale], dtype=torch.float32),
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
    )
    return TensorFP8Weight(packed, torch.tensor(input_scale, dtype=torch.float32), per_block_scale=per_block_scale)


@pytest.mark.parametrize("rows", [8, 128])
@pytest.mark.parametrize("per_block_scale", [False, True])
@pytest.mark.parametrize("functional", [False, True])
def test_tensor_fp8_projection_accepts_prequantized_fp8_without_requantizing(
    monkeypatch, rows, per_block_scale, functional
):
    monkeypatch.setattr(tensor_fp8, "persistent_copy", lambda tensor: tensor.clone())
    monkeypatch.setattr(tensor_fp8, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(tensor_fp8, "declare", lambda session, requests: None)
    monkeypatch.setattr(tensor_fp8, "register_finalizer", lambda session, fn: fn())
    monkeypatch.setattr(sm103, "is_sm103", lambda device: False)
    monkeypatch.setattr(tensor_fp8.blockscaled, "query_from_call", lambda q, p: SimpleNamespace(recipe="tensor_fp8"))
    monkeypatch.setattr(
        tensor_fp8.blockscaled, "plan",
        lambda query: SimpleNamespace(handle=42, request=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    monkeypatch.setattr(block_fp8, "_workspace_bytes", lambda plan: 0)

    seen_inputs = []

    def fake_scaled_mm(source, weight, unit_scale, output_scale, out):
        seen_inputs.append(source)
        out.copy_((source.float() @ weight.float().T) * output_scale)

    def fake_block_fp8(quantized, act_scales, values, weight_scales, out, workspace, handle):
        seen_inputs.append(quantized)
        row_scale = weight_scales[:, 0].repeat_interleave(128).unsqueeze(0)
        out.copy_((quantized.float() @ values.float().T) * row_scale)

    def fake_mm(quantized, packed, *, plan=None):
        seen_inputs.append(quantized)
        return ((quantized.float() @ packed.values.float().T) * packed.output_scale).bfloat16()

    monkeypatch.setattr(tensor_fp8, "_scaled_mm_out", fake_scaled_mm)
    monkeypatch.setattr(block_fp8, "_project_out", fake_block_fp8)
    monkeypatch.setattr(tensor_fp8.blockscaled, "mm", fake_mm)

    weight = _make_tensor_fp8_weight(per_block_scale=per_block_scale)
    g = torch.Generator().manual_seed(71)
    bf16_source = torch.randn((rows, 256), generator=g, dtype=torch.bfloat16)
    fp8_source = (bf16_source.float() / weight.input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    output = torch.empty((rows, 256), dtype=torch.bfloat16)

    proj = TensorFP8Projection(bf16_source, weight, output, session=None, name="test.prequant")
    if functional:
        proj.functional(session=None)
    else:
        proj.quantized.view(torch.uint8).fill_(0x5A)

    expected = proj(bf16_source).clone()
    seen_inputs.clear()
    if not functional:
        proj.quantized.view(torch.uint8).fill_(0x5A)

    actual = proj(fp8_source)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(seen_inputs) == 1
    assert seen_inputs[0] is fp8_source
    if not functional:
        # Bound pre-quantized call must bypass copying into self.quantized.
        assert (proj.quantized.view(torch.uint8) == 0x5A).all()

    # Validation guards.
    with pytest.raises(ValueError, match="contiguous"):
        proj(fp8_source.t().contiguous().t() if rows == 256 else torch.empty((rows, 512), dtype=torch.float8_e4m3fn)[:, :256])
    with pytest.raises(ValueError, match="BF16 or pre-quantized FP8"):
        proj(bf16_source.float())
    with pytest.raises(ValueError, match="shape or device"):
        proj(fp8_source[:rows - 1])
    with pytest.raises(ValueError, match="shape or device"):
        proj(torch.empty_like(fp8_source, device="meta"))


def test_gated_norm_tensor_fp8_specialization_functional_and_validation(monkeypatch):
    warmups = []
    monkeypatch.setattr(
        gated_norm, "warmup_triton",
        lambda kernel, args, grid, **opts: warmups.append((kernel, args, grid, opts)) or object(),
    )
    monkeypatch.setattr(gated_norm, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(gated_norm, "record_numeric_tensor", lambda t: None)

    rows, heads, dim = 4, 4, 128
    hidden = torch.zeros((rows, heads, dim), dtype=torch.bfloat16)
    gate = torch.zeros_like(hidden)
    weight = torch.ones((dim,), dtype=torch.float32)
    live = torch.tensor([3], dtype=torch.int32)
    fp8_out = torch.empty((rows, heads * dim), dtype=torch.float8_e4m3fn)
    scale_a = torch.tensor(0.05, dtype=torch.float32)
    scale_b = torch.tensor(0.20, dtype=torch.float32)

    op_a = gated_norm.PreparedGatedRMSNorm(
        hidden, gate, weight, None, live, eps=1e-6,
        round_normalized=True, activation="silu",
        fp8_output=fp8_out, fp8_input_scale=scale_a,
    )
    op_b = gated_norm.PreparedGatedRMSNorm(
        hidden, gate, weight, None, live, eps=1e-6,
        round_normalized=True, activation="silu",
        fp8_output=fp8_out, fp8_input_scale=scale_b,
    )
    assert warmups[0][0] is gated_norm._gated_rms_norm_tensor_fp8
    assert warmups[0][3] == warmups[1][3]
    assert warmups[0][3]["WRITE_BF16"] is False
    # Never pass None pointer operands to Triton kernels.
    assert all(arg is not None for arg in warmups[0][1])
    assert warmups[0][1][3] is fp8_out
    assert warmups[0][1][7] is fp8_out
    assert warmups[0][1][8].shape == (1,) and float(warmups[0][1][8].item()) == pytest.approx(0.05)

    # Functional mode releases preparation buffers and allocates contiguous FP8 output.
    refs = [weakref.ref(t) for t in (hidden, gate, fp8_out)]
    assert op_a.functional(dynamic_live=True) is op_a
    del op_b, warmups
    hidden2 = torch.ones((rows, heads, dim), dtype=torch.bfloat16)
    gate2 = torch.ones_like(hidden2)
    del hidden, gate, fp8_out
    gc.collect()
    assert all(ref() is None for ref in refs)

    launches = []

    def fake_launch(kernel, compiled, args, grid, **opts):
        launches.append((kernel, args, opts))
        args[7].view(torch.uint8).fill_(7)

    monkeypatch.setattr(gated_norm, "launch_triton", fake_launch)
    result = op_a(hidden2, gate2, live=live)
    assert result.dtype == torch.float8_e4m3fn
    assert result.shape == (rows, heads * dim)
    assert (result.view(torch.uint8) == 7).all()
    assert all(arg is not None for arg in launches[0][1])
    assert launches[0][1][3] is result and launches[0][1][7] is result

    # Validation guards.
    fp8_valid = torch.empty((rows, heads * dim), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="both fp8_output and fp8_input_scale"):
        gated_norm.PreparedGatedRMSNorm(hidden2, gate2, weight, None, live, eps=1e-6, fp8_output=fp8_valid)
    with pytest.raises(ValueError, match="both fp8_output and fp8_input_scale"):
        gated_norm.PreparedGatedRMSNorm(hidden2, gate2, weight, None, live, eps=1e-6, fp8_input_scale=scale_a)
    with pytest.raises(ValueError, match="fp8_input_scale"):
        gated_norm.PreparedGatedRMSNorm(hidden2, gate2, weight, None, live, eps=1e-6, fp8_output=fp8_valid, fp8_input_scale=0.0)
    with pytest.raises(ValueError, match="contiguous FP8"):
        gated_norm.PreparedGatedRMSNorm(
            hidden2, gate2, weight, None, live, eps=1e-6,
            fp8_output=torch.empty((rows, heads * dim), dtype=torch.bfloat16), fp8_input_scale=scale_a,
        )


def test_gdn_recovery_tensor_fp8_specialization_functional_and_validation(monkeypatch):
    warmups = []
    monkeypatch.setattr(
        gdn_recovery, "warmup_triton",
        lambda kernel, args, grid, **opts: warmups.append((kernel, args, grid, opts)) or object(),
    )
    monkeypatch.setattr(gdn_recovery, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(gdn_recovery, "record_numeric_tensor", lambda t: None)

    tokens, sequences, keys, values, width = 8, 2, 1, 3, 4
    state = torch.empty((4, values, 128, 128), dtype=torch.float32)
    base = dict(
        mixed_qkv=torch.empty((tokens, (2 * keys + values) * 128), dtype=torch.bfloat16),
        a=torch.empty((tokens, values), dtype=torch.bfloat16),
        b=torch.empty((tokens, values), dtype=torch.bfloat16),
        A_log=torch.zeros(values),
        dt_bias=torch.zeros(values),
        state=state,
        metadata=SimpleNamespace(
            query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
            state_indices=torch.tensor([[1, 0, 0, 0], [2, 0, 0, 0]], dtype=torch.int64),
            num_seqs=torch.tensor([2], dtype=torch.int32),
            num_tokens=torch.tensor([8], dtype=torch.int32),
        ),
        records=None,
        key_heads=keys,
        value_heads=values,
    )
    z = torch.empty((tokens, values * 128), dtype=torch.bfloat16)
    w = torch.ones((128,), dtype=torch.float32)
    fp8_out = torch.empty((tokens, values * 128), dtype=torch.float8_e4m3fn)
    bf16_out = torch.empty((tokens, values * 128), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="fp8_input_scale requires fused GDN output norm"):
        gdn_recovery.PreparedRecoveredRecurrence(**base, output=fp8_out, fp8_input_scale=0.1)
    with pytest.raises(ValueError, match="contiguous output"):
        gdn_recovery.PreparedRecoveredRecurrence(
            **base, output=bf16_out, z=z, norm_weight=w, norm_eps=1e-6, fp8_input_scale=0.1,
        )
    with pytest.raises(ValueError, match="contiguous output"):
        gdn_recovery.PreparedRecoveredRecurrence(
            **base, output=fp8_out, z=z, norm_weight=w, norm_eps=1e-6,
        )

    r1 = gdn_recovery.PreparedRecoveredRecurrence(
        **base, output=fp8_out, z=z, norm_weight=w, norm_eps=1e-6,
        norm_activation="silu", z_scale=0.53, fp8_input_scale=torch.tensor(0.08, dtype=torch.float32),
    )
    r2 = gdn_recovery.PreparedRecoveredRecurrence(
        **base, output=fp8_out, z=z, norm_weight=w, norm_eps=1e-6,
        norm_activation="silu", z_scale=1.97, fp8_input_scale=torch.tensor(0.32, dtype=torch.float32),
    )
    assert warmups[0][0] is gdn_recovery._verify_gated.fn
    assert warmups[0][3] == warmups[1][3]
    assert warmups[0][3]["HAS_FP8_OUTPUT"] is True
    assert warmups[0][3]["HAS_GATE_SCALE"] is True
    assert all(arg is not None for arg in warmups[0][1])
    assert float(warmups[0][1][24].item()) == pytest.approx(0.53)
    assert float(warmups[0][1][25].item()) == pytest.approx(0.08)

    out_ref = weakref.ref(fp8_out)
    r1.functional()
    assert float(r1.persistent[-1].item()) == pytest.approx(0.53)
    assert float(r1.fp8_scale.item()) == pytest.approx(0.08)
    del r2, warmups, fp8_out
    gc.collect()
    assert out_ref() is None

    launches = []

    def fake_launch(kernel, compiled, args, grid, **opts):
        launches.append((kernel, args, opts))
        args[9].view(torch.uint8).fill_(11)

    monkeypatch.setattr(gdn_recovery, "launch_triton", fake_launch)
    result = r1(base["mixed_qkv"], base["a"], base["b"], z=z)
    assert result.dtype == torch.float8_e4m3fn
    assert result.shape == (tokens, values * 128)
    assert (result.view(torch.uint8) == 11).all()
    assert all(arg is not None for arg in launches[0][1])


def test_prepared_gdn_wires_fused_tensor_fp8_producers_and_routes_fp8_source(monkeypatch):
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    monkeypatch.setattr(sm103, "is_sm103", lambda device: False)
    monkeypatch.setattr(gated_delta, "UnquantizedProjection", lambda inputs, weight, output, **kw: SimpleNamespace(inputs=inputs, output=output, functional=lambda **k: SimpleNamespace()))
    monkeypatch.setattr(gated_delta, "prepare_sequence_binding", lambda *args, **kw: SimpleNamespace(scratch=torch.empty(0, dtype=torch.uint8)))
    monkeypatch.setattr(gated_delta.short_conv, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(gated_delta.short_conv, "invocation_from_tensors", lambda **kw: kw)
    monkeypatch.setattr(gated_delta.short_conv, "plan", lambda caps, **kw: SimpleNamespace(caps=caps))
    monkeypatch.setattr(gated_delta.gdn_prefill, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(gated_delta.gdn_prefill, "invocation_from_tensors", lambda **kw: kw)
    monkeypatch.setattr(gated_delta.gdn_prefill, "plan", lambda caps, **kw: SimpleNamespace(caps=caps))
    class _StubTensorFP8Projection(TensorFP8Projection):
        def __init__(self, inputs, weight, output, **kw):
            self.inputs, self.weight, self.output = inputs, weight, output

    monkeypatch.setattr(gated_delta, "TensorFP8Projection", _StubTensorFP8Projection)

    norm_calls = []
    rec_calls = []
    monkeypatch.setattr(gated_delta, "PreparedGatedRMSNorm", lambda *args, **kw: norm_calls.append((args, kw)) or SimpleNamespace())
    monkeypatch.setattr(gated_delta, "PreparedRecoveredRecurrence", lambda *args, **kw: rec_calls.append(kw) or SimpleNamespace())

    fake_device = torch.device("cpu")
    module = SimpleNamespace(
        num_k_heads=16, num_v_heads=48, head_k_dim=128, head_v_dim=128,
        conv_dim=10240, conv_kernel_size=4, hidden_size=128, activation="silu",
        conv1d=SimpleNamespace(weight=torch.zeros((10240, 1, 4), dtype=torch.bfloat16), bias=None),
        A_log=torch.zeros((48,), dtype=torch.float32),
        dt_bias=torch.zeros((48,), dtype=torch.bfloat16),
        norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.float32), variance_epsilon=1e-6, activation="silu"),
    )
    source = torch.zeros((8, 128), dtype=torch.bfloat16)
    scratch = gated_delta.GDNScratch.allocate(8, fake_device, hidden_size=128)
    state = gated_delta.GDNState.allocate(4, fake_device, speculative_tokens=7)
    metadata = DeltaMetadata.allocate(2, fake_device, verification_columns=4)
    out_weight = _make_tensor_fp8_weight(out_features=128, in_features=6144, input_scale=0.125)
    projections = {
        "in_proj_qkvz": _make_tensor_fp8_weight(out_features=16384, in_features=128, input_scale=0.25),
        "in_proj_ba": torch.empty((96, 128), dtype=torch.bfloat16),
        "out_proj": out_weight,
    }

    class _FakeCudaDevice:
        type = "cuda"

        def __eq__(self, other):
            return other == fake_device or isinstance(other, _FakeCudaDevice)

    fake_cuda = _FakeCudaDevice()
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: fake_cuda))

    # Prefill wires PreparedGatedRMSNorm with output=None, fp8_output=scratch.gated_fp8, fp8_input_scale=out_weight.input_scale.
    gdn_prefill = gated_delta.PreparedGDN(
        module, projections, source, scratch, state, metadata,
        mode="prefill", session=None, name="layer0.prefill",
    )
    assert gdn_prefill.gated_fp8 is scratch.gated_fp8
    assert norm_calls[0][0][3] is None
    assert norm_calls[0][1]["fp8_output"] is scratch.gated_fp8
    assert norm_calls[0][1]["fp8_input_scale"] is out_weight.input_scale

    # Verify (records != None) wires PreparedRecoveredRecurrence with FP8 output and input_scale.
    records = gdn_recovery.GDNLayerRecords.allocate((0,), 2, fake_device, key_heads=16, value_heads=48, width=4)[0]
    gdn_verify = gated_delta.PreparedGDN(
        module, projections, source, scratch, state, metadata,
        mode="decode", session=None, name="layer0.verify", records=records,
    )
    assert gdn_verify.gated_fp8 is scratch.gated_fp8
    assert rec_calls[0]["output"] is scratch.gated_fp8
    assert rec_calls[0]["fp8_input_scale"] is out_weight.input_scale

    # In-place single-token decode also wires PreparedRecoveredRecurrence with FP8 output.
    meta_1 = DeltaMetadata.allocate(1, fake_device, verification_columns=1)
    gdn_inplace = gated_delta.PreparedGDN(
        module, projections, source[:1], scratch.rows(1), state, meta_1,
        mode="decode", session=None, name="layer0.inplace", in_place=True,
    )
    assert gdn_inplace.gated_fp8 is not None and gdn_inplace.gated_fp8.dtype == torch.float8_e4m3fn
    assert rec_calls[1]["fp8_input_scale"] is out_weight.input_scale

    # Non-speculative gdn_decode (records=None, in_place=False) keeps BF16 output path.
    monkeypatch.setattr(gated_delta.gdn_decode, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(gated_delta.gdn_decode, "invocation_from_tensors", lambda caps, **kw: kw)
    monkeypatch.setattr(gated_delta.gdn_decode, "plan", lambda caps, **kw: SimpleNamespace(caps=caps))
    gdn_decode = gated_delta.PreparedGDN(
        module, projections, source[:1], scratch.rows(1), state, meta_1,
        mode="decode", session=None, name="layer0.decode",
    )
    assert gdn_decode.gated_fp8 is None and gdn_decode.fp8_output_scale is None

    # Functional routing passes fp8_source to TensorFP8Projection in_proj_qkvz and BF16 source to in_proj_ba.
    owner = object.__new__(gated_delta.PreparedGDN)
    owner._functional_requested = owner._functional_ready = True
    owner._has_partitions = False
    owner.world_size = 1
    owner.fused_qkvzba, owner.fused_qkvz = False, True
    owner.parallel_projections = None
    owner.tokens = 2
    seen = {}

    class _DummyTensorFP8Proj(_StubTensorFP8Projection):
        def __init__(self, key):
            self.key = key

        def __call__(self, x):
            seen[self.key] = x
            if self.key == "in_proj_qkvz":
                return torch.zeros((2, 16384), dtype=torch.bfloat16)
            return x

    def _record_ba(x):
        seen["in_proj_ba"] = x
        return torch.zeros((2, 96), dtype=torch.bfloat16)

    owner.projections = {
        "in_proj_qkvz": _DummyTensorFP8Proj("in_proj_qkvz"),
        "in_proj_ba": _record_ba,
        "out_proj": _DummyTensorFP8Proj("out_proj"),
    }
    fp8_gated = torch.zeros((2, 6144), dtype=torch.float8_e4m3fn)
    owner._functional_sequence = lambda projected, z, a, b, *, records=None: (fp8_gated, None)

    bf16_in = torch.zeros((2, 128), dtype=torch.bfloat16)
    fp8_in = torch.zeros((2, 128), dtype=torch.float8_e4m3fn)
    owner(bf16_in, fp8_source=fp8_in)
    assert seen["in_proj_qkvz"] is fp8_in
    assert seen["in_proj_ba"] is bf16_in
    assert seen["out_proj"] is fp8_gated


def test_head_gate_fp8_functional_validation_and_full_attention_wiring(monkeypatch):
    warmups = []
    monkeypatch.setattr(
        head_gate, "warmup_triton",
        lambda kernel, args, grid, **opts: warmups.append((kernel, args, grid, opts)) or object(),
    )
    monkeypatch.setattr(head_gate, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(head_gate, "record_numeric_tensor", lambda t: None)

    rows, cols = 8, 6144
    values = torch.zeros((rows, cols), dtype=torch.bfloat16)
    packed = torch.zeros((rows, cols * 2 + 1024), dtype=torch.bfloat16)
    gates = packed[:, cols:2 * cols]
    output = torch.empty((rows, cols), dtype=torch.float8_e4m3fn)
    scale = torch.tensor(0.15, dtype=torch.float32)

    op = head_gate.PreparedHeadGateFP8(values, gates, output, scale)
    assert warmups[0][0] is head_gate._head_gate_fp8.fn
    assert warmups[0][3]["num_warps"] == 4
    assert warmups[0][3]["COLS"] == cols
    assert warmups[0][1][4] == packed.stride(0)

    refs = [weakref.ref(t) for t in (values, packed, output)]
    assert op.functional() is op
    del warmups, values, gates, packed, output
    gc.collect()
    assert all(ref() is None for ref in refs)

    launches = []

    def fake_launch(kernel, compiled, args, grid, **opts):
        launches.append((kernel, args, grid, opts))
        args[2].view(torch.uint8).fill_(19)

    monkeypatch.setattr(head_gate, "launch_triton", fake_launch)
    rt_values = torch.zeros((rows, cols), dtype=torch.bfloat16)
    rt_packed = torch.zeros((rows, cols * 2 + 1024), dtype=torch.bfloat16)
    rt_gates = rt_packed[:, cols:2 * cols]
    out = op(rt_values, rt_gates)
    assert out.dtype == torch.float8_e4m3fn and out.shape == (rows, cols)
    assert (out.view(torch.uint8) == 19).all()
    assert launches[0][0] is head_gate._head_gate_fp8
    assert launches[0][1][4] == rt_packed.stride(0)

    # FullAttention.forward feeds PreparedHeadGateFP8 output straight to o_proj.
    for is_packed in (True, False):
        attn = object.__new__(dense_decoder.FullAttention)
        attn.cache_only = False
        attn.packed = is_packed
        attn.tokens, attn.heads, attn.kv_heads, attn.dim = 4, 2, 1, 16
        attn.attention = lambda q, **kw: torch.zeros((4, 2, 16), dtype=torch.bfloat16)
        attn.attention.gated = False
        attn.write_cache = lambda *a, **kw: (
            torch.zeros((4, 2, 16), dtype=torch.bfloat16),
            torch.zeros((4, 2, 16), dtype=torch.bfloat16),
            torch.tensor([4]),
        )
        attn.output_gate_fp8 = True
        fp8_seen = []
        attn.output_gate = lambda v, g: torch.full(v.shape, 0.5, dtype=torch.float8_e4m3fn)
        attn.projections = {"o_proj": lambda x: fp8_seen.append(x) or torch.zeros((4, 32), dtype=torch.bfloat16)}
        attn.forward(
            torch.zeros((4, 32), dtype=torch.float8_e4m3fn),
            (None, None),
            metadata=SimpleNamespace(page_table=None, query_start_loc=None),
        )
        assert len(fp8_seen) == 1
        assert fp8_seen[0].dtype == torch.float8_e4m3fn
        assert fp8_seen[0].shape == (4, 32) and fp8_seen[0].is_contiguous()


@pytest.mark.parametrize("add_residual", [False, True])
@pytest.mark.parametrize("write_bf16", [False, True])
def test_rms_norm_fp8_specialization_functional_and_validation(monkeypatch, add_residual, write_bf16):
    warmups = []
    monkeypatch.setattr(
        rms_norm, "warmup_triton",
        lambda kernel, args, grid, **opts: warmups.append((kernel, args, grid, opts)) or object(),
    )
    monkeypatch.setattr(rms_norm, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(rms_norm, "record_numeric_tensor", lambda t: None)

    rows, hidden = 8, 5120
    source = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    residual = torch.zeros_like(source) if add_residual else None
    weight = torch.zeros((hidden,), dtype=torch.float32)
    bf16_out = torch.empty_like(source) if write_bf16 else None
    fp8_out = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn)

    op1 = rms_norm.PreparedRMSNormFP8(
        source, weight, fp8_out, torch.tensor(0.10, dtype=torch.float32),
        eps=1e-6, bf16_output=bf16_out, zero_centered=True, residual=residual,
    )
    op2 = rms_norm.PreparedRMSNormFP8(
        source, weight, fp8_out, torch.tensor(0.45, dtype=torch.float32),
        eps=1e-6, bf16_output=bf16_out, zero_centered=True, residual=residual,
    )
    assert warmups[0][0] is rms_norm._rms_norm_fp8_kernel.fn
    assert warmups[0][3] == warmups[1][3]
    assert warmups[0][3]["BLOCK_H"] == 8192
    assert warmups[0][3]["num_warps"] == 8
    assert warmups[0][3]["ADD_RESIDUAL"] is add_residual
    assert warmups[0][3]["WRITE_BF16"] is write_bf16
    assert all(arg is not None for arg in warmups[0][1])
    if not write_bf16:
        assert warmups[0][1][3] is fp8_out
    if not add_residual:
        assert warmups[0][1][1] is source

    # Functional mode releases preparation buffers.
    held = [source, fp8_out]
    if residual is not None:
        held.append(residual)
    if bf16_out is not None:
        held.append(bf16_out)
    refs = [weakref.ref(t) for t in held]
    assert op1.functional() is op1
    del op2, warmups, held, source, residual, bf16_out, fp8_out
    gc.collect()
    assert all(ref() is None for ref in refs)

    launches = []

    def fake_launch(kernel, compiled, args, grid, **opts):
        launches.append((kernel, args, opts))
        if opts["WRITE_BF16"]:
            args[3].fill_(2.0)
        args[4].view(torch.uint8).fill_(13)

    monkeypatch.setattr(rms_norm, "launch_triton", fake_launch)
    rt_src = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    rt_res = torch.zeros_like(rt_src) if add_residual else None
    result = op1(rt_src, rt_res)
    assert all(arg is not None for arg in launches[0][1])
    if write_bf16:
        bf16_r, fp8_r = result
        assert bf16_r.dtype == torch.bfloat16 and (bf16_r == 2.0).all()
        assert fp8_r.dtype == torch.float8_e4m3fn and (fp8_r.view(torch.uint8) == 13).all()
    else:
        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.float8_e4m3fn and (result.view(torch.uint8) == 13).all()
        assert launches[0][1][3] is result

    if add_residual:
        with pytest.raises(ValueError, match="requires a residual"):
            op1(rt_src, None)
    else:
        with pytest.raises(ValueError, match="does not accept a residual"):
            op1(rt_src, torch.zeros_like(rt_src))


def test_input_layernorm_fp8_spec_and_residual_layer_routing():
    scale_gdn = torch.tensor(0.11, dtype=torch.float32)
    scale_attn = torch.tensor(0.19, dtype=torch.float32)
    scale_other = torch.tensor(0.33, dtype=torch.float32)
    dummy_packed = SimpleNamespace(in_features=128, out_features=128)
    weights = SimpleNamespace(projections={
        "layers.0.linear_attn.in_proj_qkvz": TensorFP8Weight(dummy_packed, scale_gdn),
        "layers.0.linear_attn.in_proj_ba": torch.empty((96, 128), dtype=torch.bfloat16),
        "layers.1.self_attn.qgkv_proj": TensorFP8Weight(dummy_packed, scale_attn),
        "layers.2.linear_attn.in_proj_qkvz": torch.empty((256, 128), dtype=torch.bfloat16),
        "layers.2.linear_attn.in_proj_ba": torch.empty((96, 128), dtype=torch.bfloat16),
        "layers.3.self_attn.q_proj": TensorFP8Weight(dummy_packed, scale_attn),
        "layers.3.self_attn.k_proj": TensorFP8Weight(dummy_packed, scale_other),
        "layers.3.self_attn.v_proj": TensorFP8Weight(dummy_packed, scale_other),
    })

    spec_gdn = dense_decoder._input_layernorm_fp8_spec(weights, 0, "linear_attention")
    assert spec_gdn == (scale_gdn, True)
    spec_attn = dense_decoder._input_layernorm_fp8_spec(weights, 1, "full_attention")
    assert spec_attn == (scale_attn, False)
    spec_attn_cache = dense_decoder._input_layernorm_fp8_spec(weights, 1, "full_attention", cache_only=True)
    assert spec_attn_cache == (scale_attn, False)
    assert dense_decoder._input_layernorm_fp8_spec(weights, 2, "linear_attention") is None
    assert dense_decoder._input_layernorm_fp8_spec(weights, 3, "full_attention") is None
    # Cache-only on layer 3 only uses k_proj + v_proj, whose input_scales match.
    assert dense_decoder._input_layernorm_fp8_spec(weights, 3, "full_attention", cache_only=True) == (scale_other, False)

    # ResidualNormalizedLayer routes (bf16, fp8) to linear_attn and fp8 to self_attn.
    calls = []
    bf16_norm = torch.zeros((2, 16), dtype=torch.bfloat16)
    fp8_norm = torch.zeros((2, 16), dtype=torch.float8_e4m3fn)
    hidden = torch.zeros((2, 16), dtype=torch.bfloat16)

    lin_layer = SimpleNamespace(
        block_type="linear_attention",
        linear_attn=lambda h, *, fp8_hidden_states=None, records=None, metadata=None: (
            calls.append(("linear", h, fp8_hidden_states)) or torch.zeros_like(hidden)
        ),
        post_attention_layernorm=lambda a, h: a,
        mlp=lambda x: x,
    )
    res_lin = dense_decoder.ResidualNormalizedLayer(lin_layer)
    res_lin.forward(hidden, (bf16_norm, fp8_norm), None, metadata=None, delta=None)
    assert calls == [("linear", bf16_norm, fp8_norm)]

    attn_calls = []
    attn_fn = lambda h, **kw: (attn_calls.append(h) or torch.zeros_like(hidden), None)
    attn_fn.write_cache = lambda h, **kw: attn_calls.append(("cache", h))
    attn_layer = SimpleNamespace(
        block_type="full_attention",
        self_attn=attn_fn,
        post_attention_layernorm=lambda a, h: a,
        mlp=lambda x: x,
    )
    res_attn = dense_decoder.ResidualNormalizedLayer(attn_layer)
    res_attn.forward(hidden, fp8_norm, None, metadata=None, delta=None)
    res_cache = dense_decoder.ResidualNormalizedLayer(attn_layer, cache_only=True)
    res_cache.forward(hidden, fp8_norm, None, metadata=None, delta=None)
    assert attn_calls == [fp8_norm, ("cache", fp8_norm)]
