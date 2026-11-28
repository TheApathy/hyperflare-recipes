# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-owned GDN operands preserve prepared launches and persistent state."""

import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

from hyperflare_recipes.components import gated_delta, gated_norm, gdn_prefill_sm103, gdn_recovery


def test_functional_gated_norm_releases_bound_operands_and_returns_local_output(monkeypatch):
    monkeypatch.setattr(gated_norm, "warmup_triton", lambda *args, **kwargs: object())
    hidden = torch.ones((2, 3, 128), dtype=torch.bfloat16)
    gate = torch.ones_like(hidden)
    output = torch.zeros_like(hidden)
    weight, live = torch.ones(128), torch.tensor([2], dtype=torch.int32)
    norm = gated_norm.PreparedGatedRMSNorm(hidden, gate, weight, output, live, eps=1e-6)
    selected = norm.compiled
    references = [weakref.ref(tensor) for tensor in (hidden, gate, output)]
    assert norm.functional() is norm
    del hidden, gate, output
    gc.collect()
    assert all(reference() is None for reference in references)
    assert norm.weight is weight and norm.live is live and norm.compiled is selected

    def launch(kernel, compiled, args, grid, **options):
        assert compiled is selected
        args[3].copy_(args[0] + args[1])

    monkeypatch.setattr(gated_norm, "launch_triton", launch)
    hidden = torch.ones((2, 3, 128), dtype=torch.bfloat16)
    gate = torch.full_like(hidden, 2)
    first, second = norm(hidden, gate), norm(hidden * 2, gate)
    assert torch.equal(first, hidden + gate)
    assert torch.equal(second, hidden * 2 + gate)
    assert first.data_ptr() != second.data_ptr()


@pytest.mark.parametrize("fused", [False, True])
def test_functional_recovery_preserves_record_and_convolution_operands(monkeypatch, fused):
    owner = object.__new__(gdn_recovery.PreparedRecoveredRecurrence)
    tokens, sequences, keys, values, width = 4, 2, 1, 3, 2
    mixed = torch.empty((tokens, (2 * keys + values) * 128), dtype=torch.bfloat16)
    a, b = (torch.empty((tokens, values), dtype=torch.bfloat16) for _ in range(2))
    A_log, dt_bias = torch.zeros(values), torch.ones(values)
    state = torch.empty((3, values, 128, 128))
    starts, slots, live = torch.tensor([0, 2, 4], dtype=torch.int32), torch.tensor([1, 2]), torch.tensor([2])
    output = torch.empty((tokens, values * 128), dtype=torch.bfloat16)
    delta, recorded_keys, decay = torch.empty((sequences, values, width, 128)), torch.empty((sequences, keys, width, 128)), torch.empty((sequences, values, width))
    queries, beta = torch.empty_like(recorded_keys), torch.empty_like(decay, dtype=torch.bfloat16)
    owner.args = (mixed, a, b, A_log, dt_bias, state, starts, slots, live, output, delta, recorded_keys,
                  decay, queries, beta, mixed.stride(0), a.stride(0), b.stride(0), state.stride(0), 1)
    owner.prepare_args = (mixed, a, b, A_log, dt_bias, starts, slots, live, queries, recorded_keys, decay,
                          beta, mixed.stride(0), a.stride(0), b.stride(0), 1)
    owner.fused_convolution = fused
    convolution = (torch.empty((mixed.shape[1], 4), dtype=torch.bfloat16),
                   torch.empty((3, mixed.shape[1], 4), dtype=torch.bfloat16), slots,
                   torch.zeros(sequences, dtype=torch.bool), torch.ones(sequences, dtype=torch.int32), live)
    if fused:
        owner.prepare_args += (mixed, *convolution)
    owner.options, owner.prepare_options = {"WINDOW": width, "IN_PLACE": False}, {"WINDOW": width}
    owner.grid, owner.prepare_grid = (1, sequences * values, 1), (width, sequences * keys, 1)
    owner.compiled, owner.prepare_compiled = object(), object()
    launches = []

    def launch(kernel, compiled, args, grid, **options):
        launches.append((kernel, compiled, args, grid, options))
        if kernel is gdn_recovery._verify:
            args[9].fill_(7)

    monkeypatch.setattr(gdn_recovery, "launch_triton", launch)
    owner.functional()
    assert owner.args is None and owner.prepare_args is None
    result = owner(mixed, a, b, projected=mixed,
                   records=gdn_recovery.GDNRecords(delta, recorded_keys, decay))
    assert torch.equal(result, torch.full_like(output, 7))
    prepare, verify = launches
    assert prepare[1] is owner.prepare_compiled and verify[1] is owner.compiled
    assert verify[2][5] is state and verify[2][10] is delta and verify[2][11] is recorded_keys
    assert verify[2][12] is decay
    assert verify[2][13] is prepare[2][8] and verify[2][14] is prepare[2][11]
    assert verify[2][13] is not queries and verify[2][14] is not beta
    if fused:
        assert prepare[0] is gdn_recovery._prepare_convolved_inputs
        assert prepare[2][16] is mixed
        assert all(actual is expected for actual, expected in zip(prepare[2][17:], convolution, strict=True))


@pytest.mark.parametrize("kind", ["combined", "parallel", "separate"])
def test_functional_gdn_routes_projection_slices_without_bound_scratch(kind):
    owner = object.__new__(gated_delta.PreparedGDN)
    owner._functional_requested = owner._functional_ready = True
    owner._has_partitions = False
    owner.world_size = 1
    owner.fused_qkvzba, owner.fused_qkvz = kind == "combined", kind == "parallel"
    owner.tokens = 2
    owner.scratch = None
    owner.partitions = None
    source = torch.zeros((2, 128), dtype=torch.bfloat16)
    qkvz = torch.cat((torch.full((2, 10240), 1), torch.full((2, 6144), 2)), dim=1).to(torch.bfloat16)
    ba = torch.cat((torch.full((2, 48), 3), torch.full((2, 48), 4)), dim=1).to(torch.bfloat16)
    order = []

    def projection(name, output):
        def call(value, **kwargs):
            order.append(name)
            return output
        return call

    owner.projections = {
        "in_proj_qkvzba": projection("combined", torch.cat((qkvz, ba), dim=1)),
        "in_proj_qkv": projection("qkv", qkvz[:, :10240]),
        "in_proj_z": projection("z", qkvz[:, 10240:]),
        "in_proj_ba": projection("ba", ba),
        "out_proj": lambda value: value + 1}
    owner.parallel_projections = (lambda value: (qkvz, ba)) if kind == "parallel" else None

    def sequence(projected, z, a, b, *, records=None):
        assert records is None
        assert torch.equal(projected, qkvz[:, :10240])
        assert torch.equal(z, qkvz[:, 10240:])
        assert torch.equal(a, ba[:, 48:]) and torch.equal(b, ba[:, :48])
        return torch.zeros_like(source), None

    owner._functional_sequence = sequence
    assert torch.equal(owner(source), torch.ones_like(source))
    assert order == {"combined": ["combined"], "parallel": [], "separate": ["qkv", "z", "ba"]}[kind]


def test_functional_gdn_uses_runtime_partition_metadata_and_records():
    owner = object.__new__(gated_delta.PreparedGDN)
    owner._functional_requested = owner._functional_ready = owner._has_partitions = True
    owner.world_size, owner.fused_qkvzba, owner.fused_qkvz = 1, True, True
    owner.partitions = None
    owner.projections = {"in_proj_qkvzba": lambda source: torch.zeros((2, 16480), dtype=torch.bfloat16),
                         "out_proj": lambda value: value}
    seen = []

    def sequence(projected, z, a, b, *, records, metadata):
        seen.append((metadata, records))
        return torch.full((1, 2), float(len(seen))), None

    owner.sequences_by_role = (SimpleNamespace(_functional_sequence=sequence),
                               SimpleNamespace(_functional_sequence=sequence))
    prompt_metadata, decode_metadata, records = object(), object(), object()
    parts = (SimpleNamespace(mode="prefill", metadata=prompt_metadata, gather=lambda value: value[:1]),
             SimpleNamespace(mode="decode", metadata=decode_metadata, gather=lambda value: value[1:]))
    partitions = SimpleNamespace(parts=parts, combine=lambda outputs: torch.cat(outputs))
    result = owner(torch.zeros((2, 2560), dtype=torch.bfloat16), records=records, partitions=partitions)
    assert seen == [(prompt_metadata, None), (decode_metadata, records)]
    assert result.tolist() == [[1.0, 1.0], [2.0, 2.0]]


def test_gdn_finalization_drops_template_scratch_and_bindings():
    owner = object.__new__(gated_delta.PreparedGDN)
    owner.mode, owner.recovered = "prefill", None
    owner.partitions = owner.chunked = None
    scratch = torch.empty(64, dtype=torch.uint8)
    owner.conv_binding = SimpleNamespace(gathered_state=torch.empty((2, 8, 3), dtype=torch.bfloat16),
                                        request_ids=torch.empty(4, dtype=torch.int32))
    owner.recurrent_binding = SimpleNamespace(scratch=scratch)
    owner.scratch, owner.workspace, owner._binding_workspace, owner.output_encoding = object(), scratch, object(), object()
    owner._finalize_functional()
    assert owner.conv_binding is owner.recurrent_binding is owner.scratch is owner.workspace is None
    assert owner._binding_workspace is owner.output_encoding is None
    assert owner.recurrence_scratch == ((64,), (1,), torch.uint8)
    assert owner._functional_ready


def test_functional_sm103_prefill_preserves_gates_and_selected_operation(monkeypatch):
    owner = object.__new__(gdn_prefill_sm103.PreparedGdnPrefill)
    tokens, owner.key_heads, owner.value_heads = 2, 1, 3
    mixed = torch.arange(tokens * 5 * 128, dtype=torch.float32).reshape(tokens, -1).to(torch.bfloat16) / 1024
    owner.mixed, owner.a, owner.b = mixed, torch.full((tokens, 3), -.5, dtype=torch.bfloat16), torch.full((tokens, 3), .7, dtype=torch.bfloat16)
    owner.A_log, owner.dt_bias = torch.zeros(3), torch.full((3,), .125)
    owner.state = torch.empty((2, 3, 128, 128))
    owner.metadata = SimpleNamespace(query_start_loc=torch.tensor([0, 2], dtype=torch.int32))
    owner.indices, owner.plan = torch.tensor([1]), SimpleNamespace(_handle=73)
    owner.output = torch.zeros((tokens, 3, 128), dtype=torch.bfloat16)
    owner.sources = tuple(part.view(tokens, heads, 128) for part, heads in zip(
        mixed.split((128, 128, 384), dim=-1), (1, 1, 3), strict=True))
    owner.q, owner.k = torch.empty((tokens, 1, 128), dtype=torch.bfloat16), torch.empty((tokens, 1, 128), dtype=torch.bfloat16)
    owner.v = torch.empty_like(owner.output)
    owner.g, owner.beta = torch.empty((tokens, 3)), torch.empty((tokens, 3))
    owner.zero_args, owner.zero_grid, owner.zero_compiled = (), (1, 3, 1), object()
    calls = []

    def operation(q, k, v, g, beta, state, starts, indices, output, handle):
        calls.append((q.clone(), k.clone(), v.clone(), g.clone(), beta.clone(), state, starts, indices, handle))
        output.copy_(v)

    monkeypatch.setattr(gdn_prefill_sm103, "_tracing", lambda: True)
    monkeypatch.setattr(gdn_prefill_sm103, "launch_triton", lambda *args, **kwargs: None)
    monkeypatch.setattr(gdn_prefill_sm103, "register_finalizer", lambda session, callback: callback())
    monkeypatch.setattr(torch.ops.flare, "sm103_gdn_prefill", operation)
    expected = owner().clone()
    a, b = owner.a, owner.b
    owner.functional(session=None)
    assert owner.sources == () and owner.output is owner.q is owner.k is owner.v is owner.g is owner.beta is None
    actual = owner(mixed, a, b)
    assert torch.equal(actual, expected)
    assert all(torch.equal(first, second) for first, second in zip(calls[0][:5], calls[1][:5], strict=True))
    assert all(first is second for first, second in zip(calls[0][5:8], calls[1][5:8], strict=True))
    assert calls[0][8] == calls[1][8] == 73


def test_functional_state_partitions_preserve_row_maps_without_scratch_owners():
    from hyperflare_recipes.recipes.qwen38.mixed_state import StatePartitions

    packing = SimpleNamespace(prompt_indices=torch.tensor([0, 1]), decode_indices=torch.tensor([2, 3]),
        prompt_valid=torch.tensor([True, False]), decode_valid=torch.tensor([False, True]),
        is_prompt=torch.tensor([True, False, True, False]), prompt_source=torch.tensor([0, 0, 1, 0]),
        decode_source=torch.tensor([0, 0, 0, 1]))
    partitions = StatePartitions(packing, object(), object(), object(), object()).functional()
    source = torch.arange(12).reshape(4, 3)
    prompt, decode = (part.gather(source) for part in partitions.parts)
    assert torch.equal(prompt, torch.stack((source[0], torch.zeros_like(source[0]))))
    assert torch.equal(decode, torch.stack((torch.zeros_like(source[0]), source[3])))
    assert torch.equal(partitions.combine((prompt, decode)), torch.stack((source[0], torch.zeros_like(source[0]),
        torch.zeros_like(source[0]), source[3])))
    assert all(not hasattr(part, "scratch") and not hasattr(part, "packing") for part in partitions.parts)


def test_functional_gated_norm_uses_each_runtime_live_count(monkeypatch):
    monkeypatch.setattr(gated_norm, "warmup_triton", lambda *args, **kwargs: object())
    hidden = torch.ones((4, 2, 128), dtype=torch.bfloat16)
    gate = torch.ones_like(hidden)
    template_live = torch.zeros(1, dtype=torch.int32)
    reference = weakref.ref(template_live)
    norm = gated_norm.PreparedGatedRMSNorm(hidden, gate, torch.ones(128),
        torch.empty_like(hidden), template_live, eps=1e-6).functional(dynamic_live=True)
    del template_live
    gc.collect()
    assert reference() is None and norm.live is None

    def launch(kernel, compiled, args, grid, **options):
        live = int(args[4].item())
        args[3].copy_(args[0])
        args[3][live:].zero_()

    monkeypatch.setattr(gated_norm, "launch_triton", launch)
    for count in (4, 1, 0, 3):
        output = norm(hidden, gate, live=torch.tensor([count], dtype=torch.int32))
        assert torch.equal(output[:count], hidden[:count])
        assert not output[count:].any()


@pytest.mark.parametrize("dynamic_metadata", [False, True])
@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("z_3d", [False, True])
def test_functional_fused_recovery_releases_operands_and_wires_verify_gated(
    monkeypatch, dynamic_metadata, activation, weight_dtype, z_3d,
):
    warmups = []

    def fake_warmup(kernel, args, grid, **options):
        token = object()
        warmups.append((kernel, grid, options, token))
        return token

    monkeypatch.setattr(gdn_recovery, "warmup_triton", fake_warmup)

    tokens, sequences, keys, values, width = 8, 2, 1, 3, 4
    mixed = torch.empty((tokens, (2 * keys + values) * 128), dtype=torch.bfloat16)
    a, b = (torch.empty((tokens, values), dtype=torch.bfloat16) for _ in range(2))
    A_log, dt_bias = torch.zeros(values), torch.ones(values)
    state = torch.empty((4, values, 128, 128), dtype=torch.float32)
    packed_z = torch.empty((tokens, values * 128 + 64), dtype=torch.bfloat16)
    z = packed_z[:, :values * 128]
    if z_3d:
        z = z.view(tokens, values, 128)
    norm_weight = torch.ones(128, dtype=weight_dtype)
    output = torch.empty((tokens, values * 128), dtype=torch.bfloat16)
    records = gdn_recovery.GDNLayerRecords.allocate(
        (0,), sequences, torch.device("cpu"), key_heads=keys, value_heads=values, width=width,
    )
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        state_indices=torch.tensor([[1, 0, 0, 0], [2, 0, 0, 0]], dtype=torch.int64),
        num_seqs=torch.tensor([2], dtype=torch.int32),
        num_tokens=torch.tensor([8], dtype=torch.int32),
    )

    owner = gdn_recovery.PreparedRecoveredRecurrence(
        mixed_qkv=mixed, a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state,
        metadata=metadata, output=output, records=records[0],
        key_heads=keys, value_heads=values,
        z=z, norm_weight=norm_weight, norm_eps=1e-6, norm_activation=activation,
    )
    assert owner.fused_norm is True
    assert warmups[-1][0] is gdn_recovery._verify_gated.fn
    assert warmups[-1][1] == (1, sequences * values, 1)
    assert warmups[-1][2]["num_warps"] == 8
    assert warmups[-1][2]["MAX_TOKENS"] == tokens
    assert warmups[-1][2]["SEQUENCES"] == sequences
    assert warmups[-1][2]["TAIL_STEPS"] == tokens // sequences
    assert warmups[-1][2]["SILU_GATE"] is (activation == "silu")
    assert warmups[-1][2]["BF16_WEIGHT"] is (weight_dtype == torch.bfloat16)
    assert warmups[-1][2]["ROUND_NORMALIZED"] is True
    assert warmups[-1][2]["WEIGHT_PER_HEAD"] is False

    # Bound mode rejects runtime z/records.
    with pytest.raises(ValueError, match="functional recovery"):
        owner(z=z)

    released = [weakref.ref(t) for t in (mixed, a, b, packed_z, output, records.delta, records.keys, records.decay)]
    if dynamic_metadata:
        released.extend(weakref.ref(t) for t in (metadata.query_start_loc, metadata.num_seqs, metadata.num_tokens))
    assert owner.functional(dynamic_metadata=dynamic_metadata) is owner
    assert owner.args is None and owner.prepare_args is None
    del mixed, a, b, packed_z, z, output, records
    if dynamic_metadata:
        del metadata
    gc.collect()
    assert all(ref() is None for ref in released)

    launches = []

    def fake_launch(kernel, compiled, args, grid, **options):
        launches.append((kernel, compiled, args, grid, options))
        if kernel is gdn_recovery._verify_gated:
            args[9].fill_(3)

    monkeypatch.setattr(gdn_recovery, "launch_triton", fake_launch)

    rt_mixed = torch.empty((tokens, (2 * keys + values) * 128), dtype=torch.bfloat16)
    rt_a, rt_b = (torch.empty((tokens, values), dtype=torch.bfloat16) for _ in range(2))
    rt_packed_z = torch.empty((tokens, values * 128 + 128), dtype=torch.bfloat16)
    rt_z = rt_packed_z[:, :values * 128]
    if z_3d:
        rt_z = rt_z.view(tokens, values, 128)
    rt_records = gdn_recovery.GDNLayerRecords.allocate(
        (0,), sequences, torch.device("cpu"), key_heads=keys, value_heads=values, width=width,
    )[0]
    rt_meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 5], dtype=torch.int32),
        state_indices=torch.tensor([[1, 0, 0, 0], [2, 0, 0, 0]], dtype=torch.int64),
        num_seqs=torch.tensor([2], dtype=torch.int32),
        num_tokens=torch.tensor([5], dtype=torch.int32),
    )

    with pytest.raises(ValueError, match="gate operand z"):
        owner(rt_mixed, rt_a, rt_b, records=rt_records, metadata=rt_meta if dynamic_metadata else None)

    result = owner(
        rt_mixed, rt_a, rt_b, z=rt_z, records=rt_records,
        metadata=rt_meta if dynamic_metadata else None,
    )
    assert torch.equal(result, torch.full((tokens, values * 128), 3, dtype=torch.bfloat16))
    assert len(launches) == 2
    prep_launch, verify_launch = launches
    assert prep_launch[0] is gdn_recovery._prepare_inputs
    assert verify_launch[0] is gdn_recovery._verify_gated
    assert verify_launch[1] is warmups[-1][3]
    assert verify_launch[2][15].data_ptr() == rt_z.data_ptr()
    assert verify_launch[2][16] is norm_weight
    assert verify_launch[2][23] == rt_z.stride(0)
    if dynamic_metadata:
        assert verify_launch[2][17] is rt_meta.num_tokens


def test_fused_recovery_validation_rejects_partial_or_invalid_norm_args(monkeypatch):
    monkeypatch.setattr(gdn_recovery, "warmup_triton", lambda *args, **kwargs: object())
    tokens, sequences, keys, values, width = 4, 1, 1, 3, 4
    state = torch.empty((2, values, 128, 128), dtype=torch.float32)
    base = dict(
        mixed_qkv=torch.empty((tokens, (2 * keys + values) * 128), dtype=torch.bfloat16),
        a=torch.empty((tokens, values), dtype=torch.bfloat16),
        b=torch.empty((tokens, values), dtype=torch.bfloat16),
        A_log=torch.zeros(values),
        dt_bias=torch.zeros(values),
        state=state,
        metadata=SimpleNamespace(
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            state_indices=torch.tensor([[1, 0, 0, 0]], dtype=torch.int64),
            num_seqs=torch.tensor([1], dtype=torch.int32),
            num_tokens=torch.tensor([4], dtype=torch.int32),
        ),
        output=torch.empty((tokens, values * 128), dtype=torch.bfloat16),
        records=None,
        key_heads=keys,
        value_heads=values,
    )
    z = torch.empty((tokens, values * 128), dtype=torch.bfloat16)
    w = torch.ones(128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="fused GDN output norm"):
        gdn_recovery.PreparedRecoveredRecurrence(**base, z=z, norm_weight=w)
    with pytest.raises(ValueError, match="fused GDN output norm"):
        gdn_recovery.PreparedRecoveredRecurrence(**base, z=z, norm_weight=w, norm_eps=0.0)
    with pytest.raises(ValueError, match="fused GDN output norm"):
        gdn_recovery.PreparedRecoveredRecurrence(**base, z=z, norm_weight=w, norm_eps=1e-6, norm_activation="gelu")
    with pytest.raises(ValueError, match="fused GDN output norm"):
        gdn_recovery.PreparedRecoveredRecurrence(**base, z=z.float(), norm_weight=w, norm_eps=1e-6)


@pytest.mark.parametrize("has_encoding", [False, True])
def test_functional_gdn_uses_fused_recovery_unless_encoding_layout_present(has_encoding):
    owner = object.__new__(gated_delta.PreparedGDN)
    owner.tokens, owner.key_heads, owner.value_heads = 4, 1, 3
    owner.module = SimpleNamespace(conv_dim=5 * 128)
    owner.state = SimpleNamespace(convolution=None, recurrent=None)
    owner.conv_plan = None
    owner.chunked = None
    owner.metadata = SimpleNamespace(num_tokens=torch.tensor([4], dtype=torch.int32))
    owner.fused_recovery_norm = True
    owner.encoding_layout = (
        (((4, 3 * 128), torch.float8_e4m3fn), ((4, 12), torch.uint8), ((128, 12), torch.uint8))
        if has_encoding else ()
    )

    recovered_calls = []
    norm_calls = []

    def fake_recovered(convolved, a, b, **kwargs):
        recovered_calls.append(kwargs)
        return torch.full((4, 3 * 128), 5, dtype=torch.bfloat16)

    def fake_norm(recurrence, z, *, encoded_bases=None, live=None):
        norm_calls.append((recurrence.shape, z.shape, encoded_bases, live))
        return None if encoded_bases is not None else torch.full_like(recurrence, 9)

    owner.recovered = fake_recovered
    owner.output_norm = fake_norm

    projected = torch.zeros((4, 5 * 128), dtype=torch.bfloat16)
    z = torch.ones((4, 3 * 128), dtype=torch.bfloat16)
    a = torch.zeros((4, 3), dtype=torch.bfloat16)
    b = torch.zeros((4, 3), dtype=torch.bfloat16)

    out, encoded = owner._functional_sequence(projected, z, a, b)
    if has_encoding:
        assert "z" not in recovered_calls[0]
        assert len(norm_calls) == 1
        assert encoded is not None and len(encoded) == 3
        assert torch.equal(out, torch.full((4, 3 * 128), 5, dtype=torch.bfloat16))
    else:
        assert recovered_calls[0]["z"] is z
        assert norm_calls == []
        assert encoded is None
        assert torch.equal(out, torch.full((4, 3 * 128), 5, dtype=torch.bfloat16))


@pytest.mark.parametrize("fused_recovery_norm", [False, True])
def test_bound_gdn_run_sequence_skips_output_norm_when_fused(fused_recovery_norm):
    owner = object.__new__(gated_delta.PreparedGDN)
    owner.scratch = SimpleNamespace()
    owner.conv_binding = None
    owner.fused_recovery_norm = fused_recovery_norm
    calls = []
    owner.recovered = lambda: calls.append("recovered")
    owner.output_norm = lambda: calls.append("output_norm")
    owner.run_sequence()
    assert calls == (["recovered"] if fused_recovery_norm else ["recovered", "output_norm"])


def test_gdn_commit_uses_tuned_64_row_8_warp_tiling(monkeypatch):
    warmups = []

    def fake_warmup(kernel, args, grid, **options):
        warmups.append((kernel, grid, options))
        return object()

    monkeypatch.setattr(gdn_recovery, "warmup_triton", fake_warmup)
    monkeypatch.setattr("ignition.preparation.persistent.persistent_empty",
                        lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))

    slots, layers, sequences, key_heads, value_heads, width = 3, 2, 4, 2, 6, 8
    per_layer = value_heads * 128 * 128 * 4
    backing = torch.zeros((slots, layers * per_layer), dtype=torch.uint8)
    states = {
        layer: backing[:, layer * per_layer:(layer + 1) * per_layer].view(torch.float32).view(slots, value_heads, 128, 128)
        for layer in range(layers)
    }
    records = gdn_recovery.GDNLayerRecords.allocate(
        range(layers), sequences, torch.device("cpu"), key_heads=key_heads, value_heads=value_heads, width=width,
    )
    metadata = SimpleNamespace(
        query_start_loc=torch.zeros(sequences + 1, dtype=torch.int32),
        state_indices=torch.zeros((sequences, width), dtype=torch.int64),
        num_seqs=torch.zeros(1, dtype=torch.int32),
    )
    counts = torch.zeros(sequences, dtype=torch.int32)
    commit = gdn_recovery.PreparedGDNCommit(
        backing, states, records, metadata, counts, key_heads=key_heads, value_heads=value_heads,
    )
    assert commit.options["ROWS"] == gdn_recovery.COMMIT_ROWS == 64
    assert commit.grid == (2, sequences, layers * value_heads)
    assert warmups[0][0] is gdn_recovery._commit.fn
    assert warmups[0][1] == (2, sequences, layers * value_heads)
    assert warmups[0][2]["num_warps"] == 8 and warmups[0][2]["num_stages"] == 2


def _fake_gdn_module(hidden_size=128):
    return SimpleNamespace(
        num_k_heads=16,
        num_v_heads=48,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=10240,
        conv_kernel_size=4,
        hidden_size=hidden_size,
        activation="silu",
        conv1d=SimpleNamespace(weight=torch.zeros((10240, 1, 4), dtype=torch.bfloat16, device="meta"), bias=None),
        A_log=torch.zeros((48,), dtype=torch.float32, device="meta"),
        dt_bias=torch.zeros((48,), dtype=torch.bfloat16, device="meta"),
        norm=SimpleNamespace(
            weight=torch.ones((128,), dtype=torch.float32, device="meta"),
            variance_epsilon=1e-6,
            activation="silu",
        ),
    )


def _patch_prepared_gdn_cpu(monkeypatch, *, captured_caps=None):
    from hyperflare_recipes.components import sm103

    monkeypatch.setattr(sm103, "is_sm103", lambda device: False)
    monkeypatch.setattr(gated_delta, "UnquantizedProjection", lambda inputs, weight, output, **kw: SimpleNamespace(inputs=inputs, output=output))
    monkeypatch.setattr(gated_delta, "PreparedGatedRMSNorm", lambda *args, **kw: SimpleNamespace())
    monkeypatch.setattr(gated_delta, "prepare_sequence_binding", lambda *args, **kw: SimpleNamespace(scratch=torch.empty(0, dtype=torch.uint8)))
    monkeypatch.setattr(gated_delta.short_conv, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(gated_delta.short_conv, "invocation_from_tensors", lambda **kw: kw)
    monkeypatch.setattr(gated_delta.short_conv, "plan", lambda caps, **kw: SimpleNamespace(caps=caps))

    def fake_prefill_caps(**kw):
        caps = SimpleNamespace(**kw)
        if captured_caps is not None:
            captured_caps.append(caps)
        return caps

    monkeypatch.setattr(gated_delta.gdn_prefill, "Caps", fake_prefill_caps)
    monkeypatch.setattr(gated_delta.gdn_prefill, "invocation_from_tensors", lambda **kw: kw)
    monkeypatch.setattr(gated_delta.gdn_prefill, "plan", lambda caps, **kw: SimpleNamespace(caps=caps))


@pytest.mark.parametrize("checkpoint_export", [False, True])
def test_prepared_gdn_prefill_uses_auto_recurrence_policy(monkeypatch, checkpoint_export):
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    captured = []
    _patch_prepared_gdn_cpu(monkeypatch, captured_caps=captured)
    # Bypass only the CUDA device guard for CPU metadata testing without initializing CUDA.
    fake_device = torch.device("meta")
    module = _fake_gdn_module(hidden_size=128)
    source = torch.empty((64, 128), dtype=torch.bfloat16, device=fake_device)
    scratch = gated_delta.GDNScratch.allocate(64, fake_device, hidden_size=128)
    state = gated_delta.GDNState.allocate(4, fake_device)
    metadata = DeltaMetadata.allocate(1, torch.device("cpu"))
    # Keep metadata device equal to source device except scalar checks.
    metadata = SimpleNamespace(
        query_start_loc=metadata.query_start_loc,
        convolution_slots=metadata.convolution_slots,
        fresh=metadata.fresh,
        accepted_tokens=metadata.accepted_tokens,
        state_indices=metadata.state_indices,
        initial_state_indices=metadata.initial_state_indices,
        final_state_indices=metadata.final_state_indices,
        checkpoint_state_indices=metadata.checkpoint_state_indices,
        checkpoint_offsets=metadata.checkpoint_offsets,
        num_seqs=metadata.num_seqs,
        num_tokens=metadata.num_tokens,
    )
    projections = {
        "in_proj_qkvz": torch.empty((16384, 128), dtype=torch.bfloat16, device=fake_device),
        "in_proj_ba": torch.empty((96, 128), dtype=torch.bfloat16, device=fake_device),
        "out_proj": torch.empty((128, 6144), dtype=torch.bfloat16, device=fake_device),
    }

    # Wrap source.device.type check by patching PreparedGDN on CPU via a small subclassed tensor proxy?
    # Simpler: test the exact Caps construction by patching torch.device comparison to allow meta.
    class _FakeCudaDevice:
        type = "cuda"

        def __eq__(self, other):
            return other == fake_device or isinstance(other, _FakeCudaDevice)

    fake_cuda = _FakeCudaDevice()
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: fake_cuda))

    gated_delta.PreparedGDN(
        module, projections, source, scratch, state, metadata,
        mode="prefill", session=None, name="gdn.prefill",
        checkpoint_export=checkpoint_export,
    )
    assert len(captured) == 1
    assert captured[0].recurrence_policy == "auto"
    assert captured[0].intermediate_dtype == torch.bfloat16
    assert captured[0].checkpoint_export is checkpoint_export
    assert captured[0].max_tokens == 64
    assert captured[0].key_heads == 16 and captured[0].value_heads == 48

    captured.clear()
    det_gdn = gated_delta.PreparedGDN(
        module, projections, source, scratch, state, metadata,
        mode="prefill", session=SimpleNamespace(deterministic_output=True),
        name="gdn.prefill", checkpoint_export=checkpoint_export,
    )
    assert len(captured) == 1
    assert captured[0].recurrence_policy == "sequential_k1"
    assert captured[0].intermediate_dtype == torch.float32
    assert det_gdn.output_encoding is None


@pytest.mark.parametrize("pack_ba", [False, True])
def test_unfused_gdn_scratch_shares_contiguous_buffers_without_per_layer_copies(pack_ba):
    base = gated_delta.GDNScratch.allocate(64, torch.device("cpu"), hidden_size=128, pack_ba=pack_ba)
    for tokens in (64, 16):
        view = base.rows(tokens)
        qkv1, z1 = view.unfused_qkv_z
        qkv2, z2 = view.unfused_qkv_z
        assert qkv1 is qkv2 and z1 is z2
        assert qkv1.is_contiguous() and z1.is_contiguous()
        assert tuple(qkv1.shape) == (tokens, 10240)
        assert tuple(z1.shape) == (tokens, 6144)
        # Disjoint memory regions: writing qkv must not modify z.
        qkv1.fill_(1.0)
        z1.fill_(2.0)
        assert torch.all(qkv1 == 1.0) and torch.all(z1 == 2.0)
        if not pack_ba:
            # Zero extra allocation: both contiguous slices live inside projected_qkvz.
            base_ptr = view.projected_qkvz.data_ptr()
            assert qkv1.data_ptr() == base_ptr
            assert z1.data_ptr() == base_ptr + tokens * 10240 * 2


@pytest.mark.parametrize("pack_ba", [False, True])
def test_unfused_prepared_gdn_layers_share_scratch_without_per_layer_allocation(monkeypatch, pack_ba):
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    _patch_prepared_gdn_cpu(monkeypatch)
    fake_device = torch.device("cpu")
    module = _fake_gdn_module(hidden_size=128)
    module.conv1d.weight = torch.zeros((10240, 1, 4), dtype=torch.bfloat16)
    module.A_log = torch.zeros((48,), dtype=torch.float32)
    module.dt_bias = torch.zeros((48,), dtype=torch.bfloat16)
    module.norm.weight = torch.ones((128,), dtype=torch.float32)
    source = torch.zeros((16, 128), dtype=torch.bfloat16)
    scratch = gated_delta.GDNScratch.allocate(16, fake_device, hidden_size=128, pack_ba=pack_ba)
    state = gated_delta.GDNState.allocate(3, fake_device)
    metadata = DeltaMetadata.allocate(1, fake_device)
    projections = {
        "in_proj_qkv": torch.empty((10240, 128), dtype=torch.bfloat16),
        "in_proj_z": torch.empty((6144, 128), dtype=torch.bfloat16),
        "in_proj_ba": torch.empty((96, 128), dtype=torch.bfloat16),
        "out_proj": torch.empty((128, 6144), dtype=torch.bfloat16),
    }

    class _FakeCudaDevice:
        type = "cuda"

        def __eq__(self, other):
            return other == fake_device or isinstance(other, _FakeCudaDevice)

    fake_cuda = _FakeCudaDevice()
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: fake_cuda))

    layers = [
        gated_delta.PreparedGDN(
            module, projections, source, scratch, state, metadata,
            mode="prefill", session=None, name=f"layer{i}.gdn",
        )
        for i in range(4)
    ]
    qkv_ptrs = {layer.scratch.projected_qkv.data_ptr() for layer in layers}
    z_ptrs = {layer.scratch.z.data_ptr() for layer in layers}
    assert len(qkv_ptrs) == 1 and len(z_ptrs) == 1
    assert all(layer.scratch.projected_qkv.is_contiguous() and layer.scratch.z.is_contiguous() for layer in layers)
    assert qkv_ptrs != z_ptrs
    if not pack_ba:
        assert next(iter(qkv_ptrs)) == scratch.projected_qkvz.data_ptr()


def test_deterministic_recovery_precomputes_inplace_and_disables_fused_conv(monkeypatch):
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    tokens, sequences, key_heads, value_heads = 2, 2, 1, 3
    mixed = torch.empty((tokens, (2 * key_heads + value_heads) * 128), dtype=torch.bfloat16)
    a = torch.empty((tokens, value_heads), dtype=torch.bfloat16)
    b = torch.empty((tokens, value_heads), dtype=torch.bfloat16)
    z = torch.empty((tokens, value_heads * 128), dtype=torch.bfloat16)
    A_log = torch.zeros(value_heads)
    dt_bias = torch.ones(value_heads)
    norm_weight = torch.ones(128)
    state = torch.empty((3, value_heads, 128, 128))
    output = torch.empty((tokens, value_heads * 128), dtype=torch.bfloat16)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        state_indices=torch.tensor([[1], [2]], dtype=torch.int64),
        num_seqs=torch.tensor([2], dtype=torch.int32),
        num_tokens=torch.tensor([2], dtype=torch.int32),
    )

    warmups = []
    monkeypatch.setattr(gdn_recovery, "warmup_triton", lambda fn, *a, **kw: warmups.append((fn, kw)) or object())

    # Deterministic in-place width=1 must still precompute via _prepare_inputs(EXACT_MATH=True).
    rec = gdn_recovery.PreparedRecoveredRecurrence(
        mixed_qkv=mixed, a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state,
        metadata=meta, output=output, records=None, key_heads=key_heads,
        value_heads=value_heads, z=z, norm_weight=norm_weight, norm_eps=1e-6,
        deterministic=True,
    )
    assert rec.options["IN_PLACE"] is True
    assert rec.options["PRECOMPUTED"] is True
    assert rec.prepare_options["EXACT_MATH"] is True
    assert rec.prepare_args is not None
    assert [fn for fn, _ in warmups] == [gdn_recovery._prepare_inputs.fn, gdn_recovery._verify_gated.fn]

    # Functional execution preserves local queries/beta/keys/decay scratch without records.
    rec.functional()
    assert rec.record_layout is None
    assert rec.recovery_shapes == (
        (sequences, key_heads, 1, 128),
        (sequences, value_heads, 1),
        (sequences, key_heads, 1, 128),
        (sequences, value_heads, 1),
    )
    launches = []
    monkeypatch.setattr(gdn_recovery, "launch_triton", lambda kernel, compiled, args, grid, **opts: launches.append((kernel, args, opts)))
    out = rec(mixed, a, b, z=z)
    assert tuple(out.shape) == tuple(output.shape)
    assert [k for k, _, _ in launches] == [gdn_recovery._prepare_inputs, gdn_recovery._verify_gated]
    prep_args, verify_args = launches[0][1], launches[1][1]
    assert verify_args[11] is prep_args[9]  # keys
    assert verify_args[12] is prep_args[10]  # decay
    assert verify_args[13] is prep_args[8]  # queries
    assert verify_args[14] is prep_args[11]  # beta

    # Deterministic mode fails closed if fused convolution is requested.
    with pytest.raises(ValueError, match="deterministic GDN recovery does not fuse convolution"):
        gdn_recovery.PreparedRecoveredRecurrence(
            mixed_qkv=mixed, a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state,
            metadata=meta, output=output, records=None, key_heads=key_heads,
            value_heads=value_heads, convolution={}, deterministic=True,
        )

    # PreparedGDN decode with records disables fused_convolution and forwards deterministic=True.
    _patch_prepared_gdn_cpu(monkeypatch)
    rec_calls = []
    monkeypatch.setattr(
        gated_delta,
        "PreparedRecoveredRecurrence",
        lambda *args, **kw: rec_calls.append(kw) or SimpleNamespace(),
    )
    fake_device = torch.device("meta")
    module = _fake_gdn_module(hidden_size=128)
    source = torch.empty((12, 128), dtype=torch.bfloat16, device=fake_device)
    scratch = gated_delta.GDNScratch.allocate(12, fake_device, hidden_size=128)
    gdn_state = gated_delta.GDNState.allocate(4, fake_device, speculative_tokens=5)
    dm = DeltaMetadata.allocate(2, torch.device("cpu"), verification_columns=6)
    dm = SimpleNamespace(
        query_start_loc=dm.query_start_loc,
        convolution_slots=dm.convolution_slots,
        fresh=dm.fresh,
        accepted_tokens=dm.accepted_tokens,
        state_indices=dm.state_indices,
        initial_state_indices=dm.initial_state_indices,
        final_state_indices=dm.final_state_indices,
        checkpoint_state_indices=dm.checkpoint_state_indices,
        checkpoint_offsets=dm.checkpoint_offsets,
        num_seqs=dm.num_seqs,
        num_tokens=dm.num_tokens,
    )
    records = gdn_recovery.GDNRecords(
        delta=torch.empty((2, 48, 6, 128), device=fake_device),
        keys=torch.empty((2, 16, 6, 128), device=fake_device),
        decay=torch.empty((2, 48, 6), device=fake_device),
    )
    projections = {
        "in_proj_qkvz": torch.empty((16384, 128), dtype=torch.bfloat16, device=fake_device),
        "in_proj_ba": torch.empty((96, 128), dtype=torch.bfloat16, device=fake_device),
        "out_proj": torch.empty((128, 6144), dtype=torch.bfloat16, device=fake_device),
    }

    class _FakeCudaDevice:
        type = "cuda"

        def __eq__(self, other):
            return other == fake_device or isinstance(other, _FakeCudaDevice)

    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: _FakeCudaDevice()))
    det_decode = gated_delta.PreparedGDN(
        module, projections, source, scratch, gdn_state, dm,
        mode="decode", session=SimpleNamespace(deterministic_output=True),
        name="gdn.spec", records=records,
    )
    assert len(rec_calls) == 1
    assert rec_calls[0]["deterministic"] is True
    assert rec_calls[0]["convolution"] is None
    assert det_decode.conv_plan is not None
