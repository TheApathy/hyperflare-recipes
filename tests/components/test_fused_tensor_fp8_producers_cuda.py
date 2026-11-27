# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA numerical parity and graph-replay tests for fused Tensor-FP8 producers."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


@pytest.mark.parametrize("rows", [8, 128])
@pytest.mark.parametrize("functional", [False, True])
@torch.no_grad()
def test_tensor_fp8_projection_prequantized_cuda_parity_and_graph_replay(tmp_path, rows, functional):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    g = torch.Generator().manual_seed(3101 + rows)
    values = torch.randn((256, 512), generator=g).mul(16).to(torch.float8_e4m3fn)
    weight_scale, input_scale = 0.017, 0.031
    tensors = {
        "proj.weight": values,
        "proj.weight_scale": torch.tensor(weight_scale),
        "proj.input_scale": torch.tensor(input_scale),
    }
    save_file(tensors, str(tmp_path / "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.nbytes for t in tensors.values())},
        "weight_map": {name: "weights.safetensors" for name in tensors},
    }))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"proj": {"quant_algo": "FP8"}},
    }}))
    with DirectWeightLoader(inspect_indexed_checkpoint(tmp_path), "cuda:0") as loader:
        weight = loader.load_linear("proj")

    source_bf16 = torch.randn((rows, 512), generator=g).mul(8).bfloat16().cuda()
    source_fp8 = (source_bf16.float() / weight.input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    out_bf16 = torch.empty((rows, 256), dtype=torch.bfloat16, device="cuda")
    out_fp8 = torch.empty((rows, 256), dtype=torch.bfloat16, device="cuda")

    with PreparationSession(device=source_bf16.device, autotune=False, compile_workers=0) as session:
        proj_bf16 = TensorFP8Projection(source_bf16, weight, out_bf16, session=session, name="bf16")
        proj_fp8 = TensorFP8Projection(source_bf16, weight, out_fp8, session=session, name="fp8")
        if functional:
            proj_bf16.functional(session=session)
            proj_fp8.functional(session=session)

    expected = proj_bf16(source_bf16).clone()
    observed = torch.empty_like(expected)

    def run():
        observed.copy_(proj_fp8(source_fp8))

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    observed.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)


@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
@pytest.mark.parametrize("z_scale", [None, 0.53])
@pytest.mark.parametrize("write_bf16", [False, True])
@torch.no_grad()
def test_gated_norm_tensor_fp8_cuda_parity_and_compiled_replay(activation, z_scale, write_bf16):
    from hyperflare_recipes.components import gated_norm
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from ignition.preparation.compilation import compile_forward
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table

    rows, heads, dim = 64, 48, 128
    constants = {
        "gate_row_stride": 16384, "EPS": 1e-6, "HEADS": heads, "DIM": dim, "HEAD_BLOCK": 8,
        "ROUND_NORMALIZED": True, "BF16_WEIGHT": False, "SILU_GATE": activation == "silu",
        "NORM_BEFORE_GATE": True, "WEIGHT_PER_HEAD": False,
        "HAS_GATE_SCALE": z_scale is not None, "WRITE_BF16": write_bf16,
    }
    kwargs = {name: torch.empty(1, device="cuda") for name in (
        "Hidden", "Gate", "Weight", "Output", "Live", "GateScale", "Fp8Output", "Fp8Scale",
    )}
    mutated = set(get_mutated_tensors(
        kernel_side_table.add_kernel(gated_norm._gated_rms_norm_tensor_fp8),
        kernel_side_table.add_constant_args(constants),
        kwargs,
        {},
    ))
    assert mutated == ({"Output", "Fp8Output"} if write_bf16 else {"Fp8Output"})
    g = torch.Generator(device="cuda").manual_seed(4200 + int(write_bf16) + (17 if activation == "silu" else 0))
    hidden = torch.randn((rows, heads, dim), generator=g, device="cuda").bfloat16()
    packed = torch.randn((rows, 16384), generator=g, device="cuda").bfloat16()
    gate = packed[:, 10240:].view(rows, heads, dim)
    weight = (1.0 + 0.25 * torch.randn(dim, generator=g, device="cuda")).float()
    live = torch.tensor([50], dtype=torch.int32, device="cuda")
    fp8_scale = torch.tensor([0.041], dtype=torch.float32, device="cuda")

    ref_bf16 = torch.empty_like(hidden)
    PreparedGatedRMSNorm(
        hidden, gate, weight, ref_bf16, live,
        eps=1e-6, round_normalized=True, activation=activation, z_scale=z_scale,
    )()
    ref_fp8 = (ref_bf16.view(rows, heads * dim).float() / fp8_scale).clamp(-448, 448).to(torch.float8_e4m3fn)

    norm = PreparedGatedRMSNorm(
        hidden, gate, weight,
        torch.empty_like(hidden) if write_bf16 else None,
        live,
        eps=1e-6, round_normalized=True, activation=activation, z_scale=z_scale,
        fp8_output=torch.empty((rows, heads * dim), dtype=torch.float8_e4m3fn, device="cuda"),
        fp8_input_scale=fp8_scale,
    ).functional(dynamic_live=True)

    actual_fp8 = torch.empty((rows, heads * dim), dtype=torch.float8_e4m3fn, device="cuda")
    actual_bf16 = torch.empty_like(hidden) if write_bf16 else None

    def run():
        out = norm(hidden, gate, live=live)
        if write_bf16:
            actual_bf16.copy_(out[0])
            actual_fp8.copy_(out[1])
        else:
            actual_fp8.copy_(out)

    compiled = compile_forward(run)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    allocated = torch.cuda.memory_allocated()
    for count in (50, 17, 0, 64):
        live.fill_(count)
        ref_bf16.fill_(float("nan"))
        PreparedGatedRMSNorm(
            hidden, gate, weight, ref_bf16, live,
            eps=1e-6, round_normalized=True, activation=activation, z_scale=z_scale,
        )()
        ref_fp8 = (ref_bf16.view(rows, heads * dim).float() / fp8_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(actual_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
        assert not actual_fp8.view(torch.uint8)[count:].any()
        if write_bf16:
            assert torch.equal(actual_bf16, ref_bf16)


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize("z_scale", [None, 0.53])
@torch.no_grad()
def test_gdn_recovery_verify_gated_tensor_fp8_cuda_parity_and_compiled_replay(in_place, z_scale):
    from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedRecoveredRecurrence
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from ignition.preparation.compilation import compile_forward

    key_heads, value_heads = 16, 48
    lengths = (1, 0, 1) if in_place else (4, 0, 3)
    rows, tokens, width = len(lengths), 8, 1 if in_place else 8
    live_tokens = sum(lengths)
    slots = 1 + rows
    g = torch.Generator(device="cuda").manual_seed(5300 + int(in_place))
    mixed = (torch.randn((tokens, (2 * key_heads + value_heads) * 128), generator=g, device="cuda") * 0.5).bfloat16()
    ba = torch.randn((tokens, 2 * value_heads), generator=g, device="cuda").bfloat16()
    a, b = ba[:, value_heads:], ba[:, :value_heads]
    z = torch.randn((tokens, value_heads * 128), generator=g, device="cuda").bfloat16()
    a_log = torch.rand(value_heads, generator=g, device="cuda") * 0.5
    dt_bias = torch.randn(value_heads, generator=g, device="cuda") * 0.1
    weight = (1.0 + 0.2 * torch.randn(128, generator=g, device="cuda")).float()
    initial = torch.randn((slots, value_heads, 128, 128), generator=g, device="cuda") * 0.05
    initial[0].zero_()
    fp8_scale = torch.tensor([0.037], dtype=torch.float32, device="cuda")

    metadata = DeltaMetadata.allocate(rows, torch.device("cuda"), verification_columns=width)
    starts = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    metadata.query_start_loc.copy_(starts)
    metadata.state_indices[:, 0].copy_(torch.tensor([1 + r if lengths[r] else 0 for r in range(rows)], device="cuda"))
    metadata.num_seqs.fill_(rows)
    metadata.num_tokens.fill_(live_tokens)

    state_ref = initial.clone()
    state_fp8 = initial.clone()
    rec_ref = None if in_place else GDNLayerRecords.allocate((0,), rows, torch.device("cuda"),
        key_heads=key_heads, value_heads=value_heads, width=width)[0]
    rec_fp8 = None if in_place else GDNLayerRecords.allocate((0,), rows, torch.device("cuda"),
        key_heads=key_heads, value_heads=value_heads, width=width)[0]

    ref_bf16 = torch.full((tokens, value_heads * 128), float("nan"), dtype=torch.bfloat16, device="cuda")
    PreparedRecoveredRecurrence(
        mixed_qkv=mixed, a=a, b=b, A_log=a_log, dt_bias=dt_bias, state=state_ref,
        metadata=metadata, output=ref_bf16, records=rec_ref,
        key_heads=key_heads, value_heads=value_heads,
        z=z, norm_weight=weight, norm_eps=1e-6, norm_activation="silu",
        round_normalized=True, z_scale=z_scale,
    )()
    ref_fp8 = (ref_bf16.float() / fp8_scale).clamp(-448, 448).to(torch.float8_e4m3fn)

    op = PreparedRecoveredRecurrence(
        mixed_qkv=mixed, a=a, b=b, A_log=a_log, dt_bias=dt_bias, state=state_fp8,
        metadata=metadata, output=torch.empty((tokens, value_heads * 128), dtype=torch.float8_e4m3fn, device="cuda"),
        records=rec_fp8, key_heads=key_heads, value_heads=value_heads,
        z=z, norm_weight=weight, norm_eps=1e-6, norm_activation="silu",
        round_normalized=True, z_scale=z_scale, fp8_input_scale=fp8_scale,
    ).functional(dynamic_metadata=True)
    actual_fp8 = torch.empty((tokens, value_heads * 128), dtype=torch.float8_e4m3fn, device="cuda")

    def run():
        actual_fp8.copy_(op(mixed, a, b, z=z, records=rec_fp8, metadata=metadata))

    compiled = compile_forward(run)
    state_fp8.copy_(initial)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    state_fp8.copy_(initial)
    actual_fp8.view(torch.uint8).fill_(0xFF)
    allocated = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    assert torch.equal(actual_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert not actual_fp8.view(torch.uint8)[live_tokens:].any()
    assert torch.equal(state_fp8, state_ref)


@pytest.mark.parametrize("tokens", [1, 8, 17])
@pytest.mark.parametrize("packed", [True, False])
@torch.no_grad()
def test_head_gate_fp8_cuda_parity_and_compiled_replay(tokens, packed):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components import head_gate
    from hyperflare_recipes.components.head_gate import PreparedHeadGate, PreparedHeadGateFP8
    from ignition.preparation.compilation import compile_forward
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table

    heads, dim = 24, 256
    cols = heads * dim if packed else dim
    mutated = set(get_mutated_tensors(
        kernel_side_table.add_kernel(head_gate._head_gate_fp8),
        kernel_side_table.add_constant_args({"gate_stride": cols, "COLS": cols, "BLOCK_C": 256}),
        {name: torch.empty(1, device="cuda") for name in ("Values", "Gates", "Output", "Fp8Scale")},
        {},
    ))
    assert mutated == {"Output"}
    g = torch.Generator(device="cuda").manual_seed(6100 + tokens + int(packed))
    attended = torch.randn((tokens, heads, dim), generator=g, device="cuda").bfloat16()
    if packed:
        qgkv = torch.randn((tokens, 2 * heads * dim + 4 * dim), generator=g, device="cuda").bfloat16()
        gate_3d = qgkv[:, heads * dim:2 * heads * dim].view(tokens, heads, dim)
        values_2d = attended.view(tokens, heads * dim)
        gates_2d = gate_3d.view(tokens, heads * dim)
    else:
        qg = torch.randn((tokens, 2 * heads * dim), generator=g, device="cuda").bfloat16()
        _, gate_3d = qg.view(tokens, heads, 2 * dim).chunk(2, dim=-1)
        values_2d = attended.view(tokens * heads, dim)
        gates_2d = gate_3d.view(tokens * heads, dim)
    fp8_scale = torch.tensor([0.055], dtype=torch.float32, device="cuda")

    # Reference: PreparedHeadGate (b12x) followed by Tensor-FP8 quantization.
    # PreparationSession primes PreparedHeadGate in place on exit, so restore ref_values before executing.
    ref_values = values_2d.clone()
    with PreparationSession(device=attended.device, autotune=False, compile_workers=0) as session:
        ref_gate = PreparedHeadGate(ref_values.unsqueeze(-1), gates_2d, session=session, name="ref.gate")
    ref_values.copy_(values_2d)
    ref_gate()
    ref_fp8 = (ref_values.float() / fp8_scale).clamp(-448, 448).to(torch.float8_e4m3fn)

    op = PreparedHeadGateFP8(
        values_2d, gates_2d, torch.empty(values_2d.shape, dtype=torch.float8_e4m3fn, device="cuda"), fp8_scale,
    ).functional()
    actual_fp8 = torch.empty(values_2d.shape, dtype=torch.float8_e4m3fn, device="cuda")

    def run():
        actual_fp8.copy_(op(values_2d, gates_2d))

    compiled = compile_forward(run)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    allocated = torch.cuda.memory_allocated()
    actual_fp8.view(torch.uint8).fill_(0xFF)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    assert (actual_fp8.view(torch.uint8) == ref_fp8.view(torch.uint8)).float().mean() > 0.999
    torch.testing.assert_close(actual_fp8.float(), ref_fp8.float(), rtol=0.125, atol=0.05)


@pytest.mark.parametrize("tokens", [1, 8, 64])
@pytest.mark.parametrize("hidden_size", [256, 5120])
@pytest.mark.parametrize("add_residual", [False, True])
@pytest.mark.parametrize("write_bf16", [False, True])
@torch.no_grad()
def test_rms_norm_fp8_cuda_parity_mutation_and_compiled_replay(tokens, hidden_size, add_residual, write_bf16):
    from b12x.preparation import PreparationSession
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table
    from hyperflare_recipes.components import rms_norm
    from hyperflare_recipes.components.rms_norm import PreparedRMSNorm, PreparedRMSNormFP8
    from ignition.preparation.compilation import compile_forward

    g = torch.Generator(device="cuda").manual_seed(7200 + tokens + hidden_size)
    seed_source = torch.randn((tokens, hidden_size), generator=g, device="cuda").bfloat16()
    residual = torch.randn((tokens, hidden_size), generator=g, device="cuda").bfloat16() if add_residual else None
    weight = (0.1 * torch.randn(hidden_size, generator=g, device="cuda")).float()
    fp8_scale = torch.tensor([0.075], dtype=torch.float32, device="cuda")

    # Verify torch.compile mutation analysis sees exact mutated operands.
    constants = {
        "source_stride": hidden_size,
        "residual_stride": hidden_size,
        "HIDDEN_SIZE": hidden_size,
        "BLOCK_H": max(256, 1 << (hidden_size - 1).bit_length()),
        "EPS": 1e-6,
        "ZERO_CENTERED": True,
        "ADD_RESIDUAL": add_residual,
        "WRITE_BF16": write_bf16,
    }
    kwargs = {name: torch.empty(1, device="cuda") for name in (
        "Source", "Residual", "Weight", "Bf16Out", "Fp8Out", "Fp8Scale",
    )}
    mutated = set(get_mutated_tensors(
        kernel_side_table.add_kernel(rms_norm._rms_norm_fp8_kernel),
        kernel_side_table.add_constant_args(constants),
        kwargs,
        {},
    ))
    expected_mutated = {"Fp8Out"}
    if add_residual:
        expected_mutated.add("Source")
    if write_bf16:
        expected_mutated.add("Bf16Out")
    assert mutated == expected_mutated

    # Reference: PreparedRMSNorm followed by Tensor-FP8 quantization.
    # PreparationSession primes PreparedRMSNorm in place on exit, so restore ref_source before executing.
    ref_source = seed_source.clone()
    ref_out = torch.empty_like(ref_source)
    with PreparationSession(device=seed_source.device, autotune=False, compile_workers=0) as session:
        ref_norm = PreparedRMSNorm(
            ref_source, weight, ref_out, eps=1e-6, zero_centered=True,
            residual=residual, session=session, name="ref.rms",
        )
    ref_source.copy_(seed_source)
    ref_norm(ref_source, residual)
    ref_fp8 = (ref_out.float() / fp8_scale).clamp(-448, 448).to(torch.float8_e4m3fn)

    source = seed_source.clone()
    op = PreparedRMSNormFP8(
        source, weight,
        torch.empty((tokens, hidden_size), dtype=torch.float8_e4m3fn, device="cuda"),
        fp8_scale, eps=1e-6,
        bf16_output=torch.empty_like(source) if write_bf16 else None,
        zero_centered=True, residual=residual,
    ).functional()

    actual_fp8 = torch.empty((tokens, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
    actual_bf16 = torch.empty_like(source) if write_bf16 else None

    def run():
        out = op(source, residual)
        if write_bf16:
            actual_bf16.copy_(out[0])
            actual_fp8.copy_(out[1])
        else:
            actual_fp8.copy_(out)

    compiled = compile_forward(run)
    source.copy_(seed_source)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    preserved_residual = None if residual is None else residual.clone()
    source.copy_(seed_source)
    actual_fp8.view(torch.uint8).fill_(0xFF)
    if write_bf16:
        actual_bf16.fill_(float("nan"))
    allocated = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    assert torch.equal(source, ref_source)
    if preserved_residual is not None:
        assert torch.equal(residual, preserved_residual)
    if write_bf16:
        lower = torch.nextafter(ref_out, torch.full_like(ref_out, -torch.inf))
        upper = torch.nextafter(ref_out, torch.full_like(ref_out, torch.inf))
        assert ((actual_bf16 >= lower) & (actual_bf16 <= upper)).all()
        assert (actual_bf16 != ref_out).float().mean() < 0.001
        exact_from_bf16 = (actual_bf16.float() / fp8_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        assert torch.equal(actual_fp8.view(torch.uint8), exact_from_bf16.view(torch.uint8))
    assert (actual_fp8.view(torch.uint8) == ref_fp8.view(torch.uint8)).float().mean() > 0.999
    torch.testing.assert_close(actual_fp8.float(), ref_fp8.float(), rtol=0.125, atol=0.05)
