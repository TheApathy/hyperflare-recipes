# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA numerical parity, kernel-count, AOT, and graph-replay tests for PreparedSharedExpertGate."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


def _graph_kernel_node_count(graph: torch.cuda.CUDAGraph) -> int:
    from cuda.bindings import driver as cuda

    raw = cuda.CUgraph(graph.raw_cuda_graph())
    status, _, count = cuda.cuGraphGetNodes(raw, 0)
    assert status == cuda.CUresult.CUDA_SUCCESS
    status, nodes, _ = cuda.cuGraphGetNodes(raw, count)
    assert status == cuda.CUresult.CUDA_SUCCESS
    kernel_nodes = 0
    for node in nodes:
        status, node_type = cuda.cuGraphNodeGetType(node)
        assert status == cuda.CUresult.CUDA_SUCCESS
        if node_type == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            kernel_nodes += 1
    return kernel_nodes


@torch.no_grad()
@pytest.mark.parametrize("add_routed", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_shared_expert_gate_all_finite_bf16_bit_exact_parity(add_routed, compiled):
    from hyperflare_recipes.components.shared_expert_gate import PreparedSharedExpertGate
    from ignition.preparation.compilation import compile_forward

    gates = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gates = gates[torch.isfinite(gates)].view(-1, 1).contiguous()
    g = torch.Generator(device="cuda").manual_seed(9581 + int(add_routed))
    projected = torch.randn((gates.shape[0], 16), generator=g, device="cuda", dtype=torch.bfloat16)
    routed = torch.randn_like(projected) if add_routed else None
    out_buf = torch.empty_like(projected)

    op = PreparedSharedExpertGate(
        projected, gates, torch.empty_like(projected), routed=routed, add_routed=add_routed
    ).functional()

    def run():
        out_buf.copy_(op(projected, gates, routed))
        return out_buf

    call = compile_forward(run) if compiled else run
    call()
    torch.cuda.synchronize()

    expected = projected * torch.sigmoid(gates)
    if routed is not None:
        expected = routed + expected
    torch.testing.assert_close(out_buf.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 8, 64, 128, 4096])
@pytest.mark.parametrize("add_routed", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_shared_expert_gate_qwen38_geometry_parity_and_graph_replay(tokens, add_routed, compiled):
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table
    from hyperflare_recipes.components.shared_expert_gate import (
        PreparedSharedExpertGate,
        _shared_expert_gate_block_c,
        _shared_expert_gate_kernel,
    )
    from ignition.preparation.compilation import compile_forward

    cols = 2560
    constants = {
        "COLS": cols,
        "BLOCK_C": _shared_expert_gate_block_c(tokens, cols),
        "HAS_ROUTED": add_routed,
    }
    mutated = set(
        get_mutated_tensors(
            kernel_side_table.add_kernel(_shared_expert_gate_kernel),
            kernel_side_table.add_constant_args(constants),
            {name: torch.empty(1, dtype=torch.bfloat16, device="cuda") for name in ("Projected", "Gate", "Routed", "Output")},
            {},
        )
    )
    assert mutated == {"Output"}

    g = torch.Generator(device="cuda").manual_seed(8100 + tokens + int(add_routed))
    projected = torch.randn((tokens, cols), generator=g, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((tokens, 1), generator=g, device="cuda", dtype=torch.bfloat16)
    routed = torch.randn((tokens, cols), generator=g, device="cuda", dtype=torch.bfloat16) if add_routed else None
    actual = torch.empty((tokens, cols), device="cuda", dtype=torch.bfloat16)

    op = PreparedSharedExpertGate(
        projected, gate, torch.empty_like(actual), routed=routed, add_routed=add_routed
    ).functional()

    def run():
        actual.copy_(op(projected, gate, routed))

    call = compile_forward(run) if compiled else run
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()

    for step in range(2):
        projected.normal_(std=0.5, generator=g)
        gate.normal_(std=2.0, generator=g)
        if routed is not None:
            routed.normal_(std=0.5, generator=g)
        actual.fill_(float("nan"))
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        expected = projected * torch.sigmoid(gate)
        if routed is not None:
            expected = routed + expected
        torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
    graph.reset()


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 128, 4096])
@pytest.mark.parametrize("add_routed", [False, True])
def test_shared_expert_gate_single_kernel_launch_in_cuda_graph(tokens, add_routed):
    from hyperflare_recipes.components.shared_expert_gate import PreparedSharedExpertGate
    from hyperflare_recipes.recipes.qwen38.moe import PreparedSharedExpert

    cols = 2560
    g = torch.Generator(device="cuda").manual_seed(9200 + tokens + int(add_routed))
    projected = torch.randn((tokens, cols), generator=g, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((tokens, 1), generator=g, device="cuda", dtype=torch.bfloat16)
    routed = torch.randn((tokens, cols), generator=g, device="cuda", dtype=torch.bfloat16) if add_routed else None
    output = torch.empty((tokens, cols), device="cuda", dtype=torch.bfloat16)

    op = PreparedSharedExpertGate(projected, gate, output, routed=routed, add_routed=add_routed)
    op()
    torch.cuda.synchronize()

    fused_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(fused_graph):
        op()
    fused_graph.instantiate()
    fused_kernels = _graph_kernel_node_count(fused_graph)
    fused_graph.reset()
    assert fused_kernels == 1

    # Compare against the unfused ATen path (2 kernels without routed, 3 kernels with routed).
    PreparedSharedExpert.finish_runtime(projected, gate, routed)
    torch.cuda.synchronize()
    unfused_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(unfused_graph):
        PreparedSharedExpert.finish_runtime(projected, gate, routed)
    unfused_graph.instantiate()
    unfused_kernels = _graph_kernel_node_count(unfused_graph)
    unfused_graph.reset()
    assert unfused_kernels == (3 if add_routed else 2)


@torch.no_grad()
@pytest.mark.parametrize("add_routed", [False, True])
def test_shared_expert_gate_aot_save_load_without_retracing(tmp_path, monkeypatch, add_routed):
    from hyperflare_recipes.components.shared_expert_gate import PreparedSharedExpertGate
    from ignition.preparation import aot

    tokens, cols = 16, 2560
    g = torch.Generator(device="cuda").manual_seed(9300 + int(add_routed))
    projected = torch.randn((tokens, cols), generator=g, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((tokens, 1), generator=g, device="cuda", dtype=torch.bfloat16)
    routed = torch.randn((tokens, cols), generator=g, device="cuda", dtype=torch.bfloat16) if add_routed else None
    actual = torch.empty((tokens, cols), device="cuda", dtype=torch.bfloat16)

    op = PreparedSharedExpertGate(
        projected, gate, torch.empty_like(actual), routed=routed, add_routed=add_routed
    ).functional()

    def forward():
        actual.copy_(op(projected, gate, routed))

    artifact = aot.aot_forward(forward)
    artifact(forward)
    path = tmp_path / f"shared-gate-{int(add_routed)}.bin"
    artifact.save_compiled_function(str(path))

    def forbidden(*args, **kwargs):
        raise AssertionError("restoring PreparedSharedExpertGate must not trace or compile")

    monkeypatch.setattr(aot, "make_fx", forbidden)
    monkeypatch.setattr(aot.StorageBackend, "__init__", forbidden)
    monkeypatch.setattr(torch._dynamo.convert_frame, "fullgraph_capture", forbidden)
    with path.open("rb") as file:
        restored = torch.compiler.load_compiled_function(file)

    assert restored.guard_check(forward)
    restored(forward)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        restored(forward)

    projected.normal_(std=0.5, generator=g)
    gate.normal_(std=1.5, generator=g)
    if routed is not None:
        routed.normal_(std=0.5, generator=g)
    actual.fill_(float("nan"))
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    expected = projected * torch.sigmoid(gate)
    if routed is not None:
        expected = routed + expected
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
    graph.reset()
