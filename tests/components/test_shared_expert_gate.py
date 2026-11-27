# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU structural, compilation, and wiring tests for PreparedSharedExpertGate."""

from __future__ import annotations

import gc
from types import SimpleNamespace
import weakref

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components import mlp, shared_expert_gate
from hyperflare_recipes.components.shared_expert_gate import (
    PreparedSharedExpertGate,
    _shared_expert_gate_block_c,
    _shared_expert_gate_kernel,
)
from hyperflare_recipes.recipes.qwen38 import moe


@pytest.mark.parametrize(
    ("rows", "cols", "expected_block_c"),
    [
        (1, 2560, 256),
        (8, 2560, 256),
        (64, 2560, 256),
        (65, 2560, 512),
        (128, 2560, 512),
        (4096, 2560, 512),
        (1, 16, 128),
        (512, 128, 128),
        (512, 300, 512),
    ],
)
def test_shared_expert_gate_block_size_policy(rows, cols, expected_block_c):
    assert _shared_expert_gate_block_c(rows, cols) == expected_block_c


@pytest.mark.parametrize("rows", [1, 64, 128, 4096])
@pytest.mark.parametrize("add_routed", [False, True])
def test_shared_expert_gate_specialization_functional_and_validation(monkeypatch, rows, add_routed):
    warmups = []
    monkeypatch.setattr(
        shared_expert_gate,
        "warmup_triton",
        lambda kernel, args, grid, **opts: warmups.append((kernel, args, grid, opts)) or object(),
    )

    cols = 2560
    projected = torch.zeros((rows, cols), dtype=torch.bfloat16)
    gate = torch.zeros((rows, 1), dtype=torch.bfloat16)
    routed = torch.zeros((rows, cols), dtype=torch.bfloat16) if add_routed else None
    output = torch.empty((rows, cols), dtype=torch.bfloat16)

    op = PreparedSharedExpertGate(projected, gate, output, routed=routed, add_routed=add_routed)
    expected_block_c = 256 if rows <= 64 else 512
    assert len(warmups) == 1
    kernel, args, grid, opts = warmups[0]
    assert kernel is _shared_expert_gate_kernel.fn
    assert grid == (rows, triton.cdiv(cols, expected_block_c), 1)
    assert opts == {
        "num_warps": 4,
        "COLS": cols,
        "BLOCK_C": expected_block_c,
        "HAS_ROUTED": add_routed,
    }
    # Never pass None pointer operands to Triton kernels (AOTInductor requires non-None pointers).
    assert all(arg is not None for arg in args)
    assert args[0] is projected
    assert args[1] is gate
    assert args[2] is (routed if add_routed else projected)
    assert args[3] is output

    # Bound mode reuses pre-bound output buffer.
    launches = []

    def fake_launch(k, compiled, launch_args, launch_grid, **launch_opts):
        launches.append((k, launch_args, launch_grid, launch_opts))
        launch_args[3].fill_(3.0 if launch_opts["HAS_ROUTED"] else 1.5)

    monkeypatch.setattr(shared_expert_gate, "launch_triton", fake_launch)
    bound_out = op()
    assert bound_out is output
    assert (bound_out == (3.0 if add_routed else 1.5)).all()
    assert launches[0][0] is _shared_expert_gate_kernel
    assert launches[0][1] is op.args

    # Functional mode releases preparation buffers and allocates contiguous BF16 output.
    held = [projected, gate, output] + ([routed] if routed is not None else [])
    refs = [weakref.ref(t) for t in held]
    assert op.functional() is op
    assert op.functional() is op  # idempotent
    del warmups, launches, bound_out, held, projected, gate, routed, output, kernel, args
    gc.collect()
    assert all(ref() is None for ref in refs)

    rt_launches = []

    def fake_rt_launch(k, compiled, launch_args, launch_grid, **launch_opts):
        rt_launches.append((k, launch_args, launch_grid, launch_opts))
        launch_args[3].fill_(4.0 if launch_opts["HAS_ROUTED"] else 2.0)

    monkeypatch.setattr(shared_expert_gate, "launch_triton", fake_rt_launch)
    rt_proj = torch.zeros((rows, cols), dtype=torch.bfloat16)
    rt_gate = torch.zeros((rows, 1), dtype=torch.bfloat16)
    rt_routed = torch.zeros((rows, cols), dtype=torch.bfloat16) if add_routed else None
    rt_out = op(rt_proj, rt_gate, rt_routed)
    assert rt_out.dtype == torch.bfloat16 and rt_out.shape == (rows, cols) and rt_out.is_contiguous()
    assert (rt_out == (4.0 if add_routed else 2.0)).all()
    assert all(arg is not None for arg in rt_launches[0][1])
    assert rt_launches[0][1][2] is (rt_routed if add_routed else rt_proj)
    assert rt_launches[0][1][3] is rt_out

    # Runtime validation guards.
    with pytest.raises(ValueError, match="projected and gate"):
        op()
    with pytest.raises(ValueError, match="projected operand"):
        op(rt_proj.float(), rt_gate, rt_routed)
    with pytest.raises(ValueError, match="logits"):
        op(rt_proj, rt_gate.reshape(rows), rt_routed)
    if add_routed:
        with pytest.raises(ValueError, match="requires routed"):
            op(rt_proj, rt_gate, None)
        with pytest.raises(ValueError, match="routed operand"):
            op(rt_proj, rt_gate, rt_routed.float())
    else:
        with pytest.raises(ValueError, match="does not accept routed"):
            op(rt_proj, rt_gate, torch.zeros_like(rt_proj))


def test_shared_expert_gate_init_validation(monkeypatch):
    monkeypatch.setattr(shared_expert_gate, "warmup_triton", lambda *a, **kw: object())
    proj = torch.zeros((4, 2560), dtype=torch.bfloat16)
    gate = torch.zeros((4, 1), dtype=torch.bfloat16)
    out = torch.empty((4, 2560), dtype=torch.bfloat16)
    routed = torch.zeros((4, 2560), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="add_routed=True requires a routed tensor"):
        PreparedSharedExpertGate(proj, gate, out, routed=None, add_routed=True)
    with pytest.raises(ValueError, match="add_routed=False does not accept a routed tensor"):
        PreparedSharedExpertGate(proj, gate, out, routed=routed, add_routed=False)
    with pytest.raises(ValueError, match="projected values"):
        PreparedSharedExpertGate(proj.float(), gate, out)
    with pytest.raises(ValueError, match="gate logits"):
        PreparedSharedExpertGate(proj, torch.zeros((4, 2), dtype=torch.bfloat16), out)
    with pytest.raises(ValueError, match="output"):
        PreparedSharedExpertGate(proj, gate, out.float())
    with pytest.raises(ValueError, match="routed values"):
        PreparedSharedExpertGate(proj, gate, out, routed=routed[:, ::2], add_routed=True)


def test_shared_expert_gate_offline_sm121_ptx_mutation_and_aot_roundtrip(monkeypatch):
    from torch._dynamo.aot_compile_types import _serialize_triton_kernel
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table
    from ignition.preparation.aot import _deserialized_triton_launch, _serialized_triton_launch

    target = GPUTarget("cuda", 121, 32)
    sig = {"Projected": "*bf16", "Gate": "*bf16", "Routed": "*bf16", "Output": "*bf16"}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(4)}

    for has_routed in (False, True):
        for block_c in (256, 512):
            compiled = triton.compile(
                ASTSource(
                    fn=_shared_expert_gate_kernel.fn,
                    signature=sig,
                    constexprs={"COLS": 2560, "BLOCK_C": block_c, "HAS_ROUTED": has_routed},
                    attrs=attrs,
                ),
                target=target,
                options={"num_warps": 4},
            )
            ptx = compiled.asm["ptx"]
            assert compiled.metadata.shared == 0
            assert "div.rn.f32" in ptx
            assert "evict_first" in ptx
            assert "ld.global" in ptx and "st.global" in ptx
            assert ".local" not in ptx

    # Verify TTIR mutation analysis and AOT Triton serialization roundtrip without touching a GPU.
    previous_driver = triton.runtime.driver._active
    triton.runtime.driver.set_active(SimpleNamespace(get_current_target=lambda: target))
    try:
        for has_routed in (False, True):
            constants = {"COLS": 2560, "BLOCK_C": 256, "HAS_ROUTED": has_routed}
            kwargs = {name: torch.empty(1, dtype=torch.bfloat16) for name in ("Projected", "Gate", "Routed", "Output")}
            mutated = set(
                get_mutated_tensors(
                    kernel_side_table.add_kernel(_shared_expert_gate_kernel),
                    kernel_side_table.add_constant_args(constants),
                    kwargs,
                    {},
                )
            )
            assert mutated == {"Output"}

            fn, serialized_constants = _serialized_triton_launch(_shared_expert_gate_kernel, constants, kwargs)
            assert fn is _shared_expert_gate_kernel.fn
            assert serialized_constants["num_warps"] == 4
            assert serialized_constants["HAS_ROUTED"] is has_routed
            info = _serialize_triton_kernel(fn)
            assert _deserialized_triton_launch(info) is _shared_expert_gate_kernel.fn
    finally:
        triton.runtime.driver._active = previous_driver


def test_prepared_shared_expert_wires_both_triton_gates_on_cuda_and_preserves_static_reference(monkeypatch):
    created_gates = []

    class _FakePreparedGate:
        def __init__(self, projected, gate, output, *, routed=None, add_routed=None, session=None, name=None):
            self.projected = projected
            self.gate = gate
            self.output = output
            self.routed = routed
            self.add_routed = add_routed
            self.name = name
            self.is_functional = False
            self.calls = []
            created_gates.append(self)

        def functional(self, *, session=None):
            self.is_functional = True
            return self

        def __call__(self, projected=None, gate=None, routed=None):
            self.calls.append((projected, gate, routed))
            base = projected * torch.sigmoid(gate)
            return base if routed is None else routed + base

    monkeypatch.setattr(moe, "PreparedSharedExpertGate", _FakePreparedGate)
    monkeypatch.setattr(moe, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(mlp, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(mlp.hyperconnection, "Caps", lambda **kw: kw)
    monkeypatch.setattr(mlp.hyperconnection, "plan", lambda *a, **kw: SimpleNamespace(request=lambda **k: k))

    # 1. Staticmethod call on the class always uses the reference implementation.
    g = torch.Generator().manual_seed(42)
    p = torch.randn((4, 16), generator=g, dtype=torch.bfloat16)
    gl = torch.randn((4, 1), generator=g, dtype=torch.bfloat16)
    r = torch.randn((4, 16), generator=g, dtype=torch.bfloat16)
    torch.testing.assert_close(moe.PreparedSharedExpert.finish_runtime(p, gl), p * torch.sigmoid(gl), rtol=0, atol=0)
    torch.testing.assert_close(
        moe.PreparedSharedExpert.finish_runtime(p, gl, r), r + (p * torch.sigmoid(gl)), rtol=0, atol=0
    )

    # 2. CPU construction leaves Triton gates unset and falls back to reference math.
    cpu_source = torch.zeros((4, 2560), dtype=torch.bfloat16)
    weights = moe.SharedExpertWeights(
        torch.empty((1280, 2560), dtype=torch.bfloat16, device="meta"),
        torch.empty((2560, 640), dtype=torch.bfloat16, device="meta"),
        torch.empty((1, 2560), dtype=torch.bfloat16, device="meta"),
    )
    cpu_shared = moe.PreparedSharedExpert(
        cpu_source, weights, session=SimpleNamespace(prepare=lambda _: None), name="cpu.shared"
    )
    assert cpu_shared.gate_only is None and cpu_shared.gate_add is None
    assert created_gates == []
    torch.testing.assert_close(cpu_shared.finish_runtime(p, gl, r), r + (p * torch.sigmoid(gl)), rtol=0, atol=0)

    # 3. CUDA construction prepares both gate_only and gate_add eagerly, releases on functional(),
    #    dispatches both paths, and remains compatible with observe_moe-style attribute wrapping.
    class _FakeCudaDevice:
        type = "cuda"

        def __eq__(self, other):
            return isinstance(other, _FakeCudaDevice) or other == torch.device("cpu")

    fake_cuda = _FakeCudaDevice()
    scratch = moe.SharedExpertScratch.allocate(4, "cpu")
    routed_buf = torch.zeros((4, 2560), dtype=torch.bfloat16)
    combined_buf = torch.zeros((4, 2560), dtype=torch.bfloat16)
    real_device_prop = torch.Tensor.device
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: fake_cuda))
    try:
        cuda_shared = moe.PreparedSharedExpert(
            cpu_source,
            weights,
            session=SimpleNamespace(prepare=lambda _: None),
            name="cuda.shared",
            scratch=scratch,
            routed_output=routed_buf,
            combined_output=combined_buf,
        )
    finally:
        monkeypatch.setattr(torch.Tensor, "device", real_device_prop)

    assert len(created_gates) == 2
    assert cuda_shared.gate_only is created_gates[0] and cuda_shared.gate_only.add_routed is False
    assert cuda_shared.gate_add is created_gates[1] and cuda_shared.gate_add.add_routed is True
    assert cuda_shared.gate_add.routed is routed_buf and cuda_shared.gate_add.output is combined_buf

    cuda_shared.functional(session=None)
    assert cuda_shared.gate_only.is_functional and cuda_shared.gate_add.is_functional

    p2560 = torch.randn((4, 2560), generator=g, dtype=torch.bfloat16)
    gl4 = torch.randn((4, 1), generator=g, dtype=torch.bfloat16)
    r2560 = torch.randn((4, 2560), generator=g, dtype=torch.bfloat16)
    out_only = cuda_shared.finish_runtime(p2560, gl4)
    out_add = cuda_shared.finish_runtime(p2560, gl4, r2560)
    assert len(cuda_shared.gate_only.calls) == 1 and cuda_shared.gate_only.calls[0] == (p2560, gl4, None)
    assert len(cuda_shared.gate_add.calls) == 1 and cuda_shared.gate_add.calls[0] == (p2560, gl4, r2560)
    torch.testing.assert_close(out_only, p2560 * torch.sigmoid(gl4), rtol=0, atol=0)
    torch.testing.assert_close(out_add, r2560 + (p2560 * torch.sigmoid(gl4)), rtol=0, atol=0)

    # observe_moe pattern: capture bound finish_runtime, then shadow with wrapper.
    orig_finish = cuda_shared.finish_runtime
    observed = []

    def wrapper(projected, gate, routed=None):
        observed.append(routed is not None)
        return orig_finish(projected, gate, routed)

    cuda_shared.finish_runtime = wrapper
    cuda_shared.finish_runtime(p2560, gl4, r2560)
    cuda_shared.finish_runtime(p2560, gl4)
    assert observed == [True, False]
    assert len(cuda_shared.gate_only.calls) == 2 and len(cuda_shared.gate_add.calls) == 2


@pytest.mark.parametrize("reduces_into_shared", [False, True])
def test_prepared_qwen_moe_functional_routes_through_shared_finish_runtime(reduces_into_shared):
    g = torch.Generator().manual_seed(77)
    source = torch.randn((4, 2560), generator=g, dtype=torch.bfloat16)
    projected = torch.randn((4, 2560), generator=g, dtype=torch.bfloat16)
    gate = torch.randn((4, 1), generator=g, dtype=torch.bfloat16)
    routed = torch.randn((4, 2560), generator=g, dtype=torch.bfloat16)

    seen_finish = []
    moe_op = object.__new__(moe.PreparedQwenMoe)
    moe_op.concurrent_shared = None
    moe_op.router_projection = lambda x: torch.zeros((4, 512), dtype=torch.bfloat16)
    moe_op.routing = lambda logits: SimpleNamespace(
        ids=torch.zeros((4, 10), dtype=torch.int32),
        weights=torch.ones((4, 10), dtype=torch.float32),
    )

    class _StubShared:
        def project_runtime(self, x):
            return projected, gate

        def finish_runtime(self, p, gl, r=None):
            seen_finish.append((p, gl, r))
            base = p * torch.sigmoid(gl)
            return base if r is None else r + base

    moe_op.shared = _StubShared()
    if reduces_into_shared:
        class _Sm103Stub:
            reduces_into_shared = True

            def stage_rows(self, x, ids, w):
                return SimpleNamespace(rows=routed)

            def reduce(self, shared, *, staged):
                return staged.rows + shared

        moe_op.experts = _Sm103Stub()
    else:
        class _B12xStub:
            reduces_into_shared = False

            def __call__(self, x, ids, w):
                return routed

        moe_op.experts = _B12xStub()

    result = moe_op(source)
    assert len(seen_finish) == 1
    assert seen_finish[0][0] is projected and seen_finish[0][1] is gate
    assert seen_finish[0][2] is (None if reduces_into_shared else routed)
    torch.testing.assert_close(result, routed + (projected * torch.sigmoid(gate)), rtol=0, atol=0)
