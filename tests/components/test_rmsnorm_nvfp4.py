# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests, offline SM121 PTX verification, and decoder wiring tests for RMSNormNVFP4."""

from __future__ import annotations

import gc
import subprocess
import tempfile
from types import SimpleNamespace
import weakref

import pytest
import torch
import triton
from b12x.gemm.blockscaled import NVFP4LinearWeight
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import linear, rms_norm, sm103_projection
from hyperflare_recipes.components.rms_norm import (
    NVFP4Encoded,
    PreparedRMSNormNVFP4,
    nvfp4_scale_storage_size,
)
from hyperflare_recipes.recipes.qwen38_dense import decoder as dense_decoder


def _make_nvfp4_weight(out_features=256, in_features=256, *, with_act_scale=True,
                       global_scale_kind="multiplier", padded_in_features=None, device="cpu"):
    from b12x._lib.intrinsics.reference import as_grouped_scale_view

    padded_k = in_features if padded_in_features is None else padded_in_features
    values = torch.full((out_features, padded_k // 2), 0x22, dtype=torch.uint8, device=device)
    scale_bytes = nvfp4_scale_storage_size(out_features, padded_k)
    scale_raw = torch.full((1, scale_bytes), 0x38, dtype=torch.uint8, device=device)
    scale_mma = as_grouped_scale_view(scale_raw, out_features, padded_k)
    global_scale = torch.tensor([0.5], dtype=torch.float32, device=device)
    act_scale = torch.tensor([2.0], dtype=torch.float32, device=device) if with_act_scale else None
    return NVFP4LinearWeight(
        values=values,
        scale_mma=scale_mma,
        global_scale=global_scale,
        global_scale_kind=global_scale_kind,
        in_features=in_features,
        out_features=out_features,
        activation_global_scale=act_scale,
    )


def _make_encoded_nvfp4(rows, hidden_size, *, device="cpu"):
    return NVFP4Encoded(
        torch.empty((rows, hidden_size // 2), dtype=torch.uint8, device=device),
        torch.empty((nvfp4_scale_storage_size(rows, hidden_size),), dtype=torch.uint8, device=device),
        torch.empty((1,), dtype=torch.float32, device=device),
    )


@pytest.mark.parametrize("rows,hidden,expected", [
    (1, 16, 512),
    (128, 64, 512),
    (129, 64, 1024),
    (128, 5120, 80 * 512),
    (4096, 5120, 32 * 80 * 512),
])
def test_nvfp4_scale_storage_size(rows, hidden, expected):
    assert nvfp4_scale_storage_size(rows, hidden) == expected


@pytest.mark.parametrize("bad_rows,bad_hidden", [(0, 64), (-1, 64), (8, 0), (8, 24)])
def test_nvfp4_scale_storage_size_rejects_invalid_geometry(bad_rows, bad_hidden):
    with pytest.raises(ValueError, match="divisible by 16"):
        nvfp4_scale_storage_size(bad_rows, bad_hidden)


@pytest.mark.parametrize("add_residual", [False, True])
@pytest.mark.parametrize("rows,expected_pad", [(128, False), (130, True), (1, True)])
@pytest.mark.parametrize("global_scale_kind", ["multiplier", "reciprocal"])
def test_prepared_rmsnorm_nvfp4_specialization_functional_and_validation(
    monkeypatch, add_residual, rows, expected_pad, global_scale_kind
):
    warmups = []
    monkeypatch.setattr(
        rms_norm, "warmup_triton",
        lambda kernel, args, grid, **opts: warmups.append((kernel, args, grid, opts)) or object(),
    )
    monkeypatch.setattr(rms_norm, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(rms_norm, "record_numeric_tensor", lambda t: None)

    hidden = 5120
    source = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    residual = torch.zeros_like(source) if add_residual else None
    weight = torch.zeros((hidden,), dtype=torch.float32)
    encoded = _make_encoded_nvfp4(rows, hidden)
    act_scale = torch.tensor([1.5], dtype=torch.float32)
    weight_scale = torch.tensor([0.25], dtype=torch.float32)

    op = PreparedRMSNormNVFP4(
        source, weight, encoded.values, encoded.scale_storage, encoded.alpha,
        act_scale, weight_scale, eps=1e-6, zero_centered=True,
        residual=residual, global_scale_kind=global_scale_kind,
    )
    assert len(warmups) == 1
    kernel, args, grid, opts = warmups[0]
    assert kernel is rms_norm._rms_norm_nvfp4_kernel.fn
    assert grid == (rows,)
    assert args[10] == rows
    assert opts["HIDDEN_SIZE"] == hidden
    assert opts["TILE_K"] == 1024
    assert opts["ADD_RESIDUAL"] is add_residual
    assert opts["RECIPROCAL"] is (global_scale_kind == "reciprocal")
    assert opts["PAD_SCALE_ROWS"] is expected_pad
    assert opts["USE_PTX_FP4"] is False
    assert opts["num_warps"] == 8
    assert opts["num_stages"] == 1
    # Never pass None pointer operands to Triton kernels.
    assert all(arg is not None for arg in args)
    assert args[1] is (residual if add_residual else source)

    # Functional mode releases all preparation buffers.
    held = [source, encoded.values, encoded.scale_storage, encoded.alpha]
    if residual is not None:
        held.append(residual)
    refs = [weakref.ref(t) for t in held]
    assert op.functional() is op
    del warmups, kernel, args, held, source, residual, encoded
    gc.collect()
    assert all(ref() is None for ref in refs)

    launches = []

    def fake_launch(kernel, compiled, args, grid, **opts):
        launches.append((kernel, args, grid, opts))
        args[3].fill_(0x33)
        args[4].fill_(0x38)
        args[7].fill_(0.5)

    monkeypatch.setattr(rms_norm, "launch_triton", fake_launch)
    rt_src = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    rt_res = torch.zeros_like(rt_src) if add_residual else None
    result = op(rt_src, rt_res)
    assert isinstance(result, NVFP4Encoded)
    assert result.values.shape == (rows, hidden // 2) and result.values.dtype == torch.uint8
    assert result.scale_storage.shape == (nvfp4_scale_storage_size(rows, hidden),)
    assert result.alpha.shape == (1,) and result.alpha.dtype == torch.float32
    assert (result.values == 0x33).all()
    assert (result.scale_storage == 0x38).all()
    assert float(result.alpha.item()) == pytest.approx(0.5)
    assert all(arg is not None for arg in launches[0][1])

    # Runtime residual guards.
    if add_residual:
        with pytest.raises(ValueError, match="requires a residual"):
            op(rt_src, None)
    else:
        with pytest.raises(ValueError, match="does not accept a residual"):
            op(rt_src, torch.zeros_like(rt_src))


def test_prepared_rmsnorm_nvfp4_rejects_overlap_scratch_and_bad_args(monkeypatch):
    monkeypatch.setattr(rms_norm, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(rms_norm, "record_numeric_tensor", lambda t: None)

    rows, hidden = 8, 128
    source = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    weight = torch.zeros((hidden,), dtype=torch.float32)
    encoded = _make_encoded_nvfp4(rows, hidden)
    act_scale = torch.tensor([1.0], dtype=torch.float32)
    weight_scale = torch.tensor([1.0], dtype=torch.float32)

    # Non-zero implicit Triton scratch must be rejected immediately.
    monkeypatch.setattr(
        rms_norm, "warmup_triton",
        lambda *a, **kw: SimpleNamespace(metadata=SimpleNamespace(global_scratch_size=64, profile_scratch_size=0)),
    )
    with pytest.raises(RuntimeError, match="zero implicit Triton launch scratch"):
        PreparedRMSNormNVFP4(
            source, weight, encoded.values, encoded.scale_storage, encoded.alpha,
            act_scale, weight_scale, eps=1e-6,
        )

    monkeypatch.setattr(rms_norm, "warmup_triton", lambda *a, **kw: object())
    with pytest.raises(ValueError, match="eps"):
        PreparedRMSNormNVFP4(
            source, weight, encoded.values, encoded.scale_storage, encoded.alpha,
            act_scale, weight_scale, eps=-1e-6,
        )
    with pytest.raises(ValueError, match="global_scale_kind"):
        PreparedRMSNormNVFP4(
            source, weight, encoded.values, encoded.scale_storage, encoded.alpha,
            act_scale, weight_scale, eps=1e-6, global_scale_kind="bad",
        )
    with pytest.raises(ValueError, match="divisible by 16"):
        PreparedRMSNormNVFP4(
            torch.zeros((rows, 24), dtype=torch.bfloat16), torch.zeros((24,), dtype=torch.float32),
            torch.empty((rows, 12), dtype=torch.uint8), torch.empty((512,), dtype=torch.uint8),
            encoded.alpha, act_scale, weight_scale, eps=1e-6,
        )
    # Overlap between alpha_output and act_scale must be rejected.
    with pytest.raises(ValueError, match="must not overlap"):
        PreparedRMSNormNVFP4(
            source, weight, encoded.values, encoded.scale_storage, act_scale,
            act_scale, weight_scale, eps=1e-6,
        )


@pytest.mark.parametrize("rows,pad_scale_rows", [(128, False), (130, True), (1, True)])
@pytest.mark.parametrize("add_residual", [False, True])
@pytest.mark.parametrize("use_ptx_fp4", [True, False])
def test_rmsnorm_nvfp4_offline_sm121_compilation_and_mutation_analysis(
    monkeypatch, rows, pad_scale_rows, add_residual, use_ptx_fp4
):
    """Offline SM121 compile verifies 0 scratch, 0 spills, PTX FP4 conversion, and exact mutation analysis."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table

    target = GPUTarget("cuda", 121, 32)
    hidden = 5120
    tile_k = min(1024, max(64, triton.next_power_of_2(hidden)))
    sig = {
        "Source": "*bf16",
        "Residual": "*bf16",
        "Weight": "*fp32",
        "Nvfp4Out": "*u8",
        "ScaleOut": "*u8",
        "ActGlobalScale": "*fp32",
        "WeightGlobalScale": "*fp32",
        "AlphaOut": "*fp32",
        "source_stride": "i64",
        "residual_stride": "i64",
        "M": "i32",
    }
    consts = {
        "HIDDEN_SIZE": hidden,
        "TILE_K": tile_k,
        "EPS": 1e-6,
        "ZERO_CENTERED": True,
        "ADD_RESIDUAL": add_residual,
        "RECIPROCAL": False,
        "PAD_SCALE_ROWS": pad_scale_rows,
        "USE_PTX_FP4": use_ptx_fp4,
    }
    compiled = triton.compile(
        ASTSource(fn=rms_norm._rms_norm_nvfp4_kernel.fn, signature=sig, constexprs=consts),
        target=target,
        options={"num_warps": 8, "num_stages": 1, "enable_fp_fusion": False},
    )
    assert compiled.metadata.global_scratch_size == 0
    assert compiled.metadata.profile_scratch_size == 0
    ptx = compiled.asm["ptx"]
    assert ("cvt.rn.satfinite.e2m1x2.f32" in ptx) is use_ptx_fp4

    # Verify zero local spills (and zero stack frame on Blackwell PTX path) via cuobjdump.
    import shutil

    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda-13.0/bin/cuobjdump"
    if shutil.which(cuobjdump):
        with tempfile.NamedTemporaryFile(suffix=".cubin", mode="wb") as fc:
            fc.write(compiled.asm["cubin"])
            fc.flush()
            res = subprocess.run([cuobjdump, "--dump-resource-usage", fc.name],
                                 capture_output=True, text=True, check=True)
        usage_lines = [line for line in res.stdout.splitlines() if "REG:" in line]
        assert usage_lines, res.stdout
        assert "LOCAL:0" in usage_lines[0], usage_lines[0]
        if use_ptx_fp4:
            assert "STACK:0" in usage_lines[0], usage_lines[0]

    # Verify PyTorch get_mutated_tensors AST/TTIR analysis sees exact mutated operands.
    monkeypatch.setattr(triton.runtime.driver, "_active", SimpleNamespace(get_current_target=lambda: target))
    mut_consts = {"source_stride": hidden, "residual_stride": hidden, "M": rows, **consts}
    kwargs = {name: torch.empty(1) for name in (
        "Source", "Residual", "Weight", "Nvfp4Out", "ScaleOut",
        "ActGlobalScale", "WeightGlobalScale", "AlphaOut",
    )}
    mutated = set(get_mutated_tensors(
        kernel_side_table.add_kernel(rms_norm._rms_norm_nvfp4_kernel),
        kernel_side_table.add_constant_args(mut_consts),
        kwargs,
        {},
    ))
    expected = {"Nvfp4Out", "ScaleOut", "AlphaOut"}
    if add_residual:
        expected.add("Source")
    assert mutated == expected


@pytest.mark.parametrize("functional", [False, True])
def test_quantized_projection_encoded_nvfp4_bound_functional_and_tracing(monkeypatch, functional):
    from dataclasses import dataclass
    from ignition.preparation.compilation import _INVOCATIONS, _lower_storage

    @dataclass(frozen=True)
    class _FakeQuery:
        workspace_form: str = "owned"
        workspace_nbytes: int | None = None

    class _FakePlan:
        handle = 19

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=0)

    seen_queries = []
    seen_mm = []

    def fake_query(lhs, rhs, out=None, **kw):
        seen_queries.append((lhs, rhs, out, kw))
        return _FakeQuery()

    def fake_plan(query):
        return _FakePlan()

    @torch.library.custom_op("flare_test::nvfp4_dense_out", mutates_args=("out", "workspace"))
    def _fake_nvfp4_dense(lhs_q: torch.Tensor, lhs_sf: torch.Tensor,
                          rhs_q: torch.Tensor, rhs_sf: torch.Tensor,
                          alpha: torch.Tensor, out: torch.Tensor, workspace: torch.Tensor) -> None:
        out.fill_(float(alpha.item()))

    @_fake_nvfp4_dense.register_fake
    def _fake_nvfp4_dense_meta(lhs_q, lhs_sf, rhs_q, rhs_sf, alpha, out, workspace):
        pass

    def fake_mm(lhs, rhs, *, out, alpha, workspace, plan):
        seen_mm.append((lhs, rhs, out, alpha, workspace, plan))
        _fake_nvfp4_dense(lhs[0], lhs[1], rhs[0], rhs[1], alpha, out, workspace)
        return out

    monkeypatch.setattr(sm103_projection, "is_sm103", lambda device: False)
    monkeypatch.setattr(linear, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(linear, "declare", lambda session, requests: None)
    monkeypatch.setattr(linear, "register_finalizer", lambda session, fn, **kw: fn())
    monkeypatch.setattr(linear.blockscaled, "query_from_call", fake_query)
    monkeypatch.setattr(linear.blockscaled, "plan", fake_plan)
    monkeypatch.setattr(linear.blockscaled, "mm", fake_mm)

    rows, hidden, out_features = 128, 256, 512
    source = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    weight = _make_nvfp4_weight(out_features=out_features, in_features=hidden)
    output = torch.empty((rows, out_features), dtype=torch.bfloat16)
    encoded = _make_encoded_nvfp4(rows, hidden)
    encoded.values.fill_(0x22)
    encoded.scale_storage.fill_(0x38)
    encoded.alpha.fill_(3.25)

    proj = linear.QuantizedProjection(
        source, weight, output, session=None, name="test.nvfp4",
        activation_mode="quantized", encoded_nvfp4=encoded,
    )
    assert len(seen_queries) == 1
    q_lhs, q_rhs, q_out, q_kw = seen_queries[0]
    assert q_lhs[0].shape == (rows, hidden // 2, 1) and q_lhs[1].ndim == 6 and q_lhs[1].dtype == torch.float8_e4m3fn
    assert q_rhs[0].shape == (out_features, hidden // 2, 1) and q_rhs[1] is weight.scale_mma
    assert q_out.shape == (rows, out_features, 1)
    assert q_kw["ab_dtype"] == "float4_e2m1fn" and q_kw["sf_dtype"] == "float8_e4m3fn" and q_kw["sf_vec_size"] == 16

    if functional:
        refs = [weakref.ref(t) for t in (output, encoded.values, encoded.scale_storage, encoded.alpha)]
        proj.functional(session=None)
        seen_queries.clear()
        del output, encoded, q_lhs, q_rhs, q_out, q_kw
        gc.collect()
        assert all(ref() is None for ref in refs)
        with pytest.raises(ValueError, match="requires encoded_nvfp4"):
            proj()
        rt_enc = _make_encoded_nvfp4(rows, hidden)
        rt_enc.alpha.fill_(2.5)
        result = proj(encoded_nvfp4=rt_enc)
        assert result.shape == (rows, out_features) and result.dtype == torch.bfloat16
        assert torch.all(result == 2.5)
        # Positional NVFP4Encoded also works; BF16 source is rejected.
        result2 = proj(rt_enc)
        assert torch.all(result2 == 2.5)
        with pytest.raises(ValueError, match="not a BF16 source"):
            proj(source)

        # Verify FX tracing + _lower_storage succeeds cleanly on functional NVFP4 projection.
        module = make_fx(lambda: proj(encoded_nvfp4=rt_enc))()
        calls = _lower_storage(module)
        module.recompile()
        token = _INVOCATIONS.set(calls)
        try:
            traced_out = module()
        finally:
            _INVOCATIONS.reset(token)
        assert torch.all(traced_out == 2.5)
    else:
        result = proj()
        assert result is output
        assert torch.all(result == 3.25)
        assert len(seen_mm) == 1


def test_post_attention_layernorm_nvfp4_cutoff_and_grouped_mlp_wiring(monkeypatch):
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda device: False)

    weight_nvfp4 = _make_nvfp4_weight(out_features=512, in_features=256, with_act_scale=True)
    weight_no_act = _make_nvfp4_weight(out_features=512, in_features=256, with_act_scale=False)
    weight_bf16 = torch.empty((512, 256), dtype=torch.bfloat16)
    weights = SimpleNamespace(projections={
        "layers.0.mlp.gate_up": weight_nvfp4,
        "layers.1.mlp.gate_up": weight_no_act,
        "layers.2.mlp.gate_up": weight_bf16,
        # layer 3 ungrouped (no gate_up)
    })

    auto_session = SimpleNamespace(native_dense_activations=False)
    native_session = SimpleNamespace(native_dense_activations=True)

    # Small decode/verify M < 128 MUST NOT force W4A4 unless native_dense_activations is True.
    for small_m in (1, 8, 16, 64, 127):
        src = torch.empty((small_m, 256), dtype=torch.bfloat16)
        assert dense_decoder._post_attention_layernorm_nvfp4_spec(weights, 0, src, auto_session) is None
        assert dense_decoder._post_attention_layernorm_nvfp4_spec(weights, 0, src, native_session) is weight_nvfp4

    # Prefill M >= 128 activates fused RMSNormNVFP4 for NVFP4 weights with activation_global_scale.
    for large_m in (128, 256, 4096):
        src = torch.empty((large_m, 256), dtype=torch.bfloat16)
        assert dense_decoder._post_attention_layernorm_nvfp4_spec(weights, 0, src, auto_session) is weight_nvfp4
        assert dense_decoder._post_attention_layernorm_nvfp4_spec(weights, 1, src, auto_session) is None
        assert dense_decoder._post_attention_layernorm_nvfp4_spec(weights, 2, src, auto_session) is None
        assert dense_decoder._post_attention_layernorm_nvfp4_spec(weights, 3, src, auto_session) is None

    # SM103 must disable fused NVFP4 path.
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda device: True)
    assert dense_decoder._post_attention_layernorm_nvfp4_spec(
        weights, 0, torch.empty((128, 256), dtype=torch.bfloat16), native_session
    ) is None

    # Verify GroupedMLP forwards NVFP4Encoded through gate_up(encoded_nvfp4=source).
    mlp = object.__new__(dense_decoder.GroupedMLP)
    torch.nn.Module.__init__(mlp)
    seen = []
    mlp.encoded_nvfp4 = True
    mlp.down_source_is_gate_up = True
    mlp.gate_up = lambda source=None, *, encoded_nvfp4=None: (
        seen.append(("gate_up", source, encoded_nvfp4)) or torch.ones((128, 512), dtype=torch.bfloat16)
    )
    mlp.down = lambda x: seen.append(("down", x.shape)) or torch.zeros((128, 256), dtype=torch.bfloat16)
    enc = _make_encoded_nvfp4(128, 256)
    out = mlp(enc)
    assert out.shape == (128, 256)
    assert seen == [("gate_up", None, enc), ("down", torch.Size([128, 512]))]
