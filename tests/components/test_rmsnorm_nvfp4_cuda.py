# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, mutation analysis, compiled forward, and graph-replay tests for RMSNormNVFP4."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


def _reference_nvfp4_quantize(norm_bf16: torch.Tensor, act_global_scale: torch.Tensor,
                              weight_global_scale: torch.Tensor, *, global_scale_kind: str):
    """Run b12x's standalone NVFP4 quantizer kernel as ground-truth reference."""
    import triton
    from b12x.gemm.blockscaled import _quantize
    from hyperflare_recipes.components.rms_norm import nvfp4_scale_storage_size

    rows, hidden = norm_bf16.shape
    device = norm_bf16.device
    q = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=device)
    s = torch.full((nvfp4_scale_storage_size(rows, hidden),), 0xAB, dtype=torch.uint8, device=device)
    alpha = torch.empty((1,), dtype=torch.float32, device=device)
    cap = torch.cuda.get_device_capability(device)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    chunks, num_warps, use_ptx = _quantize.quantize_launch_config(
        rows, None, hidden, fp4=True, group=16, sm_count=sms, capability=cap,
    )
    grid = (rows, triton.cdiv(hidden // 16, chunks), 1)
    _quantize.launch(
        _quantize._quantize,
        (norm_bf16, q, s, act_global_scale.reshape(1), weight_global_scale.reshape(1), alpha, rows),
        {
            "INPUT_K": hidden,
            "K": hidden,
            "FP4": True,
            "RECIPROCAL": global_scale_kind == "reciprocal",
            "GROUP": 16,
            "CHUNKS": chunks,
            "SWIGLU": False,
            "PAD_SCALE_ROWS": True,
            "USE_PTX_FP4": use_ptx,
        },
        grid,
        device=device,
        num_warps=num_warps,
        num_stages=1,
    )
    return q, s, alpha


@pytest.mark.parametrize("rows", [1, 8, 64, 128, 130])
@pytest.mark.parametrize("hidden_size", [256, 5120])
@pytest.mark.parametrize("add_residual", [False, True])
@pytest.mark.parametrize("global_scale_kind", ["multiplier", "reciprocal"])
@torch.no_grad()
def test_rmsnorm_nvfp4_cuda_parity_mutation_and_compiled_replay(
    rows, hidden_size, add_residual, global_scale_kind
):
    from b12x.preparation import PreparationSession
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table
    from hyperflare_recipes.components import rms_norm
    from hyperflare_recipes.components.rms_norm import (
        PreparedRMSNorm,
        PreparedRMSNormNVFP4,
        nvfp4_scale_storage_size,
    )
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(9100 + rows + hidden_size + int(add_residual))
    seed_source = torch.randn((rows, hidden_size), generator=g, device=device).bfloat16()
    residual = torch.randn((rows, hidden_size), generator=g, device=device).bfloat16() if add_residual else None
    weight = (0.1 * torch.randn(hidden_size, generator=g, device=device)).float()
    act_scale = torch.tensor([1.75], dtype=torch.float32, device=device)
    weight_scale = torch.tensor([0.37], dtype=torch.float32, device=device)

    # Verify torch.compile mutation analysis sees exact mutated operands.
    tile_k = min(1024, max(64, 1 << (hidden_size - 1).bit_length()))
    constants = {
        "source_stride": hidden_size,
        "residual_stride": hidden_size,
        "M": rows,
        "HIDDEN_SIZE": hidden_size,
        "TILE_K": tile_k,
        "EPS": 1e-6,
        "ZERO_CENTERED": True,
        "ADD_RESIDUAL": add_residual,
        "RECIPROCAL": global_scale_kind == "reciprocal",
        "PAD_SCALE_ROWS": rows % 128 != 0,
        "USE_PTX_FP4": torch.cuda.get_device_capability(device)[0] >= 10,
    }
    kwargs = {name: torch.empty(1, device=device) for name in (
        "Source", "Residual", "Weight", "Nvfp4Out", "ScaleOut",
        "ActGlobalScale", "WeightGlobalScale", "AlphaOut",
    )}
    mutated = set(get_mutated_tensors(
        kernel_side_table.add_kernel(rms_norm._rms_norm_nvfp4_kernel),
        kernel_side_table.add_constant_args(constants),
        kwargs,
        {},
    ))
    expected_mutated = {"Nvfp4Out", "ScaleOut", "AlphaOut"}
    if add_residual:
        expected_mutated.add("Source")
    assert mutated == expected_mutated

    # Reference: PreparedRMSNorm -> b12x NVFP4 _quantize.
    ref_source = seed_source.clone()
    ref_norm_out = torch.empty_like(ref_source)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        ref_norm = PreparedRMSNorm(
            ref_source, weight, ref_norm_out, eps=1e-6, zero_centered=True,
            residual=residual, session=session, name="ref.rms",
        )
    ref_source.copy_(seed_source)
    ref_norm(ref_source, residual)
    ref_q, ref_s, ref_alpha = _reference_nvfp4_quantize(
        ref_norm_out, act_scale, weight_scale, global_scale_kind=global_scale_kind,
    )

    scale_bytes = nvfp4_scale_storage_size(rows, hidden_size)
    source = seed_source.clone()
    op = PreparedRMSNormNVFP4(
        source, weight,
        torch.empty((rows, hidden_size // 2), dtype=torch.uint8, device=device),
        torch.empty((scale_bytes,), dtype=torch.uint8, device=device),
        torch.empty((1,), dtype=torch.float32, device=device),
        act_scale, weight_scale, eps=1e-6, zero_centered=True,
        residual=residual, global_scale_kind=global_scale_kind,
    ).functional()

    actual_q = torch.empty((rows, hidden_size // 2), dtype=torch.uint8, device=device)
    actual_s = torch.empty((scale_bytes,), dtype=torch.uint8, device=device)
    actual_alpha = torch.empty((1,), dtype=torch.float32, device=device)

    def run():
        enc = op(source, residual)
        actual_q.copy_(enc.values)
        actual_s.copy_(enc.scale_storage)
        actual_alpha.copy_(enc.alpha)

    compiled = compile_forward(run)
    source.copy_(seed_source)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    preserved_residual = None if residual is None else residual.clone()
    source.copy_(seed_source)
    actual_q.fill_(0xFF)
    actual_s.fill_(0xFF)
    actual_alpha.fill_(float("nan"))
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    assert torch.equal(source, ref_source)
    if preserved_residual is not None:
        assert torch.equal(residual, preserved_residual)
    assert torch.equal(actual_alpha, ref_alpha)
    # Match rate against PreparedRMSNorm + b12x _quantize (>99.5% exact bytes; minor BF16 ULP ties possible).
    assert (actual_s == ref_s).float().mean() > 0.995
    assert (actual_q == ref_q).float().mean() > 0.995
    # Verify software fallback matches PTX path bit-for-bit on the same kernel.
    if torch.cuda.get_device_capability(device)[0] >= 10:
        sw_source = seed_source.clone()
        sw_op = PreparedRMSNormNVFP4(
            sw_source, weight,
            torch.empty((rows, hidden_size // 2), dtype=torch.uint8, device=device),
            torch.empty((scale_bytes,), dtype=torch.uint8, device=device),
            torch.empty((1,), dtype=torch.float32, device=device),
            act_scale, weight_scale, eps=1e-6, zero_centered=True,
            residual=residual, global_scale_kind=global_scale_kind, use_ptx_fp4=False,
        )
        sw_enc = sw_op()
        assert torch.equal(sw_enc.values, actual_q)
        assert torch.equal(sw_enc.scale_storage, actual_s)
        assert torch.equal(sw_enc.alpha, actual_alpha)


@pytest.mark.parametrize("rows", [128, 130, 512])
@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("global_scale_kind", ["multiplier", "reciprocal"])
@torch.no_grad()
def test_rmsnorm_nvfp4_with_quantized_projection_end_to_end_gemm_parity(
    rows, functional, global_scale_kind
):
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components import sm103_projection
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.rms_norm import (
        NVFP4Encoded,
        PreparedRMSNorm,
        PreparedRMSNormNVFP4,
        nvfp4_scale_storage_size,
    )
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda:0")
    if sm103_projection.is_sm103(device) or torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("requires SM120/SM121 b12x NVFP4 dense GEMM")

    hidden, out_features = 512, 256
    g = torch.Generator(device=device).manual_seed(1234 + rows)
    seed_source = torch.randn((rows, hidden), generator=g, device=device).bfloat16()
    residual = torch.randn((rows, hidden), generator=g, device=device).bfloat16()
    norm_weight = (0.1 * torch.randn(hidden, generator=g, device=device)).float()

    # Build a valid NVFP4LinearWeight using b12x pack_weight.
    w_bf16 = torch.randn((out_features, hidden), generator=g, device=device).bfloat16()
    w_gscale = torch.tensor([0.5], dtype=torch.float32, device=device)
    act_gscale = torch.tensor([2.0], dtype=torch.float32, device=device)
    w_q, w_s, _ = _reference_nvfp4_quantize(
        w_bf16, w_gscale, torch.ones((1,), dtype=torch.float32, device=device),
        global_scale_kind="multiplier",
    )
    weight = blockscaled.pack_weight(
        w_q, w_s, recipe="nvfp4",
        global_scale=w_gscale, global_scale_kind=global_scale_kind,
        activation_global_scale=act_gscale,
    )

    ref_source = seed_source.clone()
    ref_normed = torch.empty_like(ref_source)
    ref_out = torch.empty((rows, out_features), dtype=torch.bfloat16, device=device)
    fused_source = seed_source.clone()
    fused_out = torch.empty((rows, out_features), dtype=torch.bfloat16, device=device)
    scale_bytes = nvfp4_scale_storage_size(rows, hidden)
    enc_bufs = NVFP4Encoded(
        torch.empty((rows, hidden // 2), dtype=torch.uint8, device=device),
        torch.empty((scale_bytes,), dtype=torch.uint8, device=device),
        torch.empty((1,), dtype=torch.float32, device=device),
    )
    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        ref_norm = PreparedRMSNorm(
            ref_source, norm_weight, ref_normed, eps=1e-6, zero_centered=True,
            residual=residual, session=session, name="ref.norm",
        )
        ref_proj = QuantizedProjection(
            ref_normed, weight, ref_out, session=session, name="ref.proj",
            activation_mode="quantized", workspace=arena,
        )
        fused_norm = PreparedRMSNormNVFP4(
            fused_source, norm_weight, enc_bufs.values, enc_bufs.scale_storage, enc_bufs.alpha,
            act_gscale, w_gscale, eps=1e-6, zero_centered=True,
            residual=residual, global_scale_kind=global_scale_kind,
        )
        fused_proj = QuantizedProjection(
            fused_source, weight, fused_out, session=session, name="fused.proj",
            activation_mode="quantized", workspace=arena, encoded_nvfp4=enc_bufs,
        )
        if functional:
            fused_norm = fused_norm.functional()
            fused_proj = fused_proj.functional(session=session)
    arena.finalize()

    ref_source.copy_(seed_source)
    ref_norm(ref_source, residual)
    expected = ref_proj(ref_normed).clone()

    observed = torch.empty_like(expected)

    def run():
        enc = fused_norm(fused_source, residual)
        observed.copy_(fused_proj(encoded_nvfp4=enc))

    compiled = compile_forward(run)
    fused_source.copy_(seed_source)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    fused_source.copy_(seed_source)
    observed.fill_(float("nan"))
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    assert torch.equal(fused_source, ref_source)
    a, b = observed.float(), expected.float()
    assert torch.isfinite(a).all()
    relative = float((a - b).norm() / b.norm().clamp_min(1e-12))
    cosine = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
    assert relative <= 0.005 and cosine >= 0.9999, (rows, relative, cosine)
