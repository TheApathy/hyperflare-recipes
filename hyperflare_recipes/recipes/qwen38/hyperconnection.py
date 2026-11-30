# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen hyperconnection mixing and residual injection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import itertools
import weakref

import torch
import triton
from b12x.gemm import bf16_gemv, hyperconnection_gate
from b12x.gemm.blockscaled._quantize import _quantize as _quantize_nvfp4_kernel
from b12x.gemm.hyperconnection_gate._kernel import (
    projection_gate_fp8 as _projection_gate_fp8_kernel,
    projection_gate_fp8_nvfp4norm as _projection_gate_fp8_nvfp4norm_kernel,
    scaled_silu_fp8_and_inj as _scaled_silu_fp8_and_inj_kernel,
)
from b12x.norm.hyperconnection import _cute as hc_cute
from b12x.norm.hyperconnection import api as hc
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall
from torch.nn.functional import ScalingType, SwizzleType

from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate, PreparedShardedHyperconnectionGate
from hyperflare_recipes.components.linear import _NVFP4_PREFILL_ACT_GLOBAL_SCALE, UnquantizedProjection
from hyperflare_recipes.components.rms_norm import nvfp4_scale_storage_size
from hyperflare_recipes.fixtures import hyperconnection as hc_fixtures
from ignition.preparation.tuning import declare, register_finalizer
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

_COMBINE_MIX_CONTEXTS = weakref.WeakValueDictionary()
_COMBINE_MIX_FP8_CONTEXTS = weakref.WeakValueDictionary()
_COMBINE_MIX_NVFP4_CONTEXTS = weakref.WeakValueDictionary()
_MIX_NVFP4_CONTEXTS = weakref.WeakValueDictionary()
_COMBINE_MIX_HANDLES = itertools.count()
_L2_TILE_CHUNK_TOKENS = 1024
_L2_FP8_TILE_CHUNK_TOKENS = 2048
_FP8_WARMED_KEYS: set[tuple[object, ...]] = set()
_NVFP4_WARMED_KEYS: set[tuple[object, ...]] = set()
_NVFP4_HC_WEIGHT_GSCALE = 4.0
_NVFP4_MM_RECIPES = [int(ScalingType.BlockWise1x16.value)]
_NVFP4_MM_SWIZZLES = [int(SwizzleType.SWIZZLE_32_4_4.value)]


@torch.library.custom_op(
    "flare::qwen38_hc_combine_and_mix",
    mutates_args=(
        "combined",
        "mixed",
        "next_injection",
        "normalized_tile",
        "projected_tile",
        "bottleneck_tile",
        "gate_workspace_tile",
    ),
)
def _hc_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    combined: torch.Tensor,
    mixed: torch.Tensor,
    next_injection: torch.Tensor,
    normalized_tile: torch.Tensor,
    projected_tile: torch.Tensor,
    bottleneck_tile: torch.Tensor,
    gate_workspace_tile: torch.Tensor,
    handle: int,
) -> None:
    _COMBINE_MIX_CONTEXTS[handle].run(
        residual,
        block_output,
        injection,
        norm_gain,
        down_weight,
        gate_weight,
        combined,
        mixed,
        next_injection,
        normalized_tile,
        projected_tile,
        bottleneck_tile,
        gate_workspace_tile,
    )


@_hc_combine_and_mix.register_fake
def _fake_hc_combine_and_mix(
    residual,
    block_output,
    injection,
    norm_gain,
    down_weight,
    gate_weight,
    combined,
    mixed,
    next_injection,
    normalized_tile,
    projected_tile,
    bottleneck_tile,
    gate_workspace_tile,
    handle,
):
    pass


@torch.library.custom_op(
    "flare::qwen38_hc_combine_and_mix_fp8",
    mutates_args=(
        "combined",
        "mixed",
        "next_injection",
        "norm_fp8_tile",
        "norm_scale_tile",
        "projected_tile",
        "bottleneck_fp8_tile",
        "bottleneck_scale_tile",
    ),
)
def _hc_combine_and_mix_fp8(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    down_fp8: torch.Tensor,
    down_scale: torch.Tensor,
    gate_fp8: torch.Tensor,
    gate_scale: torch.Tensor,
    combined: torch.Tensor,
    mixed: torch.Tensor,
    next_injection: torch.Tensor,
    norm_fp8_tile: torch.Tensor,
    norm_scale_tile: torch.Tensor,
    projected_tile: torch.Tensor,
    bottleneck_fp8_tile: torch.Tensor,
    bottleneck_scale_tile: torch.Tensor,
    handle: int,
) -> None:
    _COMBINE_MIX_FP8_CONTEXTS[handle].run(
        residual,
        block_output,
        injection,
        norm_gain,
        down_fp8,
        down_scale,
        gate_fp8,
        gate_scale,
        combined,
        mixed,
        next_injection,
        norm_fp8_tile,
        norm_scale_tile,
        projected_tile,
        bottleneck_fp8_tile,
        bottleneck_scale_tile,
    )


@_hc_combine_and_mix_fp8.register_fake
def _fake_hc_combine_and_mix_fp8(
    residual,
    block_output,
    injection,
    norm_gain,
    down_fp8,
    down_scale,
    gate_fp8,
    gate_scale,
    combined,
    mixed,
    next_injection,
    norm_fp8_tile,
    norm_scale_tile,
    projected_tile,
    bottleneck_fp8_tile,
    bottleneck_scale_tile,
    handle,
):
    pass


@torch.library.custom_op(
    "flare::qwen38_hc_combine_and_mix_nvfp4",
    mutates_args=(
        "combined",
        "mixed",
        "mixed_q",
        "mixed_sf",
        "a4_q",
        "a4_sf",
        "next_injection",
        "norm_val_tile",
        "norm_sf_tile",
        "projected_tile",
        "bottleneck_fp8_tile",
        "bottleneck_scale_tile",
    ),
)
def _hc_combine_and_mix_nvfp4(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    down_val: torch.Tensor,
    down_sf: torch.Tensor,
    act_gscale: torch.Tensor,
    a4_gscale: torch.Tensor,
    gate_fp8: torch.Tensor,
    gate_scale: torch.Tensor,
    combined: torch.Tensor,
    mixed: torch.Tensor,
    mixed_q: torch.Tensor,
    mixed_sf: torch.Tensor,
    a4_q: torch.Tensor,
    a4_sf: torch.Tensor,
    next_injection: torch.Tensor,
    norm_val_tile: torch.Tensor,
    norm_sf_tile: torch.Tensor,
    projected_tile: torch.Tensor,
    bottleneck_fp8_tile: torch.Tensor,
    bottleneck_scale_tile: torch.Tensor,
    handle: int,
) -> None:
    _COMBINE_MIX_NVFP4_CONTEXTS[handle].run(
        residual,
        block_output,
        injection,
        norm_gain,
        down_val,
        down_sf,
        act_gscale,
        a4_gscale,
        gate_fp8,
        gate_scale,
        combined,
        mixed,
        mixed_q,
        mixed_sf,
        a4_q,
        a4_sf,
        next_injection,
        norm_val_tile,
        norm_sf_tile,
        projected_tile,
        bottleneck_fp8_tile,
        bottleneck_scale_tile,
    )


@_hc_combine_and_mix_nvfp4.register_fake
def _fake_hc_combine_and_mix_nvfp4(
    residual,
    block_output,
    injection,
    norm_gain,
    down_val,
    down_sf,
    act_gscale,
    a4_gscale,
    gate_fp8,
    gate_scale,
    combined,
    mixed,
    mixed_q,
    mixed_sf,
    a4_q,
    a4_sf,
    next_injection,
    norm_val_tile,
    norm_sf_tile,
    projected_tile,
    bottleneck_fp8_tile,
    bottleneck_scale_tile,
    handle,
):
    pass


@torch.library.custom_op(
    "flare::qwen38_hc_combine_and_mix_nvfp4_inplace",
    mutates_args=(
        "residual",
        "mixed",
        "mixed_q",
        "mixed_sf",
        "a4_q",
        "a4_sf",
        "next_injection",
        "norm_val_tile",
        "norm_sf_tile",
        "projected_tile",
        "bottleneck_fp8_tile",
        "bottleneck_scale_tile",
    ),
)
def _hc_combine_and_mix_nvfp4_inplace(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    down_val: torch.Tensor,
    down_sf: torch.Tensor,
    act_gscale: torch.Tensor,
    a4_gscale: torch.Tensor,
    gate_fp8: torch.Tensor,
    gate_scale: torch.Tensor,
    mixed: torch.Tensor,
    mixed_q: torch.Tensor,
    mixed_sf: torch.Tensor,
    a4_q: torch.Tensor,
    a4_sf: torch.Tensor,
    next_injection: torch.Tensor,
    norm_val_tile: torch.Tensor,
    norm_sf_tile: torch.Tensor,
    projected_tile: torch.Tensor,
    bottleneck_fp8_tile: torch.Tensor,
    bottleneck_scale_tile: torch.Tensor,
    handle: int,
) -> None:
    _COMBINE_MIX_NVFP4_CONTEXTS[handle].run(
        residual,
        block_output,
        injection,
        norm_gain,
        down_val,
        down_sf,
        act_gscale,
        a4_gscale,
        gate_fp8,
        gate_scale,
        residual,
        mixed,
        mixed_q,
        mixed_sf,
        a4_q,
        a4_sf,
        next_injection,
        norm_val_tile,
        norm_sf_tile,
        projected_tile,
        bottleneck_fp8_tile,
        bottleneck_scale_tile,
    )


@_hc_combine_and_mix_nvfp4_inplace.register_fake
def _fake_hc_combine_and_mix_nvfp4_inplace(
    residual,
    block_output,
    injection,
    norm_gain,
    down_val,
    down_sf,
    act_gscale,
    a4_gscale,
    gate_fp8,
    gate_scale,
    mixed,
    mixed_q,
    mixed_sf,
    a4_q,
    a4_sf,
    next_injection,
    norm_val_tile,
    norm_sf_tile,
    projected_tile,
    bottleneck_fp8_tile,
    bottleneck_scale_tile,
    handle,
):
    pass


@torch.library.custom_op(
    "flare::qwen38_hc_mix_nvfp4",
    mutates_args=(
        "mixed",
        "mixed_q",
        "mixed_sf",
        "next_injection",
        "norm_val_tile",
        "norm_sf_tile",
        "projected_tile",
        "bottleneck_fp8_tile",
        "bottleneck_scale_tile",
    ),
)
def _hc_mix_nvfp4(
    residual: torch.Tensor,
    norm_gain: torch.Tensor,
    down_val: torch.Tensor,
    down_sf: torch.Tensor,
    act_gscale: torch.Tensor,
    gate_fp8: torch.Tensor,
    gate_scale: torch.Tensor,
    mixed: torch.Tensor,
    mixed_q: torch.Tensor,
    mixed_sf: torch.Tensor,
    next_injection: torch.Tensor,
    norm_val_tile: torch.Tensor,
    norm_sf_tile: torch.Tensor,
    projected_tile: torch.Tensor,
    bottleneck_fp8_tile: torch.Tensor,
    bottleneck_scale_tile: torch.Tensor,
    handle: int,
) -> None:
    _MIX_NVFP4_CONTEXTS[handle].run(
        residual,
        norm_gain,
        down_val,
        down_sf,
        act_gscale,
        gate_fp8,
        gate_scale,
        mixed,
        mixed_q,
        mixed_sf,
        next_injection,
        norm_val_tile,
        norm_sf_tile,
        projected_tile,
        bottleneck_fp8_tile,
        bottleneck_scale_tile,
    )


@_hc_mix_nvfp4.register_fake
def _fake_hc_mix_nvfp4(
    residual,
    norm_gain,
    down_val,
    down_sf,
    act_gscale,
    gate_fp8,
    gate_scale,
    mixed,
    mixed_q,
    mixed_sf,
    next_injection,
    norm_val_tile,
    norm_sf_tile,
    projected_tile,
    bottleneck_fp8_tile,
    bottleneck_scale_tile,
    handle,
):
    pass


def _quantize_nvfp4_fp8_pair(module: torch.nn.Module, down_weight: torch.Tensor, gate_weight: torch.Tensor):
    """Cache NVFP4 down weights and per-row FP8 gate weights on ``module`` in persistent storage."""
    cached = getattr(module, "_flare_hc_nvfp4_weights", None)
    if cached is not None:
        return cached
    device = down_weight.device
    with torch.no_grad():
        down_rows, down_cols = int(down_weight.shape[0]), int(down_weight.shape[1])
        max_abs = float(down_weight.float().abs().max().item())
        w_gs_cap = (6.0 * 448.0) / max(max_abs, 1e-12)
        w_gs_val = min(_NVFP4_HC_WEIGHT_GSCALE, w_gs_cap)
        norm_act_gscale = 1.0 / w_gs_val
        w_gs = torch.tensor([w_gs_val], dtype=torch.float32, device=device)
        down_val = persistent_empty((down_rows, down_cols // 2), torch.uint8, device)
        down_sf = persistent_zeros((nvfp4_scale_storage_size(down_rows, down_cols),), torch.uint8, device)
        alpha_dummy = torch.empty((1,), dtype=torch.float32, device=device)
        n_pad = ((down_rows + 127) // 128) * 128
        groups = down_cols // 16
        _quantize_nvfp4_kernel[(n_pad, triton.cdiv(groups, 128))](
            down_weight.contiguous(),
            down_val,
            down_sf,
            w_gs,
            w_gs,
            alpha_dummy,
            down_rows,
            INPUT_K=down_cols,
            K=down_cols,
            FP4=True,
            GROUP=16,
            CHUNKS=128,
            RECIPROCAL=False,
            num_warps=4,
        )
        act_gscale = persistent_copy(
            torch.tensor([_NVFP4_PREFILL_ACT_GLOBAL_SCALE], dtype=torch.float32, device=device)
        )

        gate_scale_row = gate_weight.float().abs().amax(dim=1).clamp_min(1e-6) / 448.0
        gate_fp8 = persistent_copy(
            (gate_weight.float() / gate_scale_row[:, None])
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        gate_scale = persistent_copy(gate_scale_row.contiguous())
        for t in (down_val, down_sf, act_gscale, gate_fp8, gate_scale):
            record_numeric_tensor(t)
    cached = (down_val, down_sf, norm_act_gscale, act_gscale, gate_fp8, gate_scale)
    module._flare_hc_nvfp4_weights = cached
    return cached


class _CombineAndMixNVFP4Runner:
    """Execute combine_norm_nvfp4 -> NVFP4 down -> scaled_silu_fp8 -> gate_fp8_nvfp4norm in L2 slices."""

    def __init__(
        self,
        mixer: PreparedHyperconnection,
        chunk_tokens: int,
        *,
        norm_act_gscale: float,
        emit_nvfp4: bool,
        write_bf16: bool = True,
        emit_a4: bool = False,
    ) -> None:
        following = mixer.following
        self.eps = float(following.eps)
        self.lowrank = int(following.lowrank)
        self.has_injection = bool(following.has_injection)
        self.tokens = int(mixer.tokens)
        self.chunk_tokens = int(chunk_tokens)
        self.norm_act_gscale = float(norm_act_gscale)
        self.emit_nvfp4 = bool(emit_nvfp4)
        self.emit_a4 = bool(emit_a4)
        self.write_bf16 = bool(write_bf16) or not (self.emit_nvfp4 or self.emit_a4)
        self.handle = next(_COMBINE_MIX_HANDLES)
        _COMBINE_MIX_NVFP4_CONTEXTS[self.handle] = self

    def warm(
        self,
        device: torch.device,
        norm_gain: torch.Tensor,
        down_val: torch.Tensor,
        down_sf: torch.Tensor,
        act_gscale: torch.Tensor,
        a4_gscale: torch.Tensor,
        gate_fp8: torch.Tensor,
        gate_scale: torch.Tensor,
    ) -> None:
        key = (
            device,
            self.chunk_tokens,
            self.has_injection,
            self.emit_nvfp4,
            self.emit_a4,
            self.write_bf16,
            self.norm_act_gscale,
            int(down_val.shape[0]),
            self.lowrank,
        )
        if key in _NVFP4_WARMED_KEYS or torch.cuda.is_current_stream_capturing():
            return
        chunk = self.chunk_tokens
        res = torch.zeros((chunk, 10240), dtype=torch.bfloat16, device=device)
        blk = torch.zeros((chunk, 2560), dtype=torch.bfloat16, device=device)
        inj = torch.zeros((chunk, 4), dtype=torch.bfloat16, device=device)
        comb = torch.empty_like(res)
        mixed = torch.empty((chunk if self.write_bf16 else 1, 2560), dtype=torch.bfloat16, device=device)
        mixed_q = torch.empty((chunk if self.emit_nvfp4 else 1, 1280), dtype=torch.uint8, device=device)
        mixed_sf = torch.empty(
            (nvfp4_scale_storage_size(chunk, 2560) if self.emit_nvfp4 else 1,),
            dtype=torch.uint8,
            device=device,
        )
        a4_q = torch.empty((chunk if self.emit_a4 else 1, 1280), dtype=torch.uint8, device=device)
        a4_sf = torch.empty((chunk if self.emit_a4 else 1, 160), dtype=torch.uint8, device=device)
        next_inj = torch.empty((chunk if self.has_injection else 1, 4), dtype=torch.bfloat16, device=device)
        norm_val = torch.empty((chunk, 5120), dtype=torch.uint8, device=device)
        norm_sf = torch.empty((nvfp4_scale_storage_size(chunk, 10240),), dtype=torch.uint8, device=device)
        projected = torch.empty((chunk, int(down_val.shape[0])), dtype=torch.bfloat16, device=device)
        bt_fp8 = torch.empty((chunk, self.lowrank), dtype=torch.float8_e4m3fn, device=device)
        bt_scale = torch.empty((chunk,), dtype=torch.float32, device=device)
        self._run_slice(
            res, blk, inj, norm_gain,
            down_val, down_sf, act_gscale, a4_gscale, gate_fp8, gate_scale,
            comb, mixed, mixed_q, mixed_sf, a4_q, a4_sf, next_inj,
            norm_val, norm_sf, projected, bt_fp8, bt_scale, 0,
        )
        _NVFP4_WARMED_KEYS.add(key)

    def _run_slice(
        self,
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        norm_gain: torch.Tensor,
        down_val: torch.Tensor,
        down_sf: torch.Tensor,
        act_gscale: torch.Tensor,
        a4_gscale: torch.Tensor,
        gate_fp8: torch.Tensor,
        gate_scale: torch.Tensor,
        combined: torch.Tensor,
        mixed: torch.Tensor,
        mixed_q: torch.Tensor,
        mixed_sf: torch.Tensor,
        a4_q: torch.Tensor,
        a4_sf: torch.Tensor,
        next_injection: torch.Tensor,
        norm_val_tile: torch.Tensor,
        norm_sf_tile: torch.Tensor,
        projected_tile: torch.Tensor,
        bottleneck_fp8_tile: torch.Tensor,
        bottleneck_scale_tile: torch.Tensor,
        row_offset: int,
    ) -> None:
        chunk = int(residual.shape[0])
        hc_cute.combine_norm_nvfp4(
            residual,
            block_output,
            injection,
            norm_gain,
            combined,
            norm_val_tile,
            norm_sf_tile,
            eps=self.eps,
            streams=4,
            hidden_size=2560,
            zero_centered=False,
            global_scale=self.norm_act_gscale,
        )
        torch.ops.aten._scaled_mm_v2.out(
            norm_val_tile.view(torch.float4_e2m1fn_x2),
            down_val.view(torch.float4_e2m1fn_x2).t(),
            [norm_sf_tile.view(torch.float8_e4m3fn)],
            _NVFP4_MM_RECIPES,
            _NVFP4_MM_SWIZZLES,
            [down_sf.view(torch.float8_e4m3fn)],
            _NVFP4_MM_RECIPES,
            _NVFP4_MM_SWIZZLES,
            None,
            torch.bfloat16,
            out=projected_tile,
        )
        _scaled_silu_fp8_and_inj_kernel[(chunk,)](
            projected_tile,
            next_injection,
            bottleneck_fp8_tile,
            bottleneck_scale_tile,
            chunk,
            int(projected_tile.stride(0)),
            HAS_INJ=self.has_injection,
            S=4,
            R=self.lowrank,
            BLOCK_R=triton.next_power_of_2(self.lowrank),
            num_warps=4,
        )
        grid = (triton.cdiv(chunk, 64), triton.cdiv(2560, 64))
        _projection_gate_fp8_nvfp4norm_kernel[grid](
            bottleneck_fp8_tile,
            bottleneck_scale_tile,
            gate_fp8,
            gate_scale,
            norm_val_tile,
            norm_sf_tile,
            mixed,
            mixed_q,
            mixed_sf,
            act_gscale,
            a4_q,
            a4_sf,
            a4_gscale,
            chunk,
            row_offset,
            H=2560,
            S=4,
            R=self.lowrank,
            BM=64,
            BH=64,
            BK=64,
            NORM_INV_GSCALE=1.0 / self.norm_act_gscale,
            EMIT_NVFP4=self.emit_nvfp4,
            GROUP_M=4,
            WRITE_BF16=self.write_bf16,
            EMIT_A4=self.emit_a4,
            num_warps=4,
            num_stages=3,
        )

    def run(
        self,
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        norm_gain: torch.Tensor,
        down_val: torch.Tensor,
        down_sf: torch.Tensor,
        act_gscale: torch.Tensor,
        a4_gscale: torch.Tensor,
        gate_fp8: torch.Tensor,
        gate_scale: torch.Tensor,
        combined: torch.Tensor,
        mixed: torch.Tensor,
        mixed_q: torch.Tensor,
        mixed_sf: torch.Tensor,
        a4_q: torch.Tensor,
        a4_sf: torch.Tensor,
        next_injection: torch.Tensor,
        norm_val_tile: torch.Tensor,
        norm_sf_tile: torch.Tensor,
        projected_tile: torch.Tensor,
        bottleneck_fp8_tile: torch.Tensor,
        bottleneck_scale_tile: torch.Tensor,
    ) -> None:
        step = self.chunk_tokens
        for start in range(0, self.tokens, step):
            end = start + step
            self._run_slice(
                residual[start:end],
                block_output[start:end],
                injection[start:end],
                norm_gain,
                down_val,
                down_sf,
                act_gscale,
                a4_gscale,
                gate_fp8,
                gate_scale,
                combined[start:end],
                mixed[start:end] if self.write_bf16 else mixed,
                mixed_q,
                mixed_sf,
                a4_q,
                a4_sf,
                next_injection[start:end] if self.has_injection else next_injection,
                norm_val_tile,
                norm_sf_tile,
                projected_tile,
                bottleneck_fp8_tile,
                bottleneck_scale_tile,
                start,
            )


class _MixNVFP4Runner:
    """Execute grouped_rmsnorm_nvfp4 -> NVFP4 down -> scaled_silu_fp8 -> gate_fp8_nvfp4norm in L2 slices."""

    def __init__(
        self,
        mixer: PreparedHyperconnection,
        chunk_tokens: int,
        *,
        norm_act_gscale: float,
        emit_nvfp4: bool,
        write_bf16: bool = True,
    ) -> None:
        self.eps = float(mixer.eps)
        self.lowrank = int(mixer.lowrank)
        self.has_injection = bool(mixer.has_injection)
        self.tokens = int(mixer.tokens)
        self.chunk_tokens = int(chunk_tokens)
        self.norm_act_gscale = float(norm_act_gscale)
        self.emit_nvfp4 = bool(emit_nvfp4)
        self.write_bf16 = bool(write_bf16) or not self.emit_nvfp4
        self.handle = next(_COMBINE_MIX_HANDLES)
        _MIX_NVFP4_CONTEXTS[self.handle] = self

    def warm(
        self,
        device: torch.device,
        norm_gain: torch.Tensor,
        down_val: torch.Tensor,
        down_sf: torch.Tensor,
        act_gscale: torch.Tensor,
        gate_fp8: torch.Tensor,
        gate_scale: torch.Tensor,
    ) -> None:
        key = (
            "mix_only",
            device,
            self.chunk_tokens,
            self.has_injection,
            self.emit_nvfp4,
            self.write_bf16,
            self.norm_act_gscale,
            int(down_val.shape[0]),
            self.lowrank,
        )
        if key in _NVFP4_WARMED_KEYS or torch.cuda.is_current_stream_capturing():
            return
        chunk = self.chunk_tokens
        res = torch.zeros((chunk, 10240), dtype=torch.bfloat16, device=device)
        mixed = torch.empty((chunk if self.write_bf16 else 1, 2560), dtype=torch.bfloat16, device=device)
        mixed_q = torch.empty((chunk if self.emit_nvfp4 else 1, 1280), dtype=torch.uint8, device=device)
        mixed_sf = torch.empty(
            (nvfp4_scale_storage_size(chunk, 2560) if self.emit_nvfp4 else 1,),
            dtype=torch.uint8,
            device=device,
        )
        next_inj = torch.empty((chunk if self.has_injection else 1, 4), dtype=torch.bfloat16, device=device)
        norm_val = torch.empty((chunk, 5120), dtype=torch.uint8, device=device)
        norm_sf = torch.empty((nvfp4_scale_storage_size(chunk, 10240),), dtype=torch.uint8, device=device)
        projected = torch.empty((chunk, int(down_val.shape[0])), dtype=torch.bfloat16, device=device)
        bt_fp8 = torch.empty((chunk, self.lowrank), dtype=torch.float8_e4m3fn, device=device)
        bt_scale = torch.empty((chunk,), dtype=torch.float32, device=device)
        self._run_slice(
            res, norm_gain, down_val, down_sf, act_gscale, gate_fp8, gate_scale,
            mixed, mixed_q, mixed_sf, next_inj,
            norm_val, norm_sf, projected, bt_fp8, bt_scale, 0,
        )
        _NVFP4_WARMED_KEYS.add(key)

    def _run_slice(
        self,
        residual: torch.Tensor,
        norm_gain: torch.Tensor,
        down_val: torch.Tensor,
        down_sf: torch.Tensor,
        act_gscale: torch.Tensor,
        gate_fp8: torch.Tensor,
        gate_scale: torch.Tensor,
        mixed: torch.Tensor,
        mixed_q: torch.Tensor,
        mixed_sf: torch.Tensor,
        next_injection: torch.Tensor,
        norm_val_tile: torch.Tensor,
        norm_sf_tile: torch.Tensor,
        projected_tile: torch.Tensor,
        bottleneck_fp8_tile: torch.Tensor,
        bottleneck_scale_tile: torch.Tensor,
        row_offset: int,
    ) -> None:
        chunk = int(residual.shape[0])
        hc_cute.grouped_rmsnorm_nvfp4(
            residual,
            norm_gain,
            norm_val_tile,
            norm_sf_tile,
            eps=self.eps,
            streams=4,
            hidden_size=2560,
            zero_centered=False,
            global_scale=self.norm_act_gscale,
        )
        torch.ops.aten._scaled_mm_v2.out(
            norm_val_tile.view(torch.float4_e2m1fn_x2),
            down_val.view(torch.float4_e2m1fn_x2).t(),
            [norm_sf_tile.view(torch.float8_e4m3fn)],
            _NVFP4_MM_RECIPES,
            _NVFP4_MM_SWIZZLES,
            [down_sf.view(torch.float8_e4m3fn)],
            _NVFP4_MM_RECIPES,
            _NVFP4_MM_SWIZZLES,
            None,
            torch.bfloat16,
            out=projected_tile,
        )
        _scaled_silu_fp8_and_inj_kernel[(chunk,)](
            projected_tile,
            next_injection,
            bottleneck_fp8_tile,
            bottleneck_scale_tile,
            chunk,
            int(projected_tile.stride(0)),
            HAS_INJ=self.has_injection,
            S=4,
            R=self.lowrank,
            BLOCK_R=triton.next_power_of_2(self.lowrank),
            num_warps=4,
        )
        grid = (triton.cdiv(chunk, 64), triton.cdiv(2560, 64))
        _projection_gate_fp8_nvfp4norm_kernel[grid](
            bottleneck_fp8_tile,
            bottleneck_scale_tile,
            gate_fp8,
            gate_scale,
            norm_val_tile,
            norm_sf_tile,
            mixed,
            mixed_q,
            mixed_sf,
            act_gscale,
            mixed_q,
            mixed_sf,
            act_gscale,
            chunk,
            row_offset,
            H=2560,
            S=4,
            R=self.lowrank,
            BM=64,
            BH=64,
            BK=64,
            NORM_INV_GSCALE=1.0 / self.norm_act_gscale,
            EMIT_NVFP4=self.emit_nvfp4,
            WRITE_BF16=self.write_bf16,
            EMIT_A4=False,
            num_warps=4,
            num_stages=3,
        )

    def run(
        self,
        residual: torch.Tensor,
        norm_gain: torch.Tensor,
        down_val: torch.Tensor,
        down_sf: torch.Tensor,
        act_gscale: torch.Tensor,
        gate_fp8: torch.Tensor,
        gate_scale: torch.Tensor,
        mixed: torch.Tensor,
        mixed_q: torch.Tensor,
        mixed_sf: torch.Tensor,
        next_injection: torch.Tensor,
        norm_val_tile: torch.Tensor,
        norm_sf_tile: torch.Tensor,
        projected_tile: torch.Tensor,
        bottleneck_fp8_tile: torch.Tensor,
        bottleneck_scale_tile: torch.Tensor,
    ) -> None:
        step = self.chunk_tokens
        for start in range(0, self.tokens, step):
            end = start + step
            self._run_slice(
                residual[start:end],
                norm_gain,
                down_val,
                down_sf,
                act_gscale,
                gate_fp8,
                gate_scale,
                mixed[start:end] if self.write_bf16 else mixed,
                mixed_q,
                mixed_sf,
                next_injection[start:end] if self.has_injection else next_injection,
                norm_val_tile,
                norm_sf_tile,
                projected_tile,
                bottleneck_fp8_tile,
                bottleneck_scale_tile,
                start,
            )


def _quantize_fp8_pair(module: torch.nn.Module, down_weight: torch.Tensor, gate_weight: torch.Tensor):
    """Cache per-row FP8 E4M3 weights and scales on ``module`` in persistent device storage."""
    cached = getattr(module, "_flare_hc_fp8_weights", None)
    if cached is not None:
        return cached
    with torch.no_grad():
        down_scale_row = (
            down_weight.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 448.0
        )
        down_fp8 = persistent_copy(
            (down_weight.float() / down_scale_row)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        down_scale_col = persistent_copy(down_scale_row.t().contiguous())

        gate_scale_row = (
            gate_weight.float().abs().amax(dim=1).clamp_min(1e-6) / 448.0
        )
        gate_fp8 = persistent_copy(
            (gate_weight.float() / gate_scale_row[:, None])
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        gate_scale = persistent_copy(gate_scale_row.contiguous())
    cached = (down_fp8, down_scale_col, gate_fp8, gate_scale)
    module._flare_hc_fp8_weights = cached
    return cached


class _CombineAndMixFP8Runner:
    """Execute combine_norm_fp8 -> down (_scaled_mm) -> scaled_silu_fp8 -> gate_fp8 in L2-resident slices."""

    def __init__(self, mixer: PreparedHyperconnection, chunk_tokens: int) -> None:
        following = mixer.following
        self.eps = float(following.eps)
        self.lowrank = int(following.lowrank)
        self.has_injection = bool(following.has_injection)
        self.tokens = int(mixer.tokens)
        self.chunk_tokens = int(chunk_tokens)
        self.handle = next(_COMBINE_MIX_HANDLES)
        _COMBINE_MIX_FP8_CONTEXTS[self.handle] = self

    def warm(
        self,
        device: torch.device,
        norm_gain: torch.Tensor,
        down_fp8: torch.Tensor,
        down_scale: torch.Tensor,
        gate_fp8: torch.Tensor,
        gate_scale: torch.Tensor,
    ) -> None:
        key = (device, self.chunk_tokens, self.has_injection, int(down_fp8.shape[0]), self.lowrank)
        if key in _FP8_WARMED_KEYS or torch.cuda.is_current_stream_capturing():
            return
        chunk = self.chunk_tokens
        res = torch.zeros((chunk, 10240), dtype=torch.bfloat16, device=device)
        blk = torch.zeros((chunk, 2560), dtype=torch.bfloat16, device=device)
        inj = torch.zeros((chunk, 4), dtype=torch.bfloat16, device=device)
        comb = torch.empty_like(res)
        mixed = torch.empty((chunk, 2560), dtype=torch.bfloat16, device=device)
        next_inj = torch.empty((chunk if self.has_injection else 1, 4), dtype=torch.bfloat16, device=device)
        norm_fp8 = torch.empty((chunk, 10240), dtype=torch.float8_e4m3fn, device=device)
        norm_scale = torch.empty((chunk, 1), dtype=torch.float32, device=device)
        projected = torch.empty((chunk, int(down_fp8.shape[0])), dtype=torch.bfloat16, device=device)
        bt_fp8 = torch.empty((chunk, self.lowrank), dtype=torch.float8_e4m3fn, device=device)
        bt_scale = torch.empty((chunk,), dtype=torch.float32, device=device)
        self._run_slice(
            res, blk, inj, norm_gain, down_fp8, down_scale, gate_fp8, gate_scale,
            comb, mixed, next_inj, norm_fp8, norm_scale, projected, bt_fp8, bt_scale,
        )
        _FP8_WARMED_KEYS.add(key)

    def _run_slice(
        self,
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        norm_gain: torch.Tensor,
        down_fp8: torch.Tensor,
        down_scale: torch.Tensor,
        gate_fp8: torch.Tensor,
        gate_scale: torch.Tensor,
        combined: torch.Tensor,
        mixed: torch.Tensor,
        next_injection: torch.Tensor,
        norm_fp8_tile: torch.Tensor,
        norm_scale_tile: torch.Tensor,
        projected_tile: torch.Tensor,
        bottleneck_fp8_tile: torch.Tensor,
        bottleneck_scale_tile: torch.Tensor,
    ) -> None:
        chunk = int(residual.shape[0])
        hc_cute.combine_norm_fp8(
            residual,
            block_output,
            injection,
            norm_gain,
            combined,
            norm_fp8_tile,
            norm_scale_tile,
            eps=self.eps,
            streams=4,
            hidden_size=2560,
            zero_centered=False,
        )
        torch._scaled_mm(
            norm_fp8_tile,
            down_fp8.t(),
            scale_a=norm_scale_tile,
            scale_b=down_scale,
            out_dtype=torch.bfloat16,
            out=projected_tile,
        )
        _scaled_silu_fp8_and_inj_kernel[(chunk,)](
            projected_tile,
            next_injection,
            bottleneck_fp8_tile,
            bottleneck_scale_tile,
            chunk,
            int(projected_tile.stride(0)),
            HAS_INJ=self.has_injection,
            S=4,
            R=self.lowrank,
            BLOCK_R=triton.next_power_of_2(self.lowrank),
            num_warps=4,
        )
        grid = (triton.cdiv(chunk, 64), triton.cdiv(2560, 64))
        _projection_gate_fp8_kernel[grid](
            bottleneck_fp8_tile,
            bottleneck_scale_tile,
            gate_fp8,
            gate_scale,
            norm_fp8_tile,
            norm_scale_tile,
            mixed,
            chunk,
            H=2560,
            S=4,
            R=self.lowrank,
            BM=64,
            BH=64,
            BK=64,
            num_warps=4,
            num_stages=2,
        )

    def run(
        self,
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        norm_gain: torch.Tensor,
        down_fp8: torch.Tensor,
        down_scale: torch.Tensor,
        gate_fp8: torch.Tensor,
        gate_scale: torch.Tensor,
        combined: torch.Tensor,
        mixed: torch.Tensor,
        next_injection: torch.Tensor,
        norm_fp8_tile: torch.Tensor,
        norm_scale_tile: torch.Tensor,
        projected_tile: torch.Tensor,
        bottleneck_fp8_tile: torch.Tensor,
        bottleneck_scale_tile: torch.Tensor,
    ) -> None:
        step = self.chunk_tokens
        for start in range(0, self.tokens, step):
            end = start + step
            self._run_slice(
                residual[start:end],
                block_output[start:end],
                injection[start:end],
                norm_gain,
                down_fp8,
                down_scale,
                gate_fp8,
                gate_scale,
                combined[start:end],
                mixed[start:end],
                next_injection[start:end] if self.has_injection else next_injection,
                norm_fp8_tile,
                norm_scale_tile,
                projected_tile,
                bottleneck_fp8_tile,
                bottleneck_scale_tile,
            )


class _CombineAndMixRunner:
    """Execute combine_norm -> down -> scaled_silu -> gate in L2-resident row slices."""

    def __init__(self, mixer: PreparedHyperconnection, chunk_tokens: int) -> None:
        following = mixer.following
        self.combine_norm_plan = mixer.plans["combine_norm"]
        self.down_plan = following.down.plan
        self.silu_handle = following.plans["scaled_silu"].handle
        self.gate_plan = following.gate.plan
        self.eps = float(following.eps)
        self.lowrank = int(following.lowrank)
        self.has_injection = bool(following.has_injection)
        self.tokens = int(mixer.tokens)
        self.chunk_tokens = int(chunk_tokens)
        self.handle = next(_COMBINE_MIX_HANDLES)
        _COMBINE_MIX_CONTEXTS[self.handle] = self

    def run(
        self,
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        norm_gain: torch.Tensor,
        down_weight: torch.Tensor,
        gate_weight: torch.Tensor,
        combined: torch.Tensor,
        mixed: torch.Tensor,
        next_injection: torch.Tensor,
        normalized_tile: torch.Tensor,
        projected_tile: torch.Tensor,
        bottleneck_tile: torch.Tensor,
        gate_workspace_tile: torch.Tensor,
    ) -> None:
        step = self.chunk_tokens
        lowrank = self.lowrank
        for start in range(0, self.tokens, step):
            end = start + step
            hc.run_combine_norm(
                residual[start:end],
                block_output[start:end],
                injection[start:end],
                norm_gain,
                eps=self.eps,
                zero_centered=False,
                plan=self.combine_norm_plan,
                out=(combined[start:end], normalized_tile),
            )
            bf16_gemv.mm(
                normalized_tile,
                down_weight,
                out=projected_tile,
                plan=self.down_plan,
            )
            if self.has_injection:
                next_injection[start:end].copy_(projected_tile[:, lowrank:lowrank + 4])
            torch.ops.b12x.hyperconnection_scaled_silu(
                projected_tile[:, :lowrank],
                bottleneck_tile,
                self.silu_handle,
            )
            hyperconnection_gate.run(
                bottleneck_tile,
                gate_weight,
                normalized_tile,
                out=mixed[start:end],
                workspace=gate_workspace_tile,
                plan=self.gate_plan,
            )


def hyperconnection_extents(shard, sharded: bool):
    """Partition the lowrank axis while retaining normalization and injection weights."""
    if not sharded:
        return {}
    if shard.world_size < 2:
        raise ValueError("hyperconnection sharding requires tensor parallelism")
    lowrank = slice(*shard.partition(320, alignment=16))
    return {"input_mix_weight_down.weight": lowrank,
            "input_mix_weight_up.weight": (slice(None), lowrank)}


def normalization_gain(module):
    """Retain one FP32 gain for every prepared use of an immutable mixer."""
    gain = getattr(module, "_flare_norm_gain", None)
    if gain is None:
        gain = persistent_copy((1.0 + module.hc_norm.weight.detach().float()).contiguous())
        module._flare_norm_gain = gain
    return gain


def packed_down_projection(module: torch.nn.Module) -> torch.Tensor:
    if module.block_inject_weight is None:
        return module.input_mix_weight_down.weight
    packed = getattr(module, "packed_down_injection", None)
    if packed is None:
        down = module.input_mix_weight_down.weight
        injection = module.block_inject_weight.weight
        rows = down.shape[0] + injection.shape[0]
        packed = persistent_zeros(((rows + 15) // 16 * 16, down.shape[1]), dtype=down.dtype, device=down.device)
        with torch.no_grad():
            packed[:down.shape[0]].copy_(down)
            packed[down.shape[0]:rows].copy_(injection)
        module.input_mix_weight_down.weight = torch.nn.Parameter(packed[:down.shape[0]], requires_grad=False)
        module.block_inject_weight.weight = torch.nn.Parameter(packed[down.shape[0]:rows], requires_grad=False)
        module.register_buffer("packed_down_injection", packed, persistent=False)
    return packed


@dataclass(frozen=True)
class HyperconnectionScratch:
    """Shared activations and transient storage for serialized mixers.

    Gate workspace holds local partial logits for sharded mixers and private
    scratch for fused replicated mixers. Reduced logits have separate storage.
    """

    normalized: torch.Tensor
    projected_down: torch.Tensor
    bottleneck: torch.Tensor
    gate_workspace: torch.Tensor
    injection_logits: torch.Tensor
    block_input: torch.Tensor
    down_and_injection: torch.Tensor
    gate_logits: torch.Tensor | None = None

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, projected=None,
                 block_input=None, lowrank: int = 320) -> HyperconnectionScratch:
        if tokens <= 0:
            raise ValueError("hyperconnection token capacity must be positive")
        if lowrank not in (80, 160, 320):
            raise ValueError("Qwen hyperconnection lowrank must be 320, 160 or 80")
        def zeros(width):
            return torch.zeros((tokens, width), device=device, dtype=torch.bfloat16)
        normalized = zeros(10240)
        projected = zeros((lowrank + 4 + 15) // 16 * 16) if projected is None else projected
        bottleneck, gate_workspace = zeros(lowrank), zeros(10240)
        block_input = zeros(2560) if block_input is None else block_input
        return cls(normalized, projected[:, :lowrank], bottleneck, gate_workspace,
                   projected[:, lowrank:lowrank + 4], block_input, projected,
                   zeros(10240) if lowrank < 320 else None)

    def rows(self, tokens: int) -> HyperconnectionScratch:
        if not 0 < tokens <= self.normalized.shape[0]:
            raise ValueError("hyperconnection rows exceed scratch capacity")
        return HyperconnectionScratch(*(None if (value := getattr(self, field)) is None else value[:tokens]
                                       for field in self.__dataclass_fields__))

    def priming_arguments(self, source: torch.Tensor, norm_gain: torch.Tensor):
        """Borrow a zero-initialized source kept unchanged until preparation ends."""
        if (source.shape != self.normalized.shape or source.stride() != self.normalized.stride()
                or source.dtype != torch.bfloat16 or source.device != self.normalized.device
                or not source.is_contiguous()):
            raise ValueError("hyperconnection priming source must match normalized shape, stride, dtype and device")
        start, end = source.data_ptr(), source.data_ptr() + source.nbytes
        def overlaps(tensor):
            if tensor is None:
                return False
            extent = (1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))) * tensor.element_size()
            return tensor.numel() > 0 and start < tensor.data_ptr() + extent and tensor.data_ptr() < end
        if any(overlaps(getattr(self, field)) for field in self.__dataclass_fields__):
            raise ValueError("hyperconnection priming source requires storage separate from scratch outputs")
        return {
            "grouped_rmsnorm": (source, norm_gain, self.normalized),
            "scaled_silu": (self.projected_down, self.bottleneck),
            "combine": (source, self.block_input, self.injection_logits, self.normalized),
        }


class PreparedHyperconnection:
    """Use one shared scratch region during serialized decoder execution.

    ``mix`` returns the next block's input. Its injection logits remain live
    until ``combine``; another mixer must not overwrite the scratch in between.
    The final model mixer has no residual injection projection.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        scratch: HyperconnectionScratch,
        *,
        priming_state: torch.Tensor,
        session: PreparationSession,
        name: str,
        runtime=None,
        coordinator=None,
    ) -> None:
        if module.hc_count != 4 or module.hidden_size != 2560:
            raise ValueError("Qwen hyperconnection requires four streams of width 2560")
        self.scratch = scratch
        self._module = module
        self.eps = module.hc_norm.eps
        self.norm_gain = normalization_gain(module)
        device = scratch.normalized.device
        if self.norm_gain.device != device or device.type != "cuda":
            raise ValueError("hyperconnection weights and scratch must share a CUDA device")
        if tuple(self.norm_gain.shape) != (10240,):
            raise ValueError("hyperconnection norm weight must have 10240 elements")
        self.tokens = scratch.normalized.shape[0]
        self.lowrank = module.input_mix_weight_down.weight.shape[0]
        if scratch.bottleneck.shape[1] != self.lowrank:
            raise ValueError("hyperconnection weights and scratch have different lowrank widths")
        sharded = self.lowrank < 320
        if sharded and (runtime is None or self.lowrank * runtime.world_size != 320):
            raise ValueError("sharded hyperconnections require a matching TP collective")
        if sharded != (scratch.gate_logits is not None):
            raise ValueError("sharded hyperconnections require separate reduced-logit storage")
        caps = hc.Caps(device=device, max_tokens=self.tokens, hidden_size=2560, streams=4, lowrank=self.lowrank)
        self.plans = {}
        self.bindings = {}
        priming_arguments = scratch.priming_arguments(priming_state, self.norm_gain)
        invocations = {
            "grouped_rmsnorm": {"eps": self.eps, "zero_centered": False, "weight_dtype": "float32"},
            "scaled_silu": {},
        }
        if module.block_inject_weight is not None:
            invocations["combine"] = {"output_mode": "provided"}
        for operation, options in invocations.items():
            plan = hc.plan(caps, invocation=FrozenMapping({"operation": operation, **options}))
            arguments = priming_arguments[operation]
            kwargs = {"eps": self.eps} if operation == "grouped_rmsnorm" else {}
            declare(session, (plan.request(
                name=f"{name}.{operation}",
                prepare_call=lambda state, args=arguments, kw=kwargs: PreparedCall(run=lambda: state.launch(*args, **kw)),
                benchmark_call=partial(hc_fixtures.benchmark_call, operation=operation,
                                       arguments=arguments, kwargs=kwargs),
            ),))
            self.plans[operation] = plan
            if operation == "combine":
                continue

            def finalize(op=operation, selected_plan=plan):
                self.bindings[op] = hc.bind(selected_plan, tokens=self.tokens,
                    normalized=scratch.normalized, bottleneck=scratch.bottleneck, block_input=scratch.block_input)

            register_finalizer(session, finalize)

        self.injection = None if module.block_inject_weight is None else scratch.injection_logits
        down_output = scratch.projected_down if self.injection is None else scratch.down_and_injection
        self.down = UnquantizedProjection(scratch.normalized, packed_down_projection(module),
            down_output, session=session, name=f"{name}.down")
        if sharded:
            self.gate = PreparedShardedHyperconnectionGate(scratch.bottleneck, module.input_mix_weight_up.weight,
                scratch.normalized, scratch.block_input, scratch.gate_workspace, scratch.gate_logits,
                runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.gate")
        else:
            self.gate = PreparedHyperconnectionGate(scratch.bottleneck, module.input_mix_weight_up.weight,
                scratch.normalized, scratch.block_input, scratch.gate_workspace,
                session=session, name=f"{name}.gate")

    def prepare_combine_norm(self, following: PreparedHyperconnection, *,
                             priming_state: torch.Tensor, session: PreparationSession,
                             name: str) -> None:
        if self.injection is None:
            raise ValueError("the final hyperconnection mixer has no residual injection")
        self.following = following
        caps = hc.Caps(device=self.scratch.normalized.device, max_tokens=self.tokens,
                       hidden_size=2560, streams=4, lowrank=self.lowrank)
        combine_norm_invocation = {
            "operation": "combine_norm",
            "eps": following.eps,
            "zero_centered": False,
            "weight_dtype": "float32",
            "output_mode": "provided",
        }
        if getattr(session, "deterministic_output", False):
            combine_norm_invocation["deterministic_output"] = True
        self._deterministic_combine_norm = bool(getattr(session, "deterministic_output", False))
        plan = hc.plan(caps, invocation=FrozenMapping(combine_norm_invocation))
        arguments = (priming_state, self.scratch.block_input, self.scratch.injection_logits,
                     following.norm_gain, self.scratch.gate_workspace,
                     following.scratch.normalized[:self.tokens])
        kwargs = {"eps": following.eps}
        declare(session, (plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(*arguments, **kwargs)),
            benchmark_call=partial(hc_fixtures.benchmark_call, operation="combine_norm",
                                   arguments=arguments, kwargs=kwargs)),))
        self.plans["combine_norm"] = plan

    def functional(
        self,
        *,
        session,
        emit_nvfp4: bool = False,
        write_bf16: bool = True,
        mix_nvfp4: bool = False,
        mix_write_bf16: bool = True,
        a4_experts=None,
    ):
        self.has_injection = self.injection is not None
        self.down.functional(session=session)
        self.gate.functional(session=session)
        self._combine_mix_runner = None
        self._combine_mix_fp8_runner = None
        self._combine_mix_nvfp4_runner = None
        self._mix_nvfp4_runner = None
        self._fp8_weights = None
        self._nvfp4_weights = None
        self._mix_nvfp4_weights = None
        self._emit_nvfp4 = bool(emit_nvfp4)
        self._write_bf16 = bool(write_bf16)
        self._mix_nvfp4 = bool(mix_nvfp4)
        self._mix_write_bf16 = bool(mix_write_bf16)
        self._a4_experts = a4_experts
        self._a4_gscale = None
        self._deterministic_session = bool(getattr(session, "deterministic_output", False))
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.bindings.clear()
        self.scratch = self.injection = None
        following = getattr(self, "following", None)
        if (
            following is not None
            and "combine_norm" in self.plans
            and not getattr(self, "_deterministic_combine_norm", False)
            and following.lowrank == 320
            and not getattr(following.down, "dense", False)
            and following.down.bias is None
            and hasattr(following.gate, "plan")
        ):
            device = following.norm_gain.device
            sm12x = device.type == "cuda" and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
            if (
                sm12x
                and self.tokens >= _L2_TILE_CHUNK_TOKENS
                and self.tokens % _L2_TILE_CHUNK_TOKENS == 0
                and int(following.down.weight.shape[0]) % 16 == 0
                and int(following.down.weight.shape[1]) == 10240
                and getattr(following, "_module", None) is not None
            ):
                nvfp4_chunk = (
                    _L2_FP8_TILE_CHUNK_TOKENS
                    if self.tokens % _L2_FP8_TILE_CHUNK_TOKENS == 0
                    else _L2_TILE_CHUNK_TOKENS
                )
                down_val, down_sf, norm_act_gscale, act_gscale, gate_fp8, gate_scale = _quantize_nvfp4_fp8_pair(
                    following._module, following.down.weight, following.gate.weight
                )
                emit_a4 = False
                a4_gscale = act_gscale
                a4_experts = getattr(self, "_a4_experts", None)
                if a4_experts is not None:
                    from b12x.moe.fused_moe._binding_ops import (
                        supports_a4_init_shared,
                        supports_a4_prequant,
                    )

                    if (
                        not getattr(a4_experts, "integrated_routing", False)
                        and not getattr(a4_experts, "prequantized_input", False)
                        and not getattr(a4_experts, "grouped_output", False)
                        and bool(getattr(a4_experts, "precision", {}).get("a4_prefill"))
                        and supports_a4_init_shared(a4_experts.plan, self.tokens)
                        and supports_a4_prequant(a4_experts.plan, self.tokens)
                    ):
                        emit_a4 = True
                        a4_gscale = a4_experts.experts._impl.a1_gscale
                effective_write_bf16 = getattr(self, "_write_bf16", True)
                if a4_experts is not None and not emit_a4:
                    effective_write_bf16 = True
                self._a4_experts = None
                self._a4_gscale = a4_gscale
                runner = _CombineAndMixNVFP4Runner(
                    self,
                    nvfp4_chunk,
                    norm_act_gscale=norm_act_gscale,
                    emit_nvfp4=getattr(self, "_emit_nvfp4", False),
                    write_bf16=effective_write_bf16,
                    emit_a4=emit_a4,
                )
                runner.warm(device, following.norm_gain, down_val, down_sf, act_gscale, a4_gscale, gate_fp8, gate_scale)
                self._combine_mix_nvfp4_runner = runner
                self._nvfp4_weights = (down_val, down_sf, act_gscale, a4_gscale, gate_fp8, gate_scale)
            elif (
                self.tokens >= 2 * _L2_TILE_CHUNK_TOKENS
                and self.tokens % _L2_TILE_CHUNK_TOKENS == 0
            ):
                self._combine_mix_runner = _CombineAndMixRunner(self, _L2_TILE_CHUNK_TOKENS)

        if (
            getattr(self, "_mix_nvfp4", False)
            and not getattr(self, "_deterministic_session", False)
            and self.lowrank == 320
            and not getattr(self.down, "dense", False)
            and self.down.bias is None
            and hasattr(self.gate, "plan")
            and getattr(self, "_module", None) is not None
        ):
            device = self.norm_gain.device
            sm12x = device.type == "cuda" and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
            if (
                sm12x
                and self.tokens >= _L2_TILE_CHUNK_TOKENS
                and self.tokens % _L2_TILE_CHUNK_TOKENS == 0
                and int(self.down.weight.shape[0]) % 16 == 0
                and int(self.down.weight.shape[1]) == 10240
            ):
                nvfp4_chunk = (
                    _L2_FP8_TILE_CHUNK_TOKENS
                    if self.tokens % _L2_FP8_TILE_CHUNK_TOKENS == 0
                    else _L2_TILE_CHUNK_TOKENS
                )
                down_val, down_sf, norm_act_gscale, act_gscale, gate_fp8, gate_scale = _quantize_nvfp4_fp8_pair(
                    self._module, self.down.weight, self.gate.weight
                )
                mix_runner = _MixNVFP4Runner(
                    self,
                    nvfp4_chunk,
                    norm_act_gscale=norm_act_gscale,
                    emit_nvfp4=True,
                    write_bf16=getattr(self, "_mix_write_bf16", True),
                )
                mix_runner.warm(device, self.norm_gain, down_val, down_sf, act_gscale, gate_fp8, gate_scale)
                self._mix_nvfp4_runner = mix_runner
                self._mix_nvfp4_weights = (down_val, down_sf, act_gscale, gate_fp8, gate_scale)

    def mix_runtime(self, residual, normalized=None, *, want_nvfp4: bool = False):
        mix_runner = getattr(self, "_mix_nvfp4_runner", None)
        if want_nvfp4 and normalized is None and mix_runner is not None:
            down_val, down_sf, act_gscale, gate_fp8, gate_scale = self._mix_nvfp4_weights
            device = residual.device
            dtype = residual.dtype
            chunk = mix_runner.chunk_tokens
            mixed = torch.empty(
                (self.tokens if mix_runner.write_bf16 else 1, 2560),
                dtype=dtype,
                device=device,
            )
            mixed_q = torch.empty((self.tokens, 1280), dtype=torch.uint8, device=device)
            mixed_sf = torch.empty(
                (nvfp4_scale_storage_size(self.tokens, 2560),),
                dtype=torch.uint8,
                device=device,
            )
            next_injection = torch.empty(
                (self.tokens if self.has_injection else 1, 4),
                dtype=dtype,
                device=device,
            )
            norm_val_tile = torch.empty((chunk, 5120), dtype=torch.uint8, device=device)
            norm_sf_tile = torch.empty((nvfp4_scale_storage_size(chunk, 10240),), dtype=torch.uint8, device=device)
            projected_tile = torch.empty((chunk, int(down_val.shape[0])), dtype=dtype, device=device)
            bottleneck_fp8_tile = torch.empty((chunk, self.lowrank), dtype=torch.float8_e4m3fn, device=device)
            bottleneck_scale_tile = torch.empty((chunk,), dtype=torch.float32, device=device)
            _hc_mix_nvfp4(
                residual,
                self.norm_gain,
                down_val,
                down_sf,
                act_gscale,
                gate_fp8,
                gate_scale,
                mixed,
                mixed_q,
                mixed_sf,
                next_injection,
                norm_val_tile,
                norm_sf_tile,
                projected_tile,
                bottleneck_fp8_tile,
                bottleneck_scale_tile,
                mix_runner.handle,
            )
            inj_out = next_injection if self.has_injection else None
            return mixed, inj_out, (mixed_q, mixed_sf)
        if normalized is None:
            normalized = torch.empty((self.tokens, 10240), dtype=torch.bfloat16, device=residual.device)
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                residual, self.norm_gain, normalized, float(self.eps),
                self.plans["grouped_rmsnorm"].handle, False)
        projected = self.down(normalized)
        injection = projected[:, self.lowrank:self.lowrank + 4] if self.has_injection else None
        bottleneck = torch.empty((self.tokens, self.lowrank), dtype=torch.bfloat16, device=residual.device)
        torch.ops.b12x.hyperconnection_scaled_silu(projected[:, :self.lowrank], bottleneck,
                                                  self.plans["scaled_silu"].handle)
        mixed = self.gate(bottleneck, normalized)
        return (mixed, injection, None) if want_nvfp4 else (mixed, injection)

    def combine_runtime(self, residual, block_output, injection):
        combined = torch.empty_like(residual)
        return hc.run_combine(residual, block_output, injection, plan=self.plans["combine"], out=combined)

    def combine_norm_runtime(self, residual, block_output, injection):
        combined = torch.empty_like(residual)
        normalized = torch.empty_like(residual)
        return hc.run_combine_norm(residual, block_output, injection, self.following.norm_gain,
            eps=self.following.eps, zero_centered=False, plan=self.plans["combine_norm"],
            out=(combined, normalized))

    def combine_and_mix_runtime(
        self,
        residual,
        block_output,
        injection,
        *,
        want_nvfp4: bool = False,
        want_a4: bool = False,
        inplace: bool = False,
    ):
        nvfp4_runner = getattr(self, "_combine_mix_nvfp4_runner", None)
        following = self.following
        if nvfp4_runner is not None:
            down_val, down_sf, act_gscale, a4_gscale, gate_fp8, gate_scale = self._nvfp4_weights
            device = residual.device
            dtype = residual.dtype
            chunk = nvfp4_runner.chunk_tokens
            mixed = torch.empty(
                (self.tokens if (nvfp4_runner.write_bf16 or nvfp4_runner.emit_a4) else 1, 2560),
                dtype=dtype,
                device=device,
            )
            emit_q = nvfp4_runner.emit_nvfp4
            emit_a4 = nvfp4_runner.emit_a4
            mixed_q = torch.empty((self.tokens if emit_q else 1, 1280), dtype=torch.uint8, device=device)
            mixed_sf = torch.empty(
                (nvfp4_scale_storage_size(self.tokens, 2560) if emit_q else 1,),
                dtype=torch.uint8,
                device=device,
            )
            a4_q = torch.empty((self.tokens if emit_a4 else 1, 1280), dtype=torch.uint8, device=device)
            a4_sf = torch.empty((self.tokens if emit_a4 else 1, 160), dtype=torch.uint8, device=device)
            next_injection = torch.empty(
                (self.tokens if following.has_injection else 1, 4),
                dtype=dtype,
                device=device,
            )
            norm_val_tile = torch.empty((chunk, 5120), dtype=torch.uint8, device=device)
            norm_sf_tile = torch.empty((nvfp4_scale_storage_size(chunk, 10240),), dtype=torch.uint8, device=device)
            projected_width = int(down_val.shape[0])
            projected_tile = torch.empty((chunk, projected_width), dtype=dtype, device=device)
            bottleneck_fp8_tile = torch.empty((chunk, following.lowrank), dtype=torch.float8_e4m3fn, device=device)
            bottleneck_scale_tile = torch.empty((chunk,), dtype=torch.float32, device=device)
            if inplace:
                _hc_combine_and_mix_nvfp4_inplace(
                    residual,
                    block_output,
                    injection,
                    following.norm_gain,
                    down_val,
                    down_sf,
                    act_gscale,
                    a4_gscale,
                    gate_fp8,
                    gate_scale,
                    mixed,
                    mixed_q,
                    mixed_sf,
                    a4_q,
                    a4_sf,
                    next_injection,
                    norm_val_tile,
                    norm_sf_tile,
                    projected_tile,
                    bottleneck_fp8_tile,
                    bottleneck_scale_tile,
                    nvfp4_runner.handle,
                )
                combined = residual
            else:
                combined = torch.empty_like(residual)
                _hc_combine_and_mix_nvfp4(
                    residual,
                    block_output,
                    injection,
                    following.norm_gain,
                    down_val,
                    down_sf,
                    act_gscale,
                    a4_gscale,
                    gate_fp8,
                    gate_scale,
                    combined,
                    mixed,
                    mixed_q,
                    mixed_sf,
                    a4_q,
                    a4_sf,
                    next_injection,
                    norm_val_tile,
                    norm_sf_tile,
                    projected_tile,
                    bottleneck_fp8_tile,
                    bottleneck_scale_tile,
                    nvfp4_runner.handle,
                )
            inj_out = next_injection if following.has_injection else None
            nv_out = (mixed_q, mixed_sf) if emit_q else None
            a4_out = (a4_q, a4_sf) if emit_a4 else None
            if want_a4:
                return combined, mixed, inj_out, nv_out, a4_out
            if want_nvfp4:
                return combined, mixed, inj_out, nv_out
            return combined, mixed, inj_out
        fp8_runner = getattr(self, "_combine_mix_fp8_runner", None)
        if fp8_runner is not None:
            down_fp8, down_scale, gate_fp8, gate_scale = self._fp8_weights
            device = residual.device
            dtype = residual.dtype
            chunk = fp8_runner.chunk_tokens
            combined = torch.empty_like(residual)
            mixed = torch.empty((self.tokens, 2560), dtype=dtype, device=device)
            next_injection = torch.empty(
                (self.tokens if following.has_injection else 1, 4),
                dtype=dtype,
                device=device,
            )
            norm_fp8_tile = torch.empty((chunk, 10240), dtype=torch.float8_e4m3fn, device=device)
            norm_scale_tile = torch.empty((chunk, 1), dtype=torch.float32, device=device)
            projected_width = int(down_fp8.shape[0])
            projected_tile = torch.empty((chunk, projected_width), dtype=dtype, device=device)
            bottleneck_fp8_tile = torch.empty((chunk, following.lowrank), dtype=torch.float8_e4m3fn, device=device)
            bottleneck_scale_tile = torch.empty((chunk,), dtype=torch.float32, device=device)
            _hc_combine_and_mix_fp8(
                residual,
                block_output,
                injection,
                following.norm_gain,
                down_fp8,
                down_scale,
                gate_fp8,
                gate_scale,
                combined,
                mixed,
                next_injection,
                norm_fp8_tile,
                norm_scale_tile,
                projected_tile,
                bottleneck_fp8_tile,
                bottleneck_scale_tile,
                fp8_runner.handle,
            )
            inj_out = next_injection if following.has_injection else None
            if want_a4:
                return combined, mixed, inj_out, None, None
            return (combined, mixed, inj_out, None) if want_nvfp4 else (combined, mixed, inj_out)
        runner = getattr(self, "_combine_mix_runner", None)
        if runner is None:
            combined, normalized = self.combine_norm_runtime(residual, block_output, injection)
            mixed, next_injection = following.mix_runtime(combined, normalized)
            if want_a4:
                return combined, mixed, next_injection, None, None
            return (combined, mixed, next_injection, None) if want_nvfp4 else (combined, mixed, next_injection)
        device = residual.device
        dtype = residual.dtype
        chunk = runner.chunk_tokens
        combined = torch.empty_like(residual)
        mixed = torch.empty((self.tokens, 2560), dtype=dtype, device=device)
        next_injection = torch.empty(
            (self.tokens if following.has_injection else 1, 4),
            dtype=dtype,
            device=device,
        )
        normalized_tile = torch.empty((chunk, 10240), dtype=dtype, device=device)
        projected_width = following.down.output_layout[0][1]
        projected_tile = torch.empty((chunk, projected_width), dtype=dtype, device=device)
        bottleneck_tile = torch.empty((chunk, following.lowrank), dtype=dtype, device=device)
        gate_workspace_tile = torch.empty((chunk, 10240), dtype=dtype, device=device)
        _hc_combine_and_mix(
            residual,
            block_output,
            injection,
            following.norm_gain,
            following.down.weight,
            following.gate.weight,
            combined,
            mixed,
            next_injection,
            normalized_tile,
            projected_tile,
            bottleneck_tile,
            gate_workspace_tile,
            runner.handle,
        )
        inj_out = next_injection if following.has_injection else None
        if want_a4:
            return combined, mixed, inj_out, None, None
        return (combined, mixed, inj_out, None) if want_nvfp4 else (combined, mixed, inj_out)
