# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared 8.50 bpw INT8 block-32 BF16-scale projections for exactness-gated vocabulary heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.gemm.blockscaled._int8_tc_gemv import (
    INT8_BLOCK_SIZE,
    INT8_TC_GEMV_MAX_ROWS,
    Int8Block32LinearWeight,
    compile_int8_tc_gemv,
    dequantize_int8_block32,
    effective_int8_tc_gemv_warps,
    quantize_int8_block32,
)
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor


@weight_container(("values", "scales"))
@dataclass(frozen=True)
class Int8Block32Weight:
    """Row-major signed INT8 weights ``[N, K]`` with per-32 BF16 scales ``[N, K // 32]``."""

    values: torch.Tensor
    scales: torch.Tensor
    in_features: int
    out_features: int

    def as_b12x(self) -> Int8Block32LinearWeight:
        return Int8Block32LinearWeight(
            values=self.values,
            scales=self.scales,
            in_features=self.in_features,
            out_features=self.out_features,
        )


@torch.no_grad()
def int8_block32_lm_head(weight: torch.Tensor, *, rows_per_chunk: int = 8192) -> Int8Block32Weight:
    """Quantize a contiguous BF16 ``[vocab, hidden]`` head into persistent 8.50 bpw INT8 block-32 storage."""
    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.shape[0] % 64 != 0
        or weight.shape[1] % 64 != 0
    ):
        raise ValueError(
            "INT8 block-32 LM head requires contiguous BF16 storage with 64-aligned rows and columns"
        )
    quantized = quantize_int8_block32(
        weight, rows_per_chunk=rows_per_chunk, allocate=persistent_empty
    )
    return Int8Block32Weight(
        values=quantized.values,
        scales=quantized.scales,
        in_features=quantized.in_features,
        out_features=quantized.out_features,
    )


def _select_n_per_cta(in_features: int, max_rows: int) -> int:
    # Shapes whose K chunk count only divides <= 4 warps (e.g. Gemma 4 K=2816 ->
    # 44 chunks -> 4 warps) benefit from 32 rows/CTA while keeping M=1..8 batch-invariant.
    if max_rows <= 8 and effective_int8_tc_gemv_warps(in_features, 1, 8) <= 4:
        return 32
    return 16


@torch.library.custom_op("flare::int8_block32_tc_gemv_out", mutates_args=("out",))
def _int8_block32_tc_gemv_out(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor,
    max_rows: int,
) -> None:
    rows = int(source.shape[0])
    out_features = int(values.shape[0])
    in_features = int(values.shape[1])
    if source.is_cuda and 1 <= rows <= INT8_TC_GEMV_MAX_ROWS:
        n_per_cta = _select_n_per_cta(in_features, int(max_rows))
        runner = compile_int8_tc_gemv(
            source.device.index or 0,
            out_features,
            in_features,
            in_features,
            int(max_rows),
            split_k=1,
            warps=8,
            n_per_cta=n_per_cta,
        )
        runner(source, values, scales, out, None, None, torch.cuda.current_stream(source.device))
        return
    # Exact BF16 reference path for CPU unit tests or large-M (M > 64) scoring batches.
    w_bf16 = dequantize_int8_block32(
        Int8Block32LinearWeight(values=values, scales=scales, in_features=in_features, out_features=out_features)
    )
    out.copy_((source.float() @ w_bf16.float().t()).to(out.dtype))


@_int8_block32_tc_gemv_out.register_fake
def _fake_int8_block32_tc_gemv_out(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor,
    max_rows: int,
) -> None:
    pass


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or not a.numel() or not b.numel():
        return False
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


class Int8Block32Projection:
    """Prepared 8.50 bpw INT8 block-32 A16 projection with bound or functional output storage."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: Int8Block32Weight,
        output: torch.Tensor,
        *,
        session,
        name: str,
    ) -> None:
        del session, name
        if not isinstance(weight, Int8Block32Weight):
            raise TypeError("Int8Block32Projection requires an Int8Block32Weight")
        if (
            source.ndim != 2
            or source.dtype != torch.bfloat16
            or output.ndim != 2
            or output.dtype != torch.bfloat16
            or source.device != weight.values.device
            or output.device != source.device
            or source.shape[1] != weight.in_features
            or output.shape != (source.shape[0], weight.out_features)
            or not output.is_contiguous()
        ):
            raise ValueError(
                "INT8 block-32 projection requires matching BF16 inputs, contiguous BF16 output, and matching device"
            )
        if _overlaps(source, output):
            raise ValueError("INT8 block-32 projection output must not alias input")
        if weight.in_features % 64 != 0 or weight.scales.shape != (
            weight.out_features,
            weight.in_features // INT8_BLOCK_SIZE,
        ):
            raise ValueError("INT8 block-32 weight geometry is invalid")
        record_numeric_tensor(weight.values)
        record_numeric_tensor(weight.scales)
        self.weight = weight
        self.output = output
        self.output_layout = None
        self.max_rows = int(source.shape[0])
        self._compiled = None
        if source.is_cuda and 1 <= self.max_rows <= INT8_TC_GEMV_MAX_ROWS:
            # Pre-compile into b12x's program_cache during preparation so CUDA graph capture has zero JIT.
            self._compiled = compile_int8_tc_gemv(
                source.device.index or 0,
                weight.out_features,
                weight.in_features,
                weight.in_features,
                self.max_rows,
                split_k=1,
                warps=8,
                n_per_cta=_select_n_per_cta(weight.in_features, self.max_rows),
            )

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_compiled"] = None
        return state

    def functional(self, *, session):
        """Release caller-owned output buffer and allocate outputs per forward."""
        del session
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        if self.output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        else:
            output = self.output
        _int8_block32_tc_gemv_out(
            source,
            self.weight.values,
            self.weight.scales,
            output,
            self.max_rows,
        )
        return output
