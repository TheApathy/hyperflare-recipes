# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared fused shared-expert BF16 sigmoid gate and optional routed-output addition."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, warmup_triton

_SHARED_EXPERT_GATE_CONFIG = triton.Config({}, num_warps=4)


def _shared_expert_gate_block_c(rows: int, cols: int) -> int:
    """Select column tile size for decode vs prefill token counts."""
    cap = 256 if rows <= 64 else 512
    return min(cap, max(128, triton.next_power_of_2(cols)))


@triton.autotune(configs=[_SHARED_EXPERT_GATE_CONFIG], key=[])
@triton.jit
def _shared_expert_gate_kernel(
    Projected,
    Gate,
    Routed,
    Output,
    COLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_ROUTED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = col < COLS
    offset = row * COLS + col
    g = tl.load(Gate + row).to(tl.float32)
    # Match ATen BF16 sigmoid(gate) rounding before the product and routed sum.
    sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    p = tl.load(
        Projected + offset, mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    if HAS_ROUTED:
        # Preserve the BF16 rounding boundary before routed addition; LLVM fp_contract
        # otherwise fuses r + (p * sig).to(bf16).to(f32) into an FP32 FMA.
        shared_u16 = tl.inline_asm_elementwise(
            "cvt.rn.bf16.f32 $0, $1;",
            "=h,f",
            args=[p * sig],
            dtype=tl.uint16,
            is_pure=True,
            pack=1,
        )
        shared = shared_u16.to(tl.bfloat16, bitcast=True)
        r = tl.load(
            Routed + offset, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        out = (r + shared.to(tl.float32)).to(tl.bfloat16)
    else:
        out = (p * sig).to(tl.bfloat16)
    tl.store(Output + offset, out, mask=mask)


class PreparedSharedExpertGate:
    """Apply BF16 shared-expert sigmoid gating and optional routed addition in one launch.

    Preserves the intermediate BF16 rounding boundaries of
    ``shared = projected * torch.sigmoid(gate)`` and ``routed + shared``.
    Bound calls write into caller-owned storage; functional calls release
    preparation buffers and allocate the output inside the traced forward.
    """

    def __init__(
        self,
        projected: torch.Tensor,
        gate: torch.Tensor,
        output: torch.Tensor,
        *,
        routed: torch.Tensor | None = None,
        add_routed: bool | None = None,
        session=None,
        name=None,
    ):
        del session, name
        if add_routed is None:
            add_routed = routed is not None
        add_routed = bool(add_routed)
        if (
            projected.ndim != 2
            or projected.shape[0] <= 0
            or projected.shape[1] <= 0
            or projected.dtype != torch.bfloat16
            or not projected.is_contiguous()
        ):
            raise ValueError("shared expert gate requires contiguous 2D BF16 projected values")
        rows, cols = projected.shape
        device = projected.device
        if (
            gate.shape != (rows, 1)
            or gate.dtype != torch.bfloat16
            or gate.device != device
            or not gate.is_contiguous()
        ):
            raise ValueError(f"shared expert gate requires contiguous BF16 [{rows}, 1] gate logits on {device}")
        if (
            output.shape != (rows, cols)
            or output.dtype != torch.bfloat16
            or output.device != device
            or not output.is_contiguous()
        ):
            raise ValueError(f"shared expert gate requires contiguous BF16 [{rows}, {cols}] output on {device}")
        if add_routed:
            if routed is None:
                raise ValueError("shared expert gate with add_routed=True requires a routed tensor")
            if (
                routed.shape != (rows, cols)
                or routed.dtype != torch.bfloat16
                or routed.device != device
                or not routed.is_contiguous()
            ):
                raise ValueError(
                    f"shared expert gate requires contiguous BF16 [{rows}, {cols}] routed values on {device}"
                )
        elif routed is not None:
            raise ValueError("shared expert gate with add_routed=False does not accept a routed tensor")

        block_c = _shared_expert_gate_block_c(rows, cols)
        self.input_shape = (rows, cols)
        self.device = device
        self.add_routed = add_routed
        # Pass a non-None placeholder for Routed when HAS_ROUTED=False so AOTInductor
        # never emits a None pointer operand.
        routed_arg = routed if add_routed else projected
        self.args = (projected, gate, routed_arg, output)
        self.grid = (rows, triton.cdiv(cols, block_c), 1)
        self.options = {"COLS": cols, "BLOCK_C": block_c, "HAS_ROUTED": add_routed}
        self.compiled = warmup_triton(
            _shared_expert_gate_kernel.fn,
            self.args,
            self.grid,
            num_warps=_SHARED_EXPERT_GATE_CONFIG.num_warps,
            **self.options,
        )

    def functional(self, *, session=None):
        """Release preparation buffers and allocate BF16 output inside the traced forward."""
        del session
        self.args = None
        return self

    def __getstate__(self):
        state = self.__dict__.copy()
        state["compiled"] = None
        return state

    def _validate_runtime(self, projected: torch.Tensor, gate: torch.Tensor, routed: torch.Tensor | None) -> None:
        rows, _cols = self.input_shape
        if (
            projected.ndim != 2
            or tuple(projected.shape) != self.input_shape
            or projected.dtype != torch.bfloat16
            or not projected.is_contiguous()
            or projected.device != self.device
        ):
            raise ValueError("shared expert gate projected operand differs from prepared BF16 geometry")
        if (
            gate.shape != (rows, 1)
            or gate.dtype != torch.bfloat16
            or not gate.is_contiguous()
            or gate.device != self.device
        ):
            raise ValueError("shared expert gate logits differ from prepared BF16 geometry")
        if self.add_routed:
            if routed is None:
                raise ValueError("shared expert gate prepared with add_routed=True requires routed")
            if (
                routed.ndim != 2
                or tuple(routed.shape) != self.input_shape
                or routed.dtype != torch.bfloat16
                or not routed.is_contiguous()
                or routed.device != self.device
            ):
                raise ValueError("shared expert gate routed operand differs from prepared BF16 geometry")
        elif routed is not None:
            raise ValueError("shared expert gate prepared with add_routed=False does not accept routed")

    def __call__(
        self,
        projected: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        routed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        args = self.args
        if args is None:
            if projected is None or gate is None:
                raise ValueError("functional shared expert gate requires projected and gate operands")
            self._validate_runtime(projected, gate, routed)
            output = torch.empty(self.input_shape, dtype=torch.bfloat16, device=projected.device)
            routed_arg = routed if self.add_routed else projected
            args = (projected, gate, routed_arg, output)
        else:
            if projected is None and gate is None and routed is None:
                output = args[3]
            else:
                if projected is None or gate is None:
                    raise ValueError("shared expert gate requires projected and gate when overriding bound operands")
                self._validate_runtime(projected, gate, routed)
                output = args[3]
                routed_arg = routed if self.add_routed else projected
                args = (projected, gate, routed_arg, output)
        # Avoid reading the unpicklable CompiledKernel attribute during Dynamo tracing.
        compiled = None if torch.compiler.is_compiling() else self.compiled
        launch_triton(_shared_expert_gate_kernel, compiled, args, self.grid, **self.options)
        return output
