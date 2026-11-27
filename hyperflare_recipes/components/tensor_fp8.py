# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared tensor-scaled FP8 projections with checkpoint activation calibration."""

from dataclasses import dataclass
import math

import torch
from b12x.gemm import blockscaled
from b12x.preparation import PreparedCall

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer


_SCALED_MM_MIN_ROWS = 128
# Safe BF16 intermediate range for deferring distinct partition weight scales to FP32 consumer epilogues.
EPILOGUE_SCALE_MIN = 0.125
EPILOGUE_SCALE_MAX = 8.0


@torch.library.custom_op("flare::tensor_fp8_scaled_mm_out", mutates_args=("out",))
def _scaled_mm_out(source: torch.Tensor, weight: torch.Tensor, unit_scale: torch.Tensor,
                   output_scale: torch.Tensor, out: torch.Tensor) -> None:
    torch._scaled_mm(source, weight.t(), scale_a=unit_scale, scale_b=output_scale,
                     out_dtype=out.dtype, out=out)


@_scaled_mm_out.register_fake
def _fake_scaled_mm_out(source, weight, unit_scale, output_scale, out):
    pass


@weight_container(('packed', 'input_scale'))
@dataclass(frozen=True)
class TensorFP8Weight:
    packed: object
    input_scale: torch.Tensor
    per_block_scale: bool = False
    partition_scale_ratios: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.partition_scale_ratios is not None:
            if self.per_block_scale:
                raise ValueError("tensor-FP8 weight cannot combine per_block_scale with partition_scale_ratios")
            if (not isinstance(self.partition_scale_ratios, tuple)
                    or not self.partition_scale_ratios
                    or any(type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio <= 0
                           for ratio in self.partition_scale_ratios)):
                raise ValueError("partition_scale_ratios must be a nonempty tuple of positive finite floats")

    @property
    def in_features(self) -> int:
        return self.packed.in_features

    @property
    def out_features(self) -> int:
        return self.packed.out_features


class TensorFP8Projection:
    def __init__(self, source, weight, output, *, session, name, staging=None):
        if (source.ndim != 2 or source.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
                or source.shape[1] != weight.packed.in_features
                or output.shape != (source.shape[0], weight.packed.out_features)
                or output.dtype != torch.bfloat16 or output.device != source.device):
            raise ValueError("tensor-FP8 projection requires BF16 or FP8 input and matching BF16 output matrices")
        self.weight, self.output = weight, output
        self.input_shape = tuple(source.shape)
        self.per_block_scale = bool(weight.per_block_scale)
        self.activation_block_scale = None
        self.workspace_nbytes = None
        self.sm103 = False
        if self.per_block_scale:
            w = weight.packed
            if (w.in_features != w.padded_in_features or w.in_features % 128 or w.out_features % 128
                    or w.block_scale.dtype != torch.float32
                    or w.block_scale.shape != (w.out_features // 128, w.in_features // 128)
                    or not w.block_scale.is_contiguous() or not output.is_contiguous()):
                raise ValueError(
                    "per-block tensor-FP8 projection requires 128-aligned weights, FP32 block scales, and contiguous output"
                )
        for tensor in (weight.packed.values, weight.packed.scale_mma, weight.packed.block_scale,
                       weight.packed.output_scale, weight.input_scale):
            record_numeric_tensor(tensor)
        if staging is None:
            self.quantized = torch.empty(source.shape, dtype=torch.float8_e4m3fn, device=source.device)
        else:
            if (staging.dtype != torch.uint8 or staging.device != source.device
                    or not staging.is_contiguous() or staging.numel() < source.numel()):
                raise ValueError("tensor-FP8 staging requires sufficient contiguous device bytes")
            self.quantized = staging.flatten()[:source.numel()].view(torch.float8_e4m3fn).view(source.shape)
        rows = source.shape[0]
        per_block_k_uniform = (
            not self.per_block_scale
            or weight.packed.block_scale.device.type == "meta"
            or bool(torch.equal(
                weight.packed.block_scale,
                weight.packed.block_scale[:, :1].expand_as(weight.packed.block_scale),
            ))
        )
        deterministic_output = bool(getattr(session, "deterministic_output", False))
        self.use_scaled_mm = (
            not deterministic_output
            and rows >= _SCALED_MM_MIN_ROWS
            and rows % 16 == 0
            and per_block_k_uniform
            and weight.packed.in_features == weight.packed.padded_in_features
            and weight.packed.in_features % 16 == 0
            and weight.packed.out_features % 16 == 0
            and self.quantized.is_contiguous()
            and output.is_contiguous()
        )
        if self.use_scaled_mm:
            if self.per_block_scale:
                self.unit_scale = persistent_copy(torch.ones((rows, 1), dtype=torch.float32, device=source.device))
                self.output_scale = persistent_copy(
                    weight.packed.block_scale[:, 0].repeat_interleave(128).unsqueeze(0).contiguous()
                )
                record_numeric_tensor(self.output_scale)
            else:
                self.unit_scale = persistent_copy(torch.ones((1,), dtype=torch.float32, device=source.device))
                self.output_scale = weight.packed.output_scale
            record_numeric_tensor(self.unit_scale)
            self.plan = None
            return
        self.unit_scale = None
        self.output_scale = None
        quantized = self.quantized
        if self.per_block_scale:
            from .sm103 import is_sm103

            n, k = weight.packed.out_features, weight.packed.in_features
            self.activation_block_scale = persistent_copy(
                torch.ones((rows, k // 128), dtype=torch.float32, device=source.device)
            )
            record_numeric_tensor(self.activation_block_scale)
            self.sm103 = is_sm103(source.device)
            if self.sm103:
                from .block_fp8_sm103 import plan as sm103_plan

                self.plan = sm103_plan(rows, k, n, source.device)
            else:
                self.plan = blockscaled.plan(blockscaled.FixedBlockscaledQuery(
                    recipe="block_fp8", call_kind="serialized", max_rows=rows,
                    in_features=k, padded_in_features=k, out_features=n,
                    input_dtype="float8_e4m3fn", output_dtype="bfloat16", expected_m=rows))
            act_scales = self.activation_block_scale

            def prepare(state):
                quantized.zero_()
                w = weight.packed
                return PreparedCall(run=lambda: state.run_serialized(
                    quantized, act_scales, w.values, w.block_scale, None,
                    ab_dtype="float8_e4m3fn", sf_dtype="float32", c_dtype="bfloat16",
                    sf_vec_size=128, block_fp8=True, stream=None), owners=(weight, act_scales))

            def benchmark(state):
                inputs = benchmark_resource(session, ("tensor_fp8", name), lambda:
                    torch.randn(source.shape, device=source.device).clamp(-4, 4).to(torch.float8_e4m3fn))
                w = weight.packed
                return PreparedCall(run=lambda: state.run_serialized(
                    inputs, act_scales, w.values, w.block_scale, None,
                    ab_dtype="float8_e4m3fn", sf_dtype="float32", c_dtype="bfloat16",
                    sf_vec_size=128, block_fp8=True, stream=None), owners=(weight, act_scales))

            declare(session, (self.plan.request(name=name, prepare_call=prepare, benchmark_call=benchmark),))
            register_finalizer(session, self._finalize_workspace)
            return
        self.plan = blockscaled.plan(blockscaled.query_from_call(self.quantized, weight.packed))

        def prepare(state):
            quantized.zero_()
            w = weight.packed
            return PreparedCall(run=lambda: state.run_tensor_fp8(
                quantized, w.values, w.scale_mma, w.block_scale, w.output_scale,
                out_dtype=output.dtype, stream=None), owners=(weight,))

        def benchmark(state):
            inputs = benchmark_resource(session, ("tensor_fp8", name), lambda:
                torch.randn(source.shape, device=source.device).clamp(-4, 4).to(torch.float8_e4m3fn))
            w = weight.packed
            return PreparedCall(run=lambda: state.run_tensor_fp8(
                inputs, w.values, w.scale_mma, w.block_scale, w.output_scale,
                out_dtype=output.dtype, stream=None), owners=(weight,))

        declare(session, (self.plan.request(name=name, prepare_call=prepare, benchmark_call=benchmark),))

    def _finalize_workspace(self):
        from .block_fp8 import _workspace_bytes

        self.workspace_nbytes = _workspace_bytes(self.plan)

    def _run_block_fp8(self, quantized, output):
        from .block_fp8 import _project_out, _workspace_bytes

        activation_scales = self.activation_block_scale
        weight_scales = self.weight.packed.block_scale
        if self.sm103 and quantized.shape[0] <= 32:
            activation_scales = activation_scales.T.contiguous()
            weight_scales = weight_scales.T.contiguous()
        nbytes = _workspace_bytes(self.plan) if self.workspace_nbytes is None else self.workspace_nbytes
        workspace = torch.empty(nbytes, dtype=torch.uint8, device=quantized.device)
        _project_out(quantized, activation_scales, self.weight.packed.values,
                     weight_scales, output, workspace, self.plan.handle)

    def functional(self, *, session):
        """Expose calibrated activation and output storage to forward compilation."""
        del session
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.quantized_layout = (tuple(self.quantized.shape), self.quantized.stride(), self.quantized.dtype)
            self.output = self.quantized = None
        return self

    def __call__(self, source):
        if source.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError("tensor-FP8 projection requires BF16 or pre-quantized FP8 input")
        if (source.ndim != 2 or tuple(source.shape) != self.input_shape
                or source.device != self.weight.packed.values.device):
            raise ValueError("tensor-FP8 projection input shape or device differs from the prepared projection")
        prequantized = source.dtype == torch.float8_e4m3fn
        if prequantized and not source.is_contiguous():
            raise ValueError("pre-quantized tensor-FP8 source must be contiguous")
        output, quantized = self.output, self.quantized
        if output is None:
            quantized = source if prequantized else (
                source.float() / self.weight.input_scale
            ).clamp(-448, 448).to(torch.float8_e4m3fn)
            if self.use_scaled_mm:
                shape, stride, dtype = self.output_layout
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                _scaled_mm_out(quantized, self.weight.packed.values, self.unit_scale,
                               self.output_scale, output)
                return output
            if self.per_block_scale:
                shape, stride, dtype = self.output_layout
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                self._run_block_fp8(quantized, output)
                return output
            return blockscaled.mm(quantized, self.weight.packed, plan=self.plan)
        if prequantized:
            quantized = source
        else:
            quantized.copy_((source.float() / self.weight.input_scale).clamp(-448, 448))
        if self.use_scaled_mm:
            _scaled_mm_out(quantized, self.weight.packed.values, self.unit_scale,
                           self.output_scale, output)
        elif self.per_block_scale:
            self._run_block_fp8(quantized, output)
        else:
            output.copy_(blockscaled.mm(quantized, self.weight.packed, plan=self.plan))
        return output
