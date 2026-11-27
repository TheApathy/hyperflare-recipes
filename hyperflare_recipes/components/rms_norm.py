# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared RMS normalization reading projection slices with explicit row strides."""

from dataclasses import dataclass, replace
import math

import torch
import triton
import triton.language as tl
from b12x.norm import torch_rmsnorm
from b12x.norm.hyperconnection import api as hyperconnection
from b12x.preparation import PreparedCall

from hyperflare_recipes.fixtures.hyperconnection import HyperconnectionBenchmarkInputs
from ignition.preparation.persistent import persistent_cat, persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, warmup_triton
from ignition.preparation.tuning import benchmark_resource, declare

_RMS_NORM_FP8_CONFIG = triton.Config({}, num_warps=8)


def _byte_interval(tensor):
    start = tensor.data_ptr()
    extent = (0 if tensor.numel() == 0 else 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())))
    return start, start + extent * tensor.element_size()


def _prepare_fp8_scale(scale, device):
    if isinstance(scale, torch.Tensor):
        if (scale.dtype != torch.float32 or scale.numel() != 1 or scale.ndim > 1
                or not scale.is_contiguous() or scale.device != device):
            raise ValueError(f"fp8_input_scale tensor must be a contiguous 1-element FP32 tensor on {device}")
        return scale.reshape(1)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("fp8_input_scale must be a positive finite float or 1-element FP32 tensor")
    tensor = persistent_copy(torch.tensor([float(scale)], dtype=torch.float32, device=device))
    record_numeric_tensor(tensor)
    return tensor


@triton.autotune(configs=[_RMS_NORM_FP8_CONFIG], key=[])
@triton.jit
def _rms_norm_fp8_kernel(
    Source,
    Residual,
    Weight,
    Bf16Out,
    Fp8Out,
    Fp8Scale,
    source_stride,
    residual_stride,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EPS: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    WRITE_BF16: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < HIDDEN_SIZE
    source_offsets = row * source_stride + cols
    values = tl.load(Source + source_offsets, mask=mask, other=0.0).to(tl.float32)
    if ADD_RESIDUAL:
        residual_offsets = row * residual_stride + cols
        values = values + tl.load(Residual + residual_offsets, mask=mask, other=0.0).to(tl.float32)
        summed = values.to(Source.dtype.element_ty)
        tl.store(Source + source_offsets, summed, mask=mask)
        values = summed.to(tl.float32)
    variance = tl.sum(values * values, axis=0) / HIDDEN_SIZE
    inv_rms = tl.rsqrt(variance + EPS)
    weight = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        weight = weight + 1.0
    norm_bf16 = (values * inv_rms * weight).to(tl.bfloat16)
    out_offsets = row * HIDDEN_SIZE + cols
    if WRITE_BF16:
        tl.store(Bf16Out + out_offsets, norm_bf16, mask=mask)
    scale = tl.load(Fp8Scale)
    quantized = tl.minimum(tl.maximum(tl.div_rn(norm_bf16.to(tl.float32), scale), -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Fp8Out + out_offsets, quantized, mask=mask)


class PreparedTorchRMSNorm:
    """Caller-owned BF16 RMSNorm with Torch's vectorized FP32 arithmetic."""

    def __init__(self, source, weight, output, *, eps, session, name):
        self.weight, self.output = weight, output
        self.eps = torch.finfo(torch.float32).eps if eps is None else float(eps)
        query = torch_rmsnorm.query_from_call(source, weight, out=output, eps=self.eps)
        self.plan = torch_rmsnorm.plan(query, device=source.device)
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(source, weight, out=output, eps=self.eps), output=output)),))

    def functional(self, *, session):
        del session
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        self.output = None
        return self

    def __call__(self, source):
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        torch.ops.b12x.torch_rmsnorm(source, self.weight, output, self.eps, self.plan.handle)
        return output


class PreparedRMSNorm:
    def __init__(self, source, weight, output, *, eps, session, name, zero_centered=False, residual=None):
        if (source.ndim != 2 or source.shape != output.shape or weight.shape != source.shape[1:]
                or source.dtype not in (torch.bfloat16, torch.float32) or output.dtype != torch.bfloat16
                or weight.dtype not in (torch.bfloat16, torch.float32)
                or source.stride(1) != 1 or source.stride(0) < source.shape[1]
                or not output.is_contiguous() or not weight.is_contiguous()):
            raise ValueError("RMS normalization requires BF16/FP32 input, BF16 output, and contiguous affine weights")
        self.weight, self.output, self.eps = weight, output, float(eps)
        self.zero_centered, self.add_residual = bool(zero_centered), residual is not None
        if residual is not None and (residual.shape != source.shape or residual.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("normalization residual must match the input matrix")
        # A private accumulator preserves inputs when normalization writes an
        # overlapping output or adds a residual alias. Disjoint projection
        # slices retain their row strides through the prepared kernel.
        def byte_interval(tensor):
            start = tensor.data_ptr()
            extent = (0 if tensor.numel() == 0 else 1 + sum(
                (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())))
            return start, start + extent * tensor.element_size()

        start, end = byte_interval(source)
        aliases = (output,) if residual is None else (weight, output, residual)
        overlap = any(start < other_end and other_start < end
                      for other_start, other_end in map(byte_interval, aliases))
        self.staging = (torch.empty(source.shape, dtype=source.dtype, device=source.device)
                        if not source.is_contiguous() and overlap else None)
        if self.staging is not None:
            self.staging.copy_(source)
        prepared_source = source if self.staging is None else self.staging
        self.plan = hyperconnection.plan(hyperconnection.Caps(device=source.device,
            max_tokens=source.shape[0], hidden_size=source.shape[1], streams=1, lowrank=1, dtype=source.dtype),
            invocation={"operation": "grouped_rmsnorm", "zero_centered": self.zero_centered, "eps": self.eps,
                        "add_residual": self.add_residual,
                        "right_dtype": str(source.dtype if residual is None else residual.dtype).removeprefix("torch."),
                        "weight_dtype": str(weight.dtype).removeprefix("torch.")})
        kwargs = {"eps": self.eps} if residual is None else {"eps": self.eps, "residual": residual}
        def benchmark(state):
            arguments = ((prepared_source, weight, output) if residual is None
                         else (prepared_source, weight, residual, output))
            operands = benchmark_resource(session, ("rms_norm", name),
                lambda: HyperconnectionBenchmarkInputs("grouped_rmsnorm", arguments))
            if residual is None:
                return PreparedCall(run=lambda: state.launch(*operands.arguments, **kwargs),
                                    output=operands.output, produce=operands.produce, owners=(operands,))
            a, w, r, o = operands.arguments
            return PreparedCall(run=lambda: state.launch(a, w, o, eps=self.eps, residual=r),
                                output=o, produce=operands.produce, owners=(operands,))
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(prepared_source, weight, output, **kwargs)),
            benchmark_call=benchmark),))

    def functional(self):
        return _FunctionalRMSNorm(self.weight, self.plan, self.eps, self.zero_centered,
                                  self.add_residual, self.staging is not None)

    def __call__(self, source, residual=None):
        original_source = source
        if self.staging is not None:
            self.staging.copy_(source)
            source = self.staging
        if self.add_residual:
            torch.ops.b12x.hyperconnection_residual_rmsnorm(
                source, residual, self.weight, self.output, self.eps, self.plan.handle, self.zero_centered)
            if self.staging is not None:
                original_source.copy_(source)
        else:
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                source, self.weight, self.output, self.eps, self.plan.handle, self.zero_centered)
        return self.output


@dataclass(frozen=True)
class _FunctionalRMSNorm:
    weight: torch.Tensor
    plan: object
    eps: float
    zero_centered: bool
    add_residual: bool
    stage_source: bool

    def __call__(self, source, residual=None):
        original = source
        if self.stage_source:
            source = source.contiguous()
        output = torch.empty(source.shape, dtype=torch.bfloat16, device=source.device)
        if self.add_residual:
            torch.ops.b12x.hyperconnection_residual_rmsnorm(
                source, residual, self.weight, output, self.eps, self.plan.handle, self.zero_centered)
            if self.stage_source:
                original.copy_(source)
        else:
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                source, self.weight, output, self.eps, self.plan.handle, self.zero_centered)
        return output


class PreparedIndexedRMSNorm:
    """Normalize a nonnegative, in-range row selection without materializing a gather."""

    def __init__(self, source, indices, weight, output, *, eps, session, name, zero_centered=False):
        if (source.ndim != 2 or source.stride(1) != 1 or source.stride(0) < source.shape[1]
                or source.dtype not in (torch.bfloat16, torch.float32)
                or indices.ndim != 1 or not indices.is_contiguous()
                or indices.dtype not in (torch.int32, torch.int64)
                or output.shape != (indices.numel(), source.shape[1])
                or output.dtype != torch.bfloat16 or not output.is_contiguous()
                or weight.shape != source.shape[1:] or not weight.is_contiguous()
                or weight.dtype not in (torch.bfloat16, torch.float32)
                or any(t.device != source.device for t in (indices, weight, output))):
            raise ValueError("indexed RMS normalization requires an integer row selection and contiguous BF16 output")
        self.weight, self.output, self.eps = weight, output, float(eps)
        self.plan = hyperconnection.plan(hyperconnection.Caps(device=source.device,
            max_tokens=indices.numel(), hidden_size=source.shape[1], streams=1, lowrank=1, dtype=source.dtype),
            invocation={"operation": "grouped_rmsnorm", "zero_centered": bool(zero_centered), "eps": self.eps,
                "weight_dtype": str(weight.dtype).removeprefix("torch."),
                "indexed_rows": source.shape[0], "index_dtype": str(indices.dtype).removeprefix("torch.")})

        def benchmark(state):
            def fixture():
                operands = HyperconnectionBenchmarkInputs("grouped_rmsnorm", (source, weight, output))
                rows = torch.arange(indices.numel(), device=source.device, dtype=indices.dtype) % source.shape[0]
                return operands, rows
            operands, rows = benchmark_resource(session, ("indexed_rms_norm", name), fixture)
            a, w, o = operands.arguments
            return PreparedCall(run=lambda: state.launch(a, w, o, eps=self.eps, indices=rows),
                                output=o, produce=operands.produce, owners=(operands, rows))
        # Priming drains before publication; private operands must not become plan owners.
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: replace(benchmark(state), owners=()), benchmark_call=benchmark),))

    def functional(self):
        return _FunctionalIndexedRMSNorm(self.weight, self.plan, self.eps)

    def __call__(self, source, indices):
        torch.ops.b12x.hyperconnection_indexed_rmsnorm(
            source, self.weight, indices, self.output, self.eps, self.plan.handle)
        return self.output


@dataclass(frozen=True)
class _FunctionalIndexedRMSNorm:
    weight: torch.Tensor
    plan: object
    eps: float

    def __call__(self, source, indices):
        output = torch.empty((indices.numel(), source.shape[1]), dtype=torch.bfloat16, device=source.device)
        torch.ops.b12x.hyperconnection_indexed_rmsnorm(
            source, self.weight, indices, output, self.eps, self.plan.handle)
        return output


class PreparedPairedRMSNorm:
    """Normalize two BF16 matrices into adjacent column blocks in one launch."""

    def __init__(self, left, right, weights, output, *, eps, session, name, zero_centered=False):
        if (left.ndim != 2 or right.shape != left.shape or output.shape != (left.shape[0], 2 * left.shape[1])
                or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (left, right, output))
                or len(weights) != 2 or any(w.shape != left.shape[1:] for w in weights)
                or weights[0].dtype != weights[1].dtype):
            raise ValueError("paired normalization requires two BF16 matrices and matching gains")
        self.weight, self.output, self.eps = persistent_cat(weights), output, float(eps)
        self.plan = hyperconnection.plan(hyperconnection.Caps(device=left.device,
            max_tokens=left.shape[0], hidden_size=left.shape[1], streams=2, lowrank=1),
            invocation={"operation": "grouped_rmsnorm", "zero_centered": zero_centered, "eps": self.eps,
                        "paired": True, "weight_dtype": str(self.weight.dtype).removeprefix("torch.")})

        def benchmark(state):
            operands = benchmark_resource(session, ("paired_rms_norm", name),
                lambda: HyperconnectionBenchmarkInputs("grouped_rmsnorm", (left, self.weight, right, output)))
            a, w, b, out = operands.arguments
            return PreparedCall(run=lambda: state.launch(a, w, out, eps=self.eps, paired=b), output=out,
                                produce=operands.produce, owners=(operands,))
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(
                left, self.weight, output, eps=self.eps, paired=right)), benchmark_call=benchmark),))

    def functional(self):
        return _FunctionalPairedRMSNorm(self.weight, self.plan, self.eps)

    def __call__(self, left, right):
        torch.ops.b12x.hyperconnection_paired_rmsnorm(left, right, self.weight, self.output, self.eps, self.plan.handle)
        return self.output


@dataclass(frozen=True)
class _FunctionalPairedRMSNorm:
    weight: torch.Tensor
    plan: object
    eps: float

    def __call__(self, left, right):
        output = torch.empty((left.shape[0], 2 * left.shape[1]), dtype=torch.bfloat16, device=left.device)
        torch.ops.b12x.hyperconnection_paired_rmsnorm(left, right, self.weight, output, self.eps, self.plan.handle)
        return output


class PreparedRMSNormFP8:
    """Fused residual RMSNorm writing calibrated Tensor-FP8 and optional BF16 outputs in one launch.

    When ``residual`` is supplied, ``source`` is updated in place to ``source + residual``
    (rounded to ``source.dtype``) before RMS statistics are computed, matching
    ``PreparedRMSNorm``. When ``bf16_output`` is ``None``, the BF16 store is skipped
    entirely and calls return the FP8 tensor; otherwise calls return ``(bf16, fp8)``.
    """

    def __init__(self, source, weight, fp8_output, fp8_input_scale, *, eps,
                 bf16_output=None, zero_centered=False, residual=None):
        if type(eps) not in (int, float) or not math.isfinite(eps) or eps < 0:
            raise ValueError("RMSNormFP8 requires a nonnegative finite eps")
        if (source.ndim != 2 or source.shape[0] <= 0 or source.shape[1] <= 0
                or source.dtype not in (torch.bfloat16, torch.float32)
                or source.stride(1) != 1 or source.stride(0) < source.shape[1]
                or weight.shape != (source.shape[1],)
                or weight.dtype not in (torch.bfloat16, torch.float32)
                or not weight.is_contiguous() or weight.device != source.device
                or fp8_output.shape != source.shape or fp8_output.dtype != torch.float8_e4m3fn
                or not fp8_output.is_contiguous() or fp8_output.device != source.device):
            raise ValueError("RMSNormFP8 requires 2D BF16/FP32 input, contiguous affine weights, "
                             "and matching contiguous FP8 output")
        if bf16_output is not None and (
                bf16_output.shape != source.shape or bf16_output.dtype != torch.bfloat16
                or not bf16_output.is_contiguous() or bf16_output.device != source.device):
            raise ValueError("RMSNormFP8 BF16 output must match the input shape and device")
        if residual is not None and (
                residual.shape != source.shape or residual.dtype not in (torch.bfloat16, torch.float32)
                or residual.stride(1) != 1 or residual.stride(0) < source.shape[1]
                or residual.device != source.device):
            raise ValueError("RMSNormFP8 residual must match the input matrix geometry and device")
        fp8_scale = _prepare_fp8_scale(fp8_input_scale, source.device)
        inputs = (source, weight, fp8_scale) if residual is None else (source, residual, weight, fp8_scale)
        outputs = (fp8_output,) if bf16_output is None else (bf16_output, fp8_output)
        for index, out_tensor in enumerate(outputs):
            out_start, out_end = _byte_interval(out_tensor)
            for other in (*inputs, *outputs[index + 1:]):
                other_start, other_end = _byte_interval(other)
                if out_start < other_end and other_start < out_end:
                    raise ValueError("RMSNormFP8 outputs must not overlap inputs or each other")
        rows, hidden_size = source.shape
        block_h = max(256, triton.next_power_of_2(hidden_size))
        self.weight = weight
        self.fp8_scale = fp8_scale
        self.eps = float(eps)
        self.zero_centered = bool(zero_centered)
        self.add_residual = residual is not None
        self.write_bf16 = bf16_output is not None
        self.input_shape = (rows, hidden_size)
        self.input_dtype = source.dtype
        self.residual_dtype = None if residual is None else residual.dtype
        self.device = source.device
        self.bf16_output = bf16_output
        self.fp8_output = fp8_output
        # Pass non-None placeholder tensors for unused optional operands so AOTInductor
        # never sees a None pointer argument. Using fp8_output as the unused Bf16Out
        # placeholder avoids aliasing read-only inputs under conservative mutation analysis.
        residual_arg = source if residual is None else residual
        bf16_arg = fp8_output if bf16_output is None else bf16_output
        self.args = (source, residual_arg, weight, bf16_arg, fp8_output, fp8_scale,
                     source.stride(0), residual_arg.stride(0))
        self.grid = (rows,)
        self.options = {
            "HIDDEN_SIZE": hidden_size,
            "BLOCK_H": block_h,
            "EPS": self.eps,
            "ZERO_CENTERED": self.zero_centered,
            "ADD_RESIDUAL": self.add_residual,
            "WRITE_BF16": self.write_bf16,
        }
        self.compiled = warmup_triton(_rms_norm_fp8_kernel.fn, self.args, self.grid,
                                      num_warps=_RMS_NORM_FP8_CONFIG.num_warps, **self.options)

    def functional(self):
        """Release preparation buffers and allocate outputs inside the traced forward."""
        self.args = None
        self.bf16_output = None
        self.fp8_output = None
        return self

    def _validate_runtime(self, source, residual):
        if (source.ndim != 2 or tuple(source.shape) != self.input_shape
                or source.dtype != self.input_dtype or source.device != self.device
                or source.stride(1) != 1 or source.stride(0) < self.input_shape[1]):
            raise ValueError("RMSNormFP8 source differs from the prepared geometry or dtype")
        if self.add_residual:
            if residual is None:
                raise ValueError("RMSNormFP8 prepared with residual requires a residual operand")
            if (residual.ndim != 2 or tuple(residual.shape) != self.input_shape
                    or residual.dtype != self.residual_dtype or residual.device != self.device
                    or residual.stride(1) != 1 or residual.stride(0) < self.input_shape[1]):
                raise ValueError("RMSNormFP8 residual differs from the prepared geometry or dtype")
        elif residual is not None:
            raise ValueError("RMSNormFP8 prepared without residual does not accept a residual operand")

    def __call__(self, source=None, residual=None):
        args = self.args
        if args is None:
            if source is None:
                raise ValueError("functional RMSNormFP8 requires a source operand")
            self._validate_runtime(source, residual)
            fp8_output = torch.empty(self.input_shape, dtype=torch.float8_e4m3fn, device=source.device)
            bf16_output = (torch.empty(self.input_shape, dtype=torch.bfloat16, device=source.device)
                           if self.write_bf16 else None)
            residual_arg = residual if self.add_residual else source
            bf16_arg = bf16_output if self.write_bf16 else fp8_output
            args = (source, residual_arg, self.weight, bf16_arg, fp8_output, self.fp8_scale,
                    source.stride(0), residual_arg.stride(0))
        else:
            bf16_output, fp8_output = self.bf16_output, self.fp8_output
            if source is None:
                if residual is not None:
                    raise ValueError("RMSNormFP8 residual override requires a source operand")
            else:
                self._validate_runtime(source, residual)
                residual_arg = residual if self.add_residual else source
                bf16_arg = bf16_output if self.write_bf16 else fp8_output
                args = (source, residual_arg, self.weight, bf16_arg, fp8_output, self.fp8_scale,
                        source.stride(0), residual_arg.stride(0))
        launch_triton(_rms_norm_fp8_kernel, self.compiled, args, self.grid, **self.options)
        return (bf16_output, fp8_output) if self.write_bf16 else fp8_output
