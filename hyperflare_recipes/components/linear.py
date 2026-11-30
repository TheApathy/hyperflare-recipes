# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared b12x projections with bound or forward-local output and scratch storage."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import weakref

import torch
from b12x.gemm import bf16_gemv, blockscaled
from b12x.preparation import PreparationSession, PreparedCall

from hyperflare_recipes.components import sm103_projection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from hyperflare_recipes.fixtures import bf16_gemv as bf16_fixtures
from hyperflare_recipes.fixtures import blockscaled_gemm as gemm_fixtures
from hyperflare_recipes.fixtures.projection import input_factory
from ignition.preparation.scratch import ScratchArena, prime_owners, scratch_storage
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

_MXFP8_TO_NVFP4_CACHE: dict[tuple[int, int, int, int], object] = {}
_NVFP4_PREFILL_WEIGHT_GLOBAL_SCALE = 4.0
_NVFP4_PREFILL_ACT_GLOBAL_SCALE = 0.25


def repack_mxfp8_to_nvfp4(weight, *, cache: bool = True):
    """Repack an MXFP8LinearWeight into an NVFP4LinearWeight for SM12x execution."""
    import triton
    from b12x._lib.intrinsics.reference import as_grouped_scale_view
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight, NVFP4LinearWeight
    from b12x.gemm.blockscaled._quantize import _quantize

    if not isinstance(weight, MXFP8LinearWeight):
        raise TypeError("repack_mxfp8_to_nvfp4 requires an MXFP8LinearWeight")
    values = weight.weight.values
    n_rows, k_cols = int(weight.out_features), int(weight.in_features)
    key = (id(values), int(values.data_ptr()), n_rows, k_cols)
    if cache:
        cached = _MXFP8_TO_NVFP4_CACHE.get(key)
        if cached is not None:
            return cached
    scales = weight.weight.scale_rows.view(torch.uint8).reshape(n_rows, k_cols // 32)
    device = values.device
    chunk_rows = 2048

    # Pass 1: exact global absmax across the dequantized MXFP8 weight.
    max_abs = 0.0
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        exp = scales[start:end].to(torch.int32) - 127
        sc = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
        chunk_f = values[start:end].float().view(end - start, k_cols // 32, 32) * sc.unsqueeze(-1)
        val = float(chunk_f.abs().max().item())
        if val > max_abs:
            max_abs = val
    w_gs_cap = (6.0 * 448.0) / max(max_abs, 1e-12)
    w_gs_val = min(_NVFP4_PREFILL_WEIGHT_GLOBAL_SCALE, w_gs_cap)
    a_gs_val = 1.0 / w_gs_val
    w_gs = persistent_copy(torch.tensor([w_gs_val], dtype=torch.float32, device=device))
    a_gs = persistent_copy(torch.tensor([a_gs_val], dtype=torch.float32, device=device))

    # Pass 2: quantize dequantized BF16 chunks directly into persistent NVFP4 storage.
    n_pad = ((n_rows + 127) // 128) * 128
    k_sf = (((k_cols // 16) + 3) // 4) * 4
    w_q_p = persistent_empty((n_rows, k_cols // 2), torch.uint8, device)
    w_s_p = persistent_zeros((n_pad * k_sf,), torch.uint8, device)
    alpha_dummy = torch.empty((1,), dtype=torch.float32, device=device)
    groups = k_cols // 16
    chunks = 128 if groups >= 128 else (64 if groups >= 64 else 32)
    warps = 4 if chunks == 128 else (2 if chunks == 64 else 1)

    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        rows_c = end - start
        exp = scales[start:end].to(torch.int32) - 127
        sc = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
        chunk_bf16 = (
            values[start:end].float().view(rows_c, k_cols // 32, 32) * sc.unsqueeze(-1)
        ).reshape(rows_c, k_cols).to(torch.bfloat16).contiguous()
        c_pad = ((rows_c + 127) // 128) * 128
        s_off = (start // 128) * 128 * k_sf
        _quantize[(c_pad, triton.cdiv(groups, chunks))](
            chunk_bf16,
            w_q_p[start:end],
            w_s_p[s_off : s_off + c_pad * k_sf],
            w_gs,
            w_gs,
            alpha_dummy,
            rows_c,
            INPUT_K=k_cols,
            K=k_cols,
            FP4=True,
            RECIPROCAL=True,
            GROUP=16,
            CHUNKS=chunks,
            SWIGLU=False,
            PAD_SCALE_ROWS=True,
            USE_PTX_FP4=True,
            num_warps=warps,
        )

    del alpha_dummy
    for t in (w_q_p, w_s_p, w_gs, a_gs):
        record_numeric_tensor(t)
    packed = NVFP4LinearWeight(
        values=w_q_p,
        scale_mma=as_grouped_scale_view(w_s_p.view(1, -1), n_rows, k_cols),
        global_scale=w_gs,
        global_scale_kind="reciprocal",
        in_features=k_cols,
        out_features=n_rows,
        activation_global_scale=a_gs,
    )
    if cache:
        _MXFP8_TO_NVFP4_CACHE[key] = packed
        weakref.finalize(values, _MXFP8_TO_NVFP4_CACHE.pop, key, None)
    return packed


def prepare_projection(source, weight, output, *, session, name, workspace, activation_mode="auto", staging=None,
                       bias=None):
    """Bind a projection without changing its checkpoint weight representation."""
    from .block_fp8 import BlockFP8Projection, BlockFP8Weight
    from .int8_projection import Int8Block32Projection, Int8Block32Weight
    from .tensor_fp8 import TensorFP8Projection, TensorFP8Weight
    from .weights import GroupedLinearWeights

    if bias is not None and isinstance(
        weight, (GroupedLinearWeights, BlockFP8Weight, TensorFP8Weight, Int8Block32Weight)
    ):
        raise ValueError(f"{name}: bias is not supported for grouped, block-FP8, tensor-FP8, or INT8 block-32 projections")
    if isinstance(weight, GroupedLinearWeights):
        return PreparedProjectionGroup(source, weight, output, session=session, name=name, workspace=workspace,
                                       activation_mode=activation_mode, staging=staging)
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(source, weight, output, session=session, name=name, bias=bias)
    if isinstance(weight, Int8Block32Weight):
        return Int8Block32Projection(source, weight, output, session=session, name=name)
    if isinstance(weight, BlockFP8Weight):
        return BlockFP8Projection(source, weight, output, session=session, name=name)
    if isinstance(weight, TensorFP8Weight):
        return TensorFP8Projection(source, weight, output, session=session, name=name)
    return QuantizedProjection(source, weight, output, session=session, name=name,
                               workspace=workspace, activation_mode=activation_mode, bias=bias)


class PreparedProjectionGroup:
    """Project one source into ordered output slices with compatible weights fused."""

    def __init__(self, source, weight, output, *, session, name, workspace, activation_mode, staging):
        from .block_fp8 import BlockFP8Weight
        from .tensor_fp8 import TensorFP8Weight

        self.output = output
        self.widths = weight.widths
        self.projections, self.copies = [], []
        for index, (part, target) in enumerate(zip(weight.parts, output.split(weight.widths, dim=-1), strict=True)):
            destination = target
            if not isinstance(part, (torch.Tensor, BlockFP8Weight, TensorFP8Weight)) and not target.is_contiguous():
                if (staging is None or not staging.is_contiguous() or staging.numel() < target.numel()
                        or staging.dtype != target.dtype or staging.device != target.device):
                    raise ValueError("mixed packed projections require caller-owned contiguous staging")
                destination = staging.view(-1)[:target.numel()].view(target.shape)
            self.projections.append(prepare_projection(source, part, destination, session=session,
                name=f"{name}.part{index}", workspace=workspace, activation_mode=activation_mode))
            self.copies.append(None if destination is target else target)
        self.plans = tuple(projection.plan for projection in self.projections)

    def functional(self, *, session):
        """Keep grouped weight formats while allocating projection results locally."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = self.copies = None
            for projection in self.projections:
                projection.functional(session=session)
        return self

    def __call__(self, source):
        if self.output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            for projection, target in zip(self.projections, output.split(self.widths, dim=-1), strict=True):
                target.copy_(projection(source))
            return output
        for projection, destination in zip(self.projections, self.copies, strict=True):
            value = projection(source)
            if destination is not None:
                destination.copy_(value)
        return self.output


class BatchedUnquantizedProjection:
    """Multiply BF16 matrix stacks into caller-owned, possibly strided outputs."""

    def __init__(self, source, weight, output, *, major, session, name):
        del session, name
        if major not in ("n", "k"):
            raise ValueError("batched projections take an n-major or k-major RHS")
        self.weight = weight if major == "n" else weight.transpose(1, 2)
        if (source.ndim != 3 or output.shape[:2] != source.shape[:2]
                or self.weight.shape != (source.shape[0], source.shape[2], output.shape[2])
                or any(value.dtype != torch.bfloat16 or value.device != source.device
                       for value in (source, weight, output))):
            raise ValueError("batched BF16 projections require matching matrix stacks and outputs")
        record_numeric_tensor(weight)
        self.output = output

    def functional(self, *, session):
        """Allocate each batched result with the prepared output layout."""
        del session
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source, output=None):
        if output is not None:
            template = self.output
            shape, stride, dtype = (self.output_layout if template is None else
                (tuple(template.shape), template.stride(), template.dtype))
            if (tuple(output.shape) != shape or output.stride() != stride
                    or output.dtype != dtype or output.device != source.device):
                raise ValueError("batched output must preserve the prepared shape, strides, dtype, and device")
        else:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        _bmm_out(source, self.weight, output)
        return output


@torch.library.custom_op("flare::bmm_out", mutates_args=("out",))
def _bmm_out(source: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    torch.bmm(source, weight, out=out)


@_bmm_out.register_fake
def _fake_bmm_out(source, weight, out):
    pass


class UnquantizedProjection:
    def __init__(
        self,
        source: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        bias: torch.Tensor | None = None,
    ) -> None:
        if any(t.dtype not in (torch.bfloat16, torch.float32) for t in (source, weight, output)):
            raise TypeError("unquantized projections require BF16 or FP32 operands")
        for tensor in (weight, bias):
            if tensor is not None:
                record_numeric_tensor(tensor)
        # FlashInfer's GEMMs read and write contiguous rows; column slices of wider rows keep b12x's GEMV.
        rows = source.numel() // source.shape[-1]
        self.dense = (sm103_projection.is_sm103(source.device) and bias is None
                      and source.dtype == weight.dtype == torch.bfloat16
                      and source.is_contiguous() and output.is_contiguous()
                      and sm103_projection.dense_serves(rows, output.shape[-1]))
        if self.dense:
            # b12x's GEMV reaches about 1.7 TB/s on GB300; FlashInfer's tuned GEMMs approach its bandwidth.
            self.weight, self.bias, self.output = weight, None, output
            self.plan = sm103_projection.dense_plan(sm103_projection.DenseProjectionQuery(
                source.numel() // source.shape[-1], source.shape[-1], output.shape[-1],
                str(output.dtype).removeprefix("torch.")), source.device)
            declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(source, weight, out=output)),
                benchmark_call=partial(bf16_fixtures.benchmark_call,
                    inputs=input_factory(source, output, storage=getattr(session, "benchmark_storage", None),
                                         session=session), weight=weight,
                                       bias=None)),))
            return
        query = bf16_gemv.query_from_call(
            source,
            weight,
            out=output,
            bias=bias,
            deterministic_output=bool(getattr(session, "deterministic_output", False)),
        )
        self.plan = bf16_gemv.plan(query)
        self.weight = weight
        self.bias = bias
        self.output = output
        declare(session, (self.plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.run(source, weight, out=output, bias=bias)),
            benchmark_call=partial(bf16_fixtures.benchmark_call,
                inputs=input_factory(source, output, storage=getattr(session, "benchmark_storage", None), session=session),
                                   weight=weight, bias=bias),
        ),))

    def functional(self, *, session):
        """Allocate the selected projection's output inside each forward."""
        del session
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.dense:
            sm103_projection.bf16_out(source, self.weight, output, self.plan.handle)
            return output
        return bf16_gemv.mm(source, self.weight, out=output, plan=self.plan, bias=self.bias)


class QuantizedProjection:
    def __init__(
        self,
        source: torch.Tensor,
        weight: blockscaled.Weight,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        activation_mode: str = "quantized",
        source_activation: str = "identity",
        bias: torch.Tensor | None = None,
        workspace: ScratchArena | torch.Tensor | None = None,
        mxfp8_min_amax: float | None = None,
        encoded=None,
        encoded_nvfp4=None,
        rhs_prefetch_ready: bool = False,
        allow_bf16_atomic_reduction: bool | None = None,
        buffers=None,
        examples=None,
        example_role=None,
    ) -> None:
        from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight, _overlap, _weight_parts
        from b12x.gemm.blockscaled._linear import MXFP8LinearWeight, _validate_bias

        if examples is not None and (not isinstance(example_role, str) or not example_role):
            raise ValueError("shared projection declarations require an explicit operand role")

        # Address-dependent bias checks run before metadata-only forward compilation.
        _validate_bias(bias, out_features=weight.out_features, out_dtype=output.dtype, device=source.device)
        if bias is not None and _overlap(output, bias):
            raise ValueError("projection output must not overlap bias")

        deterministic_output = bool(getattr(session, "deterministic_output", False))
        if allow_bf16_atomic_reduction is None:
            allow_bf16_atomic_reduction = not isinstance(weight, MXFP8LinearWeight)
        elif type(allow_bf16_atomic_reduction) is not bool:
            raise TypeError("BF16 atomic reduction permission must be a boolean or None")

        self.weight = weight
        self.output = output
        self.activation_scale = getattr(weight, "activation_global_scale", None)
        native = activation_mode == "auto" and getattr(session, "native_dense_activations", False)
        if native:
            activation_mode = "quantized"
            if isinstance(weight, NVFP4LinearWeight) and self.activation_scale is None:
                raise ValueError(f"{name}: native NVFP4 dense activations require an activation global scale")
        elif isinstance(weight, NVFP4LinearWeight) and self.activation_scale is None:
            activation_mode = "a16"
        self.activation_mode = activation_mode
        self.bias = bias
        self.workspace = workspace
        self.preparation_arena = workspace if isinstance(workspace, ScratchArena) else None
        self.encoded = self.quantizer_plan = None
        self.encoded_layout = None
        self.encoded_nvfp4 = None
        self.encoded_nvfp4_layout = None
        self.nvfp4_shape = None
        self.sm103 = sm103_projection.is_sm103(source.device)
        if source_activation != "identity" and (self.sm103 or not isinstance(weight, NVFP4LinearWeight)):
            raise ValueError("rounded SwiGLU projection requires b12x NVFP4 execution")
        if encoded_nvfp4 is not None:
            from b12x._lib.intrinsics.reference import as_grouped_scale_view
            from .rms_norm import NVFP4Encoded, nvfp4_scale_storage_size

            if (self.sm103 or not isinstance(weight, NVFP4LinearWeight)
                    or self.activation_scale is None
                    or mxfp8_min_amax is not None or encoded is not None
                    or source_activation != "identity"
                    or activation_mode not in ("auto", "quantized")
                    or not isinstance(encoded_nvfp4, NVFP4Encoded)
                    or source.ndim != 2 or source.shape[0] <= 0
                    or source.shape[1] != weight.in_features
                    or weight.padded_in_features != source.shape[1]
                    or source.shape[1] % 128 != 0 or weight.out_features % 8 != 0
                    or output.shape != (source.shape[0], weight.out_features)
                    or output.dtype != torch.bfloat16 or not output.is_contiguous()
                    or output.device != source.device):
                raise ValueError("prepared pre-quantized NVFP4 projection requires non-SM103 NVFP4 weights "
                                 "with activation_global_scale, K divisible by 128, N divisible by 8, "
                                 "contiguous BF16 output, and NVFP4Encoded operands")
            rows, columns = source.shape
            scale_bytes = nvfp4_scale_storage_size(rows, columns)
            enc_values, enc_scales, enc_alpha = encoded_nvfp4
            if (enc_values.shape != (rows, columns // 2) or enc_values.dtype != torch.uint8
                    or not enc_values.is_contiguous() or enc_values.device != source.device
                    or enc_scales.shape != (scale_bytes,) or enc_scales.dtype != torch.uint8
                    or not enc_scales.is_contiguous() or enc_scales.device != source.device
                    or enc_alpha.shape != (1,) or enc_alpha.dtype != torch.float32
                    or not enc_alpha.is_contiguous() or enc_alpha.device != source.device):
                raise ValueError("pre-quantized NVFP4 activation operands differ from the expected geometry or dtype")
            self.activation_mode = "quantized"
            self.nvfp4_shape = (rows, columns, weight.out_features)
            self.encoded_nvfp4 = encoded_nvfp4
            self.parts = weight.values, weight.scale_mma, weight.global_scale
            for tensor in (*self.parts, self.activation_scale):
                if tensor is not None:
                    record_numeric_tensor(tensor)

            lhs_scale_mma = as_grouped_scale_view(enc_scales.view(1, -1), rows, columns)
            raw_source = enc_values.view(rows, columns // 2, 1), lhs_scale_mma
            raw_weight = weight.values.view(weight.out_features, columns // 2, 1), weight.scale_mma
            raw_output = output.view(rows, weight.out_features, 1)
            w_gs_f = float(weight.global_scale.item())
            a_gs_f = float(self.activation_scale.item())
            if getattr(weight, "global_scale_kind", "reciprocal") == "reciprocal":
                expected_alpha = 1.0 / (w_gs_f * a_gs_f)
            else:
                expected_alpha = w_gs_f / a_gs_f
            self._nvfp4_unit_alpha = abs(expected_alpha - 1.0) < 1e-6
            query_alpha = None if self._nvfp4_unit_alpha else enc_alpha
            query = blockscaled.query_from_call(
                raw_source, raw_weight, out=raw_output, alpha=query_alpha,
                ab_dtype="float4_e2m1fn", sf_dtype="float8_e4m3fn", sf_vec_size=16,
                allow_bf16_atomic_reduction=allow_bf16_atomic_reduction,
                deterministic_output=deterministic_output,
            )
            if workspace is None or isinstance(workspace, ScratchArena):
                query = replace(query, workspace_form="provided", workspace_nbytes=None)
            else:
                if (not isinstance(workspace, torch.Tensor) or workspace.dtype != torch.uint8
                        or workspace.ndim != 1 or not workspace.is_contiguous()
                        or workspace.device != source.device or workspace.numel() % 4 != 0):
                    raise ValueError("pre-quantized NVFP4 projection workspace must be contiguous "
                                     "4-byte-aligned uint8 storage")
                query = replace(query, workspace_form="provided", workspace_nbytes=workspace.numel())
            self.plan = blockscaled.plan(query)

            def selected_workspace(nbytes=None):
                if nbytes is None:
                    nbytes = self.plan.memory_requirements().scratch_nbytes
                return scratch_storage(workspace, nbytes=nbytes, device=source.device)

            def state_workspace_nbytes(state):
                lowering = getattr(getattr(state, "core", None), "lowering", None)
                if lowering is None:
                    return 0
                policy = lowering.policy
                if policy.split_k_slices > 1 and not policy.split_k_atomic_bf16:
                    return policy.split_k_slices * lowering.m * lowering.n * 4
                return 0

            def prepare_projection(state):
                storage = selected_workspace(state_workspace_nbytes(state))
                return PreparedCall(
                    run=lambda: state.run(*raw_source, *raw_weight, query_alpha,
                        raw_output, storage.view(torch.float32), torch.bfloat16, None),
                    owners=prime_owners(workspace, storage, encoded_nvfp4),
                )

            def benchmark_projection(state):
                def make_inputs():
                    trial_values = torch.empty((rows, columns // 2), dtype=torch.uint8, device=source.device)
                    trial_scales = torch.empty((scale_bytes,), dtype=torch.uint8, device=source.device)
                    trial_alpha = torch.ones((1,), dtype=torch.float32, device=source.device)
                    trial_output = torch.empty_like(output)
                    seed_values = torch.full_like(trial_values, 0x22)
                    seed_scales = torch.full_like(trial_scales, 0x38)
                    return (trial_values, trial_scales, trial_alpha), trial_output, (seed_values, seed_scales)

                (trial_values, trial_scales, trial_alpha), trial_output, seeds = benchmark_resource(
                    session, ("nvfp4_projection", name), make_inputs)
                lhs = (trial_values.view(rows, columns // 2, 1),
                       as_grouped_scale_view(trial_scales.view(1, -1), rows, columns))
                out = trial_output.view(rows, weight.out_features, 1)
                storage = selected_workspace(state_workspace_nbytes(state))
                bench_alpha = None if self._nvfp4_unit_alpha else trial_alpha
                def produce():
                    trial_values.copy_(seeds[0])
                    trial_scales.copy_(seeds[1])

                def run():
                    state.run(*lhs, *raw_weight, bench_alpha,
                              out, storage.view(torch.float32), torch.bfloat16, None)
                    if bias is not None:
                        trial_output.add_(bias)
                    return trial_output

                return PreparedCall(
                    run=run,
                    produce=produce, output=trial_output,
                    owners=(trial_values, trial_scales, trial_alpha, trial_output, seeds,
                            *prime_owners(workspace, storage)),
                )

            declare(session, (self.plan.request(name=name,
                prepare_call=prepare_projection, benchmark_call=benchmark_projection),))
            register_finalizer(session, lambda: setattr(self, "workspace", selected_workspace()), workspace=workspace)
            return
        if mxfp8_min_amax is not None or encoded is not None:
            from b12x.quantization import mxfp8

            if (self.sm103 or not isinstance(weight, MXFP8LinearWeight)
                    or activation_mode not in ("auto", "quantized") or bias is not None
                    or workspace is None or source.ndim != 2 or source.dtype != torch.bfloat16
                    or not source.is_contiguous() or weight.padded_in_features != source.shape[1]
                    or output.shape != (source.shape[0], weight.out_features)
                    or output.dtype != torch.bfloat16 or not output.is_contiguous()
                    or (encoded is not None and (mxfp8_min_amax is not None
                                                 or not isinstance(encoded, mxfp8.MXFP8Rows)))):
                raise ValueError("prepared MXFP8 activation projection requires BF16 rows, packed MXFP8 weights,"
                                 " BF16 output, and caller-owned scratch")
            self.activation_mode = "quantized"
            rows, columns = source.shape
            def allocate(role, shape, dtype):
                if examples is not None:
                    return declaration_tensor(examples, example_role + "." + role, shape, dtype, source.device)
                return (torch.zeros(shape, dtype=dtype, device=source.device) if buffers is None
                        else buffers.zeros(shape, dtype))

            values_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(rows, columns)
            if encoded is None:
                self.encoded_bases = (allocate("values", values_shape, torch.float8_e4m3fn),
                                      allocate("scale_rows", row_shape, torch.uint8),
                                      allocate("scale_mma", mma_shape, torch.uint8))
                self.encoded = mxfp8.dense_rows_from_bases(*self.encoded_bases)
                self.quantizer_plan = mxfp8.plan(mxfp8.query_from_call(
                    source, self.encoded.values, self.encoded.scale_rows, self.encoded.scale_mma,
                    min_amax=mxfp8_min_amax, release_dependents=rhs_prefetch_ready and rows <= 8))
            else:
                self.encoded_bases = (encoded.values, encoded.scale_rows.view(torch.uint8),
                                      mxfp8.dense_scale_storage(encoded.scale_mma))
                self.encoded = mxfp8.dense_rows_from_bases(*self.encoded_bases)
                if self.encoded.values.shape != source.shape or self.encoded.values.device != source.device:
                    raise ValueError("prepared MXFP8 activation rows must match their BF16 producer")
            encoded = self.encoded
            packed = weight.weight
            self.parts = packed.values, mxfp8.dense_scale_storage(packed.scale_mma), None
            for tensor in (packed.values, packed.scale_rows, packed.scale_mma):
                record_numeric_tensor(tensor)
            raw_source = encoded.values.view(rows, columns, 1), encoded.scale_mma
            raw_weight = packed.values.view(weight.out_features, columns, 1), packed.scale_mma
            raw_output = output.view(rows, weight.out_features, 1)
            query = blockscaled.query_from_call(raw_source, raw_weight, out=raw_output,
                ab_dtype="float8_e4m3fn", sf_dtype="float8_e8m0fnu", sf_vec_size=32,
                rhs_prefetch_ready=rhs_prefetch_ready,
                allow_bf16_atomic_reduction=allow_bf16_atomic_reduction,
                deterministic_output=deterministic_output)
            if isinstance(workspace, ScratchArena):
                query = replace(query, workspace_form="provided", workspace_nbytes=None)
            self.plan = blockscaled.plan(query)

            def selected_workspace(nbytes=None):
                if nbytes is None:
                    nbytes = self.plan.memory_requirements().scratch_nbytes
                return scratch_storage(workspace, nbytes=nbytes, device=source.device)

            def candidate_workspace():
                # RecordedPreparationSession reserves the complete candidate
                # envelope before tuning; the selected view is bound afterwards.
                return workspace.tensor if isinstance(workspace, ScratchArena) else workspace

            def prepare_quantizer(state):
                return PreparedCall(run=lambda: state.run(source, encoded.values, encoded.scale_rows,
                                                          encoded.scale_mma))

            def prepare_projection(state):
                storage = candidate_workspace()
                return PreparedCall(run=lambda: state.run(*raw_source, *raw_weight, None,
                    raw_output, storage.view(torch.float32), torch.bfloat16, None),
                    owners=prime_owners(workspace, storage, encoded))

            def benchmark_projection(state):
                def make_inputs():
                    bases = (torch.empty(values_shape, dtype=torch.float8_e4m3fn, device=source.device),
                             torch.empty(row_shape, dtype=torch.uint8, device=source.device),
                             torch.empty(mma_shape, dtype=torch.uint8, device=source.device))
                    trial = mxfp8.dense_rows_from_bases(*bases)
                    seeds = (torch.ones_like(trial.values),
                             torch.full_like(trial.scale_rows.view(torch.uint8), 127),
                             torch.full_like(trial.scale_mma.view(torch.uint8), 127))
                    return trial, torch.empty_like(output), seeds

                trial, trial_output, seeds = benchmark_resource(session, ("mxfp8_projection", name), make_inputs)
                lhs = trial.values.view(rows, columns, 1), trial.scale_mma
                out = trial_output.view(rows, weight.out_features, 1)
                storage = candidate_workspace()
                def produce():
                    trial.values.copy_(seeds[0])
                    trial.scale_rows.view(torch.uint8).copy_(seeds[1])
                    trial.scale_mma.view(torch.uint8).copy_(seeds[2])

                return PreparedCall(run=lambda: state.run(*lhs, *raw_weight, None,
                    out, storage.view(torch.float32), torch.bfloat16, None),
                    produce=produce, output=trial_output,
                    owners=(trial, trial_output, seeds, *prime_owners(workspace, storage)))

            requests = []
            if self.quantizer_plan is not None:
                requests.append(self.quantizer_plan.request(name=name + ".activation",
                    prepare_call=prepare_quantizer))
            requests.append(self.plan.request(name=name,
                prepare_call=prepare_projection, benchmark_call=benchmark_projection))
            declare(session, tuple(requests))
            register_finalizer(session, lambda: setattr(self, "workspace", selected_workspace()), workspace=workspace)
            return
        if self.sm103:
            # b12x targets SM120/SM121; SM103 runs FlashInfer's native GEMMs under the same preparation.
            from b12x.gemm.blockscaled._a16 import _weight_parts as parts

            query = sm103_projection.query_for(
                source, weight, output, workspace_form="provided")
            if native and query.mode != "quantized":
                raise ValueError(f"{name}: native dense activations are unsupported for this SM103 projection")
            self.plan = sm103_projection.plan(query,
                weight=parts(weight)[:2])
        else:
            query = blockscaled.query_from_call(source, weight, out=output, activation_mode=activation_mode,
                                               source_activation=source_activation,
                                               allow_bf16_atomic_reduction=allow_bf16_atomic_reduction,
                                               deterministic_output=deterministic_output,
                                               workspace=None if isinstance(workspace, ScratchArena) else workspace)
            if workspace is None or isinstance(workspace, ScratchArena):
                query = replace(query, workspace_form="provided", workspace_nbytes=None)
            self.plan = blockscaled.plan(query)
        values, scales, gain, _ = _weight_parts(weight)
        if self.sm103 and scales.dtype == torch.float8_e8m0fnu:
            # Operators receive UE8M0 scales as bytes, as b12x's own packed operators do.
            scales = scales.view(torch.uint8)
        self.parts = values, scales, gain
        # Packing can replace the checkpoint storage, including integer payloads
        # and byte-encoded scales. Their bits must not become export dependencies.
        planes = (*self.parts, self.activation_scale)
        if isinstance(weight, MXFP8LinearWeight):
            planes += (weight.weight.scale_rows, weight.weight.values_tiled)
        for tensor in planes:
            if tensor is not None:
                record_numeric_tensor(tensor)

        def selected_workspace(nbytes=None):
            if nbytes is None:
                nbytes = self.plan.memory_requirements().scratch_nbytes
            return scratch_storage(workspace, nbytes=nbytes, device=source.device)

        def prepare(state):
            storage = selected_workspace(state.required_workspace)
            return PreparedCall(run=lambda: state.run(source, values, scales, gain,
                                                       out=output, workspace=storage, activation_scale=self.activation_scale),
                                owners=prime_owners(workspace, storage) if storage is not None else ())

        declare(session, (self.plan.request(
            name=name,
            prepare_call=prepare,
            benchmark_call=partial(gemm_fixtures.benchmark_call,
                inputs=input_factory(source, output, storage=getattr(session, "benchmark_storage", None), session=session),
                values=values, scales=scales, gain=gain, bias=bias, weight=weight,
                activation_scale=self.activation_scale,
                selected_workspace=selected_workspace),
        ),))
        register_finalizer(session, lambda: setattr(self, "workspace", selected_workspace()), workspace=workspace)

    def functional(self, *, session):
        """Keep selected plans while moving private storage into the forward.

        Preencoded activations must be supplied through ``encoded_bases`` on each
        call. Projection-owned quantization allocates and fills its own bases.
        """
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
            self.workspace = None
            self.workspace_nbytes = None
            if self.encoded is not None:
                self.encoded_layout = tuple((tuple(base.shape), base.dtype) for base in self.encoded_bases)
                self.encoded = self.encoded_bases = None
            if getattr(self, "encoded_nvfp4", None) is not None:
                self.encoded_nvfp4_layout = tuple(
                    (tuple(tensor.shape), tensor.dtype) for tensor in self.encoded_nvfp4
                )
                self.encoded_nvfp4 = None
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self):
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        self.workspace = None
        self.preparation_arena = None

    def __call__(self, source: torch.Tensor | None = None, *, encoded_bases=None, encoded_nvfp4=None) -> torch.Tensor:
        if getattr(self, "encoded_nvfp4", None) is not None or getattr(self, "encoded_nvfp4_layout", None) is not None:
            from b12x._lib.intrinsics.reference import as_grouped_scale_view
            from .rms_norm import NVFP4Encoded

            if encoded_bases is not None:
                raise ValueError("pre-quantized NVFP4 projection does not accept MXFP8 encoded_bases")
            if encoded_nvfp4 is None and isinstance(source, NVFP4Encoded):
                encoded_nvfp4, source = source, None
            if source is not None:
                raise ValueError("pre-quantized NVFP4 projection requires encoded_nvfp4, not a BF16 source")
            if encoded_nvfp4 is None:
                if self.encoded_nvfp4 is not None:
                    encoded_nvfp4 = self.encoded_nvfp4
                else:
                    raise ValueError("functional pre-quantized NVFP4 projection requires encoded_nvfp4")
            if not isinstance(encoded_nvfp4, NVFP4Encoded):
                raise ValueError("encoded_nvfp4 must be an NVFP4Encoded tuple")
            rows, columns, out_features = self.nvfp4_shape
            values, scale_storage, alpha = encoded_nvfp4
            expected_scale_bytes = (
                self.encoded_nvfp4_layout[1][0][0] if self.encoded_nvfp4_layout is not None
                else self.encoded_nvfp4.scale_storage.shape[0]
            )
            device = self.parts[0].device
            if (values.shape != (rows, columns // 2) or values.dtype != torch.uint8
                    or not values.is_contiguous() or values.device != device
                    or scale_storage.shape != (expected_scale_bytes,) or scale_storage.dtype != torch.uint8
                    or not scale_storage.is_contiguous() or scale_storage.device != device
                    or alpha.shape != (1,) or alpha.dtype != torch.float32
                    or not alpha.is_contiguous() or alpha.device != device):
                raise ValueError("pre-quantized NVFP4 operands differ from the prepared geometry, dtype, or device")
            output, workspace = self.output, self.workspace
            if output is None:
                if self.workspace_nbytes is None:
                    raise RuntimeError("functional projection requires preparation before execution")
                shape, stride, dtype = self.output_layout
                output = torch.empty_strided(shape, stride, dtype=dtype, device=device)
                workspace_f32 = torch.empty(self.workspace_nbytes // 4, dtype=torch.float32, device=device)
            else:
                workspace_f32 = workspace.view(torch.float32)
            lhs_q_3d = values.view(rows, columns // 2, 1)
            lhs_sf_mma = as_grouped_scale_view(scale_storage.view(1, -1), rows, columns)
            rhs_q_3d = self.parts[0].view(out_features, columns // 2, 1)
            rhs_sf_mma = self.parts[1]
            out_3d = output.view(rows, out_features, 1)
            blockscaled.mm(
                (lhs_q_3d, lhs_sf_mma),
                (rhs_q_3d, rhs_sf_mma),
                out=out_3d,
                alpha=None if getattr(self, "_nvfp4_unit_alpha", False) else alpha,
                workspace=workspace_f32,
                plan=self.plan,
            )
            if self.bias is not None:
                output.add_(self.bias)
            return output
        if encoded_nvfp4 is not None:
            raise ValueError("encoded_nvfp4 requires a prepared NVFP4 activation projection")
        output, workspace = self.output, self.workspace
        if output is None:
            if self.workspace_nbytes is None:
                raise RuntimeError("functional projection requires preparation before execution")
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        if self.encoded is not None or self.encoded_layout is not None:
            from b12x import gemm
            from b12x.quantization import mxfp8

            if encoded_bases is None:
                if self.encoded is not None:
                    encoded_bases = self.encoded_bases
                elif self.quantizer_plan is not None:
                    encoded_bases = tuple(torch.zeros(shape, dtype=dtype, device=source.device)
                                          for shape, dtype in self.encoded_layout)
                else:
                    raise ValueError("functional preencoded projection requires encoded_bases")
            if self.quantizer_plan is not None:
                mxfp8.quantize_dense_rows(source, *encoded_bases, plan=self.quantizer_plan)
            gemm.mxfp8_mm_bases(encoded_bases[0], encoded_bases[2],
                self.parts[0], self.parts[1], output, workspace, plan=self.plan)
            return output
        if encoded_bases is not None:
            raise ValueError("encoded_bases requires a prepared MXFP8 activation projection")
        if self.sm103:
            values, scales, gain = self.parts
            torch.ops.flare.sm103_packed_out(source, values, scales, gain, output, workspace,
                                             self.plan.handle)
        else:
            blockscaled.mm(source, self.weight, out=output, plan=self.plan, workspace=workspace)
        if self.bias is not None:
            output.add_(self.bias)
        return output


_EXPANDED_BMM_WEIGHTS = {}


def _expanded_bmm_weight(weight):
    """BF16 copy of one packed E4M3 matrix stack with per-32 E8M0 scales along its last axis.

    E4M3 values times power-of-two scales are exact in BF16. Layers that slice the
    same weights share one copy.
    """
    values, scales = weight
    key = (values.data_ptr(), tuple(values.shape), tuple(values.stride()))
    expanded = _EXPANDED_BMM_WEIGHTS.get(key)
    if expanded is None:
        exponents = scales.view(torch.uint8).to(torch.float32) - 127
        factors = torch.exp2(exponents).repeat_interleave(32, dim=-1)[..., :values.shape[-1]]
        expanded = (values.to(torch.float32) * factors).to(torch.bfloat16)
        _EXPANDED_BMM_WEIGHTS[key] = expanded
    return expanded


# Rows b12x's BF16-by-MXFP8 BMM covers in one launch.
_BMM_ROWS = 4096


class BatchedQuantizedProjection:
    """Prepared BF16-by-rowwise-MXFP8 BMM over caller-owned strided tensors.

    The RHS remains packed E4M3 values and per-32 E8M0 scales. The native b12x
    kernel has a fixed configuration and requires no scratch. The major axis
    describes the RHS layout and the axis compressed by its scales. On SM103,
    where b12x's kernel does not run, the RHS expands once to BF16 and cuBLAS
    multiplies it.
    """

    def __init__(self, source, weight, output, *, major, session, name):
        from b12x import gemm
        from b12x.gemm._bmm._tuning import BmmQuery

        if source.ndim != 3 or output.ndim != 3 or source.shape[:2] != output.shape[:2]:
            raise ValueError("batched projections require matching batch and row dimensions")
        self.weight, self.output, self.major = weight, output, major
        for tensor in weight:
            record_numeric_tensor(tensor)
        self.expanded = None
        if sm103_projection.is_sm103(source.device):
            if major not in ("n", "k"):
                raise ValueError("batched projections take an n-major or k-major RHS")
            expanded = _expanded_bmm_weight(weight)
            # n-major stacks are [in, out]; k-major stacks are [out, in].
            self.expanded = expanded if major == "n" else expanded.transpose(1, 2)
            if self.expanded.shape != (source.shape[0], source.shape[2], output.shape[2]):
                raise ValueError("batched projection weights must match the source and output widths")
            return
        # b12x's kernel covers at most _BMM_ROWS rows; longer prefill chunks run in row slices.
        rows = source.shape[1]
        self.slices = tuple((start, min(rows, start + _BMM_ROWS)) for start in range(0, rows, _BMM_ROWS))
        self.plans = []
        for start, end in self.slices:
            plan = gemm.plan_bmm(BmmQuery(batch=source.shape[0], max_rows=end - start,
                in_features=source.shape[2], out_features=output.shape[2], b_major=major, sf_axis=major))
            rows_in, rows_out = source[:, start:end], output[:, start:end]
            declare(session, (plan.request(name=name if len(self.slices) == 1 else f"{name}.rows{start}",
                prepare_call=lambda state, rows_in=rows_in, rows_out=rows_out: PreparedCall(
                    run=lambda: state.run(rows_in, weight, rows_out, b_major=major, sf_axis=major))),))
            self.plans.append(plan)

    def functional(self, *, session):
        """Allocate each batched result with the prepared output layout."""
        del session
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source, output=None):
        from b12x import gemm

        if output is not None:
            template = self.output
            shape, stride, dtype = (self.output_layout if template is None else
                (tuple(template.shape), template.stride(), template.dtype))
            if (tuple(output.shape) != shape or output.stride() != stride
                    or output.dtype != dtype or output.device != source.device):
                raise ValueError("batched output must preserve the prepared shape, strides, dtype, and device")
        else:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.expanded is not None:
            torch.ops.flare.sm103_bmm_out(source, self.expanded, output)
            return output
        for (start, end), plan in zip(self.slices, self.plans, strict=True):
            gemm.bmm(source[:, start:end], self.weight, output[:, start:end], plan=plan,
                a_dtype="bfloat16", b_dtype="float8_e4m3fn", sf_dtype="float8_e8m0fnu",
                c_dtype="bfloat16", sf_vec_size=32, b_major=self.major, sf_axis=self.major)
        return output


# cuBLAS writes strided-batched results straight into the caller's per-head views; traced copies would
# instead stage a contiguous result (300 us per 4096-row GLM absorption on GB300).
@torch.library.custom_op("flare::sm103_bmm_out", mutates_args=("out",))
def _sm103_bmm_out(source: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    torch.bmm(source, weight, out=out)


@_sm103_bmm_out.register_fake
def _fake_sm103_bmm_out(source, weight, out):
    pass


@torch.library.custom_op("flare::parallel_mx_projections", mutates_args=("outputs", "workspaces"))
def _parallel_mx_projections(
    source: torch.Tensor, values: list[torch.Tensor], scales: list[torch.Tensor],
    outputs: list[torch.Tensor], workspaces: list[torch.Tensor],
    plans: list[int], auxiliary_stream: int, join: bool = True,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)

    def project(index):
        sm103_projection.packed_out_workspace(
            source, values[index], scales[index], None, None, outputs[index],
            workspaces[index], "none", None, plans[index], "any")

    with torch.cuda.stream(auxiliary):
        project(1)
    project(0)
    if join:
        main.wait_stream(auxiliary)


@_parallel_mx_projections.register_fake
def _fake_parallel_mx_projections(source, values, scales, outputs, workspaces, plans, auxiliary_stream, join=True):
    pass


class ParallelProjections:
    """Two prepared MX projections with explicit storage and a captured join."""

    @staticmethod
    def supports(*projections) -> bool:
        from b12x.gemm.blockscaled._a16 import _weight_parts

        for projection in projections:
            if not isinstance(projection, QuantizedProjection) or projection.bias is not None:
                return False
            values, _, gain, fp4 = _weight_parts(projection.weight)
            if values.dtype not in (torch.float8_e4m3fn, torch.uint8) or gain is not None or fp4:
                return False
        return bool(projections)

    def __init__(self, main: QuantizedProjection, auxiliary: QuantizedProjection, *, session,
                 workspace: ScratchArena):
        from b12x.gemm.blockscaled._a16 import _weight_parts

        self.projections = (main, auxiliary)
        self.arena = workspace
        self.values, self.scales, self.outputs, self.plans = [], [], [], []
        for projection in self.projections:
            values, scales, gain, fp4 = _weight_parts(projection.weight)
            if (values.dtype not in (torch.float8_e4m3fn, torch.uint8) or gain is not None or fp4
                    or projection.bias is not None):
                raise ValueError("parallel projections require unbiased MXFP8 or MXFP4 weights")
            self.values.append(values)
            self.scales.append(scales.view(torch.uint8))
            self.outputs.append(projection.output)
            self.plans.append(projection.plan.handle)
        workspace.register_parallel(*(projection.plan for projection in self.projections))
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        register_finalizer(session, self.refresh, workspace=workspace)

    def refresh(self):
        if self.outputs is None:
            self._finalize_functional()
            return
        self.workspaces = list(self.arena.views(*(
            ((projection.plan.memory_requirements().scratch_nbytes,), torch.uint8)
            for projection in self.projections)))

    def __call__(self, source):
        outputs, workspaces = self.outputs, self.workspaces
        if outputs is None:
            outputs = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                       for shape, stride, dtype in self.output_layouts]
            workspaces = [torch.empty(size, dtype=torch.uint8, device=source.device)
                          for size in self.workspace_sizes]
        _parallel_mx_projections(source, self.values, self.scales, outputs,
                                workspaces, self.plans, self.stream_handle)
        if self.outputs is None:
            return tuple(outputs)

    def allocate_runtime(self, source):
        """Allocate disjoint output and workspace tensors for fused projection overlap."""
        outputs, workspaces = self.outputs, self.workspaces
        if outputs is None:
            outputs = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                       for shape, stride, dtype in self.output_layouts]
            workspaces = [torch.empty(size, dtype=torch.uint8, device=source.device)
                          for size in self.workspace_sizes]
        return list(outputs), list(workspaces)

    def functional(self, *, session):
        """Allocate disjoint branch buffers while preserving the prepared fork and join."""
        if self.outputs is not None:
            self.output_layouts = tuple((tuple(output.shape), output.stride(), output.dtype)
                                        for output in self.outputs)
            self.outputs = self.workspaces = None
            for projection in self.projections:
                projection.functional(session=session)
            register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.workspace_sizes = tuple(projection.plan.memory_requirements().scratch_nbytes
                                     for projection in self.projections)
        self.plans = [projection.plan.handle for projection in self.projections]
        self.workspaces = None
        self.arena = None
