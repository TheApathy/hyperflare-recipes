# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen GDN projections, convolution, recurrence, and output gating."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from functools import cached_property
import itertools
import weakref

import torch
from b12x.gemm.blockscaled import Weight
from b12x.preparation import PreparationSession
from b12x.sequence import gdn_decode, gdn_prefill, short_conv
from b12x.sequence.gdn_decode._kernels import _gdn_decode_op as gdn_decode_out
from b12x.sequence.gdn_prefill._ops import gdn_prefill_out
from b12x.sequence.short_conv.api import _pipeline as short_conv_out

from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight
from hyperflare_recipes.components.recurrent import (
    DeltaMetadata,
    DeltaState,
    prepare_sequence_binding,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.gdn_prefill_sm103 import PreparedGdnPrefill, PrefillBuffers

from .gdn_recovery import GDNRecords, PreparedRecoveredRecurrence


_FUSED_GDN_CONTEXTS = weakref.WeakValueDictionary()
_FUSED_GDN_HANDLES = itertools.count()


@torch.library.custom_op(
    "flare::fused_conv_gdn_norm_nvfp4",
    mutates_args=("conv_state", "recurrent_state", "out_val", "out_scale"),
)
def _fused_conv_gdn_norm_nvfp4(
    projected: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    z: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    gate_scale: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    conv_slots: torch.Tensor,
    fresh: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    out_val: torch.Tensor,
    out_scale: torch.Tensor,
    act_global_scale: torch.Tensor,
    handle: int,
) -> None:
    _FUSED_GDN_CONTEXTS[handle].run(
        projected,
        conv_weight,
        conv_state,
        a,
        b,
        z,
        a_log,
        dt_bias,
        norm_weight,
        gate_scale,
        recurrent_state,
        query_start_loc,
        conv_slots,
        fresh,
        initial_state_indices,
        final_state_indices,
        num_seqs,
        num_tokens,
        out_val,
        out_scale,
        act_global_scale,
    )


@_fused_conv_gdn_norm_nvfp4.register_fake
def _fake_fused_conv_gdn_norm_nvfp4(
    projected,
    conv_weight,
    conv_state,
    a,
    b,
    z,
    a_log,
    dt_bias,
    norm_weight,
    gate_scale,
    recurrent_state,
    query_start_loc,
    conv_slots,
    fresh,
    initial_state_indices,
    final_state_indices,
    num_seqs,
    num_tokens,
    out_val,
    out_scale,
    act_global_scale,
    handle,
):
    pass


class _FusedConvGdnNormRunner:
    """Invoke precompiled CuTeDSL fused conv1d + GDN + gated RMSNorm-NVFP4."""

    def __init__(
        self,
        *,
        prepared: object,
        key_heads: int,
        value_heads: int,
        scale: float,
        qk_eps: float,
        norm_eps: float,
        silu_gate: bool,
        null_state_index: int | None,
    ) -> None:
        self.prepared = prepared
        self.key_heads = int(key_heads)
        self.value_heads = int(value_heads)
        self.scale = float(scale)
        self.qk_eps = float(qk_eps)
        self.norm_eps = float(norm_eps)
        self.silu_gate = bool(silu_gate)
        self.null_state_index = null_state_index
        self.handle = next(_FUSED_GDN_HANDLES)
        _FUSED_GDN_CONTEXTS[self.handle] = self

    def run(
        self,
        projected,
        conv_weight,
        conv_state,
        a,
        b,
        z,
        a_log,
        dt_bias,
        norm_weight,
        gate_scale,
        recurrent_state,
        query_start_loc,
        conv_slots,
        fresh,
        initial_state_indices,
        final_state_indices,
        num_seqs,
        num_tokens,
        out_val,
        out_scale,
        act_global_scale,
    ) -> None:
        from b12x.sequence.gdn_prefill._fused_conv_gdn_cute import launch_fused_conv_gdn_norm_nvfp4

        launch_fused_conv_gdn_norm_nvfp4(
            projected=projected,
            conv_weight=conv_weight,
            conv_state=conv_state,
            a=a,
            b=b,
            z=z,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            gate_scale=gate_scale,
            recurrent_state=recurrent_state,
            query_start_loc=query_start_loc,
            conv_slots=conv_slots,
            fresh=fresh,
            initial_state_indices=initial_state_indices,
            final_state_indices=final_state_indices,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            out_val=out_val,
            out_scale=out_scale,
            act_global_scale=act_global_scale,
            key_heads=self.key_heads,
            value_heads=self.value_heads,
            scale=self.scale,
            qk_eps=self.qk_eps,
            norm_eps=self.norm_eps,
            silu_gate=self.silu_gate,
            null_state_index=self.null_state_index,
            qk_l2norm=True,
            round_before_silu=True,
            prepared=self.prepared,
        )


@dataclass(frozen=True)
class GDNState(DeltaState):
    """Persistent chronological convolution history and transposed FP32 recurrence.

    Recurrence slots have shape ``[slot, local_value_heads, 128, 128]``.
    The canonical Transformers cache transposes the final two dimensions.
    Slot zero is reserved as the recurrence null index. Fresh decode slots must
    be zeroed by cache maintenance before replay; prefill selects null initial
    state through metadata. Convolution fresh flags discard prior history.
    """

    @classmethod
    def allocate(
        cls, slots: int, device: torch.device, *, speculative_tokens: int = 0,
        world_size: int = 1,
    ) -> GDNState:
        return super().allocate(slots, device, heads=48 // world_size, channels=10240 // world_size,
                                speculative_tokens=speculative_tokens)


@dataclass(frozen=True)
class GDNScratch:
    """Caller-owned graph operands reusable across serialized decoder layers."""

    projected_qkv: torch.Tensor
    convolved_qkv: torch.Tensor
    z: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    recurrence: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor
    projected_qkvz: torch.Tensor
    projected_ba: torch.Tensor
    # Contiguous heads and gates for SM103's chunked prefill (see gdn_prefill_sm103.PrefillBuffers).
    prefill_query: torch.Tensor
    prefill_key: torch.Tensor
    prefill_value: torch.Tensor
    prefill_decay: torch.Tensor
    prefill_beta: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, world_size=1, hidden_size=2560, buffers=None,
                 output=None, pack_ba=False) -> GDNScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("GDN token capacity must be positive")
        def zeros(width):
            return (torch.zeros((tokens, width), device=device, dtype=torch.bfloat16) if buffers is None
                    else buffers.zeros((tokens, width), torch.bfloat16))
        if pack_ba:
            packed = zeros(16480 // world_size)
            qkvz, ba = packed.split((16384 // world_size, 96 // world_size), dim=-1)
        else:
            qkvz = zeros(16384 // world_size)
            ba = zeros(96 // world_size)
        convolved, recurrence, gated = (
            zeros(width)
            for width in (10240 // world_size, 6144 // world_size, 6144 // world_size))
        output = zeros(hidden_size) if output is None else output
        prefill = PrefillBuffers.allocate(tokens if sm103.is_sm103(device) else 0, device,
                                         key_heads=16 // world_size, value_heads=48 // world_size,
                                         buffers=buffers)
        return cls(qkvz[:, :10240 // world_size], convolved, qkvz[:, 10240 // world_size:], ba[:, 48 // world_size:], ba[:, :48 // world_size],
                   recurrence, gated, output, qkvz, ba, prefill.query, prefill.key, prefill.value, prefill.decay,
                   prefill.beta)

    @cached_property
    def unfused_qkv_z(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Disjoint contiguous QKV and Z buffers shared by serialized unfused layers.

        When ``projected_qkvz`` is contiguous (the unpacked B/A layout), its
        storage is partitioned into contiguous ``projected_qkv`` and ``z``
        views with zero extra device memory. Otherwise one contiguous pair is
        allocated once on this scratch instance and reused across layers.
        """
        tokens = self.projected_qkvz.shape[0]
        qkv_width, z_width = self.projected_qkv.shape[1], self.z.shape[1]
        if self.projected_qkvz.is_contiguous():
            flat = self.projected_qkvz.view(-1)
            qkv_elems = tokens * qkv_width
            return (
                flat[:qkv_elems].view(tokens, qkv_width),
                flat[qkv_elems:qkv_elems + tokens * z_width].view(tokens, z_width),
            )
        return (
            torch.zeros_like(self.projected_qkv, memory_format=torch.contiguous_format),
            torch.zeros_like(self.z, memory_format=torch.contiguous_format),
        )

    @cached_property
    def mxfp8_output(self):
        return self.allocate_mxfp8_output()

    @cached_property
    def gated_fp8(self) -> torch.Tensor:
        """Contiguous Tensor-FP8 buffer for fused gated-norm outputs shared across serialized layers."""
        return torch.zeros_like(self.gated, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format)

    def allocate_mxfp8_output(self, *, buffers=None):
        from b12x.quantization import mxfp8

        rows, columns = self.gated.shape
        shapes = mxfp8.dense_rows_storage_shapes(rows, columns)
        bases = tuple(torch.zeros(shape, dtype=dtype, device=self.gated.device) if buffers is None
                      else buffers.zeros(shape, dtype)
                      for shape, dtype in zip(shapes, (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True))
        bases[1].fill_(127)
        bases[2].fill_(127)
        return mxfp8.dense_rows_from_bases(*bases)

    def rows(self, tokens: int) -> GDNScratch:
        if type(tokens) is not int or not 0 < tokens <= self.projected_qkv.shape[0]:
            raise ValueError("GDN rows exceed scratch capacity")
        return GDNScratch(
            *(getattr(self, field.name)[:tokens] for field in fields(self))
        )


def _validate_geometry(module: torch.nn.Module, world_size=1) -> None:
    required = {
        "num_k_heads": 16 // world_size,
        "num_v_heads": 48 // world_size,
        "head_k_dim": 128,
        "head_v_dim": 128,
        "conv_dim": 10240 // world_size,
        "conv_kernel_size": 4,
    }
    if any(getattr(module, name, None) != value for name, value in required.items()):
        raise ValueError("GDN geometry requires 16 key heads, 48 value heads, and 128-element head dimensions before sharding")
    if module.activation != "silu" or module.norm.activation not in ("silu", "sigmoid"):
        raise ValueError(
            "Qwen GDN requires SiLU convolution and SiLU/sigmoid output gating"
        )
    if module.conv1d.bias is not None:
        raise ValueError("Qwen GDN convolution must not have bias")


class PreparedGDN:
    """One fixed-capacity decode or prefill pipeline over a canonical GDN module.

    The module supplies geometry and exact unquantized parameters. The projection
    mapping supplies calibrated QKV/Z and output weights with packed or BF16 B/A
    projections. Preparation
    requires zero live counts and must finish before graph capture. Bound calls
    retain caller scratch; ``functional`` keeps selected plans, weights, metadata,
    and persistent state while tracing allocations for sequence intermediates.

    ``workspace`` and ``projection_workspace`` may be shared by serialized
    layers and graph buckets. Their storage must cover every selected plan and
    remain live until all referencing graphs drain. Concurrent graph execution
    over either shared workspace is invalid.

    Prefill preserves the gated norm's BF16 rounding and optional MXFP8 output
    encoding. Captured execution requires no Python callback.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        projections: Mapping[str, Weight],
        source: torch.Tensor,
        scratch: GDNScratch,
        state: GDNState,
        metadata: DeltaMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        checkpoint_export: bool = False,
        workspace: torch.Tensor | None = None,
        projection_workspace: torch.Tensor | None = None,
        projection_staging: torch.Tensor | None = None,
        records: GDNRecords | None = None,
        in_place: bool = False,
        partitions=None,
        prepare_projections: bool = True,
        gdn_buffers=None,
        preencoded_nvfp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.world_size = 48 // module.num_v_heads
        self.key_heads, self.value_heads = module.num_k_heads, module.num_v_heads
        world_size = self.world_size
        _validate_geometry(module, world_size)
        if mode not in ("decode", "prefill"):
            raise ValueError("GDN graph mode must be decode or prefill")
        self.module, self.scratch, self.state, self.metadata = (
            module,
            scratch,
            state,
            metadata,
        )
        self.mode = mode
        self._binding_workspace = workspace
        self.tokens, self.device = source.shape[0], source.device
        if (
            source.ndim != 2
            or source.shape[1] != module.hidden_size
            or source.dtype != torch.bfloat16
        ):
            raise ValueError("GDN source must be BF16 with the module's hidden width")
        if self.device.type != "cuda":
            raise ValueError("prepared GDN requires CUDA")
        widths = tuple(width if index == 7 else width // world_size for index, width in
                       enumerate((10240, 10240, 6144, 48, 48, 6144, 6144, module.hidden_size, 16384, 96)))
        qkvz_stride, ba_stride = scratch.projected_qkvz.stride(0), scratch.projected_ba.stride(0)
        if qkvz_stride < 16384 // world_size or ba_stride < 96 // world_size:
            raise ValueError("GDN projection row strides must cover their complete outputs")
        strides = (qkvz_stride, 10240 // world_size, qkvz_stride, ba_stride, ba_stride,
                   6144 // world_size, 6144 // world_size, module.hidden_size, qkvz_stride, ba_stride)
        # Projection operands; the chunked-prefill buffers are validated where they are used.
        projected = [field for field in fields(scratch) if not field.name.startswith("prefill_")]
        for field, width, stride in zip(projected, widths, strides, strict=True):
            tensor = getattr(scratch, field.name)
            if (
                tensor.device != self.device
                or tensor.dtype != torch.bfloat16
                or tuple(tensor.shape) != (self.tokens, width)
                or tensor.stride() != (stride, 1)
            ):
                raise ValueError(
                    f"GDN scratch {field.name} has incompatible shape, dtype, or layout"
                )
        for tensor in (
            module.conv1d.weight,
            module.A_log,
            module.dt_bias,
            module.norm.weight,
        ):
            if tensor.device != self.device:
                raise ValueError(
                    "canonical GDN parameters and graph buffers must share a device"
                )
        if state.convolution.ndim != 3 or state.convolution.shape[1] != module.conv_dim:
            raise ValueError(
                f"GDN convolution history must have shape [slots, {module.conv_dim}, 3 + drafts]"
            )
        self.speculative_tokens = state.convolution.shape[2] - 3
        if not 0 <= self.speculative_tokens <= 15:
            raise ValueError(
                "GDN history supports zero through fifteen speculative tokens"
            )
        if state.recurrent.ndim != 4 or tuple(state.recurrent.shape[1:]) != (
            self.value_heads,
            128,
            128,
        ):
            raise ValueError(f"GDN recurrence must have shape [slots, {self.value_heads}, 128, 128]")
        self.sequences = metadata.query_start_loc.numel() - 1
        if (
            self.sequences <= 0
            or metadata.state_indices.ndim != 2
            or metadata.state_indices.shape[0] != self.sequences
        ):
            raise ValueError("GDN metadata capacities disagree")
        columns = metadata.state_indices.shape[1]
        if mode == "decode" and (
            self.tokens > self.sequences * columns
            or columns > self.speculative_tokens + 1
        ):
            raise ValueError(
                "decode token/verification capacity exceeds its convolution history"
            )
        if metadata.num_tokens.item() or metadata.num_seqs.item():
            raise ValueError(
                "GDN preparation requires zero live token and sequence counts"
            )
        self.fused_qkvzba = "in_proj_qkvzba" in projections
        self.fused_qkvz = "in_proj_qkvz" in projections
        expected = ({"in_proj_qkvzba"} if self.fused_qkvzba else
                    {"in_proj_qkvz", "in_proj_ba"} if self.fused_qkvz else
                    {"in_proj_qkv", "in_proj_z", "in_proj_ba"})
        expected.add("out_proj")
        if set(projections) != expected:
            raise ValueError("GDN requires QKV/Z, packed B/A, and output projection weights")
        self.z_scale = 1.0
        self._z_scale_tensor = None
        if self.fused_qkvz:
            qkvz_weight = projections["in_proj_qkvz"]
            if isinstance(qkvz_weight, TensorFP8Weight) and qkvz_weight.partition_scale_ratios is not None:
                ratios = qkvz_weight.partition_scale_ratios
                if len(ratios) != 2 or ratios[0] != 1.0:
                    raise ValueError("fused GDN in_proj_qkvz epilogue scale ratios must be (1.0, z_scale)")
                self.z_scale = float(ratios[1])
                if self.z_scale != 1.0:
                    self._z_scale_tensor = persistent_copy(
                        torch.tensor([self.z_scale], dtype=torch.float32, device=self.device)
                    )
                    record_numeric_tensor(self._z_scale_tensor)
        if (
            not self.fused_qkvzba
            and not self.fused_qkvz
            and partitions is None
            and (
                scratch.projected_qkv.stride() != (scratch.projected_qkv.shape[1], 1)
                or scratch.z.stride() != (scratch.z.shape[1], 1)
            )
        ):
            projected_qkv, z = scratch.unfused_qkv_z
            scratch = replace(scratch, projected_qkv=projected_qkv, z=z)
            self.scratch = scratch

        from b12x.gemm.blockscaled._linear import MXFP8LinearWeight, NVFP4LinearWeight
        from .rms_norm import NVFP4Encoded, nvfp4_scale_storage_size

        deterministic = bool(getattr(session, "deterministic_output", False))
        self._deterministic = deterministic
        self._checkpoint_export = bool(checkpoint_export)
        self.output_encoding = None
        self.output_encoding_nvfp4 = None
        self._nvfp4_act_global_scale = None
        if (prepare_projections and mode == "prefill" and partitions is None
                and not deterministic and not sm103.is_sm103(self.device)):
            out_w = projections["out_proj"]
            if (isinstance(out_w, NVFP4LinearWeight)
                    and out_w.activation_global_scale is not None
                    and self.tokens >= 2048 and self.tokens % 128 == 0
                    and self.device.type == "cuda"
                    and torch.cuda.get_device_capability(self.device) in ((12, 0), (12, 1))
                    and out_w.in_features == out_w.padded_in_features
                    and out_w.in_features % 128 == 0 and out_w.out_features % 16 == 0):
                cols = self.value_heads * 128
                scale_bytes = nvfp4_scale_storage_size(self.tokens, cols)
                # Share scratch.gated (unused when output_norm writes NVFP4 directly) across all 36 layers.
                raw_u8 = scratch.gated.view(torch.uint8).reshape(-1)
                val_bytes = self.tokens * (cols // 2)
                sc_start = ((val_bytes + 255) // 256) * 256
                val_buf = raw_u8[:val_bytes].view(self.tokens, cols // 2)
                sc_buf = raw_u8[sc_start : sc_start + scale_bytes]
                alpha_val = persistent_copy(
                    (1.0 / (out_w.activation_global_scale * out_w.global_scale)).reshape(1).contiguous()
                )
                record_numeric_tensor(alpha_val)
                self.output_encoding_nvfp4 = NVFP4Encoded(val_buf, sc_buf, alpha_val)
                self._nvfp4_act_global_scale = out_w.activation_global_scale
            elif isinstance(out_w, MXFP8LinearWeight):
                self.output_encoding = (scratch.mxfp8_output if gdn_buffers is None
                                       else scratch.allocate_mxfp8_output(buffers=gdn_buffers))

        self._input_nvfp4_alphas: dict[str, torch.Tensor] = {}

        def _maybe_input_nvfp4(key: str, weight):
            if preencoded_nvfp4 is None or key not in ("in_proj_qkvzba", "in_proj_qkvz", "in_proj_qkv", "in_proj_z"):
                return None
            from .linear import _NVFP4_PREFILL_ACT_GLOBAL_SCALE

            if (
                isinstance(weight, NVFP4LinearWeight)
                and weight.activation_global_scale is not None
                and abs(float(weight.activation_global_scale.item()) - _NVFP4_PREFILL_ACT_GLOBAL_SCALE) < 1e-6
                and weight.in_features == weight.padded_in_features == source.shape[1]
                and weight.in_features % 128 == 0
                and weight.out_features % 16 == 0
                and self.tokens >= 1024
                and self.tokens % 128 == 0
            ):
                val_buf, sc_buf = preencoded_nvfp4
                alpha_val = persistent_copy(
                    (1.0 / (weight.activation_global_scale * weight.global_scale)).reshape(1).contiguous()
                )
                record_numeric_tensor(alpha_val)
                self._input_nvfp4_alphas[key] = alpha_val
                return NVFP4Encoded(val_buf, sc_buf, alpha_val)
            return None

        def projection(key, inputs, output):
            weight = projections[key]
            options = dict(session=session, name=f"{name}.{key}")
            if isinstance(weight, TensorFP8Weight):
                return TensorFP8Projection(inputs, weight, output, staging=projection_staging, **options)
            if isinstance(weight, torch.Tensor):
                return UnquantizedProjection(inputs, weight, output, **options)
            enc_nvfp4 = self.output_encoding_nvfp4 if key == "out_proj" else _maybe_input_nvfp4(key, weight)
            return QuantizedProjection(inputs, weight, output, activation_mode="auto",
                                       allow_bf16_atomic_reduction=False if (key == "in_proj_qkvzba" and isinstance(weight, MXFP8LinearWeight)) else None,
                                       workspace=projection_workspace,
                                       encoded=self.output_encoding if key == "out_proj" else None,
                                       encoded_nvfp4=enc_nvfp4,
                                       **options)

        if prepare_projections:
            if self.fused_qkvzba:
                width = 16480 // world_size
                if (qkvz_stride != width or ba_stride != width
                        or scratch.projected_ba.data_ptr() != scratch.projected_qkvz.data_ptr() + 2 * 16384 // world_size):
                    raise ValueError("combined GDN projection requires adjacent QKV/Z and B/A column views")
                packed = scratch.projected_qkvz.as_strided((self.tokens, width), (width, 1))
                inputs = (("in_proj_qkvzba", packed),)
            else:
                inputs = (("in_proj_qkvz", scratch.projected_qkvz),) if self.fused_qkvz else (
                    ("in_proj_qkv", scratch.projected_qkv), ("in_proj_z", scratch.z))
                inputs = (*inputs, ("in_proj_ba", scratch.projected_ba))
            self.projections = {key: projection(key, source, output) for key, output in inputs}
            self.projections["out_proj"] = projection("out_proj", scratch.gated, scratch.output)
            self.parallel_projections = None
            if (self.fused_qkvz and mode == "decode" and self.tokens <= 16
                    and isinstance(projection_workspace, ScratchArena) and projection_workspace.overlap
                    and all(isinstance(self.projections[key], QuantizedProjection)
                            for key in ("in_proj_qkvz", "in_proj_ba"))):
                from hyperflare_recipes.components.linear import ParallelProjections

                if ParallelProjections.supports(
                    self.projections["in_proj_qkvz"], self.projections["in_proj_ba"]
                ):
                    self.parallel_projections = ParallelProjections(
                        self.projections["in_proj_qkvz"], self.projections["in_proj_ba"],
                        session=session, workspace=projection_workspace)
        self.partitions = partitions
        if partitions is not None:
            self.sequences_by_role = tuple(
                PreparedGDN(module, projections, part.scratch.output, part.scratch, state, part.metadata,
                    mode=part.mode, session=session, name=f"{name}.{part.mode}", workspace=workspace,
                    projection_workspace=projection_workspace, records=records if part.mode == "decode" else None,
                    in_place=in_place if part.mode == "decode" else False, prepare_projections=False)
                for part in partitions.parts)
            return
        self.conv_weight = module.conv1d.weight.squeeze(1)
        conv_args = {
            "x": scratch.projected_qkv,
            "conv_weight": self.conv_weight,
            "query_start_loc": metadata.query_start_loc,
            "state_slot_ids": metadata.convolution_slots,
            "state_is_fresh": metadata.fresh,
            "num_accepted_tokens": metadata.accepted_tokens,
            "num_seqs": metadata.num_seqs,
            "num_tokens": metadata.num_tokens,
            "conv_state": state.convolution,
            "out": scratch.convolved_qkv,
        }
        conv_caps = short_conv.Caps(
            device=self.device,
            mode=mode,
            channels=module.conv_dim,
            kernel_size=4,
            max_tokens=self.tokens,
            max_seqs=self.sequences,
            max_state_slots=state.convolution.shape[0],
            max_speculative_tokens=self.speculative_tokens,
        )
        self.conv_plan = short_conv.plan(
            conv_caps,
            invocation=short_conv.invocation_from_tensors(**conv_args),
        )
        fused_convolution = (
            mode == "decode"
            and records is not None
            and metadata.state_indices.shape[1] > 1
            and not deterministic
        )
        self.conv_binding = None
        if fused_convolution:
            self.conv_plan = None
        else:
            self.conv_binding = prepare_sequence_binding(
                self.conv_plan,
                conv_args,
                session=session,
                name=f"{name}.short_conv",
                public_bind=short_conv.bind,
                bind_plan=True,
                workspace=workspace,
                mode=mode,
                set_binding=lambda binding: setattr(self, "conv_binding", binding),
            )
        common = {
            "A_log": module.A_log,
            "dt_bias": module.dt_bias,
            "recurrent_state": state.recurrent,
            "num_seqs": metadata.num_seqs,
            "num_tokens": metadata.num_tokens,
            "output": (scratch.gated if mode == "decode" else scratch.recurrence).view(
                self.tokens, self.value_heads, 128),
            "a": scratch.a,
            "b": scratch.b,
        }
        self.recovered = None
        self.chunked = None
        self.fused_recovery_norm = False
        self.fp8_output_scale = None
        self.gated_fp8 = None
        tensor_fp8_out = (
            prepare_projections
            and partitions is None
            and isinstance(projections["out_proj"], TensorFP8Weight)
        )
        if mode == "decode" and (records is not None or in_place):
            # Speculative verification records corrections and the round commits the accepted ones;
            # single-token rounds advance the committed state in place.
            # Fuse gated RMSNorm directly into verification when no MXFP8 output encoding is attached.
            self.fused_recovery_norm = self.output_encoding is None
            if self.fused_recovery_norm and tensor_fp8_out:
                self.fp8_output_scale = projections["out_proj"].input_scale
                self.gated_fp8 = scratch.gated_fp8
            norm_kwargs = (
                dict(
                    z=scratch.z,
                    norm_weight=module.norm.weight,
                    norm_eps=module.norm.variance_epsilon,
                    norm_activation=module.norm.activation,
                    round_normalized=True,
                    z_scale=self._z_scale_tensor,
                    fp8_input_scale=self.fp8_output_scale,
                )
                if self.fused_recovery_norm
                else {}
            )
            recovery_output = (
                (self.gated_fp8 if self.gated_fp8 is not None else scratch.gated)
                if self.fused_recovery_norm
                else scratch.recurrence
            )
            self.recovered = PreparedRecoveredRecurrence(
                mixed_qkv=scratch.convolved_qkv, a=scratch.a, b=scratch.b, A_log=module.A_log,
                dt_bias=module.dt_bias, state=state.recurrent, metadata=metadata,
                output=recovery_output,
                records=records, key_heads=self.key_heads, value_heads=self.value_heads,
                convolution=conv_args if fused_convolution else None, buffers=gdn_buffers,
                deterministic=deterministic, **norm_kwargs)
        elif mode == "decode":
            caps = gdn_decode.Caps(
                device=self.device,
                max_tokens=self.tokens,
                max_seqs=self.sequences,
                max_state_slots=state.recurrent.shape[0],
                key_heads=self.key_heads,
                value_heads=self.value_heads,
                state_index_columns=columns,
                state_dtype=torch.float32,
                gate_activation=module.norm.activation,
                null_state_index=0,
            )
            args = dict(
                **common,
                mixed_qkv=scratch.convolved_qkv,
                z=scratch.z.view(self.tokens, self.value_heads, 128),
                norm_weight=module.norm.weight,
                query_start_loc=metadata.query_start_loc,
                num_accepted_tokens=metadata.accepted_tokens,
                state_indices=metadata.state_indices,
            )
            self.recurrent_plan = gdn_decode.plan(
                caps,
                invocation=gdn_decode.invocation_from_tensors(caps, **args),
            )
            operation = gdn_decode
        elif sm103.is_sm103(self.device) and not checkpoint_export:
            # FlashInfer's chunked delta rule replaces b12x's token-sequential prefill on SM103.
            self.chunked = PreparedGdnPrefill(
                mixed_qkv=scratch.convolved_qkv, a=scratch.a, b=scratch.b, A_log=module.A_log,
                dt_bias=module.dt_bias, state=state.recurrent, metadata=metadata,
                output=scratch.recurrence.view(self.tokens, self.value_heads, 128),
                key_heads=self.key_heads, value_heads=self.value_heads, session=session, name=f"{name}.prefill",
                buffers=PrefillBuffers(scratch.prefill_query, scratch.prefill_key, scratch.prefill_value,
                                       scratch.prefill_decay, scratch.prefill_beta))
        else:
            caps = gdn_prefill.Caps(
                device=self.device,
                max_tokens=self.tokens,
                max_seqs=self.sequences,
                max_state_slots=state.recurrent.shape[0],
                key_heads=self.key_heads,
                value_heads=self.value_heads,
                checkpoint_export=checkpoint_export,
                null_state_index=0,
                intermediate_dtype=torch.float32 if deterministic else torch.bfloat16,
                recurrence_policy=(
                    "sequential_k1"
                    if deterministic
                    else "auto"
                ),
            )
            q, k, v = scratch.convolved_qkv.split((2048 // world_size, 2048 // world_size, 6144 // world_size), dim=-1)
            args = dict(
                **common,
                q=q.view(self.tokens, self.key_heads, 128),
                k=k.view(self.tokens, self.key_heads, 128),
                v=v.view(self.tokens, self.value_heads, 128),
                cu_seqlens=metadata.query_start_loc,
                initial_state_indices=metadata.initial_state_indices,
                final_state_indices=metadata.final_state_indices,
                checkpoint_state_indices=metadata.checkpoint_state_indices,
                checkpoint_offsets=metadata.checkpoint_offsets,
            )
            self.recurrent_plan = gdn_prefill.plan(
                caps,
                invocation=gdn_prefill.invocation_from_tensors(**args),
            )
            operation = gdn_prefill
        def set_recurrent_binding(binding):
            self.recurrent_binding = binding
            self.workspace = binding.scratch

        if self.recovered is None and self.chunked is None:
            self.recurrent_binding = prepare_sequence_binding(
                self.recurrent_plan,
                args,
                session=session,
                name=f"{name}.{mode}",
                public_bind=operation.bind,
                workspace=workspace,
                mode=mode,
                set_binding=set_recurrent_binding,
                run_options={"eps": module.norm.variance_epsilon} if mode == "decode" else None,
            )
        if mode != "decode" or (self.recovered is not None and not self.fused_recovery_norm):
            # Qwen's gated norm, fused: it rounds normalized values to BF16 before weighting.
            if mode != "decode" and self.output_encoding is None and self.output_encoding_nvfp4 is None and tensor_fp8_out:
                self.fp8_output_scale = projections["out_proj"].input_scale
                self.gated_fp8 = scratch.gated_fp8
            self.output_norm = PreparedGatedRMSNorm(
                scratch.recurrence.view(self.tokens, self.value_heads, 128),
                scratch.z.view(self.tokens, self.value_heads, 128), module.norm.weight,
                None if (self.output_encoding is not None or self.output_encoding_nvfp4 is not None or self.gated_fp8 is not None)
                else scratch.gated.view(self.tokens, self.value_heads, 128),
                metadata.num_tokens,
                eps=module.norm.variance_epsilon, round_normalized=True, activation=module.norm.activation,
                encoded=self.output_encoding, z_scale=self._z_scale_tensor,
                fp8_output=self.gated_fp8, fp8_input_scale=self.fp8_output_scale,
                encoded_nvfp4=self.output_encoding_nvfp4,
                nvfp4_global_scale=self._nvfp4_act_global_scale)

    def functional(self, *, session, dynamic_metadata=False):
        """Keep selected kernels and persistent state while tracing intermediate allocations."""
        if getattr(self, "_functional_requested", False):
            return self
        self._functional_requested = True
        self._dynamic_metadata = dynamic_metadata
        self._has_partitions = self.partitions is not None
        self._functional_ready = False
        self.encoding_layout = ()
        self.nvfp4_encoding_layout = None
        self._fused_conv_gdn_runner = None
        if self.output_encoding is not None:
            from b12x.quantization import mxfp8

            self.encoding_layout = tuple((tuple(base.shape), base.dtype) for base in (
                self.output_encoding.values, self.output_encoding.scale_rows.view(torch.uint8),
                mxfp8.dense_scale_storage(self.output_encoding.scale_mma)))
        elif self.output_encoding_nvfp4 is not None:
            enc_vals, enc_scales, enc_alpha = self.output_encoding_nvfp4
            self.nvfp4_encoding_layout = (
                tuple(enc_vals.shape),
                tuple(enc_scales.shape),
                enc_alpha,
            )
            if (
                not getattr(self, "_deterministic", False)
                and not getattr(self, "_checkpoint_export", False)
                and self.mode == "prefill"
                and self.conv_plan is not None
                and self.recovered is None
                and self.chunked is None
                and self.partitions is None
                and self.value_heads == 3 * self.key_heads
                and self.module.norm.activation in ("silu", "sigmoid")
                and getattr(self.module.conv1d, "bias", None) is None
                and int(self.conv_weight.shape[1]) == 4
            ):
                from b12x.sequence.gdn_prefill._fused_conv_gdn_cute import compile_fused_conv_gdn_norm_nvfp4

                raw_fused = compile_fused_conv_gdn_norm_nvfp4(
                    device=self.device,
                    key_heads=self.key_heads,
                    value_heads=self.value_heads,
                    a_log_dtype=self.module.A_log.dtype,
                    dt_bias_dtype=self.module.dt_bias.dtype,
                    norm_weight=self.module.norm.weight,
                    state_indices_dtype=self.metadata.initial_state_indices.dtype,
                    silu_gate=self.module.norm.activation == "silu",
                    has_gate_scale=self._z_scale_tensor is not None,
                    null_state_index=0,
                    qk_l2norm=True,
                    round_before_silu=True,
                )
                self._fused_conv_gdn_runner = _FusedConvGdnNormRunner(
                    prepared=raw_fused,
                    key_heads=self.key_heads,
                    value_heads=self.value_heads,
                    scale=128 ** -0.5,
                    qk_eps=1e-6,
                    norm_eps=self.module.norm.variance_epsilon,
                    silu_gate=self.module.norm.activation == "silu",
                    null_state_index=0,
                )
        if hasattr(self, "projections"):
            for projection in self.projections.values():
                projection.functional(session=session)
            if self.parallel_projections is not None:
                self.parallel_projections.functional(session=session)
        if self.partitions is not None:
            if not dynamic_metadata:
                self.partitions = self.partitions.functional()
            for sequence in self.sequences_by_role:
                sequence.functional(session=session, dynamic_metadata=dynamic_metadata)
        elif self.recovered is not None:
            self.recovered.functional(dynamic_metadata=dynamic_metadata)
        elif self.chunked is not None:
            self.chunked.functional(session=session, dynamic_metadata=dynamic_metadata)
        if hasattr(self, "output_norm"):
            self.output_norm.functional(session=session, dynamic_live=dynamic_metadata)
        register_finalizer(session, self._finalize_functional, workspace=self._binding_workspace)
        return self

    def _finalize_functional(self):
        if getattr(self, "conv_binding", None) is not None:
            self.convolution_scratch = tuple((tuple(t.shape), tuple(t.stride()), t.dtype)
                                            for t in (self.conv_binding.gathered_state,
                                                      self.conv_binding.request_ids))
        if (self.partitions is None and self.recovered is None and self.chunked is None
                and self.mode == "prefill" and self.recurrent_binding is not None):
            scratch = self.recurrent_binding.scratch
            self.recurrence_scratch = (tuple(scratch.shape), tuple(scratch.stride()), scratch.dtype)
        self.conv_binding = None
        self.recurrent_binding = None
        self.scratch = None
        self.output_encoding = None
        self.output_encoding_nvfp4 = None
        self.gated_fp8 = None
        self.workspace = None
        self._binding_workspace = None
        if getattr(self, "_dynamic_metadata", False):
            self.metadata = None
            if self._has_partitions:
                self.partitions = None
        self._functional_ready = True

    def _functional_sequence(self, projected, z, a, b, *, records=None, metadata=None):
        runtime_metadata = metadata
        metadata = self.metadata if metadata is None else metadata
        if metadata is None:
            raise ValueError("functional GDN requires metadata at invocation")
        state, module = self.state, self.module
        if records is not None and self.recovered is None:
            raise ValueError("GDN correction records require a prepared verification recurrence")
        fused_runner = getattr(self, "_fused_conv_gdn_runner", None)
        if fused_runner is not None and records is None and self.nvfp4_encoding_layout is not None:
            from .rms_norm import NVFP4Encoded

            val_shape, sc_shape, alpha = self.nvfp4_encoding_layout
            out_val = torch.empty(val_shape, dtype=torch.uint8, device=projected.device)
            out_scale = torch.empty(sc_shape, dtype=torch.uint8, device=projected.device)
            _fused_conv_gdn_norm_nvfp4(
                projected,
                self.conv_weight,
                state.convolution,
                a,
                b,
                z,
                module.A_log,
                module.dt_bias,
                module.norm.weight,
                self._z_scale_tensor,
                state.recurrent,
                metadata.query_start_loc,
                metadata.convolution_slots,
                metadata.fresh,
                metadata.initial_state_indices,
                metadata.final_state_indices,
                metadata.num_seqs,
                metadata.num_tokens,
                out_val,
                out_scale,
                self._nvfp4_act_global_scale,
                fused_runner.handle,
            )
            return out_val, NVFP4Encoded(out_val, out_scale, alpha)
        convolved = torch.empty((self.tokens, module.conv_dim), dtype=torch.bfloat16, device=projected.device)
        if self.conv_plan is not None:
            gathered, request_ids = (torch.empty_strided(shape, stride, dtype=dtype, device=projected.device)
                                     for shape, stride, dtype in self.convolution_scratch)
            short_conv_out(projected, self.conv_weight, metadata.query_start_loc,
                metadata.convolution_slots, metadata.fresh, metadata.accepted_tokens, metadata.fresh,
                metadata.num_seqs, metadata.num_tokens, state.convolution, convolved,
                gathered, request_ids, None, self.conv_plan.handle)
        if self.recovered is not None:
            if getattr(self, "fused_recovery_norm", False) and not self.encoding_layout:
                gated = self.recovered(convolved, a, b, z=z, projected=projected, records=records,
                                       metadata=runtime_metadata)
                return gated.view(self.tokens, -1), None
            recurrence = self.recovered(convolved, a, b, projected=projected, records=records,
                                        metadata=runtime_metadata)
        elif self.chunked is not None:
            recurrence = self.chunked(convolved, a, b, metadata=runtime_metadata)
        elif self.mode == "decode":
            gated = torch.empty((self.tokens, self.value_heads, 128), dtype=torch.bfloat16, device=projected.device)
            z_scale = getattr(self, "_z_scale_tensor", None)
            z_in = (z.float() * z_scale).to(z.dtype) if z_scale is not None else z
            gdn_decode_out(convolved, a, b, z_in.view_as(gated), module.A_log, module.dt_bias,
                module.norm.weight, state.recurrent, metadata.query_start_loc, metadata.accepted_tokens,
                metadata.state_indices, metadata.num_seqs, metadata.num_tokens, gated,
                module.norm.variance_epsilon, 128 ** -.5, 0., self.recurrent_plan.handle)
            return gated.view(self.tokens, -1), None
        else:
            recurrence = torch.empty((self.tokens, self.value_heads, 128), dtype=torch.bfloat16,
                                     device=projected.device)
            q, k, v = convolved.split((self.key_heads * 128, self.key_heads * 128, self.value_heads * 128), dim=-1)
            shape, stride, dtype = self.recurrence_scratch
            workspace = torch.empty_strided(shape, stride, dtype=dtype, device=projected.device)
            gdn_prefill_out(workspace, q.view(self.tokens, self.key_heads, 128),
                k.view(self.tokens, self.key_heads, 128), v.view(self.tokens, self.value_heads, 128),
                a, b, module.A_log, module.dt_bias, state.recurrent, metadata.query_start_loc,
                metadata.initial_state_indices, metadata.final_state_indices,
                metadata.checkpoint_state_indices, metadata.checkpoint_offsets, metadata.num_seqs,
                metadata.num_tokens, recurrence, self.recurrent_plan.handle, 128 ** -.5, 1e-6, None, None)
        recurrence = recurrence.view(self.tokens, self.value_heads, 128)
        encoded = None
        encoded_nvfp4 = None
        if self.encoding_layout:
            encoded = tuple(torch.empty(shape, dtype=dtype, device=projected.device) if index == 0
                            else torch.full(shape, 127, dtype=dtype, device=projected.device)
                            for index, (shape, dtype) in enumerate(self.encoding_layout))
        elif getattr(self, "nvfp4_encoding_layout", None) is not None:
            from .rms_norm import NVFP4Encoded

            val_shape, sc_shape, alpha = self.nvfp4_encoding_layout
            encoded_nvfp4 = NVFP4Encoded(
                torch.empty(val_shape, dtype=torch.uint8, device=projected.device),
                torch.empty(sc_shape, dtype=torch.uint8, device=projected.device),
                alpha,
            )
        if encoded_nvfp4 is not None:
            gated = self.output_norm(recurrence, z.view_as(recurrence), encoded_bases=encoded,
                                     encoded_nvfp4=encoded_nvfp4, live=metadata.num_tokens)
        else:
            gated = self.output_norm(recurrence, z.view_as(recurrence), encoded_bases=encoded,
                                     live=metadata.num_tokens)
        return (recurrence if gated is None else gated).view(self.tokens, -1), (encoded_nvfp4 if encoded_nvfp4 is not None else encoded)

    def _functional(self, source, *, fp8_source=None, encoded_nvfp4=None, records=None, metadata=None, partitions=None):
        if not self._functional_ready:
            raise RuntimeError("functional GDN requires completed sequence binding finalization")
        from .rms_norm import NVFP4Encoded

        input_nvfp4_alphas = getattr(self, "_input_nvfp4_alphas", {})
        if self.fused_qkvzba:
            qkvzba_proj = self.projections["in_proj_qkvzba"]
            alpha_val = input_nvfp4_alphas.get("in_proj_qkvzba")
            if alpha_val is not None:
                if encoded_nvfp4 is None:
                    raise ValueError("GDN in_proj_qkvzba requires pre-quantized NVFP4 source")
                packed = qkvzba_proj(encoded_nvfp4=NVFP4Encoded(encoded_nvfp4[0], encoded_nvfp4[1], alpha_val))
            else:
                packed = qkvzba_proj(source)
            qkvz, ba = packed.split((16384 // self.world_size, 96 // self.world_size), dim=-1)
        elif self.parallel_projections is not None:
            qkvz, ba = self.parallel_projections(source)
        else:
            if self.fused_qkvz:
                qkvz_proj = self.projections["in_proj_qkvz"]
                alpha_val = input_nvfp4_alphas.get("in_proj_qkvz")
                if alpha_val is not None:
                    if encoded_nvfp4 is None:
                        raise ValueError("GDN in_proj_qkvz requires pre-quantized NVFP4 source")
                    qkvz = qkvz_proj(encoded_nvfp4=NVFP4Encoded(encoded_nvfp4[0], encoded_nvfp4[1], alpha_val))
                else:
                    qkvz_in = fp8_source if (fp8_source is not None and isinstance(qkvz_proj, TensorFP8Projection)) else source
                    qkvz = qkvz_proj(qkvz_in)
            else:
                qkvz = None
                qkv_proj, z_proj = self.projections["in_proj_qkv"], self.projections["in_proj_z"]
                a_qkv = input_nvfp4_alphas.get("in_proj_qkv")
                a_z = input_nvfp4_alphas.get("in_proj_z")
                projected = (
                    qkv_proj(encoded_nvfp4=NVFP4Encoded(encoded_nvfp4[0], encoded_nvfp4[1], a_qkv))
                    if a_qkv is not None
                    else qkv_proj(fp8_source if (fp8_source is not None and isinstance(qkv_proj, TensorFP8Projection)) else source)
                )
                z = (
                    z_proj(encoded_nvfp4=NVFP4Encoded(encoded_nvfp4[0], encoded_nvfp4[1], a_z))
                    if a_z is not None
                    else z_proj(fp8_source if (fp8_source is not None and isinstance(z_proj, TensorFP8Projection)) else source)
                )
            ba = self.projections["in_proj_ba"](source)
        if qkvz is not None:
            projected, z = qkvz.split((10240 // self.world_size, 6144 // self.world_size), dim=-1)
        b, a = ba.chunk(2, dim=-1)
        if not self._has_partitions:
            if metadata is None:
                gated, encoded = self._functional_sequence(projected, z, a, b, records=records)
            else:
                gated, encoded = self._functional_sequence(projected, z, a, b, records=records, metadata=metadata)
        else:
            partitions = self.partitions if partitions is None else partitions
            if partitions is None:
                raise ValueError("functional partitioned GDN requires runtime partitions")
            qkvz = torch.cat((projected, z), dim=-1) if qkvz is None else qkvz
            outputs = []
            for part, sequence in zip(partitions.parts, self.sequences_by_role, strict=True):
                packed_qkvz, packed_ba = part.gather(qkvz), part.gather(ba)
                part_projected, part_z = packed_qkvz.split((10240 // self.world_size, 6144 // self.world_size), dim=-1)
                part_b, part_a = packed_ba.chunk(2, dim=-1)
                values, _ = sequence._functional_sequence(part_projected, part_z, part_a, part_b,
                    records=records if part.mode == "decode" else None, metadata=part.metadata)
                outputs.append(values)
            gated, encoded = partitions.combine(outputs), None
        if encoded is None:
            return self.projections["out_proj"](gated)
        from .rms_norm import NVFP4Encoded
        if isinstance(encoded, NVFP4Encoded):
            return self.projections["out_proj"](encoded_nvfp4=encoded)
        return self.projections["out_proj"](gated, encoded_bases=encoded)

    def __call__(self, source: torch.Tensor, *, fp8_source=None, encoded_nvfp4=None, records=None, metadata=None, partitions=None) -> torch.Tensor:
        if getattr(self, "_functional_requested", False):
            return self._functional(source, fp8_source=fp8_source, encoded_nvfp4=encoded_nvfp4, records=records, metadata=metadata, partitions=partitions)
        if records is not None or metadata is not None or partitions is not None:
            raise ValueError("runtime GDN operands require functional execution")
        scratch = self.scratch
        if self.fused_qkvzba:
            self.projections["in_proj_qkvzba"](source)
        elif self.parallel_projections is None:
            if self.fused_qkvz:
                qkvz_proj = self.projections["in_proj_qkvz"]
                qkvz_proj(fp8_source if (fp8_source is not None and isinstance(qkvz_proj, TensorFP8Projection)) else source)
            else:
                qkv_proj, z_proj = self.projections["in_proj_qkv"], self.projections["in_proj_z"]
                qkv_proj(fp8_source if (fp8_source is not None and isinstance(qkv_proj, TensorFP8Projection)) else source)
                z_proj(fp8_source if (fp8_source is not None and isinstance(z_proj, TensorFP8Projection)) else source)
            self.projections["in_proj_ba"](source)
        else:
            self.parallel_projections(source)
        if self.partitions is None:
            self.run_sequence()
        else:
            for part, sequence in zip(self.partitions.parts, self.sequences_by_role):
                part.gather(scratch.projected_qkvz, part.scratch.projected_qkvz)
                part.gather(scratch.projected_ba, part.scratch.projected_ba)
                sequence.run_sequence()
            self.partitions.combine(tuple(part.scratch.gated for part in self.partitions.parts), scratch.gated)
        if self.output_encoding_nvfp4 is not None:
            return self.projections["out_proj"](encoded_nvfp4=self.output_encoding_nvfp4)
        return self.projections["out_proj"](self.gated_fp8 if self.gated_fp8 is not None else scratch.gated)

    def run_sequence(self):
        scratch = self.scratch
        if self.conv_binding is not None:
            short_conv.run(self.conv_binding)
        if self.recovered is not None:
            self.recovered()
            if not self.fused_recovery_norm:
                self.output_norm()
        elif self.mode == "decode":
            z_scale = getattr(self, "_z_scale_tensor", None)
            if z_scale is not None:
                scratch.z.copy_((scratch.z.float() * z_scale).to(scratch.z.dtype))
            gdn_decode.run(
                self.recurrent_binding, eps=self.module.norm.variance_epsilon
            )
        else:
            scratch.recurrence.zero_()
            if self.chunked is not None:
                self.chunked()
            else:
                gdn_prefill.run(self.recurrent_binding)
            self.output_norm()


__all__ = [ "GDNScratch", "GDNState", "PreparedGDN"]
