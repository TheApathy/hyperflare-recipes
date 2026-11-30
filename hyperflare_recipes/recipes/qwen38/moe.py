# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen routed NVFP4 experts and the shared MXFP8 expert."""

from __future__ import annotations

from dataclasses import dataclass, replace
from weakref import finalize as weak_finalize, ref as weak_ref

import torch
import triton
from b12x.gemm import blockscaled
from b12x.moe import fused_moe
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import (
    _NVFP4_PREFILL_ACT_GLOBAL_SCALE,
    QuantizedProjection,
    UnquantizedProjection,
)
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import NVFP4Encoded, nvfp4_scale_storage_size
from hyperflare_recipes.components.shared_expert_gate import PreparedSharedExpertGate
from hyperflare_recipes.components.weights import MLPWeights
from .checkpoint_schema import TEXT_PREFIX
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from .weights import QwenWeightLoader
from ignition.preparation.rebuild_manifest import weight_container

_PACKED_ROUTER_GATE_CACHE: dict[int, tuple[object, torch.Tensor]] = {}
_PACKED_ROUTER_GATE_NVFP4_CACHE: dict[int, tuple[object, object, torch.Tensor]] = {}
_PACKED_LOGITS_SCRATCH_CACHE: dict[int, tuple[object, torch.Tensor]] = {}


def _shared_packed_logits(router_logits: torch.Tensor) -> torch.Tensor:
    key = id(router_logits)
    entry = _PACKED_LOGITS_SCRATCH_CACHE.get(key)
    if entry is not None and entry[0]() is router_logits and entry[1].shape == (router_logits.shape[0], 528):
        return entry[1]
    buf = torch.zeros((router_logits.shape[0], 528), dtype=router_logits.dtype, device=router_logits.device)
    _PACKED_LOGITS_SCRATCH_CACHE[key] = (weak_ref(router_logits), buf)
    weak_finalize(router_logits, _PACKED_LOGITS_SCRATCH_CACHE.pop, key, None)
    return buf


def _packed_router_and_shared_gate(router: torch.Tensor, shared_gate: torch.Tensor) -> torch.Tensor:
    key = id(router)
    entry = _PACKED_ROUTER_GATE_CACHE.get(key)
    if entry is not None and entry[0]() is router and entry[1].device == router.device:
        return entry[1]
    buf = torch.zeros((528, router.shape[1]), dtype=router.dtype, device=router.device)
    buf[:512].copy_(router)
    buf[512:513].copy_(shared_gate)
    packed = persistent_copy(buf)
    record_numeric_tensor(packed)
    _PACKED_ROUTER_GATE_CACHE[key] = (weak_ref(router), packed)
    weak_finalize(router, _PACKED_ROUTER_GATE_CACHE.pop, key, None)
    return packed


_ROUTER_NVFP4_WEIGHT_GSCALE = 64.0
_ROUTER_NVFP4_LOGITS_SCALE = 1.0 / (_NVFP4_PREFILL_ACT_GLOBAL_SCALE * _ROUTER_NVFP4_WEIGHT_GSCALE)


def _packed_router_and_shared_gate_nvfp4(router: torch.Tensor, shared_gate: torch.Tensor):
    from b12x.gemm.blockscaled._a16 import pack_nvfp4_weight
    from b12x.gemm.blockscaled._quantize import _quantize as _quantize_nvfp4_kernel

    key = id(router)
    entry = _PACKED_ROUTER_GATE_NVFP4_CACHE.get(key)
    if entry is not None and entry[0]() is router and entry[1].values.device == router.device:
        return entry[1], entry[2]
    packed = _packed_router_and_shared_gate(router, shared_gate)
    n, k = packed.shape
    device = packed.device
    w_gs = _ROUTER_NVFP4_WEIGHT_GSCALE
    val_buf = torch.empty((n, k // 2), dtype=torch.uint8, device=device)
    sf_buf = torch.zeros((nvfp4_scale_storage_size(n, k),), dtype=torch.uint8, device=device)
    quant_gs_t = torch.tensor([w_gs], dtype=torch.float32, device=device)
    # Use unit-alpha (w_gs_unit * act_gs == 1.0) so b12x selects the cuBLASLt NVFP4
    # backend; exact power-of-2 output scale (1 / (4 * 64) = 2^-8) is folded into
    # route_topk and SwiGLU shared-gate fusion at zero extra memory traffic.
    w_gs_unit_t = persistent_copy(
        torch.tensor([1.0 / _NVFP4_PREFILL_ACT_GLOBAL_SCALE], dtype=torch.float32, device=device)
    )
    act_gs_t = persistent_copy(
        torch.tensor([_NVFP4_PREFILL_ACT_GLOBAL_SCALE], dtype=torch.float32, device=device)
    )
    alpha_val = persistent_copy(torch.ones((1,), dtype=torch.float32, device=device))
    alpha_dummy = torch.empty((1,), dtype=torch.float32, device=device)
    _quantize_nvfp4_kernel[(((n + 127) // 128) * 128, triton.cdiv(k // 16, 128))](
        packed.contiguous(),
        val_buf,
        sf_buf,
        quant_gs_t,
        quant_gs_t,
        alpha_dummy,
        n,
        INPUT_K=k,
        K=k,
        FP4=True,
        GROUP=16,
        CHUNKS=128,
        RECIPROCAL=False,
        num_warps=4,
    )
    val = persistent_copy(val_buf)
    sf = persistent_copy(sf_buf)
    for tensor in (val, sf, w_gs_unit_t, act_gs_t, alpha_val):
        record_numeric_tensor(tensor)
    weight = replace(
        pack_nvfp4_weight(val, sf, w_gs_unit_t, global_scale_kind="reciprocal"),
        activation_global_scale=act_gs_t,
    )
    _PACKED_ROUTER_GATE_NVFP4_CACHE[key] = (weak_ref(router), weight, alpha_val)
    weak_finalize(router, _PACKED_ROUTER_GATE_NVFP4_CACHE.pop, key, None)
    return weight, alpha_val


@weight_container(('gate_up', 'down', 'gate'))
@dataclass(frozen=True)
class SharedExpertWeights:
    gate_up: blockscaled.Weight | torch.Tensor
    down: blockscaled.Weight | torch.Tensor
    gate: torch.Tensor

    @classmethod
    def load(cls, loader: QwenWeightLoader, layer: int) -> SharedExpertWeights:
        if type(layer) is not int or not 0 <= layer < 48:
            raise ValueError("decoder layer must be an integer in [0, 48)")
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp"
        extent = loader.shard.partition(640, alignment=32)
        return cls(
            loader.load_linear_group(tuple(f"{prefix}.shared_expert.{name}" for name in ("gate_proj", "up_proj")),
                                    row_ranges=(extent, extent)),
            loader.load_linear(f"{prefix}.shared_expert.down_proj", columns=extent),
            loader.load_tensor(f"{prefix}.shared_expert_gate.weight"),
        )


@weight_container(('router', 'experts', 'shared'))
@dataclass(frozen=True)
class QwenMoeWeights:
    router: torch.Tensor
    experts: fused_moe.PreparedExperts
    shared: SharedExpertWeights
    experts_a4_prefill: bool = False

    @classmethod
    def load(cls, loader: QwenWeightLoader, layer: int, *, scale_scratch=None) -> QwenMoeWeights:
        shared = SharedExpertWeights.load(loader, layer)
        return cls(
            loader.load_tensor(f"{TEXT_PREFIX}.layers.{layer}.mlp.gate.weight"),
            loader.load_experts(layer, scale_scratch=scale_scratch),
            shared,
            experts_a4_prefill=loader.force_moe_decode_a16,
        )


@dataclass(frozen=True)
class SharedExpertScratch:
    gate_up: torch.Tensor
    intermediate: torch.Tensor
    projected: torch.Tensor
    gate_logits: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, intermediate=640) -> SharedExpertScratch:
        if tokens <= 0:
            raise ValueError("shared expert capacity must be positive")
        return cls(*(torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
                     for width in (2 * intermediate, intermediate, 2560, 1, 2560)))

    def rows(self, tokens: int) -> SharedExpertScratch:
        if not 0 < tokens <= self.gate_up.shape[0]:
            raise ValueError("shared expert rows exceed scratch capacity")
        return SharedExpertScratch(*(getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


@dataclass(frozen=True)
class QwenMoeScratch:
    """Tensor examples for routed and shared expert preparation."""

    router_logits: torch.Tensor
    router: RouterScratch
    routed_output: torch.Tensor
    output: torch.Tensor
    shared: SharedExpertScratch

    @classmethod
    def allocate(cls, tokens: int, device, *, intermediate=640, output=None) -> QwenMoeScratch:
        if tokens <= 0:
            raise ValueError("MoE capacity must be positive")
        def zeros(width):
            return torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
        return cls(zeros(512), RouterScratch.allocate(tokens, device, experts=512, top_k=10),
            zeros(2560), zeros(2560) if output is None else output,
            SharedExpertScratch.allocate(tokens, device, intermediate=intermediate))

    def rows(self, tokens: int) -> QwenMoeScratch:
        if not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("MoE rows exceed scratch capacity")
        return QwenMoeScratch(self.router_logits[:tokens], self.router.rows(tokens),
            self.routed_output[:tokens], self.output[:tokens], self.shared.rows(tokens))


def _finish_runtime_reference(projected: torch.Tensor, gate: torch.Tensor,
                              routed: torch.Tensor | None = None) -> torch.Tensor:
    shared = projected * torch.sigmoid(gate)
    return shared if routed is None else routed + shared


class _SharedFinishRuntime:
    """Expose static reference semantics on the class and prepared Triton gating on instances."""

    def __get__(self, instance, owner=None):
        if instance is None:
            return _finish_runtime_reference
        return instance._finish_runtime


class PreparedSharedExpert(PreparedMLP):
    """MXFP8 or stored BF16 SwiGLU with BF16 SiLU and sigmoid boundaries."""

    def __init__(self, source, weights: SharedExpertWeights, *, session: PreparationSession, name: str,
                 scratch: SharedExpertScratch | None = None, projection_workspace: ScratchArena | torch.Tensor | None = None,
                 routed_output: torch.Tensor | None = None, combined_output: torch.Tensor | None = None,
                 gate_logits_override: torch.Tensor | None = None,
                 preencoded_nvfp4: tuple[torch.Tensor, torch.Tensor] | None = None,
                 fuse_shared_gate: torch.Tensor | None = None,
                 fuse_shared_gate_scale: float = 1.0):
        if source.ndim != 2 or source.shape[1] != 2560 or source.dtype != torch.bfloat16:
            raise ValueError("shared expert input must be BF16 [tokens, 2560]")
        def geometry(weight):
            return tuple(reversed(weight.shape)) if isinstance(weight, torch.Tensor) else (weight.in_features, weight.out_features)

        intermediate = geometry(weights.down)[0]
        if geometry(weights.gate_up) != (2560, 2 * intermediate):
            raise ValueError("shared gate/up projection must have geometry [2*intermediate,2560]")
        if geometry(weights.down) != (intermediate, 2560):
            raise ValueError("shared down projection must have geometry [2560,intermediate]")
        if tuple(weights.gate.shape) != (1, 2560):
            raise ValueError("shared expert gate must have geometry [1, 2560]")
        tokens, device = source.shape[0], source.device
        scratch = SharedExpertScratch.allocate(tokens, device, intermediate=intermediate) if scratch is None else scratch.rows(tokens)
        for field, width in zip(scratch.__dataclass_fields__, (2 * intermediate, intermediate, 2560, 1, 2560), strict=True):
            tensor = getattr(scratch, field)
            if tensor.shape != (tokens, width) or tensor.dtype != torch.bfloat16 or tensor.device != device or not tensor.is_contiguous():
                raise ValueError(f"shared expert {field} requires contiguous BF16 [{tokens}, {width}] on {device}")
            setattr(self, field, tensor)
        self.scratch = scratch
        self._input_nvfp4_alpha = None
        enc_up = None
        if preencoded_nvfp4 is not None:
            from b12x.gemm.blockscaled._linear import NVFP4LinearWeight
            from hyperflare_recipes.components.linear import _NVFP4_PREFILL_ACT_GLOBAL_SCALE
            from hyperflare_recipes.components.rms_norm import NVFP4Encoded

            gu_w = weights.gate_up
            if (
                isinstance(gu_w, NVFP4LinearWeight)
                and gu_w.activation_global_scale is not None
                and abs(float(gu_w.activation_global_scale.item()) - _NVFP4_PREFILL_ACT_GLOBAL_SCALE) < 1e-6
                and gu_w.in_features == gu_w.padded_in_features == 2560
                and gu_w.out_features % 16 == 0
                and tokens >= 1024
                and tokens % 128 == 0
            ):
                val_buf, sc_buf = preencoded_nvfp4
                alpha_val = persistent_copy(
                    (1.0 / (gu_w.activation_global_scale * gu_w.global_scale)).reshape(1).contiguous()
                )
                record_numeric_tensor(alpha_val)
                self._input_nvfp4_alpha = alpha_val
                enc_up = NVFP4Encoded(val_buf, sc_buf, alpha_val)
        super().__init__(source, MLPWeights(weights.gate_up, weights.down), self.gate_up,
            self.intermediate, self.projected, session=session, name=name,
            workspace=projection_workspace, activation_mode="auto", encoded_nvfp4=enc_up,
            shared_gate_example=fuse_shared_gate, shared_gate_scale=fuse_shared_gate_scale)
        self.output = scratch.output
        if gate_logits_override is None:
            self.gate_projection = UnquantizedProjection(source, weights.gate, self.gate_logits,
                session=session, name=f"{name}.shared_gate")
        else:
            self.gate_projection = None
        # Prepare both gate-only and gate-plus-routed specializations up front so neither
        # runtime execution nor CUDA graph capture compiles lazily.
        if device.type == "cuda":
            self.gate_only = PreparedSharedExpertGate(
                self.projected, self.gate_logits, self.output,
                add_routed=False, session=session, name=f"{name}.gate_only",
            )
            self.gate_add = PreparedSharedExpertGate(
                self.projected, self.gate_logits,
                self.output if combined_output is None else combined_output,
                routed=self.projected if routed_output is None else routed_output,
                add_routed=True, session=session, name=f"{name}.gate_add",
            )
        else:
            self.gate_only = self.gate_add = None

    def functional(self, *, session):
        super().functional(session=session)
        if self.gate_projection is not None:
            self.gate_projection.functional(session=session)
        if self.gate_only is not None:
            self.gate_only.functional(session=session)
        if self.gate_add is not None:
            self.gate_add.functional(session=session)
        self.scratch = self.gate_logits = self.projected = None
        return self

    def project_runtime(self, source, *, encoded_nvfp4=None, shared_gate=None):
        if self._input_nvfp4_alpha is not None:
            if encoded_nvfp4 is None:
                raise ValueError("shared expert gate_up requires pre-quantized NVFP4 source")
            enc = NVFP4Encoded(encoded_nvfp4[0], encoded_nvfp4[1], self._input_nvfp4_alpha)
            projected = super().__call__(source, encoded_nvfp4=enc, shared_gate=shared_gate)
        else:
            projected = super().__call__(source, shared_gate=shared_gate)
        gate = None if self.gate_projection is None else self.gate_projection(source)
        return projected, gate

    def _finish_runtime(self, projected, gate, routed=None):
        if gate is not None and not gate.is_contiguous():
            gate = gate.contiguous()
        if routed is None:
            if self.gate_only is not None:
                return self.gate_only(projected, gate)
        elif self.gate_add is not None:
            return self.gate_add(projected, gate, routed)
        return _finish_runtime_reference(projected, gate, routed)

    finish_runtime = _SharedFinishRuntime()


class PreparedQwenMoe:
    """Native FP32 routing and shared-expert composition around routed experts.

    Preparation retains selected plans, weights, and tensor layouts. Calls
    allocate local outputs and workspaces before CUDA graph capture. Native
    replay executes the captured nodes without calling this Python object.
    """

    def __init__(self, source, weights: QwenMoeWeights, *, session: PreparationSession, name: str,
                 scratch: QwenMoeScratch | None = None, workspace: ScratchArena | torch.Tensor | None = None,
                 projection_workspace: ScratchArena | torch.Tensor | None = None, prefill: bool = False,
                 preencoded_nvfp4: tuple[torch.Tensor, torch.Tensor] | None = None):
        if (weights.experts.num_experts, weights.experts.hidden_size) != (512, 2560):
            raise ValueError("Qwen MoE requires all 512 experts with hidden size 2560")
        if tuple(weights.router.shape) != (512, 2560):
            raise ValueError("Qwen router weight must have geometry [512, 2560]")
        if source.ndim != 2 or source.shape[1] != 2560 or source.dtype != torch.bfloat16:
            raise ValueError("Qwen MoE source must be BF16 [tokens, 2560]")
        self.source = source
        scratch = QwenMoeScratch.allocate(source.shape[0], source.device, intermediate=weights.experts.intermediate_size) if scratch is None else scratch.rows(source.shape[0])
        for tensor, width in ((scratch.router_logits, 512), (scratch.routed_output, 2560), (scratch.output, 2560)):
            if tensor.shape != (source.shape[0], width) or tensor.dtype != torch.bfloat16 or tensor.device != source.device or not tensor.is_contiguous():
                raise ValueError("MoE scratch geometry, BF16 dtype and device must match source")
        self.scratch = scratch
        self.router_logits, self.router = scratch.router_logits, scratch.router
        self.routed_output, self.output = scratch.routed_output, scratch.output
        self._packed_router_gate = (
            prefill
            and source.shape[0] >= 2048
            and source.device.type == "cuda"
            and not getattr(session, "deterministic_output", False)
        )
        self._router_nvfp4_alpha = None
        router_logits_scale = 1.0
        if self._packed_router_gate:
            packed_logits = _shared_packed_logits(self.router_logits)
            use_nvfp4_router = (
                preencoded_nvfp4 is not None
                and source.shape[0] % 128 == 0
                and torch.cuda.get_device_capability(source.device) in ((12, 0), (12, 1))
            )
            if use_nvfp4_router:
                packed_nvfp4, router_alpha = _packed_router_and_shared_gate_nvfp4(weights.router, weights.shared.gate)
                enc_router = NVFP4Encoded(preencoded_nvfp4[0], preencoded_nvfp4[1], router_alpha)
                self.router_projection = QuantizedProjection(
                    source,
                    packed_nvfp4,
                    packed_logits,
                    session=session,
                    name=f"{name}.router",
                    workspace=projection_workspace,
                    activation_mode="auto",
                    encoded_nvfp4=enc_router,
                )
                self._router_nvfp4_alpha = router_alpha
                router_logits_scale = _ROUTER_NVFP4_LOGITS_SCALE
            else:
                packed_weight = _packed_router_and_shared_gate(weights.router, weights.shared.gate)
                self.router_projection = UnquantizedProjection(source, packed_weight, packed_logits,
                    session=session, name=f"{name}.router")
            self.routing = PreparedRouter(
                packed_logits[:, :512], self.router, session=session,
                name=f"{name}.route_topk", logits_scale=router_logits_scale,
            )
            gate_override = packed_logits[:, 512:513]
        else:
            self.router_projection = UnquantizedProjection(source, weights.router, self.router_logits,
                session=session, name=f"{name}.router")
            self.routing = PreparedRouter(self.router_logits, self.router, session=session, name=f"{name}.route_topk")
            gate_override = None
        fuse_gate = gate_override if (self._packed_router_gate and weights.experts_a4_prefill) else None
        self.shared = PreparedSharedExpert(source, weights.shared, session=session, name=f"{name}.shared",
            scratch=scratch.shared, projection_workspace=projection_workspace,
            routed_output=self.routed_output, combined_output=self.output,
            gate_logits_override=gate_override, preencoded_nvfp4=preencoded_nvfp4,
            fuse_shared_gate=fuse_gate, fuse_shared_gate_scale=router_logits_scale)
        self.experts = PreparedRoutedExperts(source, weights.experts, self.router.ids,
            self.router.weights, self.routed_output, session=session, name=f"{name}.experts", workspace=workspace,
            router_plan=self.routing.plan, a4_prefill=prefill and weights.experts_a4_prefill)
        self.concurrent_shared = None
        if (source.shape[0] <= 256 and isinstance(workspace, ScratchArena) and workspace is projection_workspace
                and workspace.overlap):
            self.concurrent_shared = ConcurrentSharedExpert(self.shared,
                parallel_plans=(self.router_projection.plan, self.routing.plan, self.experts.plan),
                gate_projection=self.shared.gate_projection, session=session, workspace=workspace)

            def finalize_overlap():
                self.concurrent_shared.defer_launch = (
                    source.shape[0] <= 2 and self.experts.binding.implementation == "micro")

            register_finalizer(session, finalize_overlap, workspace=workspace)

    def functional(self, *, session):
        self.router_projection.functional(session=session)
        self.routing.functional(session=session)
        self.experts.functional(session=session)
        if self.concurrent_shared is None:
            self.shared.functional(session=session)
        else:
            self.concurrent_shared.functional(session=session)
        self.source = self.scratch = self.router_logits = self.router = None
        self.routed_output = self.output = None
        return self

    def _functional(self, source, *, encoded_nvfp4=None, prequant_a4=None):
        fuses_gate = getattr(self.shared, "fuses_shared_gate", False)
        if getattr(self, "_packed_router_gate", False) and self.concurrent_shared is None:
            if self._router_nvfp4_alpha is not None:
                if encoded_nvfp4 is None:
                    raise ValueError("NVFP4 router projection requires pre-quantized NVFP4 source")
                enc_router = NVFP4Encoded(encoded_nvfp4[0], encoded_nvfp4[1], self._router_nvfp4_alpha)
                packed = self.router_projection(encoded_nvfp4=enc_router)
            else:
                packed = self.router_projection(source)
            logits = packed[:, :512]
            gate = packed[:, 512:513]
            if encoded_nvfp4 is not None:
                projected, _ = self.shared.project_runtime(
                    source, encoded_nvfp4=encoded_nvfp4, shared_gate=gate if fuses_gate else None,
                )
            else:
                projected, _ = self.shared.project_runtime(
                    source, shared_gate=gate if fuses_gate else None,
                )
        else:
            if self.concurrent_shared is None:
                if encoded_nvfp4 is not None:
                    projected, gate = self.shared.project_runtime(source, encoded_nvfp4=encoded_nvfp4)
                else:
                    projected, gate = self.shared.project_runtime(source)
            else:
                pending = self.concurrent_shared.start(source)
            if getattr(self, "_packed_router_gate", False):
                packed = self.router_projection(source)
                logits = packed[:, :512]
                gate = packed[:, 512:513]
            else:
                logits = self.router_projection(source)
        routes = self.routing(logits)
        if getattr(self.experts, "reduces_into_shared", False):
            staged = self.experts.stage_rows(source, routes.ids, routes.weights)
            if self.concurrent_shared is not None:
                projected = self.concurrent_shared.finish(pending, staged.rows)
                gate = pending.gate
            shared = self.shared.finish_runtime(projected, gate)
            return self.experts.reduce(shared, staged=staged)
        if getattr(self.experts, "accepts_a4_init_shared", False) and self.concurrent_shared is None:
            a4_q = a4_sf = None
            if prequant_a4 is not None and getattr(self.experts, "accepts_a4_prequant", False):
                a4_q, a4_sf = prequant_a4
            if fuses_gate:
                return self.experts(source, routes.ids, routes.weights,
                                    output_init=projected,
                                    prequant_a_values=a4_q, prequant_a_scales=a4_sf)
            return self.experts(source, routes.ids, routes.weights,
                                shared_projected=projected, shared_gate=gate,
                                prequant_a_values=a4_q, prequant_a_scales=a4_sf)
        routed = self.experts(source, routes.ids, routes.weights)
        if fuses_gate and self.concurrent_shared is None:
            return projected + routed
        if self.concurrent_shared is not None:
            projected = self.concurrent_shared.finish(pending, routed)
            gate = pending.gate
        return self.shared.finish_runtime(projected, gate, routed)

    def __call__(self, source: torch.Tensor, *, encoded_nvfp4=None, prequant_a4=None) -> torch.Tensor:
        return self._functional(source, encoded_nvfp4=encoded_nvfp4, prequant_a4=prequant_a4)
