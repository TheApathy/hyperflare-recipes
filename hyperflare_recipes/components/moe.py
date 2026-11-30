# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared expert routing and packed expert execution with caller-owned storage."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from b12x.moe import fused_moe
from b12x.moe.fused_moe.workloads import TUNING_WORKLOAD_VERSION
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

from hyperflare_recipes.fixtures import fused_moe as moe_fixtures
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, warmup_triton
from ignition.preparation.tuning import declare, register_finalizer


_SCALED_ROUTE_CONFIG = triton.Config({}, num_warps=4)


@triton.autotune(configs=[_SCALED_ROUTE_CONFIG], key=[])
@triton.jit
def _route_topk_scaled_kernel(
    logits_ptr,
    topk_logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    correction_bias_ptr,
    image_correction_bias_ptr,
    image_mask_ptr,
    num_valid_tokens_ptr,
    logits_row_stride,
    topk_row_stride,
    ids_row_stride,
    weights_row_stride,
    correction_bias_stride,
    image_correction_bias_stride,
    image_mask_stride,
    routed_scaling_factor,
    num_experts,
    LOGITS_SCALE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCORE_FUNC: tl.constexpr,
    HAS_CORRECTION_BIAS: tl.constexpr,
    HAS_IMAGE_BIAS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    topk_offsets = tl.arange(0, TOPK_BLOCK)
    topk_mask = topk_offsets < TOP_K

    if HAS_VALID_TOKENS:
        if pid >= tl.load(num_valid_tokens_ptr):
            tl.store(topk_logits_ptr + pid * topk_row_stride + topk_offsets, 0.0, topk_mask)
            tl.store(topk_ids_ptr + pid * ids_row_stride + topk_offsets, -1, topk_mask)
            tl.store(topk_weights_ptr + pid * weights_row_stride + topk_offsets, 0.0, topk_mask)
            return

    expert_offsets = tl.arange(0, BLOCK_E)
    expert_offsets_i32 = expert_offsets.to(tl.int32)
    neg_inf = float("-inf")
    logits = tl.load(
        logits_ptr + pid * logits_row_stride + expert_offsets,
        mask=expert_offsets < num_experts,
        other=neg_inf,
    ).to(tl.float32) * LOGITS_SCALE
    if SCORE_FUNC == "sqrtsoftplus":
        scores = tl.sqrt(tl.maximum(logits, 0.0) + libdevice.log1p(tl.exp(-tl.abs(logits))))
    elif SCORE_FUNC == "sigmoid":
        scores = tl.sigmoid(logits)
    elif HAS_CORRECTION_BIAS or HAS_IMAGE_BIAS:
        exp_logits = tl.exp(logits - tl.max(logits, axis=0))
        scores = exp_logits / tl.sum(exp_logits, axis=0)
    else:
        scores = logits
    selection_scores = scores
    if HAS_CORRECTION_BIAS:
        selection_scores += tl.load(
            correction_bias_ptr + expert_offsets * correction_bias_stride,
            mask=expert_offsets < num_experts,
            other=0.0,
        ).to(tl.float32)
    if HAS_IMAGE_BIAS:
        is_image = tl.load(image_mask_ptr + pid * image_mask_stride)
        image_bias = tl.load(
            image_correction_bias_ptr + expert_offsets * image_correction_bias_stride,
            mask=expert_offsets < num_experts,
            other=0.0,
        ).to(tl.float32)
        selection_scores = tl.where(is_image, scores + image_bias, selection_scores)
    eligible = expert_offsets < num_experts
    remaining = tl.where(eligible, selection_scores, neg_inf)

    clean = remaining + 0.0
    bits = clean.to(tl.uint32, bitcast=True)
    key_u32 = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    packed = tl.where(
        eligible,
        (key_u32.to(tl.uint64) << 16) | expert_offsets.to(tl.uint64),
        tl.full((BLOCK_E,), 0, dtype=tl.uint64),
    )
    topk_ids = tl.zeros((TOPK_BLOCK,), dtype=tl.int32)
    for slot in range(TOP_K):
        best_packed = tl.max(packed, axis=0)
        best_ids = (best_packed & 0xFFFF).to(tl.int32)
        topk_ids = tl.where(topk_offsets == slot, best_ids, topk_ids)
        packed = tl.where(expert_offsets_i32 == best_ids, 0, packed)

    topk_logits = tl.gather(logits, topk_ids, axis=0)
    if SCORE_FUNC == "sqrtsoftplus" or SCORE_FUNC == "sigmoid":
        topk_weights = tl.where(topk_mask, tl.gather(scores, topk_ids, axis=0), 0.0)
        if RENORMALIZE and (TOP_K > 1 or SCORE_FUNC == "sigmoid"):
            topk_weights /= tl.sum(topk_weights, axis=0) + 1e-20
    elif RENORMALIZE:
        masked_logits = tl.where(topk_mask, topk_logits, neg_inf)
        shifted = masked_logits - tl.max(masked_logits, axis=0)
        exp_logits = tl.where(topk_mask, tl.exp(shifted), 0.0)
        topk_weights = exp_logits / tl.sum(exp_logits, axis=0)
    else:
        topk_weights = topk_logits
    topk_weights *= routed_scaling_factor

    tl.store(topk_logits_ptr + pid * topk_row_stride + topk_offsets, topk_logits, mask=topk_mask)
    tl.store(topk_ids_ptr + pid * ids_row_stride + topk_offsets, topk_ids, mask=topk_mask)
    tl.store(topk_weights_ptr + pid * weights_row_stride + topk_offsets, topk_weights, mask=topk_mask)


class _PreparedScaledRouter:
    """Fused scaled-logit top-k routing preserving b12x routing semantics."""

    def __init__(
        self,
        logits: torch.Tensor,
        scratch: RouterScratch,
        *,
        logits_scale: float,
        score_func: str,
        renormalize: bool,
        routed_scaling_factor: float,
        correction_bias=None,
        image_correction_bias=None,
        image_mask=None,
        num_valid_tokens=None,
    ):
        tokens, experts = logits.shape
        top_k = scratch.ids.shape[1]
        self.grid = (tokens, 1, 1)
        self.num_experts = int(experts)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.logits_row_stride = int(logits.stride(0))
        self.topk_row_stride = int(scratch.selected_logits.stride(0))
        self.ids_row_stride = int(scratch.ids.stride(0))
        self.weights_row_stride = int(scratch.weights.stride(0))
        self.correction_bias = correction_bias
        self.image_correction_bias = image_correction_bias
        self.correction_bias_stride = int(correction_bias.stride(0)) if correction_bias is not None else 0
        self.image_correction_bias_stride = (
            int(image_correction_bias.stride(0)) if image_correction_bias is not None else 0
        )
        self.image_mask_stride = int(image_mask.stride(0)) if image_mask is not None else 0
        self.options = {
            "LOGITS_SCALE": float(logits_scale),
            "BLOCK_E": triton.next_power_of_2(experts),
            "TOP_K": int(top_k),
            "TOPK_BLOCK": triton.next_power_of_2(top_k),
            "RENORMALIZE": bool(renormalize),
            "SCORE_FUNC": str(score_func),
            "HAS_CORRECTION_BIAS": correction_bias is not None,
            "HAS_IMAGE_BIAS": image_correction_bias is not None and image_mask is not None,
            "HAS_VALID_TOKENS": num_valid_tokens is not None,
        }
        args = self._build_args(
            logits, scratch, image_mask=image_mask, num_valid_tokens=num_valid_tokens
        )
        self.compiled = warmup_triton(
            _route_topk_scaled_kernel.fn,
            args,
            self.grid,
            num_warps=_SCALED_ROUTE_CONFIG.num_warps,
            **self.options,
        )

    def __getstate__(self):
        state = dict(self.__dict__)
        state["compiled"] = None
        return state

    def _build_args(self, logits, scratch, *, image_mask=None, num_valid_tokens=None):
        bias = self.correction_bias if self.correction_bias is not None else logits
        img_bias = self.image_correction_bias if self.image_correction_bias is not None else logits
        mask = image_mask if image_mask is not None else scratch.ids
        valid = num_valid_tokens if num_valid_tokens is not None else scratch.ids
        return (
            logits,
            scratch.selected_logits,
            scratch.ids,
            scratch.weights,
            bias,
            img_bias,
            mask,
            valid,
            self.logits_row_stride,
            self.topk_row_stride,
            self.ids_row_stride,
            self.weights_row_stride,
            self.correction_bias_stride,
            self.image_correction_bias_stride,
            self.image_mask_stride,
            self.routed_scaling_factor,
            self.num_experts,
        )

    def __call__(self, logits, scratch, *, image_mask=None, num_valid_tokens=None):
        args = self._build_args(
            logits, scratch, image_mask=image_mask, num_valid_tokens=num_valid_tokens
        )
        compiled = None if torch.compiler.is_compiling() else self.compiled
        launch_triton(_route_topk_scaled_kernel, compiled, args, self.grid, **self.options)


def _prepare_scale_expansion(state, *, ids, experts, workspace):
    call = moe_fixtures.scale_expansion_call(state, ids=torch.zeros_like(ids), experts=experts)
    return replace(call, owners=prime_owners(workspace, *call.owners))


@dataclass(frozen=True)
class RouterScratch:
    """Caller-owned selected logits, expert IDs, and FP32 route weights."""

    selected_logits: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, experts: int, top_k: int, buffers=None) -> RouterScratch:
        if (any(type(value) is not int or value <= 0 for value in (tokens, experts, top_k))
                or top_k > experts or experts > 1024):
            raise ValueError("router requires positive integer dimensions and top_k <= experts <= 1024")
        def zeros(dtype):
            return (torch.zeros((tokens, top_k), dtype=dtype, device=device) if buffers is None
                    else buffers.zeros((tokens, top_k), dtype))
        return cls(zeros(torch.float32), zeros(torch.int32), zeros(torch.float32).fill_(1 / top_k))

    def rows(self, tokens: int) -> RouterScratch:
        if type(tokens) is not int or not 0 < tokens <= self.ids.shape[0]:
            raise ValueError("router rows exceed scratch capacity")
        return RouterScratch(*(getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


ROUTE_PACK_BYTES = 16


@dataclass(frozen=True)
class RouteRecord:
    """One row-interleaved record of selected expert IDs and FP32 route-weight bits."""

    words: torch.Tensor

    @classmethod
    def _validate_geometry(cls, rows: int, top_k: int) -> None:
        if type(rows) is not int or type(top_k) is not int or rows <= 0 or top_k <= 0 or 8 * top_k % ROUTE_PACK_BYTES:
            raise ValueError("a route record needs positive rows and a row of whole 16-byte packs")

    @classmethod
    def allocate(cls, rows: int, top_k: int, device, *, buffers=None) -> RouteRecord:
        cls._validate_geometry(rows, top_k)
        def zeros():
            return (torch.zeros((rows, 2 * top_k), dtype=torch.int32, device=device) if buffers is None
                    else buffers.zeros((rows, 2 * top_k), torch.int32))
        return cls(zeros())

    @classmethod
    def empty(cls, rows: int, top_k: int, device) -> RouteRecord:
        cls._validate_geometry(rows, top_k)
        return cls(torch.empty((rows, 2 * top_k), dtype=torch.int32, device=device))

    @property
    def top_k(self) -> int:
        return self.words.shape[1] // 2

    @property
    def packed(self) -> torch.Tensor:
        """The records as the contiguous BF16 rows a shard gather moves."""
        return self.words.view(torch.bfloat16)

    def router_scratch(self, selected_logits: torch.Tensor) -> RouterScratch:
        """The router outputs over this record's ID and weight words."""
        return RouterScratch(selected_logits, self.words[:, :self.top_k],
                             self.words[:, self.top_k:].view(torch.float32))

    def rows(self, count: int) -> RouteRecord:
        if type(count) is not int or not 0 < count <= self.words.shape[0]:
            raise ValueError("route record rows exceed capacity")
        return RouteRecord(self.words[:count])

    def read(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """Copy the records into the contiguous route buffers a consumer reads."""
        ids.copy_(self.words[:, :self.top_k])
        weights.copy_(self.words[:, self.top_k:].view(torch.float32))

    def write(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """Copy the routes a router produced into the records a gather sends."""
        self.words[:, :self.top_k].copy_(ids)
        self.words[:, self.top_k:].view(torch.float32).copy_(weights)


class PreparedRouter:
    """Native top-k routing, FP32 weights, and descending-ID ties.

    Route weights retain the library's FP32 precision without a BF16 roundtrip.
    The fixed route plan has no opaque scratch or mutable binding.
    A prepared image mask can select an image-specific correction bias per row
    within the same routing operation.
    A device-side valid-token count excludes the padded suffix of packed input;
    those rows receive expert ID -1 and zero weights.
    """

    def __init__(self, logits: torch.Tensor, scratch: RouterScratch, *,
                 session: PreparationSession, name: str, score_func="softmax",
                 renormalize=True, routed_scaling_factor=1.0, logits_scale=1.0,
                 correction_bias=None,
                 image_correction_bias=None, image_mask=None, num_valid_tokens=None):
        if logits.ndim != 2 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(1) != 1:
            raise ValueError("router logits must be BF16 or FP32 [tokens, experts] with contiguous expert columns")
        tokens, experts = logits.shape
        shape = scratch.ids.shape
        if len(shape) != 2 or shape[0] != tokens or not 0 < shape[1] <= experts <= 1024:
            raise ValueError("router output geometry must match tokens and top_k <= experts <= 1024")
        for tensor, dtype in ((scratch.selected_logits, torch.float32),
                              (scratch.ids, torch.int32), (scratch.weights, torch.float32)):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != logits.device or tensor.stride(1) != 1:
                raise ValueError("router outputs require matched shapes, native dtypes/device, and contiguous top-k columns")
        self.logits = logits
        self.scratch, self.device = scratch, logits.device
        self.dtype = logits.dtype
        self.options = {key: value for key, value in (
            ("correction_bias", correction_bias), ("image_correction_bias", image_correction_bias),
            ("image_mask", image_mask), ("num_valid_tokens", num_valid_tokens)) if value is not None}
        self.shape, self.stride = logits.shape, logits.stride()
        self.plan = fused_moe.plan_route_topk(fused_moe.RouteTopKInvocation(
            num_tokens=tokens, num_experts=experts, top_k=shape[1], logits_dtype=str(logits.dtype).removeprefix("torch."),
            score_func=score_func, renormalize=renormalize, routed_scaling_factor=routed_scaling_factor,
            has_correction_bias=correction_bias is not None,
            has_image_correction_bias=image_correction_bias is not None,
            has_image_mask=image_mask is not None,
            has_valid_tokens=num_valid_tokens is not None,
            logits_row_stride=logits.stride(0), topk_row_stride=scratch.selected_logits.stride(0),
            ids_row_stride=scratch.ids.stride(0), weights_row_stride=scratch.weights.stride(0)))
        self._scaled_runner = None
        if float(logits_scale) != 1.0:
            self._scaled_runner = _PreparedScaledRouter(
                logits,
                scratch,
                logits_scale=float(logits_scale),
                score_func=score_func,
                renormalize=renormalize,
                routed_scaling_factor=routed_scaling_factor,
                correction_bias=correction_bias,
                image_correction_bias=image_correction_bias,
                image_mask=image_mask,
                num_valid_tokens=num_valid_tokens,
            )
        else:
            options = dict(self.options)
            declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(logits, scratch.selected_logits, scratch.ids, scratch.weights, **options),
                owners=(logits, scratch))),))

    def functional(self, *, session):
        """Return route destinations allocated within the traced forward."""
        del session
        if self.scratch is not None:
            self.output_layouts = tuple((tuple(t.shape), t.stride(), t.dtype)
                                       for t in (self.scratch.selected_logits, self.scratch.ids, self.scratch.weights))
            self.dynamic_options = tuple(name for name in ("image_mask", "num_valid_tokens") if name in self.options)
            self.options = {name: value for name, value in self.options.items() if name not in self.dynamic_options}
            self.logits = self.scratch = None
        return self

    def empty_routes(self):
        return RouterScratch(*(torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                               for shape, stride, dtype in self.output_layouts))

    def runtime_options(self, *, image_mask=None, num_valid_tokens=None):
        options = dict(self.options)
        for name, value in (("image_mask", image_mask), ("num_valid_tokens", num_valid_tokens)):
            if name in self.dynamic_options:
                if value is None:
                    raise ValueError(f"functional router requires {name}")
                options[name] = value
            elif value is not None:
                raise ValueError(f"router was prepared without {name}")
        return options

    def __call__(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        if (logits.dtype != self.dtype or logits.shape != self.shape
                or logits.stride() != self.stride or logits.device != self.device):
            raise ValueError("router logits must preserve the prepared dtype, shape, strides, and device")
        scratch = self.scratch
        options = self.options
        if scratch is None:
            scratch = self.empty_routes()
            options = self.runtime_options(image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        if self._scaled_runner is not None:
            self._scaled_runner(
                logits,
                scratch,
                image_mask=options.get("image_mask"),
                num_valid_tokens=options.get("num_valid_tokens"),
            )
        else:
            fused_moe.route_topk(self.plan, logits, scratch.selected_logits,
                                 scratch.ids, scratch.weights, **options)
        if self.scratch is None:
            return scratch


class PreparedRoutedExperts:
    """Prepared native expert execution with fixed source and route storage.

    Recipes supply expert geometry and enforce their complete model contract.
    Reduction order follows the execution plan selected by b12x.
    """

    def __new__(cls, source=None, experts=None, *args, **kwargs):
        # Experts loaded for SM103 execute through FlashInfer's native kernels. Unpickling, as compiler
        # workers do with a forward's metadata, creates the instance without arguments.
        from hyperflare_recipes.components.moe_sm103 import Sm103Experts, Sm103RoutedExperts

        if isinstance(experts, Sm103Experts):
            return Sm103RoutedExperts(source, experts, *args, **kwargs)
        return super().__new__(cls)

    def __init__(self, source, experts, ids, weights, output, *, session: PreparationSession, name: str,
                 workspace: ScratchArena | torch.Tensor | None = None, router_plan=None,
                 a4_prefill=False, routing=None, router=None, route_output=None, activation_mode=None,
                 a_scales=None, reserve_sms: int = 0):
        from b12x.moe.fused_moe._binding_ops import materialize_scale_templates

        materialize_scale_templates(experts)
        # b12x owns the final weight/scale planes after repacking. Classify those
        # exact tensors, not opaque execution scratch or the discarded source.
        for field in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
                      "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale"):
            record_numeric_tensor(getattr(experts._impl, field))
        representation = experts._impl.representation
        if representation is not None:
            # A plan can keep alternate scale layouts beside its canonical planes.
            for field in ("w13_scale", "w2_scale", "w13_sfb", "w2_sfb",
                          "w13_global_scale", "w2_global_scale", "micro_w13_scale", "micro_w2_scale",
                          "micro_w13_global_scale", "micro_w2_global_scale"):
                tensor = getattr(representation.value, field, None)
                if tensor is not None:
                    record_numeric_tensor(tensor)
        decoder = experts._impl.nvfp4_csf
        if decoder is not None:
            # Compressed records contain numeric offsets, not device pointers.
            for plane in (decoder.first, decoder.second):
                for tensor in (plane.fixed, plane.exceptions, plane.task_offsets, plane.value_lut):
                    if tensor is not None:
                        record_numeric_tensor(tensor)
            record_numeric_tensor(decoder.active)
            for plane in decoder.indexed_scales or ():
                record_numeric_tensor(plane.storage)
        # A16 experts prepared with A4 capability run large prefill calls with quantized activations,
        # except under deterministic_output=True where prefill and decode must share identical W4A16 arithmetic.
        effective_a4_prefill = bool(a4_prefill) and not bool(getattr(session, "deterministic_output", False))
        precision = {} if experts.plan.activation.outer_scale == "token" else {"a4_prefill": effective_a4_prefill}
        self.source = source
        self.a_scales = a_scales
        self.prequantized_input = a_scales is not None
        self.experts = experts
        self.preparation_arena = workspace
        self.num_experts = experts.num_experts
        self.precision = precision
        self.output = output
        self.output_source = output
        self.grouped_output = False
        if route_output is not None and experts.plan.activation.outer_scale == "token":
            from ignition.components.collectives import WeightedGroupSource

            output = route_output
            self.output = output
            self.output_source = WeightedGroupSource(output, weights, ids, experts.num_experts)
            self.grouped_output = True
        self.scratch = None
        self.router = router
        self.route_inputs = {}
        if router is not None and experts.plan.activation.outer_scale == "token":
            query = router.plan.query
            routing = replace(routing or fused_moe.RoutingSpec(),
                logits_dtype=router.dtype, score_func=query.score_func,
                renormalize=query.renormalize, routed_scaling_factor=query.routed_scaling_factor,
                has_correction_bias=query.has_correction_bias,
                has_image_correction_bias=query.has_image_correction_bias,
                has_image_mask=query.has_image_mask, has_valid_tokens=query.has_valid_tokens)
            self.route_inputs = dict(router_logits=router.logits,
                selected_logits=router.scratch.selected_logits, **router.options)
        if getattr(session, "deterministic_output", False):
            routing = replace(routing or fused_moe.RoutingSpec(), deterministic_output=True)
        integrated_query = router.plan.query if self.route_inputs else None
        invocation = FrozenMapping({**precision, "tuning_route_pattern": TUNING_WORKLOAD_VERSION,
            "tuning_route_source": "b12x",
            **({"tuning_execution": "cuda_graph"} if experts.has_csf_blocks else {})})
        self.scale_plan = fused_moe.plan_scale_expansion(
            experts, routes=ids.numel(), ids_dtype=ids.dtype, invocation=invocation,
        ) if experts.has_csf_blocks else None
        self.plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=source.shape[0], top_k=ids.shape[1],
                route_num_experts=experts.num_experts if self.route_inputs else 0,
                output_layout="routes" if output.ndim == 3 else "token",
                input_format="mxfp8" if self.prequantized_input else "bf16",
                reserve_sms=reserve_sms),
            scale_expansion=self.scale_plan, invocation=invocation, routing=routing,
            activation_mode=activation_mode,
        )
        route_input_templates = dict(self.route_inputs)
        scale_input_kwargs = {"a_scales": a_scales} if self.prequantized_input else {}

        def prepare_call(state):
            scratch = planned_scratch(state.scratch.scratch_specs(), workspace)
            self.scratch = scratch
            route_inputs = dict(route_input_templates)
            if route_inputs:
                route_inputs["router_logits"] = torch.zeros_like(route_inputs["router_logits"])
                route_inputs["selected_logits"] = torch.zeros_like(route_inputs["selected_logits"])
                if "num_valid_tokens" in route_inputs:
                    route_inputs["num_valid_tokens"] = torch.full_like(route_inputs["num_valid_tokens"], source.shape[0])
            binding = state.bind(a=source, topk_ids=torch.zeros_like(ids), topk_weights=torch.full_like(weights, 1 / ids.shape[1]),
                output=output, scratch=scratch, input_scales_static=True, **precision, **route_inputs, **scale_input_kwargs)
            return PreparedCall(run=lambda: state.run(binding), owners=prime_owners(workspace, scratch, binding))

        scale_requests = () if self.scale_plan is None else (self.scale_plan.request(
            name=f"{name}/scales",
            prepare_call=partial(_prepare_scale_expansion, ids=ids, experts=experts, workspace=workspace),
            benchmark_call=partial(moe_fixtures.scale_expansion_benchmark_call,
                source=source, experts=experts, top_k=ids.shape[1], session=session, name=name,
                allocate_router=RouterScratch.allocate, router_plan=router_plan,
                integrated_query=integrated_query, output_template=output)),)
        declare(session, (*scale_requests, self.plan.request(name=name, prepare_call=prepare_call,
            dependencies=tuple(request.name for request in scale_requests),
            benchmark_call=partial(moe_fixtures.benchmark_call, source=source, experts=experts,
                top_k=ids.shape[1], session=session, name=name, workspace=workspace,
                allocate_router=RouterScratch.allocate, router_plan=router_plan, precision=precision,
                integrated_query=integrated_query, output_template=output, a_scales=a_scales)),))

        def finalize():
            self.scratch = planned_scratch(self.plan.scratch_specs(), workspace)
            self.binding = fused_moe.bind(self.plan, a=source, topk_ids=ids, topk_weights=weights,
                output=output, scratch=self.scratch, input_scales_static=True, **precision,
                **route_input_templates, **scale_input_kwargs)

        register_finalizer(session, finalize, workspace=workspace)

    def functional(self, *, session):
        """Keep prepared kernels and allocate routed outputs and scratch in the forward."""
        if self.output is not None:
            if self.experts.has_csf_blocks and not isinstance(self.preparation_arena, ScratchArena):
                raise ValueError("functional compressed experts require an arena preparation-release boundary")
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.integrated_routing = bool(self.route_inputs)
            self.output = self.output_source = self.source = self.a_scales = None
            if self.router is not None:
                self.router.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self):
        from b12x.moe.fused_moe._binding_ops import (
            release_scale_templates, release_weight_views, scale_buffers,
            supports_a4_init_shared, supports_a4_prequant, supports_prequant_mxfp8,
        )

        specs = self.plan.scratch_specs()
        if len(specs) != 1 or specs[0].dtype != torch.uint8:
            raise ValueError("functional experts require one prepared byte workspace")
        self.workspace_nbytes = specs[0].nbytes
        self.scale_inputs, storage = scale_buffers(self.binding)
        self.scale_layouts = tuple((tuple(t.shape), t.stride(), t.dtype) for t in storage)
        self.accepts_prequant_mxfp8 = (
            not self.integrated_routing and supports_prequant_mxfp8(self.plan, self.output_layout[0][0])
        )
        self.accepts_a4_init_shared = (
            not self.integrated_routing
            and not getattr(self, "prequantized_input", False)
            and not getattr(self, "grouped_output", False)
            and bool(getattr(self, "precision", {}).get("a4_prefill"))
            and supports_a4_init_shared(self.plan, self.output_layout[0][0])
        )
        self.accepts_a4_prequant = (
            self.accepts_a4_init_shared
            and supports_a4_prequant(self.plan, self.output_layout[0][0])
        )
        self.a4_input_gscale = (
            self.experts._impl.a1_gscale
            if self.accepts_a4_prequant
            else None
        )
        release_weight_views(self.experts._impl)
        if self.experts.has_csf_blocks and self.preparation_arena is not None:
            self.preparation_arena.register_preparation_release(
                partial(release_scale_templates, self.experts, self.plan))
        self.scratch = self.binding = None
        self.route_inputs = {}
        self.preparation_arena = None

    def route(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        if self.output is None:
            if self.integrated_routing:
                return self.router.empty_routes()
            return self.router(logits, image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        if self.route_inputs:
            if logits is not self.router.logits:
                raise ValueError("integrated expert routing requires the prepared logit storage")
        else:
            self.router(logits)

    def __call__(self, source=None, ids=None, weights=None, *, router_logits=None, selected_logits=None,
                 image_mask=None, num_valid_tokens=None, prequant_a_values=None, prequant_a_scales=None,
                 a_scales=None, shared_projected=None, shared_gate=None, output_init=None):
        if self.output is None:
            from b12x.moe.fused_moe._binding_ops import (
                prepared_moe_mxfp8_out, prepared_moe_out, prepared_moe_prequant_out,
                prepared_moe_shared_out, prepared_routed_moe_out,
            )

            if source is None or ids is None or weights is None:
                raise ValueError("functional experts require source, expert IDs, and route weights")
            shape, stride, dtype = self.output_layout
            output = (
                output_init
                if output_init is not None
                else torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            )
            scratch = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            storage = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                       for shape, stride, dtype in self.scale_layouts]
            if self.integrated_routing:
                if router_logits is None or selected_logits is None:
                    raise ValueError("integrated experts require router logits and selected-logit destinations")
                options = self.router.runtime_options(image_mask=image_mask, num_valid_tokens=num_valid_tokens)
                prepared_routed_moe_out(source, router_logits, selected_logits, weights, ids, output,
                    scratch, self.scale_inputs, storage, self.plan.handle,
                    options.get("correction_bias"), options.get("image_correction_bias"),
                    options.get("image_mask"), options.get("num_valid_tokens"), False)
            elif getattr(self, "prequantized_input", False):
                if a_scales is None:
                    raise ValueError("prequantized functional experts require a_scales")
                prepared_moe_mxfp8_out(source, a_scales, weights, ids, output, scratch, self.scale_inputs, storage,
                    self.plan.handle, True, None, None, None, None, None, False,
                    self.precision.get("a4_prefill"))
            elif a_scales is not None:
                raise ValueError("a_scales requires prequantized MXFP8 expert preparation")
            elif output_init is not None:
                prepared_moe_shared_out(source, weights, ids, None, None, output, scratch,
                    self.scale_inputs, storage, self.plan.handle, True, None, None, None, None, None, False,
                    self.precision.get("a4_prefill"), prequant_a_values, prequant_a_scales, True)
            elif shared_projected is not None and shared_gate is not None:
                prepared_moe_shared_out(source, weights, ids, shared_projected, shared_gate, output, scratch,
                    self.scale_inputs, storage, self.plan.handle, True, None, None, None, None, None, False,
                    self.precision.get("a4_prefill"), prequant_a_values, prequant_a_scales, False)
            elif prequant_a_values is not None and prequant_a_scales is not None:
                prepared_moe_prequant_out(source, prequant_a_values, prequant_a_scales, weights, ids, output,
                    scratch, self.scale_inputs, storage, self.plan.handle, True, None, None, None, None, None,
                    False, self.precision.get("a4_prefill"))
            else:
                prepared_moe_out(source, weights, ids, output, scratch, self.scale_inputs, storage,
                    self.plan.handle, True, None, None, None, None, None, False,
                    self.precision.get("a4_prefill"))
            if self.grouped_output:
                from ignition.components.collectives import WeightedGroupSource

                return WeightedGroupSource(output, weights, ids, self.num_experts)
            return output
        fused_moe.run(binding=self.binding)
        return self.output


