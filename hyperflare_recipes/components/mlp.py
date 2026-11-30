# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared SwiGLU MLPs using b12x projections and caller-owned buffers."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.gemm.blockscaled._quantize import _pack_e2m1x2, _scale_offset
from b12x.norm import hyperconnection
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, warmup_triton
from ignition.preparation.tuning import declare

_SWIGLU_NVFP4_CONFIG = triton.Config({}, num_warps=4)


@triton.autotune(configs=[_SWIGLU_NVFP4_CONFIG], key=[])
@triton.jit
def _swiglu_nvfp4_kernel(
    GateUp,
    SharedGate,
    OutValues,
    OutScales,
    GlobalScale,
    WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROUND_SILU: tl.constexpr,
    HAS_SHARED_GATE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    col = blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = col < WIDTH
    base = row * (2 * WIDTH)
    gate = tl.load(GateUp + base + col, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    up = tl.load(GateUp + base + WIDTH + col, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    silu = gate * tl.sigmoid(gate)
    if ROUND_SILU:
        silu = silu.to(tl.bfloat16).to(tl.float32)
    act = (silu * up).to(tl.bfloat16).to(tl.float32)
    if HAS_SHARED_GATE:
        g_logit = tl.load(SharedGate + row * GATE_STRIDE).to(tl.float32) * GATE_SCALE
        sig = tl.sigmoid(g_logit).to(tl.bfloat16).to(tl.float32)
        act = (act * sig).to(tl.bfloat16).to(tl.float32)

    groups: tl.constexpr = WIDTH // 16
    local_groups: tl.constexpr = BLOCK_C // 16
    x_pairs = tl.reshape(act, (local_groups, 8, 2))
    x_lo, x_hi = tl.split(x_pairs)
    amax = tl.max(tl.maximum(tl.abs(x_lo), tl.abs(x_hi)), 1)
    g = tl.load(GlobalScale)
    sf = (amax * (1.0 / 6.0) * g).to(tl.float8e4nv)
    eff = sf.to(tl.float32) * tl.div_rn(1.0, g)
    inv = tl.where(eff == 0.0, 0.0, tl.div_rn(1.0, eff))
    packed = _pack_e2m1x2(x_lo * inv[:, None], x_hi * inv[:, None])

    pair_col = blk * (BLOCK_C // 2) + tl.arange(0, BLOCK_C // 2)
    tl.store(
        OutValues + row * (WIDTH // 2) + pair_col,
        tl.reshape(packed, (BLOCK_C // 2,)),
        mask=pair_col < (WIDTH // 2),
    )
    group = blk * local_groups + tl.arange(0, local_groups)
    sf_byte = sf.to(tl.uint8, bitcast=True)
    tl.store(
        OutScales + _scale_offset(tl.program_id(0), group, groups),
        sf_byte,
        mask=group < groups,
    )


class _PreparedSwiGLUNVFP4:
    """Fused SwiGLU activation and swizzled NVFP4 quantization for down_proj."""

    def __init__(
        self,
        gate_up,
        out_values,
        out_scales,
        global_scale,
        alpha,
        *,
        width,
        round_silu,
        shared_gate_example=None,
        shared_gate_scale: float = 1.0,
    ):
        rows = int(gate_up.shape[0])
        block_c = min(512, max(128, triton.next_power_of_2(width)))
        # Ensure BLOCK_C divides WIDTH or masks cleanly with multiple-of-16 width.
        if width % block_c != 0:
            block_c = 128
        self.val_shape = tuple(out_values.shape)
        self.sc_shape = tuple(out_scales.shape)
        self.global_scale = global_scale
        self.alpha = alpha
        self.has_shared_gate = shared_gate_example is not None
        self.gate_stride = int(shared_gate_example.stride(0)) if self.has_shared_gate else 1
        self.grid = (rows, triton.cdiv(width, block_c), 1)
        self.options = {
            "WIDTH": int(width),
            "BLOCK_C": int(block_c),
            "ROUND_SILU": bool(round_silu),
            "HAS_SHARED_GATE": bool(self.has_shared_gate),
            "GATE_STRIDE": int(self.gate_stride),
            "GATE_SCALE": float(shared_gate_scale),
        }
        gate_arg = shared_gate_example if self.has_shared_gate else gate_up
        args = (gate_up, gate_arg, out_values, out_scales, global_scale)
        self.compiled = warmup_triton(
            _swiglu_nvfp4_kernel.fn,
            args,
            self.grid,
            num_warps=_SWIGLU_NVFP4_CONFIG.num_warps,
            **self.options,
        )

    def __getstate__(self):
        state = dict(self.__dict__)
        state["compiled"] = None
        return state

    def __call__(self, gate_up, *, out_values=None, out_scales=None, shared_gate=None):
        from .rms_norm import NVFP4Encoded

        if out_values is None:
            out_values = torch.empty(self.val_shape, dtype=torch.uint8, device=gate_up.device)
        if out_scales is None:
            out_scales = torch.empty(self.sc_shape, dtype=torch.uint8, device=gate_up.device)
        if self.has_shared_gate:
            if shared_gate is None:
                raise ValueError("shared_gate is required when SwiGLU NVFP4 fuses shared expert gating")
            gate_arg = shared_gate
        else:
            gate_arg = gate_up
        args = (gate_up, gate_arg, out_values, out_scales, self.global_scale)
        compiled = None if torch.compiler.is_compiling() else self.compiled
        launch_triton(_swiglu_nvfp4_kernel, compiled, args, self.grid, **self.options)
        return NVFP4Encoded(out_values, out_scales, self.alpha)


@dataclass(frozen=True)
class MLPScratch:
    gate_up: torch.Tensor
    intermediate: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens, hidden, intermediate, device, *, buffers=None):
        if any(type(value) is not int or value <= 0 for value in (tokens, hidden, intermediate)):
            raise ValueError("MLP scratch dimensions must be positive integers")
        return cls(*((torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
                      if buffers is None else buffers.zeros((tokens, width), torch.bfloat16))
                     for width in (2 * intermediate, intermediate, hidden)))

    def rows(self, tokens):
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("MLP rows exceed scratch capacity")
        return MLPScratch(self.gate_up[:tokens], self.intermediate[:tokens], self.output[:tokens])


class PreparedMLP:
    """Dense or shared-expert MLP, including rank-local intermediate partitions.

    Gate/up projection rows are gate first, then up. The output is a partial
    hidden vector for sharded weights; the caller owns its collective reduction.
    All output and intermediate buffers must remain live through graph replay.
    """

    def __init__(self, source, weights: MLPWeights, gate_up, intermediate, output, *,
                 session, name, workspace, swiglu_limit=float("inf"), round_silu=True,
                 activation_mode="auto", gate_up_bias=None, down_bias=None, clamp_after_silu=False,
                 swiglu_alpha=1., swiglu_beta=0., encoded=None, encoded_nvfp4=None,
                 shared_gate_example=None, shared_gate_scale: float = 1.0):
        self.gate_up, self.intermediate, self.output = gate_up, intermediate, output
        self.swiglu_limit, self.round_silu = swiglu_limit, round_silu
        if source.ndim != 2 or intermediate.ndim != 2:
            raise ValueError("MLP input and intermediate must be matrices")
        tokens, hidden = source.shape
        width = intermediate.shape[1]
        for tensor, shape in ((source, (tokens, hidden)), (gate_up, (tokens, 2 * width)),
                              (intermediate, (tokens, width)), (output, (tokens, hidden))):
            if (tensor.dtype != torch.bfloat16 or tensor.shape != shape
                    or tensor.device != source.device or not tensor.is_contiguous()):
                raise ValueError("MLP buffers require contiguous BF16 storage with matching geometry and device")

        def projection(input, weight, out, suffix, bias, *, preencoded=None, preencoded_nvfp4=None):
            from hyperflare_recipes.components.block_fp8 import BlockFP8Projection, BlockFP8Weight

            if isinstance(weight, BlockFP8Weight):
                if bias is not None or preencoded is not None or preencoded_nvfp4 is not None:
                    raise ValueError("block-FP8 MLP projections do not support bias or preencoded MXFP8 inputs")
                return BlockFP8Projection(input, weight, out, session=session, name=f"{name}.{suffix}")
            if isinstance(weight, torch.Tensor):
                if preencoded is not None or preencoded_nvfp4 is not None:
                    raise ValueError("unquantized MLP projections do not support preencoded MXFP8 inputs")
                return UnquantizedProjection(input, weight, out, session=session, name=f"{name}.{suffix}", bias=bias)
            return QuantizedProjection(input, weight, out, session=session,
                                       name=f"{name}.{suffix}", workspace=workspace,
                                       activation_mode=activation_mode, bias=bias,
                                       encoded=preencoded, encoded_nvfp4=preencoded_nvfp4)

        self.up_projection = projection(source, weights.gate_up, gate_up, "gate_up", gate_up_bias,
                                        preencoded=encoded, preencoded_nvfp4=encoded_nvfp4)
        from b12x.gemm.blockscaled._linear import NVFP4LinearWeight
        from .rms_norm import NVFP4Encoded, nvfp4_scale_storage_size

        self.swiglu_nvfp4 = None
        self._swiglu_nvfp4_bufs = None
        use_swiglu_nvfp4 = (
            not getattr(session, "deterministic_output", False)
            and isinstance(weights.down, NVFP4LinearWeight)
            and weights.down.activation_global_scale is not None
            and down_bias is None
            and swiglu_limit == float("inf")
            and swiglu_alpha == 1.0
            and swiglu_beta == 0.0
            and tokens >= 2048
            and tokens % 128 == 0
            and width % 128 == 0
            and isinstance(source.device, torch.device)
            and source.device.type == "cuda"
            and not sm103.is_sm103(source.device)
            and torch.cuda.get_device_capability(source.device) in ((12, 0), (12, 1))
            and weights.down.in_features == weights.down.padded_in_features
            and weights.down.out_features % 16 == 0
        )
        if use_swiglu_nvfp4:
            scale_bytes = nvfp4_scale_storage_size(tokens, width)
            raw_u8 = intermediate.view(torch.uint8).reshape(-1)
            val_bytes = tokens * (width // 2)
            sc_start = ((val_bytes + 255) // 256) * 256
            val_buf = raw_u8[:val_bytes].view(tokens, width // 2)
            sc_buf = raw_u8[sc_start : sc_start + scale_bytes]
            alpha_val = persistent_copy(
                (1.0 / (weights.down.activation_global_scale * weights.down.global_scale)).reshape(1).contiguous()
            )
            record_numeric_tensor(alpha_val)
            enc_nvfp4 = NVFP4Encoded(val_buf, sc_buf, alpha_val)
            self.down_projection = projection(intermediate, weights.down, output, "down", down_bias,
                                              preencoded_nvfp4=enc_nvfp4)
            self.swiglu_nvfp4 = _PreparedSwiGLUNVFP4(
                gate_up, val_buf, sc_buf, weights.down.activation_global_scale, alpha_val,
                width=width, round_silu=round_silu, shared_gate_example=shared_gate_example,
                shared_gate_scale=shared_gate_scale,
            )
            self.fuses_shared_gate = bool(self.swiglu_nvfp4.has_shared_gate)
            self._swiglu_nvfp4_bufs = (val_buf, sc_buf)
            self.activation_plan = None
        else:
            self.fuses_shared_gate = False
            self.down_projection = projection(intermediate, weights.down, output, "down", down_bias)
            self.activation_plan = hyperconnection.plan(
                hyperconnection.Caps(device=source.device, max_tokens=tokens, hidden_size=width),
                invocation={"operation": "swiglu", "limit": swiglu_limit, "round_silu": round_silu,
                            "clamp_after_silu": clamp_after_silu,
                            "swiglu_alpha": swiglu_alpha, "swiglu_beta": swiglu_beta},
            )
            declare(session, (self.activation_plan.request(
                name=f"{name}.swiglu", prepare_call=lambda state: PreparedCall(
                    run=lambda: state.launch(gate_up, gate_up, intermediate),
                ),
            ),))
        self._functional_layout = None

    def functional(self, *, session):
        """Run the prepared MLP with compiler-local projection and activation outputs."""
        if self._functional_layout is None:
            self._functional_layout = (
                tuple(self.gate_up.shape), self.gate_up.stride(), self.gate_up.dtype,
                tuple(self.intermediate.shape), self.intermediate.stride(), self.intermediate.dtype,
                tuple(self.output.shape), self.output.stride(), self.output.dtype,
            )
            self.up_projection.functional(session=session)
            self.down_projection.functional(session=session)
            self.gate_up = self.intermediate = self.output = None
            self._swiglu_nvfp4_bufs = None
        return self

    def __call__(self, source, *, encoded_bases=None, encoded_nvfp4=None, shared_gate=None):
        up_kwargs = {}
        if encoded_bases is not None:
            up_kwargs["encoded_bases"] = encoded_bases
        if encoded_nvfp4 is not None:
            up_kwargs["encoded_nvfp4"] = encoded_nvfp4
            source_for_up = None
        else:
            source_for_up = source
        if self._functional_layout is not None:
            _, _, _, intermediate_shape, intermediate_stride, intermediate_dtype, _, _, _ = self._functional_layout
            gate_up = self.up_projection(source_for_up, **up_kwargs)
            if self.swiglu_nvfp4 is not None:
                enc = self.swiglu_nvfp4(gate_up, shared_gate=shared_gate)
                return self.down_projection(encoded_nvfp4=enc)
            intermediate = torch.empty_strided(intermediate_shape, intermediate_stride, dtype=intermediate_dtype,
                                               device=source.device)
            hyperconnection.run_swiglu(gate_up, limit=self.swiglu_limit,
                                      round_silu=self.round_silu, out=intermediate,
                                      plan=self.activation_plan)
            return self.down_projection(intermediate)
        self.up_projection(source_for_up, **up_kwargs)
        if self.swiglu_nvfp4 is not None:
            val_buf, sc_buf = self._swiglu_nvfp4_bufs
            enc = self.swiglu_nvfp4(self.gate_up, out_values=val_buf, out_scales=sc_buf, shared_gate=shared_gate)
            return self.down_projection(encoded_nvfp4=enc)
        hyperconnection.run_swiglu(self.gate_up, limit=self.swiglu_limit,
                                  round_silu=self.round_silu, out=self.intermediate,
                                  plan=self.activation_plan)
        return self.down_projection(self.intermediate)


class PreparedUngatedMLP:
    """Two projections with a BF16 ReLU-squared or SiLU intermediate."""

    def __init__(self, source, up_weight, down_weight, projected, intermediate, output, *,
                 activation, session, name, workspace, up_bias=None, down_bias=None):
        if activation not in ("relu2", "silu"):
            raise ValueError("ungated MLP activation must be relu2 or silu")
        if (source.ndim != 2 or projected.ndim != 2 or projected.shape != intermediate.shape
                or projected.shape[0] != source.shape[0] or output.shape[0] != source.shape[0]
                or any(t.dtype != torch.bfloat16 or t.device != source.device or not t.is_contiguous()
                       for t in (source, projected, intermediate, output))):
            raise ValueError("ungated MLP buffers require matching contiguous BF16 rows")
        self.activation, self.intermediate = activation, intermediate

        def projection(x, weight, y, suffix, bias):
            from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight

            if isinstance(weight, TensorFP8Weight):
                if bias is not None:
                    raise ValueError("tensor-FP8 MLP projections do not support bias")
                return TensorFP8Projection(x, weight, y, session=session, name=name + suffix)
            kwargs = dict(session=session, name=name + suffix, bias=bias)
            if isinstance(weight, torch.Tensor):
                return UnquantizedProjection(x, weight, y, **kwargs)
            return QuantizedProjection(x, weight, y, workspace=workspace, activation_mode="auto", **kwargs)

        self.up_projection = projection(source, up_weight, projected, ".up", up_bias)
        self.down_projection = projection(intermediate, down_weight, output, ".down", down_bias)
        if activation == "relu2":
            self.activation_plan = hyperconnection.plan(hyperconnection.Caps(device=source.device,
                max_tokens=source.shape[0], hidden_size=projected.shape[1]), invocation={"operation": "relu2"})
            declare(session, (self.activation_plan.request(name=name + ".relu2", prepare_call=lambda state:
                PreparedCall(run=lambda: state.launch(projected, projected, intermediate))),))

    def functional(self, *, session):
        """Keep the prepared arithmetic while allocating intermediate storage locally."""
        if self.intermediate is not None:
            self.intermediate_layout = (tuple(self.intermediate.shape), self.intermediate.stride(),
                                        self.intermediate.dtype)
            self.up_projection.functional(session=session)
            self.down_projection.functional(session=session)
            self.intermediate = None
        return self

    def __call__(self, source):
        value = self.up_projection(source)
        intermediate = self.intermediate
        if intermediate is None:
            shape, stride, dtype = self.intermediate_layout
            intermediate = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        intermediate.copy_(torch.relu(value).square() if self.activation == "relu2"
                           else torch.nn.functional.silu(value))
        return self.down_projection(intermediate)
