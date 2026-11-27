"""Prepared BF16 and fused Tensor-FP8 head gates with explicit gate row strides."""

import math

import torch
import triton
import triton.language as tl
from b12x.norm.hyperconnection import api as hyperconnection
from b12x.preparation import PreparedCall

from hyperflare_recipes.fixtures.hyperconnection import HyperconnectionBenchmarkInputs
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, warmup_triton
from ignition.preparation.tuning import benchmark_resource, declare

_HEAD_GATE_FP8_CONFIG = triton.Config({}, num_warps=4)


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


@triton.autotune(configs=[_HEAD_GATE_FP8_CONFIG], key=[])
@triton.jit(do_not_specialize_on_alignment=["gate_stride"])
def _head_gate_fp8(Values, Gates, Output, Fp8Scale, gate_stride,
                   COLS: tl.constexpr, BLOCK_C: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = col < COLS
    values = tl.load(Values + row * COLS + col, mask=mask, other=0.0).to(tl.float32)
    gates = tl.load(Gates + row * gate_stride + col, mask=mask, other=0.0).to(tl.float32)
    # Match BF16 gate sigmoid and product rounding before calibrated FP8 quantization.
    gate_sig = tl.sigmoid(gates).to(tl.bfloat16).to(tl.float32)
    gated = (values * gate_sig).to(tl.bfloat16)
    scale = tl.load(Fp8Scale)
    quantized = tl.minimum(tl.maximum(tl.div_rn(gated.to(tl.float32), scale), -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Output + row * COLS + col, quantized, mask=mask)


class PreparedHeadGate:
    def __init__(self, values, gates, *, session, name):
        if (values.ndim != 3 or values.dtype != torch.bfloat16 or not values.is_contiguous()
                or gates.shape != values.shape[:2] or gates.dtype != values.dtype
                or gates.device != values.device or gates.stride(1) != 1
                or gates.stride(0) < gates.shape[1]):
            raise ValueError("head gates require contiguous BF16 values and matching strided gate rows")
        value_start, gate_start = values.data_ptr(), gates.data_ptr()
        gate_bytes = ((gates.shape[0] - 1) * gates.stride(0) + gates.shape[1]) * gates.element_size()
        if value_start < gate_start + gate_bytes and gate_start < value_start + values.numel() * values.element_size():
            raise ValueError("head gate logits must not overlap mutable values")
        self.values, self.gates = values, gates
        self.plan = hyperconnection.plan(hyperconnection.Caps(device=values.device,
            max_tokens=values.shape[0], streams=values.shape[1], hidden_size=values.shape[2],
            lowrank=1, dtype=values.dtype),
            invocation={"operation": "head_gate", "gate_stride": gates.stride(0)})

        def benchmark(state):
            operands = benchmark_resource(session, ("head_gate", name),
                lambda: HyperconnectionBenchmarkInputs("head_gate", (values, gates, values)))
            v, g, _ = operands.arguments
            return PreparedCall(run=lambda: state.launch(v, g, v), output=v,
                                produce=operands.produce, owners=(operands,))

        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(values, gates, values)),
            benchmark_call=benchmark),))

    def functional(self, *, session):
        """Consume forward-local values and gates with the prepared row strides."""
        del session
        self.values = self.gates = None
        return self

    def __call__(self, values=None, gates=None):
        values = self.values if values is None else values
        gates = self.gates if gates is None else gates
        if values is None or gates is None:
            raise ValueError("head gate requires values and gates")
        torch.ops.b12x.hyperconnection_head_gate(values, gates, self.plan.handle)
        return values


class PreparedHeadGateFP8:
    """Apply BF16 sigmoid head gating and write calibrated Tensor-FP8 activations in one launch."""

    def __init__(self, values, gates, output, fp8_input_scale, *, session=None, name=None):
        del session, name
        if (values.ndim != 2 or values.shape[0] <= 0 or values.shape[1] <= 0
                or values.dtype != torch.bfloat16 or not values.is_contiguous()
                or gates.shape != values.shape or gates.dtype != torch.bfloat16
                or gates.device != values.device or gates.stride(1) != 1
                or gates.stride(0) < values.shape[1]
                or output.shape != values.shape or output.dtype != torch.float8_e4m3fn
                or not output.is_contiguous() or output.device != values.device):
            raise ValueError("FP8 head gate requires 2D contiguous BF16 values, strided BF16 gates, "
                             "and matching contiguous FP8 output")
        rows, cols = values.shape
        fp8_scale = _prepare_fp8_scale(fp8_input_scale, values.device)
        out_start = output.data_ptr()
        out_end = out_start + output.numel() * output.element_size()
        for other in (values, gates, fp8_scale):
            other_start = other.data_ptr()
            if other.ndim == 2:
                other_bytes = ((other.shape[0] - 1) * other.stride(0) + other.shape[1]) * other.element_size()
            else:
                other_bytes = other.numel() * other.element_size()
            if out_start < other_start + other_bytes and other_start < out_end:
                raise ValueError("FP8 head gate output must not overlap values, gates, or scale")
        block_c = min(256, max(128, triton.next_power_of_2(cols)))
        self.input_shape = (rows, cols)
        self.device = values.device
        self.fp8_scale = fp8_scale
        self.args = (values, gates, output, fp8_scale, gates.stride(0))
        self.grid = (rows, triton.cdiv(cols, block_c), 1)
        self.options = {"COLS": cols, "BLOCK_C": block_c}
        self.compiled = warmup_triton(_head_gate_fp8.fn, self.args, self.grid,
                                      num_warps=_HEAD_GATE_FP8_CONFIG.num_warps, **self.options)

    def functional(self, *, session=None):
        """Release preparation buffers and allocate FP8 output inside the traced forward."""
        del session
        self.args = None
        return self

    def __getstate__(self):
        state = dict(self.__dict__)
        state["compiled"] = None
        return state

    def __call__(self, values=None, gates=None):
        args = self.args
        if args is None:
            if values is None or gates is None:
                raise ValueError("functional FP8 head gate requires values and gates")
            if (values.ndim != 2 or tuple(values.shape) != self.input_shape
                    or values.dtype != torch.bfloat16 or not values.is_contiguous()
                    or values.device != self.device
                    or gates.shape != values.shape or gates.dtype != torch.bfloat16
                    or gates.device != values.device or gates.stride(1) != 1
                    or gates.stride(0) < values.shape[1]):
                raise ValueError("FP8 head gate operands differ from the prepared BF16 geometry")
            output = torch.empty(self.input_shape, dtype=torch.float8_e4m3fn, device=values.device)
            args = (values, gates, output, self.fp8_scale, gates.stride(0))
        else:
            if (values is None) != (gates is None):
                raise ValueError("FP8 head gate requires both values and gates when overriding bound operands")
            output = args[2]
            if values is not None:
                if (values.ndim != 2 or tuple(values.shape) != self.input_shape
                        or values.dtype != torch.bfloat16 or not values.is_contiguous()
                        or values.device != self.device
                        or gates.shape != values.shape or gates.dtype != torch.bfloat16
                        or gates.device != values.device or gates.stride(1) != 1
                        or gates.stride(0) < values.shape[1]):
                    raise ValueError("FP8 head gate operands differ from the prepared BF16 geometry")
                args = (values, gates, output, self.fp8_scale, gates.stride(0))
        compiled = None if torch.compiler.is_compiling() else self.compiled
        launch_triton(_head_gate_fp8, compiled, args, self.grid, **self.options)
        return output
