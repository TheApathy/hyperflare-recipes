# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-calibrated FP8 projections and allocation-stable graph replay."""

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection
from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires an explicitly assigned CUDA device")


@pytest.mark.parametrize("rows,columns", [(1, (32, 320)), (17, (32, 320)), (128, (32, 320)), (128, (0, 512))])
@pytest.mark.parametrize("shared", [False, True])
@torch.no_grad()
def test_tensor_fp8_calibration_survives_loading_and_replay(tmp_path, rows, columns, shared):
    from b12x.preparation import PreparationSession

    generator = torch.Generator().manual_seed(2741)
    values = torch.randn((256, 512), generator=generator).mul(20).to(torch.float8_e4m3fn)
    weight_scale, input_scale = .017, .031
    tensors = {"proj.weight": values, "proj.weight_scale": torch.tensor(weight_scale),
               "proj.input_scale": torch.tensor(input_scale)}
    save_file(tensors, str(tmp_path / "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.nbytes for t in tensors.values())},
        "weight_map": {name: "weights.safetensors" for name in tensors}}))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"proj": {"quant_algo": "FP8"}}}}))
    c0, c1 = columns
    with DirectWeightLoader(inspect_indexed_checkpoint(tmp_path), "cuda:0") as loader:
        weight = loader.load_linear("proj", rows=(128, 256), columns=columns)
        assert loader._session.torch_copy_bytes == 0
    source = torch.randn((rows, c1 - c0), generator=generator).mul(10).bfloat16()
    device_source = source.cuda()
    output = torch.empty((rows, 128), dtype=torch.bfloat16, device="cuda")
    staging = torch.empty(rows * 512, dtype=torch.uint8, device="cuda") if shared else None
    with PreparationSession(device=device_source.device, autotune=False, compile_workers=0) as session:
        projection = TensorFP8Projection(device_source, weight, output, session=session, name="tensor-fp8", staging=staging)
        assert projection.use_scaled_mm == (rows >= 128 and c1 - c0 == 512)
        if shared:
            assert projection.quantized.data_ptr() == staging.data_ptr()
        projection(device_source)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            projection(device_source)
        for factor in (1., -.5, 2.):
            device_source.copy_(source * factor)
            output.fill_(float("nan"))
            allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
            quantized = ((source * factor).float() / input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            expected = (quantized.float() @ values.float()[128:256, c0:c1].T) * (weight_scale * input_scale)
            torch.testing.assert_close(output.float().cpu(), expected, rtol=.015, atol=.03)


@torch.no_grad()
def test_tensor_fp8_mixed_group_fuses_identical_scales_only(tmp_path):
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
    from hyperflare_recipes.components.weights import GroupedLinearWeights

    g = torch.Generator().manual_seed(91)
    wa = torch.randn((128, 256), generator=g).to(torch.float8_e4m3fn)
    wb = torch.randn((64, 256), generator=g).to(torch.float8_e4m3fn)
    wc = torch.randn((64, 256), generator=g).to(torch.float8_e4m3fn)
    tensors = {
        "a.weight": wa, "a.weight_scale": torch.tensor(0.02), "a.input_scale": torch.tensor(0.03),
        "b.weight": wb, "b.weight_scale": torch.tensor(0.02), "b.input_scale": torch.tensor(0.03),
        "c.weight": wc, "c.weight_scale": torch.tensor(0.05), "c.input_scale": torch.tensor(0.03),
    }
    save_file(tensors, str(tmp_path / "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.nbytes for t in tensors.values())},
        "weight_map": {name: "weights.safetensors" for name in tensors}}))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {k: {"quant_algo": "FP8"} for k in ("a", "b", "c")}}}))
    with DirectWeightLoader(inspect_indexed_checkpoint(tmp_path), "cuda:0") as loader:
        fused = loader.load_mixed_linear_group(("a", "b"))
        assert isinstance(fused, TensorFP8Weight)
        assert fused.out_features == 192
        mixed = loader.load_mixed_linear_group(("a", "b", "c"))
        assert isinstance(mixed, GroupedLinearWeights)
        assert mixed.widths == (192, 64)


@pytest.mark.parametrize("rows", [8, 128])
@pytest.mark.parametrize("functional", [False, True])
@torch.no_grad()
def test_tensor_fp8_group_distinct_weight_scales_cuda_parity(tmp_path, rows, functional):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight

    g = torch.Generator().manual_seed(409)
    wa = torch.randn((256, 256), generator=g).mul(16).to(torch.float8_e4m3fn)
    wb = torch.randn((128, 256), generator=g).mul(16).to(torch.float8_e4m3fn)
    input_scale = 0.041
    ws_a, ws_b = 0.013, 0.029
    tensors = {
        "a.weight": wa, "a.weight_scale": torch.tensor(ws_a), "a.input_scale": torch.tensor(input_scale),
        "b.weight": wb, "b.weight_scale": torch.tensor(ws_b), "b.input_scale": torch.tensor(input_scale),
    }
    save_file(tensors, str(tmp_path / "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.nbytes for t in tensors.values())},
        "weight_map": {name: "weights.safetensors" for name in tensors}}))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"a": {"quant_algo": "FP8"}, "b": {"quant_algo": "FP8"}}}}))
    with DirectWeightLoader(inspect_indexed_checkpoint(tmp_path), "cuda:0") as loader:
        weight = loader.load_linear_group(("a", "b"))
    assert isinstance(weight, TensorFP8Weight)
    assert weight.per_block_scale is True
    assert torch.equal(weight.packed.values[:256].cpu().view(torch.uint8), wa.view(torch.uint8))
    assert torch.equal(weight.packed.values[256:].cpu().view(torch.uint8), wb.view(torch.uint8))

    source = torch.randn((rows, 256), generator=g).mul(8).bfloat16()
    device_source = source.cuda()
    output = torch.empty((rows, 384), dtype=torch.bfloat16, device="cuda")
    with PreparationSession(device=device_source.device, autotune=False, compile_workers=0) as session:
        projection = TensorFP8Projection(device_source, weight, output, session=session, name="tensor-fp8-per-block")
        if functional:
            projection.functional(session=session)
    assert projection.use_scaled_mm == (rows >= 128)
    actual = projection(device_source)
    torch.cuda.synchronize()
    quantized = (source.float() / input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    expected = torch.cat((
        (quantized.float() @ wa.float().T) * (ws_a * input_scale),
        (quantized.float() @ wb.float().T) * (ws_b * input_scale),
    ), dim=-1)
    torch.testing.assert_close(actual.float().cpu(), expected, rtol=.015, atol=.03)


@pytest.mark.parametrize("rows", [8, 128])
@pytest.mark.parametrize("functional", [False, True])
@torch.no_grad()
def test_tensor_fp8_group_epilogue_scales_cuda_parity(tmp_path, rows, functional):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight

    g = torch.Generator().manual_seed(512)
    wa = torch.randn((256, 256), generator=g).mul(16).to(torch.float8_e4m3fn)
    wb = torch.randn((128, 256), generator=g).mul(16).to(torch.float8_e4m3fn)
    input_scale = 0.041
    ws_a, ws_b = 0.013, 0.025
    tensors = {
        "a.weight": wa, "a.weight_scale": torch.tensor(ws_a), "a.input_scale": torch.tensor(input_scale),
        "b.weight": wb, "b.weight_scale": torch.tensor(ws_b), "b.input_scale": torch.tensor(input_scale),
    }
    save_file(tensors, str(tmp_path / "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.nbytes for t in tensors.values())},
        "weight_map": {name: "weights.safetensors" for name in tensors}}))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"a": {"quant_algo": "FP8"}, "b": {"quant_algo": "FP8"}}}}))
    with DirectWeightLoader(inspect_indexed_checkpoint(tmp_path), "cuda:0") as loader:
        weight = loader.load_linear_group(("a", "b"), epilogue_scales=True)
    assert isinstance(weight, TensorFP8Weight)
    assert weight.per_block_scale is False
    assert weight.partition_scale_ratios is not None
    assert weight.partition_scale_ratios[0] == 1.0
    assert weight.partition_scale_ratios[1] == pytest.approx(ws_b / ws_a, rel=1e-6)
    assert torch.equal(weight.packed.values[:256].cpu().view(torch.uint8), wa.view(torch.uint8))
    assert torch.equal(weight.packed.values[256:].cpu().view(torch.uint8), wb.view(torch.uint8))

    source = torch.randn((rows, 256), generator=g).mul(8).bfloat16()
    device_source = source.cuda()
    output = torch.empty((rows, 384), dtype=torch.bfloat16, device="cuda")
    with PreparationSession(device=device_source.device, autotune=False, compile_workers=0) as session:
        projection = TensorFP8Projection(device_source, weight, output, session=session, name="tensor-fp8-epilogue")
        if functional:
            projection.functional(session=session)
    assert projection.per_block_scale is False
    assert projection.use_scaled_mm == (rows >= 128)
    if rows >= 128:
        assert projection.unit_scale.shape == (1,)
        assert projection.output_scale.shape == (1,)
    actual = projection(device_source)
    torch.cuda.synchronize()
    part_a, part_b = actual.split((256, 128), dim=-1)
    rescaled = torch.cat((part_a.float(), part_b.float() * weight.partition_scale_ratios[1]), dim=-1)
    quantized = (source.float() / input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    expected = torch.cat((
        (quantized.float() @ wa.float().T) * (ws_a * input_scale),
        (quantized.float() @ wb.float().T) * (ws_b * input_scale),
    ), dim=-1)
    torch.testing.assert_close(rescaled.cpu(), expected, rtol=.015, atol=.03)
