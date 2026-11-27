# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint NVFP4 DFlash2 body arithmetic and mutable graph replay."""

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.recipes.test_qwen38_dense_dflash_cuda import DRAFT, TARGET, relative_error, rms, rotary

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires assigned CUDA GPU and Qwen DFlash2 checkpoint",
)


def decoded_nvfp4(weight):
    from hyperflare_recipes.components.weights import _NVFP4_E2M1_VALUES

    values = weight.values
    n, packed_k = values.shape
    padded_k = packed_k * 2
    lut = torch.tensor(_NVFP4_E2M1_VALUES, dtype=torch.float32, device=values.device)
    low = values & 0x0F
    high = (values >> 4) & 0x0F
    nibbles = torch.stack((low, high), dim=-1).reshape(n, padded_k)
    mags = lut[(nibbles & 0x07).long()]
    signs = torch.where((nibbles & 0x08) != 0, -1.0, 1.0)
    unpacked = (mags * signs).reshape(n, padded_k // 16, 16)

    # Unswizzle NVFP4 scale_mma from CuTe's 6D strided MMA view (32, 4, n_tiles, 4, k_tiles, 1)
    # or flat F8_128x4 storage [n_tiles, k_tiles, 32, 4, 4] back to [n, padded_k // 16].
    rows_padded = ((n + 127) // 128) * 128
    cols_padded = ((padded_k // 16 + 3) // 4) * 4
    scale_fp8 = weight.scale_mma.view(torch.float8_e4m3fn)
    if scale_fp8.ndim == 6:
        unswizzled = scale_fp8.permute(2, 1, 0, 4, 3, 5).reshape(rows_padded, cols_padded)[:n, :padded_k // 16]
    else:
        swizzled = scale_fp8.reshape(rows_padded // 128, cols_padded // 4, 32, 4, 4)
        unswizzled = swizzled.permute(0, 3, 2, 1, 4).reshape(rows_padded, cols_padded)[:n, :padded_k // 16]
    gain = weight.global_scale.float().reshape(())
    reconstructed = unpacked * (unswizzled.float() * gain).unsqueeze(-1)
    return reconstructed.reshape(n, padded_k)[:, :weight.in_features].bfloat16()


def projection_reference(projection, source):
    return F.linear(source.float(), decoded_nvfp4(projection.weight).float()).bfloat16()


def check(actual, expected):
    error = relative_error(actual, expected)
    assert error < 0.015, error
    return error


def replay(graph):
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()
    graph.replay()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    for name in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
        assert before[name] == after[name], name


@pytest.fixture(scope="module")
def weights():
    from hyperflare_recipes.components.dflash2_weights import DraftWeights
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
    from hyperflare_recipes.recipes.qwen38_dense.draft_config import load as load_draft

    if not all((path / "config.json").is_file() for path in (TARGET, DRAFT)):
        pytest.skip("requires pinned Qwen3.8-27B target and DFlash2 checkpoints")
    target = ModelConfig.load(TARGET)
    config = replace(target, draft=load_draft(DRAFT, target))
    shard = TensorParallelShard(0, 1)
    return SimpleNamespace(
        config=config,
        shard=shard,
        draft=DraftWeights.load(DRAFT, config.draft, "cuda:0", shard, body_quantization="nvfp4"),
    )


@torch.no_grad()
def test_nvfp4_checkpoint_body_geometry_and_preserved_weights(weights):
    from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight
    from safetensors import safe_open

    draft = weights.draft
    with safe_open(DRAFT / "model.safetensors", framework="pt", device="cpu") as source:
        def exact(actual, name):
            assert actual.dtype == torch.bfloat16
            assert torch.equal(actual.cpu(), source.get_tensor(name)), name

        def geometry(actual, rows, columns):
            assert isinstance(actual, NVFP4LinearWeight)
            assert actual.activation_global_scale is None
            assert actual.global_scale_kind == "multiplier"
            assert (actual.out_features, actual.in_features) == (rows, columns)
            assert decoded_nvfp4(actual).shape == (rows, columns)

        geometry(draft.projection, 5120, 25600)
        geometry(draft.context_kv, 10240, 5120)
        exact(draft.hidden_norm, "hidden_norm.weight")
        exact(draft.norm, "norm.weight")
        for index, layer in enumerate(draft.layers):
            prefix = f"layers.{index}."
            for actual, rows, columns in (
                (layer.qkv, 6144, 5120),
                (layer.output, 5120, 4096),
                (layer.mlp.gate_up, 34816, 5120),
                (layer.mlp.down, 5120, 17408),
            ):
                geometry(actual, rows, columns)
            for actual, suffix in (
                (layer.query_norm, "self_attn.q_norm"),
                (layer.key_norm, "self_attn.k_norm"),
                (layer.input_norm, "input_layernorm"),
                (layer.post_attention_norm, "post_attention_layernorm"),
            ):
                exact(actual, prefix + suffix + ".weight")
            for name in ("attention_conv", "mlp_conv"):
                exact(getattr(layer, name)["base"], prefix + name + ".base_kernel")
                exact(getattr(layer, name)["projection"], prefix + name + ".kernel_projection.weight")
        for name, tensor in draft.selector.items():
            suffix = dict(
                projection="hidden_projection.weight",
                predecessor="predecessor_codebook",
                successor="successor_codebook",
            )[name]
            exact(tensor, "candidate_selector." + suffix)
        raw = source.get_tensor("fc.weight").cuda()
        err = relative_error(decoded_nvfp4(draft.projection), raw)
        assert err < 0.12, err


def _metadata(rows=1):
    from hyperflare_recipes.components.paged_batch import Metadata
    return Metadata.allocate(8 * rows, rows, 1, "cuda", samples=8 * rows)


def _set_metadata(batch, starts, lengths, states):
    rows = len(starts)
    batch.set(
        torch.tensor(starts, device="cuda"),
        torch.tensor(lengths, device="cuda", dtype=torch.int32),
        torch.tensor(states, device="cuda"),
        torch.zeros((rows, 1), device="cuda", dtype=torch.int32),
        torch.zeros((rows, 8), device="cuda", dtype=torch.int64),
        torch.tensor([rows], device="cuda", dtype=torch.int32),
    )


def _rings():
    return {
        f"draft{i}.{kind}": torch.zeros((3, 2048, 8, 128), device="cuda", dtype=torch.float8_e4m3fn)
        for i in range(5) for kind in ("key", "value")
    }


@torch.no_grad()
def test_nvfp4_context_and_layer_compiled_mutable_replay(weights):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.dflash2 import DraftAttention, DraftScratch, PreparedContext, _draft_templates
    from hyperflare_recipes.components.mlp import PreparedMLP
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from tests.components.dflash_readback_support import ProjectionReadback

    torch.manual_seed(5028)
    source = torch.randn((8, 5120), device="cuda", dtype=torch.bfloat16)
    ctx_source = torch.randn((16, 25600), device="cuda", dtype=torch.bfloat16)
    batch = _metadata(1)
    ctx_batch = _metadata(2)
    history = _rings()
    _set_metadata(batch, [17], [8], [1])
    _set_metadata(ctx_batch, [2047, 0], [8, 0], [1, 2])
    counts = torch.tensor([8, 0], device="cuda", dtype=torch.int32)
    arena = ScratchArena("cuda")
    layer = weights.draft.layers[0]
    with PreparationSession(device="cuda:0", autotune=False) as session:
        context = PreparedContext(
            weights, ctx_source, ctx_batch, SimpleNamespace(reserved_region=history.__getitem__),
            session=session, name="nvfp4.context", workspace=arena, runtime=None, coordinator=None,
        )
        projected_readback = torch.empty((16, 5120), dtype=torch.bfloat16, device="cuda")
        kv_readback = torch.empty((16, 10240), dtype=torch.bfloat16, device="cuda")
        context.project_kv = ProjectionReadback(context.project_kv, kv_readback, source=projected_readback)

        geometry = DraftScratch.allocate(weights.config.draft, weights.shard, 8, "cuda")
        scratch = _draft_templates(weights.config.draft, weights.shard, geometry, "cuda")
        attention = DraftAttention(
            0, layer, source, weights.config.draft, weights.shard, scratch, batch,
            SimpleNamespace(reserved_region=history.__getitem__), runtime=None, coordinator=None,
            session=session, name="nvfp4.attention0", workspace=arena,
        )
        mlp = PreparedMLP(
            source, layer.mlp, scratch.mlp.gate_up, scratch.mlp.intermediate, scratch.mlp.output,
            session=session, name="nvfp4.mlp0", workspace=arena, activation_mode="a16",
        )
        attention.functional()
        mlp.functional(session=session)
        mlp.up_projection = ProjectionReadback(mlp.up_projection, scratch.mlp.gate_up)
        mlp.down_projection = ProjectionReadback(
            mlp.down_projection, scratch.mlp.output, source=scratch.mlp.intermediate,
        )
        arena.finalize()

        def body():
            context(ctx_source, counts, ctx_batch)
            projected, query, key, value = attention.project(source, batch)
            attended = attention.attend(query, key, value, batch)
            output = attention.reduce(attention.output(attended.flatten(1)))
            for dst, val in (
                (scratch.qkv, projected),
                (scratch.output, output),
            ):
                dst.copy_(val)
            mlp(source)

        forward = compile_forward(body)
        forward()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            forward()
        ctx_source.normal_()
        source.normal_()
        replay(graph)
        projected_expected = rms(projection_reference(context.project, ctx_source), weights.draft.hidden_norm)
        check(projected_readback, projected_expected)
        check(kv_readback, projection_reference(context.project_kv, projected_readback))
        check(scratch.qkv, projection_reference(attention.qkv, source))
        check(scratch.mlp.gate_up, projection_reference(mlp.up_projection, source))
        gate, up = scratch.mlp.gate_up.chunk(2, -1)
        check(scratch.mlp.intermediate, F.silu(gate) * up)
        check(scratch.mlp.output, projection_reference(mlp.down_projection, scratch.mlp.intermediate))
        graph.reset()
