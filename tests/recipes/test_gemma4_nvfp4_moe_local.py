# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Local Gemma 4 26B NVFP4 compatibility, offline SM121 compilation, and CUDA MoE parity/benchmark tests."""

from dataclasses import replace
import json
from pathlib import Path
import struct

import pytest
import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.bf16_experts import (
    _count_routes_kernel,
    _gelu_tanh,
    _init_bins_kernel,
    _scatter_routes_kernel,
    _scan_experts_kernel,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.gemma4.config import ModelConfig
from hyperflare_recipes.recipes.gemma4.moe import (
    PreparedMoE,
    _moe_nvfp4_stage1_kernel,
    _moe_nvfp4_stage2_kernel,
    _nvfp4_tile_config,
    geglu_moe_reference,
)
from hyperflare_recipes.recipes.gemma4.pool import continuation_layout, page_bytes
from hyperflare_recipes.recipes.gemma4.recipe import RECIPE
from hyperflare_recipes.recipes.gemma4.weights import (
    BF16ExpertsWeight,
    Gemma4WeightLoader,
    NVFP4ExpertsWeight,
)
from ignition import planning
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.frontend import prepare_frontend

import os
LOCAL_GEMMA4_26B = Path(os.environ.get("FLARE_TEST_GEMMA4_26B_SNAPSHOT") or "/nonexistent/gemma4-26b")
_CUDA_GATE = not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1")


def _gemma4_26b_raw() -> dict:
    layer_types = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(30)]
    ignore = [
        "lm_head",
        "model.embed_vision*",
        "model.vision_tower*",
        *(f"model.language_model.layers.{i}.router*" for i in range(30)),
    ]
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": True,
            "enable_moe_block": True,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 2816,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 2112,
            "moe_intermediate_size": 704,
            "num_experts": 128,
            "top_k_experts": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "num_hidden_layers": 30,
            "num_kv_shared_layers": 0,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "vocab_size": 262144,
            "layer_types": layer_types,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1_000_000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10_000.0,
                    "rope_type": "default",
                },
            },
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "config_groups": {
                "group_0": {
                    "input_activations": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                    "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                    "targets": ["Linear"],
                }
            },
            "ignore": ignore,
        },
    }


def _tiny_moe_config(*, hidden: int = 32, inter: int = 16, experts: int = 4, top_k: int = 2) -> ModelConfig:
    raw = _gemma4_26b_raw()
    raw["text_config"].update(
        hidden_size=hidden,
        intermediate_size=inter,
        moe_intermediate_size=inter,
        num_experts=experts,
        top_k_experts=top_k,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
    )
    raw["quantization_config"]["ignore"] = [
        "lm_head",
        "model.embed_vision*",
        "model.vision_tower*",
        "model.language_model.layers.0.router*",
        "model.language_model.layers.1.router*",
    ]
    return ModelConfig.from_dict(raw)


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    offset = 0
    header = {}
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    encoded = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + (b"\x00" * offset))


@pytest.mark.skipif(not LOCAL_GEMMA4_26B.is_dir(), reason="local Gemma-4 26B NVFP4 checkpoint absent")
def test_local_gemma4_26b_config_manifest_and_frontend():
    config = ModelConfig.load(LOCAL_GEMMA4_26B)
    assert config.architecture == "Gemma4ForConditionalGeneration"
    assert config.hidden == 2816
    assert config.text["intermediate_size"] == 2112
    assert config.moe_intermediate_size == 704
    assert config.num_experts == 128
    assert config.top_k_experts == 8
    assert config.num_layers == 30
    assert config.enable_moe and config.attention_k_eq_v
    assert config.ple_dim == 0
    assert config.first_kv_shared_layer == 30

    manifest = inspect_indexed_checkpoint(LOCAL_GEMMA4_26B)
    assert manifest.index_path is None
    assert len(manifest.shards) == 1
    assert "model.language_model.embed_tokens.weight" in manifest.tensors
    assert "model.language_model.norm.weight" in manifest.tensors

    loader = Gemma4WeightLoader(manifest, "cpu", config=config, shard=TensorParallelShard(0, 1))
    selected = loader._selected_names()
    assert not any(name.startswith(("model.vision_tower.", "model.embed_vision.")) for name in selected)
    assert any(name.startswith("model.language_model.layers.0.moe.experts.0.") for name in selected)

    for layer_idx in range(config.num_layers):
        prefix = f"model.language_model.layers.{layer_idx}"
        assert f"{prefix}.router.proj.weight" in manifest.tensors
        assert manifest.tensors[f"{prefix}.router.proj.weight"].shape == (128, 2816)
        assert manifest.tensors[f"{prefix}.router.proj.weight"].dtype == "BF16"
        assert manifest.tensors[f"{prefix}.mlp.down_proj.weight"].shape == (2816, 1056)
        assert manifest.tensors[f"{prefix}.mlp.down_proj.weight"].dtype == "U8"
        for expert_idx in (0, 63, 127):
            for proj, w_shape, s_shape in (
                ("gate_proj", (704, 1408), (704, 176)),
                ("up_proj", (704, 1408), (704, 176)),
                ("down_proj", (2816, 352), (2816, 44)),
            ):
                base = f"{prefix}.moe.experts.{expert_idx}.{proj}"
                assert manifest.tensors[f"{base}.weight"].shape == w_shape
                assert manifest.tensors[f"{base}.weight"].dtype == "U8"
                assert manifest.tensors[f"{base}.weight_scale"].shape == s_shape
                assert manifest.tensors[f"{base}.weight_scale"].dtype == "F8_E4M3"
                assert manifest.tensors[f"{base}.weight_scale_2"].dtype == "F32"

    frontend = prepare_frontend(LOCAL_GEMMA4_26B, eos_token_ids=[1, 106, 50])
    assert frontend["eos_token_ids"] == [1, 106, 50]
    assert frontend["tokenizer"]["bos_token"] == "<bos>"


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_unpinned_local_26b_directory_resolves_exact_rank_costs_and_assistant(tmp_path, monkeypatch, world_size):
    (tmp_path / "config.json").write_text(json.dumps(_gemma4_26b_raw()))
    _write_minimal_safetensors(
        tmp_path / "model.safetensors",
        {"model.language_model.norm.weight": ("BF16", [2816], 2816 * 2)},
    )

    resolved = resolve(str(tmp_path))
    assert resolved.recipe is RECIPE
    assert resolved.directory == tmp_path.resolve()

    config = ModelConfig.load(tmp_path)
    gpus = tuple(
        planning.Gpu(i, "NVIDIA GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1))
        for i in range(world_size)
    )
    params = replace(resolved.recipe.parameters, max_concurrency=4)
    plan = planning.fit(resolved.recipe, resolved.checkpoint, gpus, parameters=params, reserve_bytes=0)

    shard = TensorParallelShard(0, world_size)
    expected_row_bytes = continuation_layout(config, shard).row_bytes
    expected_page_bytes = page_bytes(config, shard)
    ctx = plan.parameter_context
    adjusted = plan.parameters.adjust_rank_costs(
        resolved.recipe.costs(world_size, plan.speculation, resolved.checkpoint), ctx
    )
    assert adjusted.state_row_bytes == expected_row_bytes
    assert adjusted.page_bytes == expected_page_bytes

    available = plan.supply_bytes - plan.fixed_bytes
    assert plan.pages == max(available // expected_page_bytes, plan.minimum_pages)

    if world_size == 1:
        seen = {}

        def fake_prepare(snapshot, prep_config, *, progress, core_storage):
            seen.update(snapshot=snapshot, config=prep_config)
            return "prepared"

        import huggingface_hub

        monkeypatch.setattr("hyperflare_recipes.recipes.gemma4.bootstrap.prepare", fake_prepare)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: f"/hub/{repo}")
        assert resolved.recipe.prepare(
            tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None, core_storage=None
        ) == "prepared"
        assert seen["config"].draft_checkpoint == "/hub/google/gemma-4-26B-A4B-it-assistant"


@pytest.mark.skipif(not LOCAL_GEMMA4_26B.is_dir(), reason="local Gemma-4 26B NVFP4 checkpoint absent")
def test_local_gemma4_26b_directory_plan_fit_on_gb10():
    resolved = resolve(str(LOCAL_GEMMA4_26B))
    assert resolved.recipe is RECIPE
    assert resolved.cached(LOCAL_GEMMA4_26B)
    gpu = planning.Gpu(0, "NVIDIA GB10", "GPU-0", 128 << 30, 120 << 30, (12, 1))
    params = replace(resolved.recipe.parameters, max_concurrency=4, speculation=None)
    plan = planning.fit(resolved.recipe, resolved.checkpoint, (gpu,), parameters=params, reserve_bytes=0)
    assert plan.fits
    # Must match 26B page_bytes (14,417,920), not E2B fallback (1,179,648).
    expected_page_bytes = 14_417_920
    available = plan.supply_bytes - plan.fixed_bytes
    assert plan.pages == max(available // expected_page_bytes, plan.minimum_pages)


class _DummySession:
    def flush(self):
        pass


@pytest.mark.parametrize("expert_subpath", ["experts", "moe.experts"])
def test_gemma4_weight_loader_loads_both_nvfp4_expert_prefixes_on_cpu(expert_subpath):
    config = _tiny_moe_config(hidden=32, inter=16, experts=2, top_k=2)
    prefix = "model.language_model.layers.0"
    sources = {}
    for e in range(config.num_experts):
        for proj, out_d, in_d in (
            ("gate_proj", 16, 32),
            ("up_proj", 16, 32),
            ("down_proj", 32, 16),
        ):
            base = f"{prefix}.{expert_subpath}.{e}.{proj}"
            sources[f"{base}.weight"] = torch.full((out_d, in_d // 2), 0x21 + e, dtype=torch.uint8)
            sources[f"{base}.weight_scale"] = torch.ones((out_d, in_d // 16), dtype=torch.float8_e4m3fn)
            sources[f"{base}.weight_scale_2"] = torch.tensor(0.25 * (e + 1), dtype=torch.float32)

    class _FakeManifest:
        tensors = sources

    loader = Gemma4WeightLoader(_FakeManifest(), "cpu", config=config, shard=TensorParallelShard(0, 1))
    loader._session = _DummySession()
    loader._sources = sources
    loader._copy = lambda dst, src, *, numeric=True: dst.copy_(src)

    loaded = loader._load_experts(prefix)
    assert isinstance(loaded, NVFP4ExpertsWeight)
    assert loaded.gate_up_weight.shape == (2, 32, 16)
    assert loaded.gate_up_scale.shape == (2, 32, 2)
    assert loaded.gate_up_scale_2.shape == (2, 2)
    assert loaded.down_weight.shape == (2, 32, 8)
    assert loaded.down_scale.shape == (2, 32, 1)
    assert loaded.down_scale_2.shape == (2,)
    assert torch.all(loaded.gate_up_weight[0] == 0x21)
    assert torch.all(loaded.gate_up_weight[1] == 0x22)
    assert torch.allclose(loaded.gate_up_scale_2[1], torch.tensor([0.5, 0.5]))
    assert torch.allclose(loaded.down_scale_2, torch.tensor([0.25, 0.5]))


@pytest.mark.parametrize("expert_subpath", ["experts", "moe.experts"])
def test_gemma4_weight_loader_loads_both_bf16_fused_expert_prefixes_on_cpu(expert_subpath):
    config = _tiny_moe_config(hidden=32, inter=16, experts=2, top_k=2)
    prefix = "model.language_model.layers.0"
    sources = {
        f"{prefix}.{expert_subpath}.gate_up_proj": torch.randn((2, 32, 32), dtype=torch.bfloat16),
        f"{prefix}.{expert_subpath}.down_proj": torch.randn((2, 32, 16), dtype=torch.bfloat16),
    }

    class _FakeManifest:
        tensors = sources

    loader = Gemma4WeightLoader(_FakeManifest(), "cpu", config=config, shard=TensorParallelShard(0, 1))
    loader._session = _DummySession()
    loader._sources = sources
    loader._copy = lambda dst, src, *, numeric=True: dst.copy_(src)

    loaded = loader._load_experts(prefix)
    assert isinstance(loaded, BF16ExpertsWeight)
    assert torch.equal(loaded.gate_up_proj, sources[f"{prefix}.{expert_subpath}.gate_up_proj"])
    assert torch.equal(loaded.down_proj, sources[f"{prefix}.{expert_subpath}.down_proj"])


def test_nvfp4_tile_config_and_offline_sm121_ptx_compilation():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    assert _nvfp4_tile_config(1) == (16, 64, 64, 128, 4, 3)
    assert _nvfp4_tile_config(64) == (16, 64, 64, 128, 4, 3)
    assert _nvfp4_tile_config(65) == (64, 64, 128, 128, 8, 3)
    assert _nvfp4_tile_config(4096) == (64, 64, 128, 128, 8, 3)

    target = GPUTarget("cuda", 121, 64)
    sig1 = {
        "source": "*bf16",
        "gate_up_weight": "*u8",
        "gate_up_scale": "*fp8e4nv",
        "gate_up_scale_2": "*fp32",
        "sorted_pair_ids": "*i32",
        "tile_expert_ids": "*i32",
        "intermediate": "*bf16",
    }
    sig2 = {
        "intermediate": "*bf16",
        "down_weight": "*u8",
        "down_scale": "*fp8e4nv",
        "down_scale_2": "*fp32",
        "top_k_weights": "*fp32",
        "sorted_pair_ids": "*i32",
        "tile_expert_ids": "*i32",
        "routed_out": "*bf16",
    }
    for tokens in (1, 512):
        tile_m, tile_n_s1, tile_n_s2, tile_k, num_warps, num_stages = _nvfp4_tile_config(tokens)
        c1 = triton.compile(
            ASTSource(
                fn=_moe_nvfp4_stage1_kernel,
                signature=sig1,
                constexprs={
                    "TOP_K": 8,
                    "HIDDEN": 2816,
                    "INTER": 704,
                    "TILE_M": tile_m,
                    "TILE_N": tile_n_s1,
                    "TILE_K": tile_k,
                },
                attrs={(i,): [["tt.divisibility", 16]] for i in range(len(sig1))},
            ),
            target=target,
            options={"num_warps": num_warps, "num_stages": num_stages},
        )
        c2 = triton.compile(
            ASTSource(
                fn=_moe_nvfp4_stage2_kernel,
                signature=sig2,
                constexprs={
                    "HIDDEN": 2816,
                    "INTER": 704,
                    "TILE_M": tile_m,
                    "TILE_N": tile_n_s2,
                    "TILE_K": tile_k,
                },
                attrs={(i,): [["tt.divisibility", 16]] for i in range(len(sig2))},
            ),
            target=target,
            options={"num_warps": num_warps, "num_stages": num_stages},
        )
        assert "mma.sync" in c1.asm["ptx"]
        assert "mma.sync" in c2.asm["ptx"]
        assert c1.metadata.shared <= 99 * 1024
        assert c2.metadata.shared <= 99 * 1024


# ---------------------------------------------------------------------------
# CUDA parity, graph-capture zero-alloc replay, and speedup microbenchmarks
# ---------------------------------------------------------------------------


def _make_nvfp4_moe_fixture(
    device: torch.device,
    *,
    hidden: int = 2816,
    inter: int = 704,
    num_experts: int = 128,
    top_k: int = 8,
    seed: int = 42,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    config = _tiny_moe_config(hidden=hidden, inter=inter, experts=num_experts, top_k=top_k)
    gate_up_weight = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device, generator=gen)
    gate_up_scale = (torch.rand((num_experts, 2 * inter, hidden // 16), device=device, generator=gen) * 1.5 + 0.25).to(torch.float8_e4m3fn)
    gate_up_scale_2 = (torch.rand((num_experts, 2), device=device, generator=gen) * 0.02 + 0.005).to(torch.float32)
    down_weight = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device, generator=gen)
    down_scale = (torch.rand((num_experts, hidden, inter // 16), device=device, generator=gen) * 1.5 + 0.25).to(torch.float8_e4m3fn)
    down_scale_2 = (torch.rand((num_experts,), device=device, generator=gen) * 0.02 + 0.005).to(torch.float32)
    experts = NVFP4ExpertsWeight(
        gate_up_weight=gate_up_weight,
        gate_up_scale=gate_up_scale,
        gate_up_scale_2=gate_up_scale_2,
        down_weight=down_weight,
        down_scale=down_scale,
        down_scale_2=down_scale_2,
    )
    weights = {
        "pre_feedforward_layernorm_2": (torch.randn(hidden, device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16),
        "post_feedforward_layernorm_2": (torch.randn(hidden, device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16),
        "router_scale": (torch.randn(hidden, device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16),
        "per_expert_scale": (torch.rand(num_experts, device=device, generator=gen) * 0.5 + 0.75).to(torch.bfloat16),
        "router_proj": (torch.randn(num_experts, hidden, device=device, generator=gen) * 0.5).to(torch.bfloat16),
        "experts": experts,
    }
    return config, weights


def _prepare_functional_moe(config, weights, tokens: int, device: torch.device):
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    session = RecordedPreparationSession(
        device=device,
        checkpoint=f"gemma4-nvfp4-moe-t{tokens}",
        workload_schema="gemma4",
        numerical_policy="default",
    )
    session.__enter__()
    arena = ScratchArena(device)
    session.register_scratch(arena)
    source = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
    valid = torch.tensor([tokens], dtype=torch.int32, device=device)
    examples = {}
    moe = PreparedMoE(
        weights,
        config,
        source,
        valid,
        session=session,
        name=f"gemma4_moe_t{tokens}",
        workspace=arena,
        examples=examples,
    )
    moe.functional(session=session)
    session.tune(show_progress=False)
    arena.release_preparation()
    session.freeze()
    return moe, session


@pytest.mark.skipif(_CUDA_GATE, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize(
    "tokens,valid_tokens",
    [
        (1, 1),
        (8, 8),
        (8, 3),
        (128, 97),
        (512, 512),
    ],
)
@torch.no_grad()
def test_cuda_nvfp4_moe_parity_decode_and_prefill(tokens, valid_tokens):
    device = torch.device("cuda:0")
    config, weights = _make_nvfp4_moe_fixture(device)
    moe, session = _prepare_functional_moe(config, weights, tokens, device)
    try:
        gen = torch.Generator(device=device).manual_seed(100 + tokens)
        residual = (torch.randn((tokens, config.hidden), device=device, generator=gen) * 0.5).to(torch.bfloat16)
        valid = torch.tensor([valid_tokens], dtype=torch.int32, device=device)
        actual = moe(residual, num_valid_tokens=valid)
        torch.cuda.synchronize(device)

        ref = geglu_moe_reference(
            residual[:valid_tokens],
            pre_norm_weight=weights["pre_feedforward_layernorm_2"],
            post_norm_weight=weights["post_feedforward_layernorm_2"],
            router_scale=weights["router_scale"],
            per_expert_scale=weights["per_expert_scale"],
            router_proj_weight=weights["router_proj"],
            experts=weights["experts"],
            top_k=config.top_k_experts,
            eps=config.rms_norm_eps,
        )
        assert actual.shape == (tokens, config.hidden)
        assert actual.dtype == torch.bfloat16
        assert torch.isfinite(actual).all()

        act_valid = actual[:valid_tokens].float()
        ref_valid = ref.float()
        diff = act_valid - ref_valid
        max_abs = diff.abs().max().item()
        rel_l2 = (diff.norm() / ref_valid.norm().clamp_min(1e-6)).item()
        cos = torch.nn.functional.cosine_similarity(act_valid.flatten(), ref_valid.flatten(), dim=0).item()
        assert cos > 0.999, f"tokens={tokens} valid={valid_tokens}: cosine={cos:.6f}, rel_l2={rel_l2:.5f}, max_abs={max_abs:.4f}"
        assert rel_l2 < 2e-2, f"tokens={tokens} valid={valid_tokens}: rel_l2={rel_l2:.5f}, max_abs={max_abs:.4f}"
        assert max_abs < 0.15, f"tokens={tokens} valid={valid_tokens}: max_abs={max_abs:.4f}, cos={cos:.6f}"
        if valid_tokens < tokens:
            assert torch.count_nonzero(actual[valid_tokens:]) == 0
    finally:
        session.__exit__(None, None, None)


@pytest.mark.skipif(_CUDA_GATE, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("tokens", [8, 512])
@torch.no_grad()
def test_cuda_nvfp4_moe_graph_capture_zero_alloc_replay(tokens):
    device = torch.device("cuda:0")
    config, weights = _make_nvfp4_moe_fixture(device)
    moe, session = _prepare_functional_moe(config, weights, tokens, device)
    try:
        static_in = torch.randn((tokens, config.hidden), dtype=torch.bfloat16, device=device) * 0.5
        static_valid = torch.tensor([tokens], dtype=torch.int32, device=device)

        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            _ = moe(static_in, num_valid_tokens=static_valid)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            static_out = moe(static_in, num_valid_tokens=static_valid)
        stream.synchronize()

        fresh_in = torch.randn((tokens, config.hidden), dtype=torch.bfloat16, device=device) * 0.5
        static_in.copy_(fresh_in)
        torch.cuda.synchronize(device)
        mem_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        mem_after = torch.cuda.memory_allocated(device)
        assert mem_after == mem_before, f"CUDA graph replay allocated {mem_after - mem_before} bytes"

        eager_out = moe(fresh_in, num_valid_tokens=static_valid)
        torch.cuda.synchronize(device)
        assert torch.equal(static_out, eager_out)
    finally:
        session.__exit__(None, None, None)


@triton.jit
def _legacy_dequant_e2m1(nibble):
    mag = nibble & 7
    sign = tl.where(nibble >= 8, -1.0, 1.0)
    mag_f = mag.to(tl.float32)
    val = tl.where(
        mag <= 4,
        0.5 * mag_f,
        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
    )
    return val * sign


@triton.jit
def _legacy_nvfp4_stage1_kernel(
    source,
    gate_up_weight,
    gate_up_scale,
    gate_up_scale_2,
    sorted_pair_ids,
    tile_expert_ids,
    intermediate,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    tile_id = tl.program_id(0)
    n_id = tl.program_id(1)
    expert = tl.load(tile_expert_ids + tile_id).to(tl.int64)
    if expert < 0:
        return
    m_offs = tl.arange(0, TILE_M)
    n_offs = n_id * TILE_N + tl.arange(0, TILE_N)
    n_mask = n_offs < INTER
    pairs = tl.load(sorted_pair_ids + tile_id * TILE_M + m_offs).to(tl.int64)
    m_mask = pairs >= 0
    tokens = tl.where(m_mask, pairs // TOP_K, 0)

    gate_acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    up_acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    HALF_K: tl.constexpr = TILE_K // 2
    PACKED_H: tl.constexpr = HIDDEN // 2
    SCALE_H: tl.constexpr = HIDDEN // 16

    w_base = gate_up_weight + expert * (2 * INTER) * PACKED_H
    s_base = gate_up_scale + expert * (2 * INTER) * SCALE_H
    g_gate = tl.load(gate_up_scale_2 + expert * 2).to(tl.float32)
    g_up = tl.load(gate_up_scale_2 + expert * 2 + 1).to(tl.float32)
    j_offs = tl.arange(0, HALF_K)

    for k_start in range(0, HIDDEN, TILE_K):
        k_even = k_start + 2 * j_offs
        k_odd = k_even + 1
        x_even = tl.load(
            source + tokens[:, None] * HIDDEN + k_even[None, :],
            mask=m_mask[:, None] & (k_even[None, :] < HIDDEN),
            other=0.0,
        )
        x_odd = tl.load(
            source + tokens[:, None] * HIDDEN + k_odd[None, :],
            mask=m_mask[:, None] & (k_odd[None, :] < HIDDEN),
            other=0.0,
        )
        byte_offs = (k_start // 2) + j_offs
        scale_offs = (k_start // 16) + (j_offs // 8)
        byte_mask = (byte_offs[:, None] < PACKED_H) & n_mask[None, :]

        packed_gate = tl.load(w_base + n_offs[None, :] * PACKED_H + byte_offs[:, None], mask=byte_mask, other=0)
        scale_gate = tl.load(s_base + n_offs[None, :] * SCALE_H + scale_offs[:, None], mask=byte_mask, other=0.0).to(tl.float32) * g_gate
        gate_acc += tl.dot(x_even, (_legacy_dequant_e2m1(packed_gate & 0x0F) * scale_gate).to(tl.bfloat16))
        gate_acc += tl.dot(x_odd, (_legacy_dequant_e2m1(packed_gate >> 4) * scale_gate).to(tl.bfloat16))

        packed_up = tl.load(w_base + (INTER + n_offs)[None, :] * PACKED_H + byte_offs[:, None], mask=byte_mask, other=0)
        scale_up = tl.load(s_base + (INTER + n_offs)[None, :] * SCALE_H + scale_offs[:, None], mask=byte_mask, other=0.0).to(tl.float32) * g_up
        up_acc += tl.dot(x_even, (_legacy_dequant_e2m1(packed_up & 0x0F) * scale_up).to(tl.bfloat16))
        up_acc += tl.dot(x_odd, (_legacy_dequant_e2m1(packed_up >> 4) * scale_up).to(tl.bfloat16))

    gate_val = _gelu_tanh(gate_acc.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    up_val = up_acc.to(tl.bfloat16).to(tl.float32)
    out = (gate_val * up_val).to(tl.bfloat16)
    safe_pairs = tl.where(m_mask, pairs, 0)
    tl.store(intermediate + safe_pairs[:, None] * INTER + n_offs[None, :], out, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _legacy_nvfp4_stage2_kernel(
    intermediate,
    down_weight,
    down_scale,
    down_scale_2,
    top_k_weights,
    sorted_pair_ids,
    tile_expert_ids,
    routed_out,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    tile_id = tl.program_id(0)
    n_id = tl.program_id(1)
    expert = tl.load(tile_expert_ids + tile_id).to(tl.int64)
    if expert < 0:
        return
    m_offs = tl.arange(0, TILE_M)
    n_offs = n_id * TILE_N + tl.arange(0, TILE_N)
    n_mask = n_offs < HIDDEN
    pairs = tl.load(sorted_pair_ids + tile_id * TILE_M + m_offs).to(tl.int64)
    m_mask = pairs >= 0
    safe_pairs = tl.where(m_mask, pairs, 0)

    acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    HALF_K: tl.constexpr = TILE_K // 2
    PACKED_I: tl.constexpr = INTER // 2
    SCALE_I: tl.constexpr = INTER // 16

    w_base = down_weight + expert * HIDDEN * PACKED_I
    s_base = down_scale + expert * HIDDEN * SCALE_I
    g_down = tl.load(down_scale_2 + expert).to(tl.float32)
    j_offs = tl.arange(0, HALF_K)

    for k_start in range(0, INTER, TILE_K):
        k_even = k_start + 2 * j_offs
        k_odd = k_even + 1
        x_even = tl.load(intermediate + safe_pairs[:, None] * INTER + k_even[None, :], mask=m_mask[:, None] & (k_even[None, :] < INTER), other=0.0)
        x_odd = tl.load(intermediate + safe_pairs[:, None] * INTER + k_odd[None, :], mask=m_mask[:, None] & (k_odd[None, :] < INTER), other=0.0)
        byte_offs = (k_start // 2) + j_offs
        scale_offs = (k_start // 16) + (j_offs // 8)
        byte_mask = (byte_offs[:, None] < PACKED_I) & n_mask[None, :]
        packed_down = tl.load(w_base + n_offs[None, :] * PACKED_I + byte_offs[:, None], mask=byte_mask, other=0)
        scale_down = tl.load(s_base + n_offs[None, :] * SCALE_I + scale_offs[:, None], mask=byte_mask, other=0.0).to(tl.float32) * g_down
        acc += tl.dot(x_even, (_legacy_dequant_e2m1(packed_down & 0x0F) * scale_down).to(tl.bfloat16))
        acc += tl.dot(x_odd, (_legacy_dequant_e2m1(packed_down >> 4) * scale_down).to(tl.bfloat16))

    weights = tl.load(top_k_weights + safe_pairs, mask=m_mask, other=0.0).to(tl.float32)
    out = (acc.to(tl.bfloat16).to(tl.float32) * weights[:, None]).to(tl.bfloat16)
    tl.store(routed_out + safe_pairs[:, None] * HIDDEN + n_offs[None, :], out, mask=m_mask[:, None] & n_mask[None, :])


@pytest.mark.skipif(_CUDA_GATE, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("tokens", [1, 8, 512, 4096])
@torch.no_grad()
def test_cuda_nvfp4_moe_microbenchmark_and_parity(tokens):
    device = torch.device("cuda:0")
    hidden, inter, num_experts, top_k = 2816, 704, 128, 8
    _, weights = _make_nvfp4_moe_fixture(device, hidden=hidden, inter=inter, num_experts=num_experts, top_k=top_k)
    experts: NVFP4ExpertsWeight = weights["experts"]
    gen = torch.Generator(device=device).manual_seed(777 + tokens)
    moe_input = (torch.randn((tokens, hidden), device=device, generator=gen) * 0.5).to(torch.bfloat16)
    router_logits = torch.randn((tokens, num_experts), device=device, generator=gen)
    top_w, top_idx = torch.topk(torch.softmax(router_logits, dim=-1), k=top_k, dim=-1)
    top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).reshape(-1).to(torch.float32)
    top_idx = top_idx.reshape(-1).to(torch.int32)
    valid = torch.tensor([tokens], dtype=torch.int32, device=device)
    total_pairs = tokens * top_k

    def run_variant(stage1_fn, stage2_fn, tile_m, tile_n1, tile_n2, tile_k, num_warps, num_stages):
        max_tiles = min(total_pairs, triton.cdiv(total_pairs, tile_m) + num_experts)
        max_padded = max_tiles * tile_m
        counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
        starts = torch.zeros(num_experts, dtype=torch.int32, device=device)
        tcounts = torch.zeros(num_experts, dtype=torch.int32, device=device)
        ranks = torch.zeros(total_pairs, dtype=torch.int32, device=device)
        sorted_ids = torch.zeros(max_padded, dtype=torch.int32, device=device)
        tile_eids = torch.zeros(max_tiles, dtype=torch.int32, device=device)
        inter_buf = torch.zeros((total_pairs, inter), dtype=torch.bfloat16, device=device)
        out_buf = torch.zeros((total_pairs, hidden), dtype=torch.bfloat16, device=device)
        init_cap = max(max_padded, max_tiles, num_experts)
        opts = {"num_warps": num_warps}
        if num_stages is not None:
            opts["num_stages"] = num_stages

        def step():
            _init_bins_kernel[(triton.cdiv(init_cap, 256), 1, 1)](
                counts, tile_eids, sorted_ids, num_experts, max_tiles, max_padded, 256, num_warps=4
            )
            _count_routes_kernel[(triton.cdiv(total_pairs, 256), 1, 1)](
                top_idx, valid, counts, ranks, top_k, total_pairs, 256, num_warps=4
            )
            _scan_experts_kernel[(1, 1, 1)](counts, starts, tcounts, num_experts, tile_m, num_warps=4)
            _scatter_routes_kernel[(triton.cdiv(total_pairs, 256), 1, 1)](
                top_idx, valid, ranks, starts, sorted_ids, tile_eids, top_k, total_pairs, tile_m, 256, num_warps=4
            )
            stage1_fn[(max_tiles, triton.cdiv(inter, tile_n1), 1)](
                moe_input, experts.gate_up_weight, experts.gate_up_scale, experts.gate_up_scale_2,
                sorted_ids, tile_eids, inter_buf, top_k, hidden, inter, tile_m, tile_n1, tile_k, **opts
            )
            stage2_fn[(max_tiles, triton.cdiv(hidden, tile_n2), 1)](
                inter_buf, experts.down_weight, experts.down_scale, experts.down_scale_2,
                top_w, sorted_ids, tile_eids, out_buf, hidden, inter, tile_m, tile_n2, tile_k, **opts
            )

        for _ in range(3):
            step()
        torch.cuda.synchronize(device)
        iters = 20 if tokens <= 512 else 10
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            step()
        end_ev.record()
        torch.cuda.synchronize(device)
        ms = start_ev.elapsed_time(end_ev) / iters
        reduced = out_buf.view(tokens, top_k, hidden).sum(dim=1)
        return reduced, ms

    tile_m, tile_n1, tile_n2, tile_k, num_warps, num_stages = _nvfp4_tile_config(tokens)
    opt_out, opt_ms = run_variant(
        _moe_nvfp4_stage1_kernel, _moe_nvfp4_stage2_kernel,
        tile_m, tile_n1, tile_n2, tile_k, num_warps, num_stages,
    )
    leg_out, leg_ms = run_variant(
        _legacy_nvfp4_stage1_kernel, _legacy_nvfp4_stage2_kernel,
        16, 64, 64, 64, 4, None,
    )

    diff = opt_out.float() - leg_out.float()
    cos = torch.nn.functional.cosine_similarity(opt_out.float().flatten(), leg_out.float().flatten(), dim=0).item()
    rel_l2 = (diff.norm() / leg_out.float().norm().clamp_min(1e-6)).item()
    max_abs = diff.abs().max().item()
    speedup = leg_ms / opt_ms
    print(
        f"\n[Gemma4-26B NVFP4 MoE M={tokens:4d}] legacy={leg_ms:.3f} ms  optimized={opt_ms:.3f} ms  "
        f"speedup={speedup:.2f}x  cos={cos:.6f}  rel_l2={rel_l2:.5f}  max_abs={max_abs:.4f}"
    )
    assert cos > 0.9995, f"M={tokens}: cosine={cos:.6f}, rel_l2={rel_l2:.5f}, max_abs={max_abs:.4f}"
    assert rel_l2 < 1.5e-2, f"M={tokens}: rel_l2={rel_l2:.5f}, max_abs={max_abs:.4f}"


def test_draft_weight_loader_allows_unquantized_bf16_draft():
    from hyperflare_recipes.recipes.gemma4.weights import DraftWeightLoader

    class _FakeManifest:
        tensors = {}

    loader = DraftWeightLoader(_FakeManifest(), "cpu", config=None, shard=TensorParallelShard(0, 1))
    assert loader.quantization == {}


def test_gemma4_sampling_defaults_allow_greedy_top_k_one():
    ranges = RECIPE.sampling_defaults.ranges
    assert ranges["top_k"].min == 1
    assert ranges["top_k"].max == 64
    assert ranges["temperature"].min <= 0.1
    assert ranges["temperature"].max >= 1.0
