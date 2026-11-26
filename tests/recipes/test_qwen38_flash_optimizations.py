# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Qwen3.8 Flash Next CSF scales, fused GDN/QSA, packed verification, and bench support."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.bench.observations import ObservationForward
from ignition.cli.bench import Settings as BenchSettings
from ignition.errors import UsageError
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    PromptLogprobsParameters,
    SpeculationParameters,
)
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.selection import BenchmarkSelection

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from hyperflare_recipes.recipes.qwen38 import attention as attention_mod
from hyperflare_recipes.recipes.qwen38 import bootstrap as bootstrap_mod
from hyperflare_recipes.recipes.qwen38 import decoder as decoder_mod
from hyperflare_recipes.recipes.qwen38 import dflash as dflash_mod
from hyperflare_recipes.recipes.qwen38 import recipe as recipe_mod
from hyperflare_recipes.recipes.qwen38 import speculative_model as speculative_mod
from hyperflare_recipes.recipes.qwen38 import weights as weights_mod


class _DummySession:
    def __init__(self):
        self.requests = []
        self.finalizers = []

    def declare(self, *args, **kwargs):
        self.requests.append((args, kwargs))

    def register_finalizer(self, fn, **kwargs):
        self.finalizers.append((fn, kwargs))


class _DummyPlan:
    def __init__(self, name="plan"):
        self.name = name
        self.handle = 7

    def request(self, **kwargs):
        return SimpleNamespace(**kwargs)

    def scratch_specs(self):
        return ()


def _gpu(capability=(12, 1), total_gib=128, free_gib=120):
    return planning.Gpu(
        0, "NVIDIA GB10" if capability == (12, 1) else "Test GPU", "GPU-test",
        total_gib << 30, free_gib << 30, capability,
    )


def _fake_manifest(*, has_csf=True, expert_scale_bytes=4_156_604_564, total_bytes=73_529_505_900):
    """Build a synthetic CheckpointManifest exercising CSF vs expanded scale accounting."""
    tensors = {}
    if has_csf:
        per_layer_csf = expert_scale_bytes // 48
        # 48 routed expert layers with CSF scale entries plus one remainder tensor.
        for layer in range(48):
            name = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj.nvfp4_csf_data"
            tensors[name] = SimpleNamespace(name=name, nbytes=per_layer_csf, component="decoder_experts")
        remainder = total_bytes - per_layer_csf * 48
        tensors["model.language_model.embed_tokens.weight"] = SimpleNamespace(
            name="model.language_model.embed_tokens.weight", nbytes=remainder, component="decoder",
        )
    else:
        tensors["model.language_model.embed_tokens.weight"] = SimpleNamespace(
            name="model.language_model.embed_tokens.weight", nbytes=total_bytes, component="decoder",
        )
    return SimpleNamespace(
        snapshot=Path("/tmp/fake-qwen38"),
        headers_sha256="h" * 64,
        metadata_sha256={"config.json": "c" * 64},
        tensors=tensors,
    )


# ---------------------------------------------------------------------------
# 1. CSF Expert Block Scale Compression & Memory Accounting
# ---------------------------------------------------------------------------


def test_csf_scale_compression_defaults_and_weights_bytes_savings():
    recipe = recipe_mod.RECIPE
    checkpoint = recipe.checkpoints[0]
    params_csf = recipe.parameters
    params_native = replace(params_csf, expert_scale_compression=ExpertScaleCompressionParameters(encoding=None))

    assert params_csf.expert_scale_compression == ExpertScaleCompressionParameters(encoding="csf")
    assert checkpoint.expansion_bytes == 3_393_142_636
    assert checkpoint.scale_compressed_device_bytes == {"csf": checkpoint.device_bytes}

    for world_size in (1, 2, 4):
        csf_bytes = recipe.weights_bytes(checkpoint, world_size, params_csf)
        native_bytes = recipe.weights_bytes(checkpoint, world_size, params_native)
        assert csf_bytes == -(-checkpoint.device_bytes // world_size)
        assert native_bytes == -(-(checkpoint.device_bytes + checkpoint.expansion_bytes) // world_size)
        assert native_bytes - csf_bytes == (
            -(-(checkpoint.device_bytes + checkpoint.expansion_bytes) // world_size)
            - (-(-checkpoint.device_bytes // world_size))
        )

    # Exact TP1 savings: 3,393,142,636 bytes (~3.16 GiB).
    assert (
        recipe.weights_bytes(checkpoint, 1, params_native)
        - recipe.weights_bytes(checkpoint, 1, params_csf)
        == 3_393_142_636
    )

    # Without learned speculation, draft bytes are excluded from CSF weights too.
    plain_csf = recipe.weights_bytes(checkpoint, 1, replace(params_csf, speculation=None))
    assert plain_csf == checkpoint.device_bytes - checkpoint.draft_bytes

    # With DFlash2, draft weights use DFlash2 WEIGHT_BYTES while keeping CSF savings.
    dflash_spec = replace(params_csf.speculation, method="dflash2")
    dflash_csf = recipe.weights_bytes(checkpoint, 1, replace(params_csf, speculation=dflash_spec))
    dflash_native = recipe.weights_bytes(checkpoint, 1, replace(params_native, speculation=dflash_spec))
    assert dflash_native - dflash_csf == 3_393_142_636
    assert dflash_csf == checkpoint.device_bytes - checkpoint.draft_bytes + recipe.speculative_methods["dflash2"].draft_bytes


def test_csf_scale_compression_falls_back_on_sm103_and_reclaims_gb10_plan_memory():
    recipe = recipe_mod.RECIPE
    checkpoint = recipe.checkpoints[0]
    params_csf = recipe.parameters
    params_native = replace(params_csf, expert_scale_compression=ExpertScaleCompressionParameters(encoding=None))

    gb10 = (_gpu((12, 1), total_gib=128, free_gib=120),)
    sm103 = (_gpu((10, 3), total_gib=192, free_gib=180),)

    csf_gb10 = planning.fit(recipe, checkpoint, gb10, parameters=params_csf)
    native_gb10 = planning.fit(recipe, checkpoint, gb10, parameters=params_native)

    assert native_gb10.weights_bytes - csf_gb10.weights_bytes == 3_393_142_636
    assert csf_gb10.pages > native_gb10.pages

    # When ParameterContext carries SM103 GPUs, adjust_weights_bytes keeps expanded scale bytes.
    base = recipe.base_weights_bytes(checkpoint, 1, params_csf.speculation)
    sm103_ctx = ParameterContext(
        recipe=recipe, checkpoint=checkpoint, root=params_csf, defaults=recipe.parameters,
        world_size=1, gpus=sm103,
    )
    gb10_ctx = ParameterContext(
        recipe=recipe, checkpoint=checkpoint, root=params_csf, defaults=recipe.parameters,
        world_size=1, gpus=gb10,
    )
    assert params_csf.adjust_weights_bytes(base, sm103_ctx) == base
    assert params_csf.adjust_weights_bytes(base, gb10_ctx) == base - checkpoint.expansion_bytes


def test_planned_weight_load_bytes_avoids_false_gb10_rejection():
    manifest = _fake_manifest(has_csf=True)
    shard1 = TensorParallelShard(0, 1)
    shard2 = TensorParallelShard(0, 2)

    csf_tp1 = decoder_mod.planned_weight_load_bytes(manifest, shard1, expert_scale_compression="csf", sm103=False)
    native_tp1 = decoder_mod.planned_weight_load_bytes(manifest, shard1, expert_scale_compression=None, sm103=False)
    sm103_tp1 = decoder_mod.planned_weight_load_bytes(manifest, shard1, expert_scale_compression="csf", sm103=True)

    # CSF keeps expert scales compressed and allocates only one shared layer-sized scale buffer + 2 GiB staging.
    one_layer_scales = 512 * (1280 * 160 + 2560 * 40)
    assert csf_tp1 == 73_529_505_900 + one_layer_scales + decoder_mod._WEIGHT_LOAD_STAGING_BYTES
    # Native and SM103 expand all 48 layers of expert block scales at load.
    assert native_tp1 == sm103_tp1
    assert native_tp1 - csf_tp1 > 3_000_000_000

    # A 128 GiB GB10 with ~80 GiB free must pass the CSF check (previously rejected by stored + 8 GiB = ~103 GiB).
    assert csf_tp1 < (80 << 30)

    # TP2 scales down per rank.
    csf_tp2 = decoder_mod.planned_weight_load_bytes(manifest, shard2, expert_scale_compression="csf", sm103=False)
    assert csf_tp2 < csf_tp1

    with pytest.raises(ValueError, match="expert scale compression"):
        decoder_mod.planned_weight_load_bytes(manifest, shard1, expert_scale_compression="bogus")


@pytest.mark.parametrize(
    "encoding,is_sm103,has_csf,expect_scratch",
    [
        ("csf", False, True, True),
        (None, False, True, False),
        ("csf", True, True, False),
        ("csf", False, False, False),
    ],
)
def test_model_weights_load_threads_scale_scratch_for_csf(
    monkeypatch, encoding, is_sm103, has_csf, expect_scratch,
):
    manifest = _fake_manifest(has_csf=has_csf, total_bytes=16 << 20, expert_scale_bytes=48 * 1024)
    sentinel_scratch = object()
    scratch_calls = []
    moe_scale_scratches = []

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3) if is_sm103 else (12, 1))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(decoder_mod, "device_memory_info", lambda device: (100 << 30, 128 << 30))
    monkeypatch.setattr(decoder_mod, "allocated_tensor_bytes", lambda device: 0)
    monkeypatch.setattr(decoder_mod, "allocate_expert_scale_scratch", lambda device, *, shard: (
        scratch_calls.append((device, shard)) or sentinel_scratch
    ))

    class _FakeLoader:
        def __init__(self, *args, **kwargs):
            self.allocated_bytes = 1234

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_tensors(self, paths, extents=None, *, temporary=False):
            return [torch.zeros((8, 8), dtype=torch.bfloat16) for _ in paths]

        def load_tensor(self, name):
            return torch.zeros((8, 8), dtype=torch.bfloat16)

        def load_sharded_rows(self, name, **kwargs):
            return torch.zeros((4, 8), dtype=torch.bfloat16)

        def load_gdn_projections(self, prefix):
            return {"in_proj_qkvzba": object(), "out_proj": object()}

        def load_qsa_projections(self, prefix):
            return {"qgkv_proj": object(), "o_proj": object(), "indexer.index_qk_proj": object()}

        def load_vision_projections(self):
            return {}

    def _fake_moe_load(loader, layer, *, force_decode_a16=False, scale_scratch=None):
        moe_scale_scratches.append(scale_scratch)
        return SimpleNamespace(
            layer=layer,
            router=torch.zeros((8, 8), dtype=torch.bfloat16),
            shared=SimpleNamespace(gate=torch.zeros((1, 8), dtype=torch.bfloat16)),
        )

    def _hc():
        return SimpleNamespace(
            hc_norm=SimpleNamespace(weight=None),
            input_mix_weight_down=SimpleNamespace(weight=None),
            input_mix_weight_up=SimpleNamespace(weight=None),
            block_inject_weight=None,
        )

    class _FakeTree:
        def __init__(self):
            layers = []
            for idx in range(48):
                layer = SimpleNamespace(
                    linear_attn=SimpleNamespace(
                        A_log=None, dt_bias=None,
                        conv1d=SimpleNamespace(weight=None),
                        norm=SimpleNamespace(weight=None),
                        num_k_heads=16, num_v_heads=48, conv_dim=10240,
                    ),
                    self_attn=SimpleNamespace(
                        q_norm=SimpleNamespace(weight=None),
                        k_norm=SimpleNamespace(weight=None),
                        indexer=SimpleNamespace(
                            q_layernorm=SimpleNamespace(weight=None),
                            k_layernorm=SimpleNamespace(weight=None),
                        ),
                    ),
                    attn_hyper_connection=_hc(),
                    mlp_hyper_connection=_hc(),
                    mlp=SimpleNamespace(
                        gate=SimpleNamespace(weight=None),
                        shared_expert_gate=SimpleNamespace(weight=None),
                    ),
                )
                if idx == 1:
                    layer.ple = SimpleNamespace(
                        key_proj=SimpleNamespace(weight=None),
                        value_proj=SimpleNamespace(weight=None),
                        conv1d=SimpleNamespace(weight=None),
                        norm_key=SimpleNamespace(weight=None),
                        norm_query=SimpleNamespace(weight=None),
                        norm_conv=SimpleNamespace(weight=None),
                    )
                layers.append(layer)
            self.model = SimpleNamespace(
                language_model=SimpleNamespace(
                    embed_tokens=SimpleNamespace(weight=None),
                    hyper_connection_mixer=_hc(),
                    layers=layers,
                ),
                visual=SimpleNamespace(named_parameters=lambda: ()),
            )
            self.lm_head = SimpleNamespace(weight=None)

        def get_submodule(self, path):
            cur = self
            for part in path.split("."):
                cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
            return cur

    monkeypatch.setattr(decoder_mod, "create_model_tree", lambda m: _FakeTree())
    monkeypatch.setattr(decoder_mod, "QwenWeightLoader", _FakeLoader)
    monkeypatch.setattr(decoder_mod.QwenMoeWeights, "load", staticmethod(_fake_moe_load))
    monkeypatch.setattr(decoder_mod, "packed_down_projection", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder_mod, "VisionWeights", SimpleNamespace(load=staticmethod(lambda *a, **kw: SimpleNamespace())))

    loaded = decoder_mod.ModelWeights.load(
        manifest, torch.device("cuda", 0), shard=TensorParallelShard(0, 1),
        expert_scale_compression=encoding,
    )
    assert len(loaded.layers) == 48
    assert len(moe_scale_scratches) == 48
    if expect_scratch:
        assert len(scratch_calls) == 1
        assert all(value is sentinel_scratch for value in moe_scale_scratches)
    else:
        assert scratch_calls == []
        assert all(value is None for value in moe_scale_scratches)


def test_model_weights_load_rejects_insufficient_free_memory(monkeypatch):
    manifest = _fake_manifest(has_csf=True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
    monkeypatch.setattr(decoder_mod, "device_memory_info", lambda device: (50 << 30, 128 << 30))
    with pytest.raises(MemoryError, match="free CUDA bytes"):
        decoder_mod.ModelWeights.load(
            manifest, torch.device("cuda", 0), shard=TensorParallelShard(0, 1),
            expert_scale_compression="csf",
        )


def test_identity_separates_csf_and_study_widths():
    manifest = _fake_manifest()
    base = bootstrap_mod.PreparationConfig(parameters=recipe_mod.RECIPE.parameters)
    native = bootstrap_mod.PreparationConfig(
        parameters=replace(
            recipe_mod.RECIPE.parameters,
            expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
        )
    )
    dflash_params = replace(
        recipe_mod.RECIPE.parameters,
        max_concurrency=1,
        speculation=replace(recipe_mod.RECIPE.speculation, method="dflash2", draft_tokens=7),
    )
    study_selection = BenchmarkSelection(
        batches=(1,), contexts=(8192,), width=8, speculation_study=True, study_widths=(8,),
    )
    dflash_cfg = bootstrap_mod.PreparationConfig(parameters=dflash_params, draft_snapshot=Path("draft"))
    study_cfg = bootstrap_mod.PreparationConfig(
        parameters=dflash_params, draft_snapshot=Path("draft"), benchmark_selection=study_selection,
    )
    draft = SimpleNamespace(text={"hidden_size": 2560, "block_size": 8})

    assert bootstrap_mod._identity(manifest, config=base) != bootstrap_mod._identity(manifest, config=native)
    assert (
        bootstrap_mod._identity(manifest, config=dflash_cfg, draft_config=draft)
        != bootstrap_mod._identity(manifest, config=study_cfg, draft_config=draft)
    )


# ---------------------------------------------------------------------------
# 2. Fused 36L GDN Input Projections (`in_proj_qkvzba`)
# ---------------------------------------------------------------------------


def test_gdn_packs_ba_alignment_policy():
    assert weights_mod.gdn_packs_ba(1) is True
    assert weights_mod.gdn_packs_ba(2) is True
    assert weights_mod.gdn_packs_ba(4) is False


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_load_gdn_projections_packs_qkvzba_for_tp1_tp2_and_splits_for_tp4(world_size):
    prefix = "model.language_model.layers.0.linear_attn"

    for rank in range(world_size):
        loader = object.__new__(weights_mod.QwenWeightLoader)
        loader.shard = TensorParallelShard(rank, world_size)
        loader.linear_format = lambda part: ("mxfp8", "quantized")
        groups = []
        linears = {}

        def _load_linear_group(names, *, row_ranges):
            entry = (names, row_ranges)
            groups.append(entry)
            return SimpleNamespace(names=names, row_ranges=row_ranges)

        def _load_linear(name, **kwargs):
            linears[name] = kwargs
            return SimpleNamespace(name=name, kwargs=kwargs)

        loader.load_linear_group = _load_linear_group
        loader.load_linear = _load_linear

        loaded = loader.load_gdn_projections(prefix)
        assert "out_proj" in loaded
        if world_size in (1, 2):
            assert set(loaded) == {"in_proj_qkvzba", "out_proj"}
            names, row_ranges = loaded["in_proj_qkvzba"].names, loaded["in_proj_qkvzba"].row_ranges
            assert names == (
                f"{prefix}.in_proj_qkv",
                f"{prefix}.in_proj_qkv",
                f"{prefix}.in_proj_qkv",
                f"{prefix}.in_proj_z",
                f"{prefix}.in_proj_b",
                f"{prefix}.in_proj_a",
            )
            total_width = sum(end - start for start, end in row_ranges)
            assert total_width == 16480 // world_size
            assert total_width % 16 == 0
        else:
            assert set(loaded) == {"in_proj_qkvz", "in_proj_ba", "out_proj"}
            qkvz_width = sum(end - start for start, end in loaded["in_proj_qkvz"].row_ranges)
            ba_width = sum(end - start for start, end in loaded["in_proj_ba"].row_ranges)
            assert qkvz_width == 16384 // 4
            assert ba_width == 96 // 4 == 24


def test_load_gdn_projections_keeps_separate_when_formats_differ():
    prefix = "model.language_model.layers.0.linear_attn"
    loader = object.__new__(weights_mod.QwenWeightLoader)
    loader.shard = TensorParallelShard(0, 1)
    loader.linear_format = lambda part: (
        ("bf16", "unquantized") if part.endswith((".in_proj_b", ".in_proj_a")) else ("mxfp8", "quantized")
    )
    loader.load_linear_group = lambda names, *, row_ranges: SimpleNamespace(names=names, row_ranges=row_ranges)
    loader.load_linear = lambda name, **kwargs: SimpleNamespace(name=name, kwargs=kwargs)

    loaded = loader.load_gdn_projections(prefix)
    assert set(loaded) == {"in_proj_qkvz", "in_proj_ba", "out_proj"}


@pytest.mark.parametrize("world_size,expected_packed", [(1, True), (2, True), (4, False)])
def test_decoder_scratch_allocate_matches_gdn_ba_packing(world_size, expected_packed):
    scratch = decoder_mod.DecoderScratch.allocate(8, torch.device("cpu"), world_size=world_size)
    gdn = scratch.gdn
    if expected_packed:
        assert gdn.projected_qkvz.stride() == (16480 // world_size, 1)
        assert gdn.projected_ba.stride() == (16480 // world_size, 1)
        assert (
            gdn.projected_ba.data_ptr() - gdn.projected_qkvz.data_ptr()
            == (16384 // world_size) * gdn.projected_qkvz.element_size()
        )
    else:
        assert gdn.projected_qkvz.is_contiguous()
        assert gdn.projected_ba.is_contiguous()
        assert gdn.projected_qkvz.stride(0) == 16384 // world_size
        assert gdn.projected_ba.stride(0) == 96 // world_size

    unpacked = decoder_mod.DecoderScratch.allocate(8, torch.device("cpu"), world_size=world_size, pack_ba=False)
    assert unpacked.gdn.projected_qkvz.is_contiguous()
    assert unpacked.gdn.projected_ba.is_contiguous()


# ---------------------------------------------------------------------------
# 3. Fused 12L QSA Head-Norm + MRoPE + FP8 KV Write & Output Gating
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_load_qsa_projections_deinterleaves_q_and_gate_per_rank(world_size):
    prefix = "model.language_model.layers.3.self_attn"
    for rank in range(world_size):
        loader = object.__new__(weights_mod.QwenWeightLoader)
        loader.shard = TensorParallelShard(rank, world_size)
        loader.load_linear_group = lambda names, *, row_ranges: SimpleNamespace(names=names, row_ranges=row_ranges)
        loader.load_linear = lambda name, **kwargs: SimpleNamespace(name=name, kwargs=kwargs)

        loaded = loader.load_qsa_projections(prefix)
        assert set(loaded) == {"qgkv_proj", "o_proj", "indexer.index_qk_proj"}

        names = loaded["qgkv_proj"].names
        row_ranges = loaded["qgkv_proj"].row_ranges
        q_heads = 24 // world_size
        kv_heads = max(1, 2 // world_size)
        q_first, _ = loader.shard.partition(24 * 512)
        kv_first, kv_last = tuple(head * 256 for head in loader.shard.replicated_partition(2))

        assert len(names) == len(row_ranges) == 2 * q_heads + 2
        assert names == (f"{prefix}.q_proj",) * (2 * q_heads) + (f"{prefix}.k_proj", f"{prefix}.v_proj")
        assert row_ranges[:q_heads] == tuple(
            (q_first + h * 512, q_first + h * 512 + 256)
            for h in range(q_heads)
        )
        assert row_ranges[q_heads:2 * q_heads] == tuple(
            (q_first + h * 512 + 256, q_first + (h + 1) * 512)
            for h in range(q_heads)
        )
        assert row_ranges[-2] == (kv_first, kv_last)
        assert row_ranges[-1] == (kv_first, kv_last)
        assert sum(end - start for start, end in row_ranges) == q_heads * 512 + kv_heads * 512


def _build_prepared_attention(monkeypatch, *, tokens=4, world_size=1, deinterleaved=True, cache_only=False):
    session = _DummySession()
    gate_calls = []

    class _FakeProjection:
        def __init__(self, source, weight, output, **kwargs):
            self.source, self.weight, self.output = source, weight, output
            self.kwargs = kwargs
            self.plan = _DummyPlan(kwargs.get("name", "proj"))
            self.called_with = []

        def functional(self, *, session):
            return self

        def __call__(self, x):
            self.called_with.append(x)
            return torch.zeros((x.shape[0], self.output.shape[1]), dtype=x.dtype, device=x.device)

    class _FakeHeadGate:
        def __init__(self, values, gates, *, session, name):
            self.init_values = values
            self.init_gates = gates
            self.plan = _DummyPlan(name)
            self.functional_called = False

        def functional(self, *, session):
            self.functional_called = True
            return self

        def __call__(self, values=None, gates=None):
            gate_calls.append((values, gates))
            # Match b12x::hyperconnection_head_gate semantics in FP32 -> BF16 in place.
            scale = torch.sigmoid(gates.float()).to(torch.bfloat16).float()
            values.copy_((values.float() * scale.unsqueeze(-1)).to(torch.bfloat16))
            return values

    monkeypatch.setattr(attention_mod, "declare", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_mod, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_mod, "QuantizedProjection", _FakeProjection)
    monkeypatch.setattr(attention_mod, "PreparedHeadGate", _FakeHeadGate)
    monkeypatch.setattr(attention_mod.qsa, "Caps", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(attention_mod.qsa, "invocation_from_tensors", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(attention_mod.qsa, "plan", lambda *args, **kwargs: _DummyPlan("qsa"))

    device = torch.device("cpu")
    shard = TensorParallelShard(0, world_size)
    source = torch.zeros((tokens, 2560), dtype=torch.bfloat16)
    scratch = attention_mod.QSAScratch.allocate(tokens, device, world_size=world_size)
    state = attention_mod.QSAState.allocate(pages=1, slots=2, device=device, kv_heads=max(1, 2 // world_size))
    metadata = attention_mod.QSAMetadata.allocate(tokens=tokens, batch=1, context=128, device=device)
    rotary = attention_mod.RotaryTables(torch.ones(128, 32), torch.zeros(128, 32), torch.zeros(32, dtype=torch.int64))
    key_name = "qgkv_proj" if deinterleaved else "qkv_proj"
    weights = {name: object() for name in (key_name, "o_proj", "indexer.index_qk_proj")}
    module = SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=1e-6),
        q_norm=torch.nn.RMSNorm(256, eps=1e-6),
        k_norm=torch.nn.RMSNorm(256, eps=1e-6),
        indexer=SimpleNamespace(
            q_layernorm=SimpleNamespace(weight=torch.zeros(128)),
            k_layernorm=SimpleNamespace(weight=torch.zeros(128)),
        ),
    )
    arena = ScratchArena("cpu")
    op = attention_mod.PreparedAttention(
        module, weights, source, scratch, state, metadata, rotary,
        session=session, name="qsa", workspace=arena, max_cache_pages=2,
        cache_only=cache_only, shard=shard,
    )
    return op, scratch, state, metadata, session, gate_calls


def test_prepared_attention_fuses_qk_norm_rope_kv_write_and_head_gate(monkeypatch):
    op, scratch, state, metadata, session, gate_calls = _build_prepared_attention(
        monkeypatch, tokens=4, world_size=1, deinterleaved=True, cache_only=False,
    )
    assert op.deinterleaved_qg is True
    assert op.output_gate is not None
    assert op.output_gate.init_values.shape == (4, 24 * 256, 1)
    assert op.output_gate.init_values.is_contiguous()
    assert op.output_gate.init_gates.shape == (4, 24 * 256)
    assert op.output_gate.init_gates.stride() == (24 * 512 + 2 * 512, 1)
    assert not hasattr(op, "writer")
    assert not hasattr(op, "write_kwargs")

    # _attention_plans collects output_gate.plan alongside qsa and projections.
    plans = decoder_mod._attention_plans(op, is_qsa=True)
    assert op.output_gate.plan in plans

    op.functional(session=session)
    assert op.output_gate.functional_called is True
    op.constants = {"k_descale": torch.ones(1)}
    op.workspace_bytes = 16

    fused_calls = []

    def _fake_fused(query, key, value, q_weight, k_weight, cos, sin, slot_mapping, query_out, k_cache, v_cache, **kwargs):
        fused_calls.append(dict(
            query=query, key=key, value=value, q_weight=q_weight, k_weight=k_weight,
            slot_mapping=slot_mapping, query_out=query_out, k_cache=k_cache, v_cache=v_cache,
            kwargs=kwargs,
        ))
        query_out.fill_(1.0)

    monkeypatch.setattr(attention_mod, "qk_head_norm_rope_kv_write", _fake_fused)

    projected_qkv = torch.full((4, 24 * 512 + 2 * 512), 0.5, dtype=torch.bfloat16)
    projected_index = torch.zeros((4, 640), dtype=torch.bfloat16)
    op.projections["qkv_proj"] = lambda x: projected_qkv
    op.projections["indexer.index_qk_proj"] = lambda x: projected_index

    attended_capture = {}

    def _fake_qsa(source, bindings, dynamic, workspace):
        bindings["output"].fill_(2.0)
        attended_capture["ptr"] = bindings["output"].data_ptr()

    op.functional_qsa = _fake_qsa

    o_proj_inputs = []

    def _fake_o_proj(gated):
        o_proj_inputs.append(gated)
        return torch.full((4, 2560), 3.0, dtype=torch.bfloat16)

    op.projections["o_proj"] = _fake_o_proj

    # Mark rows 0..1 active, rows 2..3 inactive.
    metadata.request_ids.copy_(torch.tensor([0, 0, -1, -1], dtype=torch.int32))
    metadata.rope_positions.zero_()
    metadata.slot_mapping.copy_(torch.tensor([0, 1, -1, -1], dtype=torch.int32))

    out = op(torch.zeros((4, 2560), dtype=torch.bfloat16), metadata)

    # Single fused Q/K head-norm + MRoPE + KV write call with exact slices.
    assert len(fused_calls) == 1
    call = fused_calls[0]
    assert call["query"].shape == (4, 24, 256)
    assert call["key"].shape == (4, 2, 256)
    assert call["value"].shape == (4, 2, 256)
    assert call["k_cache"] is state.main_k_cache
    assert call["v_cache"] is state.main_v_cache

    # Output gate ran in-place on attended without allocating a separate [T, 6144] buffer.
    assert len(gate_calls) == 1
    values_arg, gates_arg = gate_calls[0]
    assert values_arg.data_ptr() == attended_capture["ptr"]
    assert gates_arg.data_ptr() == projected_qkv[:, 24 * 256:24 * 512].data_ptr()
    assert len(o_proj_inputs) == 1
    assert o_proj_inputs[0].data_ptr() == attended_capture["ptr"]

    # Numerical check: 2.0 * bf16(sigmoid(0.5)) matches FP32 sigmoid before BF16 rounding.
    expected_gated = (2.0 * torch.sigmoid(torch.tensor(0.5, dtype=torch.float32)).to(torch.bfloat16).float()).to(torch.bfloat16)
    assert torch.equal(o_proj_inputs[0], torch.full_like(o_proj_inputs[0], expected_gated.item()))

    # Inactive rows are zeroed after o_proj.
    assert (out[:2] == 3.0).all()
    assert (out[2:] == 0.0).all()


def test_prepared_attention_cache_only_and_legacy_qkv_paths(monkeypatch):
    # cache_only skips Q norm/RoPE and output_gate.
    op_cache, _, state_cache, metadata_cache, session_cache, _ = _build_prepared_attention(
        monkeypatch, tokens=2, world_size=1, deinterleaved=True, cache_only=True,
    )
    assert op_cache.output_gate is None
    op_cache.functional(session=session_cache)
    op_cache.constants = {"k_descale": torch.ones(1)}
    op_cache.workspace_bytes = 16
    op_cache.projections["qkv_proj"] = lambda x: torch.zeros((2, 24 * 512 + 2 * 512), dtype=torch.bfloat16)
    op_cache.projections["indexer.index_qk_proj"] = lambda x: torch.zeros((2, 640), dtype=torch.bfloat16)
    op_cache.functional_qsa = lambda *args, **kwargs: None

    calls = []
    monkeypatch.setattr(
        attention_mod,
        "qk_head_norm_rope_kv_write",
        lambda q, k, v, qw, kw, cos, sin, slot, qout, kc, vc, **kw_args: calls.append((q, qw, qout, kc, vc)),
    )
    metadata_cache.rope_positions.zero_()
    assert op_cache(torch.zeros((2, 2560), dtype=torch.bfloat16), metadata_cache) is None
    assert len(calls) == 1
    assert calls[0][:3] == (None, None, None)
    assert calls[0][3] is state_cache.main_k_cache
    assert calls[0][4] is state_cache.main_v_cache

    # Legacy interleaved qkv_proj (MTP Layer 48) uses fused KV write and unfused gate fallback.
    op_legacy, _, _, metadata_legacy, session_legacy, gate_calls = _build_prepared_attention(
        monkeypatch, tokens=2, world_size=1, deinterleaved=False, cache_only=False,
    )
    assert op_legacy.deinterleaved_qg is False
    assert op_legacy.output_gate is None
    op_legacy.functional(session=session_legacy)
    op_legacy.constants = {"k_descale": torch.ones(1)}
    op_legacy.workspace_bytes = 16
    op_legacy.projections["qkv_proj"] = lambda x: torch.zeros((2, 24 * 512 + 2 * 512), dtype=torch.bfloat16)
    op_legacy.projections["indexer.index_qk_proj"] = lambda x: torch.zeros((2, 640), dtype=torch.bfloat16)
    op_legacy.functional_qsa = lambda source, bindings, dynamic, ws: bindings["output"].fill_(1.0)
    op_legacy.projections["o_proj"] = lambda gated: torch.ones((2, 2560), dtype=torch.bfloat16)
    metadata_legacy.request_ids.zero_()
    metadata_legacy.rope_positions.zero_()
    out = op_legacy(torch.zeros((2, 2560), dtype=torch.bfloat16), metadata_legacy)
    assert gate_calls == []
    assert out.shape == (2, 2560)


def test_prepared_attention_concurrent_and_row_sharded_paths_preserve_fusion(monkeypatch):
    # Concurrent overlap path: project_runtime -> fused qk_head_norm_rope_kv_write -> attend_runtime -> output_gate.
    op, _, _, metadata, session, gate_calls = _build_prepared_attention(
        monkeypatch, tokens=4, world_size=1, deinterleaved=True, cache_only=False,
    )
    op.functional(session=session)
    op.constants = {"k_descale": torch.ones(1)}
    op.workspace_bytes = 16

    events = []
    projected_qkv = torch.zeros((4, 24 * 512 + 2 * 512), dtype=torch.bfloat16)
    projected_index = torch.zeros((4, 640), dtype=torch.bfloat16)
    op.concurrent = SimpleNamespace(
        project_runtime=lambda src: (events.append("project"), ((projected_qkv, projected_index), ("ws",)))[1],
        attend_runtime=lambda src, bindings, dynamic, pws: (events.append("attend"), bindings["output"].fill_(1.0))[1],
    )
    monkeypatch.setattr(
        attention_mod,
        "qk_head_norm_rope_kv_write",
        lambda *args, **kwargs: events.append("fused_kv_write"),
    )
    op.projections["o_proj"] = lambda gated: (events.append("o_proj"), torch.ones((4, 2560), dtype=torch.bfloat16))[1]
    metadata.request_ids.zero_()
    metadata.rope_positions.zero_()
    op(torch.zeros((4, 2560), dtype=torch.bfloat16), metadata)
    assert events == ["project", "fused_kv_write", "attend", "o_proj"]
    assert len(gate_calls) == 1

    # Row-sharded pre_gather_runtime / post_gather_runtime path.
    events.clear()
    gate_calls.clear()
    op.concurrent = None
    op.projections["qkv_proj"] = lambda src: projected_qkv
    op.projections["indexer.index_qk_proj"] = lambda src: projected_index
    op.sharded = SimpleNamespace(
        mode="row",
        overlap=False,
        select_row_runtime=lambda src, bindings, dynamic, ws: (events.append("select_row"), ({}, "send"))[1],
        finish_row_runtime=lambda bindings, dynamic, cc, send, ws, gather_dependencies=(): (
            events.append("finish_row"), bindings["output"].fill_(1.0),
        )[1],
    )
    stage = op.pre_gather_runtime(torch.zeros((4, 2560), dtype=torch.bfloat16), metadata)
    assert events == ["fused_kv_write", "select_row"]
    out = op.post_gather_runtime(stage)
    assert events == ["fused_kv_write", "select_row", "finish_row", "o_proj"]
    assert len(gate_calls) == 1
    assert out.shape == (4, 2560)


# ---------------------------------------------------------------------------
# 4. Packed Verification & Benchmark Support (`ignition bench qwen3.8-flash`)
# ---------------------------------------------------------------------------


def test_packed_verification_and_bench_declarations():
    recipe = recipe_mod.RECIPE
    assert recipe.speculation.packed_verification is True
    assert recipe.speculation.graph_budget == 64
    assert recipe.benchmark_world_sizes == (1,)
    assert recipe.speculation_study is True

    # DFlash2 produces ragged packed shapes within graph_budget=64.
    dflash_params = replace(
        recipe.parameters,
        speculation=replace(recipe.speculation, method="dflash2"),
    )
    dflash_cfg = bootstrap_mod.PreparationConfig(parameters=dflash_params, draft_snapshot=Path("draft"))
    shapes = set(dflash_cfg.speculative_round_shapes)
    assert len([s for s in shapes if s[1] > 1]) <= 64
    assert (32, 6, 128) in shapes
    assert {(batch, 1, batch) for batch in (1, 2, 4, 8, 16, 32)} <= shapes
    assert any(batch * width > packed for batch, width, packed in shapes)
    assert all(batch <= packed <= min(128, batch * width) for batch, width, packed in shapes)
    assert dflash_cfg.decode_tokens == 128
    assert dflash_cfg.decode_samples == 32 * 6

    # Classic MTP stays rectangular even with packed_verification=True on recipe defaults.
    mtp_cfg = bootstrap_mod.PreparationConfig(parameters=recipe.parameters)
    assert all(packed == batch * width for batch, width, packed in mtp_cfg.speculative_round_shapes)
    assert len(mtp_cfg.speculative_round_shapes) == 34


def test_benchmark_validation_and_selection_planning():
    recipe = recipe_mod.RECIPE
    checkpoint = recipe.checkpoints[0]
    dflash_params = replace(
        recipe.parameters,
        max_concurrency=4,
        speculation=replace(recipe.speculation, method="dflash2", draft_tokens=7),
    )
    ctx_dflash = ParameterContext(recipe=recipe, checkpoint=checkpoint, root=dflash_params, command="bench")
    ctx_mtp = ParameterContext(recipe=recipe, checkpoint=checkpoint, root=recipe.parameters, command="bench")

    # Round benchmark with DFlash2 (width 8) and ragged --verify-prefixes succeeds.
    dflash_params.validate_for_benchmark(
        BenchSettings(batches=(1, 2, 4), contexts=(512, 2048), width=8, warmup=1, repetitions=2, seeds=(0,)),
        ctx_dflash,
    )
    dflash_params.validate_for_benchmark(
        BenchSettings(batches=(1,), contexts=(8192,), width=8, warmup=1, repetitions=2, seeds=(0,), verification_prefixes=(1, 4, 6, 8)),
        ctx_dflash,
    )
    # Speculation study at width 8 succeeds with DFlash2.
    dflash_params.validate_for_benchmark(
        BenchSettings(batches=(1,), contexts=(8192,), width=8, warmup=1, repetitions=2, seeds=(0,), speculation_study=True, study_widths=(8,)),
        ctx_dflash,
    )
    # Prefill benchmark succeeds with MTP, DFlash2, or --no-mtp.
    for params in (recipe.parameters, dflash_params, replace(recipe.parameters, speculation=None)):
        params.validate_for_benchmark(
            BenchSettings(batches=(1,), contexts=(0, 8192), width=8, warmup=1, repetitions=2, seeds=(0,), prefill=True),
            ParameterContext(recipe=recipe, checkpoint=checkpoint, root=params, command="bench"),
        )

    # Round benchmark or study without DFlash2 is rejected.
    with pytest.raises(UsageError, match="dflash2"):
        recipe.parameters.validate_for_benchmark(
            BenchSettings(batches=(1,), contexts=(512,), width=8, warmup=1, repetitions=2, seeds=(0,)),
            ctx_mtp,
        )
    with pytest.raises(UsageError, match="dflash2"):
        recipe.parameters.validate_for_benchmark(
            BenchSettings(batches=(1,), contexts=(8192,), width=8, warmup=1, repetitions=2, seeds=(0,), speculation_study=True),
            ctx_mtp,
        )
    # Width > 8 (13, 16) is rejected on qwen3.8-flash.
    with pytest.raises(UsageError, match="width 8"):
        dflash_params.validate_for_benchmark(
            BenchSettings(batches=(1,), contexts=(8192,), width=16, warmup=1, repetitions=2, seeds=(0,)),
            ctx_dflash,
        )
    with pytest.raises(UsageError, match="width 8"):
        dflash_params.validate_for_benchmark(
            BenchSettings(batches=(1,), contexts=(8192,), width=13, warmup=1, repetitions=2, seeds=(0,), speculation_study=True, study_widths=(8, 13)),
            ctx_dflash,
        )

    # PreparationConfig with BenchmarkSelection sizes pages and round shapes accurately.
    selection = BenchmarkSelection(batches=(1,), contexts=(8192,), width=8, verification_prefixes=(1, 4, 6, 8))
    cfg = bootstrap_mod.PreparationConfig(
        parameters=replace(dflash_params, max_concurrency=1),
        draft_snapshot=Path("draft"),
        benchmark_selection=selection,
    )
    assert cfg.speculative_round_shapes == ((1, 1, 1), (1, 8, 4), (1, 8, 6), (1, 8, 8))
    assert cfg.preparation_pages >= selection.physical_pages(64)

    study_sel = BenchmarkSelection(batches=(1,), contexts=(8192,), width=8, speculation_study=True, study_widths=(8,))
    study_cfg = bootstrap_mod.PreparationConfig(
        parameters=replace(dflash_params, max_concurrency=1),
        draft_snapshot=Path("draft"),
        benchmark_selection=study_sel,
    )
    assert study_cfg.speculative_round_shapes == ((1, 8, 8),)
    assert study_cfg.decode_tokens == 8

    # Invalid PreparationConfig benchmark combinations are rejected.
    with pytest.raises(ValueError, match="dflash2"):
        bootstrap_mod.PreparationConfig(
            parameters=replace(recipe.parameters, max_concurrency=1),
            benchmark_selection=selection,
        )
    with pytest.raises(ValueError, match="unscored text graphs"):
        bootstrap_mod.PreparationConfig(
            parameters=replace(dflash_params, max_concurrency=1, prompt_logprobs=PromptLogprobsParameters(enabled=True)),
            draft_snapshot=Path("draft"),
            benchmark_selection=selection,
        )
    with pytest.raises(ValueError, match="separate prefill and verification graphs"):
        bootstrap_mod.PreparationConfig(
            parameters=replace(dflash_params, max_concurrency=1, mixed_prefill=MixedPrefillParameters(enabled=True)),
            draft_snapshot=Path("draft"),
            benchmark_selection=selection,
        )


def test_recipe_prepare_forwards_benchmark_selection(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(bootstrap_mod, "prepare_model", lambda snapshot, config, **kwargs: captured.setdefault("config", config))

    selection = BenchmarkSelection(batches=(1,), contexts=(512,), width=8, prefill_chunk=4096)
    plan = replace(
        planning.fit(
            recipe_mod.RECIPE,
            recipe_mod.RECIPE.checkpoints[0],
            (_gpu((12, 1), total_gib=128, free_gib=120),),
            parameters=replace(recipe_mod.RECIPE.parameters, speculation=None),
        ),
        benchmark_selection=selection,
    )
    config = recipe_mod.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    assert config is captured["config"]
    assert config.benchmark_selection == selection
    assert config.max_active == selection.max_batch == 1


def test_prefill_forwards_expose_observation_contract():
    rows = 1
    device = torch.device("cpu")
    gdn = SimpleNamespace(
        num_tokens=torch.tensor([512], dtype=torch.int32),
        num_seqs=torch.tensor([1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 512], dtype=torch.int32),
        convolution_slots=torch.tensor([1], dtype=torch.int64),
    )
    qsa = SimpleNamespace(
        query_positions=torch.arange(512, dtype=torch.int64),
        request_ids=torch.zeros(512, dtype=torch.int32),
        rope_positions=torch.zeros((512, 3), dtype=torch.int64),
    )
    ple = SimpleNamespace(token_ids=torch.zeros(512, dtype=torch.int64))
    runtime = SimpleNamespace(
        gdn=gdn,
        qsa=qsa,
        ple=ple,
        values={"positions": torch.tensor([1024], dtype=torch.int64), "active": torch.tensor([True])},
    )
    state = SimpleNamespace(
        rows=rows,
        inputs=SimpleNamespace(query_lengths=torch.tensor([512], dtype=torch.int32)),
        begin_runtime=lambda: runtime,
    )

    class _FakeDecoder:
        embedding_injection = None

        def __init__(self):
            self.state = state

        def __call__(self, rt):
            return (
                None,
                None,
                SimpleNamespace(
                    residual=torch.zeros((512, 10240), dtype=torch.bfloat16),
                    draft_features=torch.zeros((512, 2560), dtype=torch.bfloat16),
                ),
                None,
            )

        def functional(self, *, session):
            return self

        def release_outputs(self):
            pass

    decoder = _FakeDecoder()

    # 1) Plain prefill forward (`PreparedDecoderForward`).
    plain = decoder_mod.PreparedDecoderForward(decoder)
    plain_obs = ObservationForward(plain, rows=rows, device=device, draft=False)
    plain_obs()
    assert plain_obs.outputs["target.live_counts"].tolist() == [512, 1]
    assert plain_obs.outputs["target.starts"].tolist() == [1024]
    assert plain_obs.outputs["target.lengths"].tolist() == [512]
    assert plain_obs.outputs["target.query_start_loc"].tolist() == [0, 512]

    # 2) DFlash2 prefill absorption (`PreparedQwenContextAbsorption`).
    context = SimpleNamespace(functional=lambda: (lambda features, lengths, metadata: None))
    dflash_prefill = dflash_mod.PreparedQwenContextAbsorption(decoder, context, session=None)
    dflash_obs = ObservationForward(dflash_prefill, rows=rows, device=device, draft=False)
    dflash_obs()
    assert dflash_obs.outputs["target.live_counts"].tolist() == [512, 1]
    assert dflash_obs.outputs["target.starts"].tolist() == [1024]
    assert dflash_obs.outputs["target.lengths"].tolist() == [512]
    assert dflash_obs.outputs["target.query_start_loc"].tolist() == [0, 512]

    # 3) Classic MTP prefill absorption (`PreparedPrefillAbsorption`).
    mtp_prefill = object.__new__(speculative_mod.PreparedPrefillAbsorption)
    mtp_prefill.decoder = decoder
    mtp_prefill.owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.tensor([0], dtype=torch.int32),
            request_state_rows=torch.zeros((1, 8), dtype=torch.int64),
        ),
        requests=SimpleNamespace(capacity=1, consumed_tokens=torch.tensor([1024], dtype=torch.int64)),
        pool=SimpleNamespace(region=lambda name: torch.zeros((2, 10240) if "residual" == name.split("_")[-1] else (2, 3), dtype=torch.bfloat16 if name.endswith("residual") else torch.int64)),
    )
    mtp_prefill.finish_runtime = lambda *args, **kwargs: None
    mtp_obs = ObservationForward(mtp_prefill, rows=rows, device=device, draft=False)
    mtp_obs()
    assert mtp_obs.outputs["target.live_counts"].tolist() == [512, 1]
    assert mtp_obs.outputs["target.starts"].tolist() == [1024]
    assert mtp_obs.outputs["target.lengths"].tolist() == [512]
    assert mtp_obs.outputs["target.query_start_loc"].tolist() == [0, 512]


def test_benchmark_state_snapshots_qsa_raw_selector_and_study_rng():
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState

    device = torch.device("cpu")
    buffers = {"token_ids": torch.zeros(4, dtype=torch.int64), "state_pool": torch.zeros((10, 16), dtype=torch.uint8)}
    state = SimpleNamespace(
        backing=buffers["state_pool"],
        memory_capacity=torch.tensor([3, 2], dtype=torch.int64),
    )
    cache = {3: attention_mod.QSAState.allocate(pages=4, slots=2, device=device)}
    requests = DeviceRequestState.allocate(device, capacity=2)
    speculation = SimpleNamespace(
        rng=SpeculativeRngState.allocate(device, capacity=2),
        previous_accepted=torch.ones(2, dtype=torch.int32),
        generation=torch.zeros(2, dtype=torch.int64),
        offset=torch.zeros(2, dtype=torch.int64),
    )
    study_owner = SimpleNamespace(
        rng=SpeculativeRngState.allocate(device, capacity=2),
        previous_accepted=torch.ones(2, dtype=torch.int32),
        generation=torch.zeros(2, dtype=torch.int64),
        offset=torch.zeros(2, dtype=torch.int64),
    )

    snapshot = bootstrap_mod._benchmark_state(
        buffers, state, cache, requests, speculation, {8: study_owner}, pages=2,
    )
    assert snapshot["state_pool"].shape == (3, 16)
    assert snapshot["cache.3.main_k_cache"].shape[0] == 2
    assert snapshot["cache.3.main_v_cache"].shape[0] == 2
    assert snapshot["cache.3.compressed_k_cache"].shape[0] == 2
    for field in ("raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions"):
        assert snapshot[f"cache.3.{field}"] is getattr(cache[3], field)
    assert "request.consumed_tokens" in snapshot
    assert snapshot["speculation.generation"] is speculation.generation
    assert snapshot["speculation.offset"] is speculation.offset
    assert snapshot["study8.generation"] is study_owner.generation
    assert snapshot["study8.offset"] is study_owner.offset
