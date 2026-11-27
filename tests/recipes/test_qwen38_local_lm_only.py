# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Qwen3.8 Flash Next text-only vision skip, PLE dtype, and local draft support."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.cli import parse_args
from ignition.cli.config import Configuration
from ignition.cli.preparation import Host, derive, resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import CheckpointError
from ignition.preparation.checkpoint import TensorMetadata, inspect_indexed_checkpoint
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.components.dflash2_weights import validate_metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import ResolvedModel, recipes
from hyperflare_recipes.recipes.qwen38 import bootstrap as bootstrap_mod
from hyperflare_recipes.recipes.qwen38 import checkpoint as checkpoint_mod
from hyperflare_recipes.recipes.qwen38 import checkpoint_schema as qwen38
from hyperflare_recipes.recipes.qwen38 import contract as contract_mod
from hyperflare_recipes.recipes.qwen38 import decoder as decoder_mod
from hyperflare_recipes.recipes.qwen38 import draft_config as draft_config_mod
from hyperflare_recipes.recipes.qwen38 import recipe as recipe_mod
from hyperflare_recipes.recipes.qwen38 import weights as weights_mod


def _synthetic_config(*, include_vision_quant=True, ple_dtype="nvfp4", drop_ple_dtype=False, expert_csf=False):
    text = dict(qwen38.TEXT_GEOMETRY)
    text["layer_types"] = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(48)]
    if drop_ple_dtype:
        text.pop("ple_embedding_dtype", None)
    else:
        text["ple_embedding_dtype"] = ple_dtype
    quant = qwen38.expected_quantization(language_model_only=not include_vision_quant)
    if not expert_csf:
        for i in range(48):
            quant[f"{qwen38.TEXT_PREFIX}.layers.{i}.mlp.experts"] = {
                "quant_algo": "NVFP4",
                "group_size": 16,
            }
    return {
        "architectures": [qwen38.ARCHITECTURE],
        "model_type": "qwen4_exp",
        "text_config": text,
        "vision_config": dict(qwen38.VISION_GEOMETRY),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": quant,
        },
    }


def _gpu(capability=(12, 1), total_gib=128, free_gib=120):
    return planning.Gpu(
        0, "NVIDIA GB10" if capability == (12, 1) else "Test GPU", "GPU-test",
        total_gib << 30, free_gib << 30, capability,
    )


def test_language_model_only_schema_and_config_skip_vision_quantization():
    full_quant = qwen38.expected_quantization()
    lm_quant = qwen38.expected_quantization(language_model_only=True)
    assert any(name.startswith("model.visual.") for name in full_quant)
    assert not any(name.startswith("model.visual.") for name in lm_quant)
    assert len(full_quant) - len(lm_quant) == 110

    bf16_vision_config = _synthetic_config(include_vision_quant=False)
    # Full validation rejects missing vision quantization entries.
    with pytest.raises(CheckpointError, match=r"model\.visual\."):
        checkpoint_mod._validate_config(bf16_vision_config, language_model_only=False)
    # Text-only validation accepts BF16 vision encoders and even omitted vision_config.
    checkpoint_mod._validate_config(bf16_vision_config, language_model_only=True)
    no_vision_section = dict(bf16_vision_config)
    no_vision_section.pop("vision_config")
    checkpoint_mod._validate_config(no_vision_section, language_model_only=True)

    # Quantized-vision checkpoints also validate cleanly in text-only mode.
    quant_vision_config = _synthetic_config(include_vision_quant=True)
    checkpoint_mod._validate_config(quant_vision_config, language_model_only=True)

    # Unmapped non-visual quantization entries are still rejected in text-only mode.
    extra = _synthetic_config(include_vision_quant=False)
    extra["quantization_config"]["quantized_layers"]["model.language_model.extra_proj"] = {
        "quant_algo": "MXFP8",
        "group_size": 32,
    }
    with pytest.raises(CheckpointError, match="unmapped quantization entry"):
        checkpoint_mod._validate_config(extra, language_model_only=True)


def test_ple_embedding_dtype_none_allowed_only_with_nvfp4_quantized_ple():
    omitted_ple = _synthetic_config(include_vision_quant=False, drop_ple_dtype=True)
    checkpoint_mod._validate_config(omitted_ple, language_model_only=True)

    none_ple = _synthetic_config(include_vision_quant=False, ple_dtype=None)
    checkpoint_mod._validate_config(none_ple, language_model_only=True)

    # Explicit non-NVFP4 dtypes are still rejected even when quantized_layers declares NVFP4.
    for bad_dtype in ("float8_e4m3fn", "bfloat16", "mxfp4"):
        invalid = _synthetic_config(include_vision_quant=False, ple_dtype=bad_dtype)
        with pytest.raises(CheckpointError, match="ple_embedding_dtype"):
            checkpoint_mod._validate_config(invalid, language_model_only=True)

    # Omitted ple_embedding_dtype is rejected if quantized_layers lacks the exact NVFP4 entry.
    missing_ple_quant = _synthetic_config(include_vision_quant=False, drop_ple_dtype=True)
    missing_ple_quant["quantization_config"]["quantized_layers"].pop(f"{qwen38.PLE_PREFIX}.ngram_embedding")
    with pytest.raises(CheckpointError, match="ple_embedding_dtype"):
        checkpoint_mod._validate_config(missing_ple_quant, language_model_only=True)


def test_validate_tensors_skips_visual_tensors_only_in_language_model_only_mode():
    quant = _synthetic_config(include_vision_quant=False)["quantization_config"]["quantized_layers"]
    lm_tensors = {}
    for name, dtype, shape in qwen38.expected_tensors(quant, language_model_only=True):
        concrete = tuple(16 if dim is None else dim for dim in shape)
        lm_tensors[name] = TensorMetadata(
            name=name, shard="shard.safetensors", offset=0, nbytes=16, shape=concrete, dtype=dtype,
        )
    # Add BF16 visual tensors that would fail full validation.
    lm_tensors["model.visual.blocks.0.attn.qkv.weight"] = TensorMetadata(
        name="model.visual.blocks.0.attn.qkv.weight",
        shard="shard.safetensors",
        offset=0,
        nbytes=16,
        shape=(3456, 1152),
        dtype="BF16",
    )

    checkpoint_mod._validate_tensors(lm_tensors, quant, language_model_only=True)

    with pytest.raises(CheckpointError, match=r"model\.visual\."):
        checkpoint_mod._validate_tensors(lm_tensors, quant, language_model_only=False)

    # Missing decoder tensor is still rejected in text-only mode.
    missing = dict(lm_tensors)
    del missing["lm_head.weight"]
    with pytest.raises(CheckpointError, match="missing required tensor: lm_head.weight"):
        checkpoint_mod._validate_tensors(missing, quant, language_model_only=True)

    # Unmapped non-visual tensor is still rejected in text-only mode.
    extra = dict(lm_tensors)
    extra["model.language_model.unexpected.weight"] = TensorMetadata(
        name="model.language_model.unexpected.weight",
        shard="shard.safetensors",
        offset=0,
        nbytes=8,
        shape=(4,),
        dtype="BF16",
    )
    with pytest.raises(CheckpointError, match="unmapped tensor: model.language_model.unexpected.weight"):
        checkpoint_mod._validate_tensors(extra, quant, language_model_only=True)


def test_frontend_asset_inspection_strict_vs_unpinned_local(tmp_path):
    for name in qwen38.FRONTEND_SHA256:
        (tmp_path / name).write_bytes(f"local-{name}\n".encode())

    # Default strict=True rejects any mismatch against the pinned reference revision.
    with pytest.raises(CheckpointError, match="does not match reference revision"):
        checkpoint_mod._inspect_frontend_assets(tmp_path)

    # strict=False fingerprints local assets accurately.
    digests = checkpoint_mod._inspect_frontend_assets(tmp_path, strict=False, language_model_only=True)
    assert set(digests) == set(qwen38.FRONTEND_SHA256)
    for name, digest in digests.items():
        assert digest == hashlib.sha256(f"local-{name}\n".encode()).hexdigest()

    # Text-only unpinned snapshots may omit preprocessor_config.json, but still require tokenizer assets.
    (tmp_path / "preprocessor_config.json").unlink()
    digests_no_preproc = checkpoint_mod._inspect_frontend_assets(tmp_path, strict=False, language_model_only=True)
    assert "preprocessor_config.json" not in digests_no_preproc
    assert {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"} == set(digests_no_preproc)

    (tmp_path / "tokenizer.json").unlink()
    with pytest.raises(CheckpointError, match="missing required frontend asset: tokenizer.json"):
        checkpoint_mod._inspect_frontend_assets(tmp_path, strict=False, language_model_only=True)


def test_planned_weight_load_bytes_and_loader_exclude_vision_when_language_model_only(monkeypatch):
    tensors = {
        "model.language_model.embed_tokens.weight": SimpleNamespace(
            name="model.language_model.embed_tokens.weight", nbytes=10 << 20, component="decoder_other",
        ),
        "model.visual.pos_embed.weight": SimpleNamespace(
            name="model.visual.pos_embed.weight", nbytes=4 << 20, component="vision",
        ),
        "mtp.fc_embedding.weight": SimpleNamespace(
            name="mtp.fc_embedding.weight", nbytes=2 << 20, component="mtp",
        ),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": SimpleNamespace(
            name="model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            nbytes=3 << 20,
            component="ple_tables",
        ),
    }
    manifest = SimpleNamespace(
        snapshot=Path("/tmp/fake-qwen38"),
        headers_sha256="h" * 64,
        metadata_sha256={"config.json": "c" * 64},
        tensors=tensors,
    )
    shard = TensorParallelShard(0, 1)

    full = decoder_mod.planned_weight_load_bytes(manifest, shard, language_model_only=False)
    lm_only = decoder_mod.planned_weight_load_bytes(manifest, shard, language_model_only=True)
    assert full - lm_only == 4 << 20

    full_loader = weights_mod.QwenWeightLoader(manifest, "cuda:0", language_model_only=False)
    lm_loader = weights_mod.QwenWeightLoader(manifest, "cuda:0", language_model_only=True)
    assert "model.visual.pos_embed.weight" in full_loader._selected_names()
    assert "model.visual.pos_embed.weight" not in lm_loader._selected_names()
    assert "model.language_model.embed_tokens.weight" in lm_loader._selected_names()

    # ModelWeights.load skips VisionWeights.load and returns vision=None.
    vision_called = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(decoder_mod, "device_memory_info", lambda device: (100 << 30, 128 << 30))
    monkeypatch.setattr(decoder_mod, "allocated_tensor_bytes", lambda device: 0)

    class _FakeLoader:
        def __init__(self, *args, language_model_only=False, **kwargs):
            self.language_model_only = language_model_only

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_tensors(self, paths, extents=None, *, temporary=False):
            return [torch.zeros((8, 8), dtype=torch.bfloat16) for _ in paths]

        def load_gdn_projections(self, prefix):
            return {"in_proj_qkvzba": object(), "out_proj": object()}

        def load_qsa_projections(self, prefix):
            return {"qgkv_proj": object(), "o_proj": object(), "indexer.index_qk_proj": object()}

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
    monkeypatch.setattr(
        decoder_mod.QwenMoeWeights,
        "load",
        staticmethod(lambda loader, layer, **kw: SimpleNamespace(
            router=torch.zeros((8, 8), dtype=torch.bfloat16),
            shared=SimpleNamespace(gate=torch.zeros((1, 8), dtype=torch.bfloat16)),
        )),
    )
    monkeypatch.setattr(decoder_mod, "packed_down_projection", lambda *a, **kw: None)
    monkeypatch.setattr(
        decoder_mod,
        "VisionWeights",
        SimpleNamespace(load=staticmethod(lambda *a, **kw: vision_called.append(True) or SimpleNamespace())),
    )

    loaded_lm = decoder_mod.ModelWeights.load(
        manifest, torch.device("cuda", 0), shard=shard, language_model_only=True,
    )
    assert loaded_lm.vision is None
    assert vision_called == []


def test_text_only_contract_and_identity_separation():
    from ignition.components.state import StateLayout

    layout = StateLayout.from_specs((("consumed_tokens", (1,), torch.int64),))
    pool = SimpleNamespace(layout=layout)
    signatures = {
        "prefill512": GraphSignature(
            "prefill", 1, 512,
            ("request_state_rows", "row_slot_ids", "row_generations", "live_rows",
             "query_lengths", "token_ids", "prefill_positions", "page_tables", "sample_enabled"),
        ),
        "decode1": GraphSignature(
            "decode", 1, 1,
            ("request_state_rows", "row_slot_ids", "row_generations", "live_rows",
             "query_lengths", "page_tables", "sample_enabled"),
        ),
    }
    doc = contract_mod.prepare(signatures, {}, pool, image_slots=0, page_tokens=64, draft_lag=0)
    assert doc["vision"]["max_images"] == 0
    assert doc["vision"]["feature_slots"] == 0
    assert doc["vision"]["patch_capacities"] == []
    assert doc["frontend"]["image_tokens"] is None
    assert doc["frontend"]["image_preparation"] is None
    assert doc["frontend"]["position_dimensions"] == 3
    prefill_buffers = {entry["buffer"] for entry in doc["graphs"][0]["inputs"]}
    assert "vision_token_indices" not in prefill_buffers
    assert "vision_feature_slot" not in prefill_buffers
    assert "prefill_positions" in prefill_buffers

    # Tuning identity separates language_model_only=True from False.
    manifest = SimpleNamespace(headers_sha256="h" * 64, metadata_sha256={"config.json": "c" * 64})
    base_cfg = bootstrap_mod.PreparationConfig()
    lm_cfg = bootstrap_mod.PreparationConfig(
        parameters=replace(base_cfg.parameters, vision=replace(base_cfg.parameters.vision, language_model_only=True)),
    )
    assert bootstrap_mod._identity(manifest, config=base_cfg) != bootstrap_mod._identity(manifest, config=lm_cfg)


def test_cli_language_model_only_and_draft_checkpoint_resolution(monkeypatch, tmp_path):
    draft_dir = tmp_path / "local-dflash2"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text("{}")

    model = ResolvedModel(recipe_mod.RECIPE, recipe_mod.RECIPE.checkpoints[0])
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    host = Host((_gpu(),), None)

    args = parse_args(
        [
            "bench", "qwen3.8-flash",
            "--language-model-only",
            "--speculative-method", "dflash2",
            "--draft-checkpoint", str(draft_dir),
            "--max-concurrency", "4",
        ],
        recipes=recipes(),
    )
    params = resolve_parameters(model, args, configuration, multi_host=False)
    plan = derive(configuration, model, host, gpus="0", parameters=params)
    assert plan.language_model_only is True
    assert plan.image_concurrency == 0
    assert plan.max_images == 0
    assert plan.parameters.draft_checkpoint == str(draft_dir)

    # --draft-checkpoint must reject non-dflash2 method, missing dir, missing config.json, and --no-mtp.
    with pytest.raises(UsageError, match="--speculative-method dflash2"):
        bad = replace(recipe_mod.RECIPE.parameters, draft_checkpoint=str(draft_dir))
        bad.validate(ParameterContext(recipe=recipe_mod.RECIPE, checkpoint=model.checkpoint, root=bad))
    with pytest.raises(UsageError, match="does not exist"):
        bad = replace(
            recipe_mod.RECIPE.parameters,
            speculation=replace(recipe_mod.RECIPE.speculation, method="dflash2"),
            draft_checkpoint=str(tmp_path / "missing"),
        )
        bad.validate(ParameterContext(recipe=recipe_mod.RECIPE, checkpoint=model.checkpoint, root=bad))
    empty_dir = tmp_path / "empty-draft"
    empty_dir.mkdir()
    with pytest.raises(UsageError, match="lacks config.json"):
        bad = replace(
            recipe_mod.RECIPE.parameters,
            speculation=replace(recipe_mod.RECIPE.speculation, method="dflash2"),
            draft_checkpoint=str(empty_dir),
        )
        bad.validate(ParameterContext(recipe=recipe_mod.RECIPE, checkpoint=model.checkpoint, root=bad))
    with pytest.raises(UsageError, match="--no-mtp"):
        no_mtp_args = parse_args(
            ["export", "qwen3.8-flash", "--no-mtp", "--draft-checkpoint", str(draft_dir)],
            recipes=recipes(),
        )
        resolve_parameters(model, no_mtp_args, configuration, multi_host=False)

    # recipe.prepare uses --draft-checkpoint directly without calling snapshot_download,
    # and sets strict_frontend_hashes based on pinned vs local checkpoint identity.
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda *a, **kw: pytest.fail("snapshot_download must not be called when --draft-checkpoint is set"),
    )
    captured = {}
    monkeypatch.setattr(
        bootstrap_mod,
        "prepare_model",
        lambda snapshot, config, **kw: captured.setdefault("config", config),
    )

    pinned_cfg = recipe_mod.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    assert pinned_cfg.draft_snapshot == draft_dir.resolve()
    assert pinned_cfg.strict_frontend_hashes is True
    assert pinned_cfg.language_model_only is True

    captured.clear()
    local_checkpoint = replace(plan.checkpoint, repository=str(tmp_path / "local-model"), revision="0" * 40)
    local_plan = replace(plan, checkpoint=local_checkpoint)
    local_cfg = recipe_mod.prepare(tmp_path / "local-model", local_plan, compile_forwards=False, kernel_cache=None, progress=None)
    assert local_cfg.draft_snapshot == draft_dir.resolve()
    assert local_cfg.strict_frontend_hashes is False


def test_local_qwen38_flash_hybrid_and_dflash2_checkpoints_validate_on_cpu():
    import os
    main_env = os.environ.get("FLARE_TEST_QWEN38_FLASH_SNAPSHOT")
    draft_env = os.environ.get("FLARE_TEST_QWEN38_FLASH_DFLASH2")
    if not (main_env and draft_env):
        pytest.skip("FLARE_TEST_QWEN38_FLASH_SNAPSHOT or FLARE_TEST_QWEN38_FLASH_DFLASH2 is not set")
    main_dir = Path(main_env)
    draft_dir = Path(draft_env)
    if not (main_dir.is_dir() and draft_dir.is_dir()):
        pytest.skip("local Qwen3.8 Flash Next hybrid or DFlash2 checkpoint is unavailable")

    manifest = checkpoint_mod.inspect_qwen38_checkpoint(
        main_dir, language_model_only=True, strict_frontend_hashes=False,
    )
    assert len(manifest.tensors) == 301_593
    assert len(manifest.shards) == 40
    lm_load = decoder_mod.planned_weight_load_bytes(
        manifest, TensorParallelShard(0, 1), expert_scale_compression="csf", language_model_only=True,
    )
    full_load = decoder_mod.planned_weight_load_bytes(
        manifest, TensorParallelShard(0, 1), expert_scale_compression="csf", language_model_only=False,
    )
    assert full_load - lm_load == 897_862_112

    template = bootstrap_mod._chat_template_asset(main_dir)
    assert template["sha256"] == "3b3e332d6e0dbaa3225fed0862b966b790b2a8e225f192a2a5a1a14412793f48"

    draft_cfg = draft_config_mod.load(draft_dir)
    draft_manifest = inspect_indexed_checkpoint(draft_dir)
    validate_metadata(draft_manifest, draft_cfg)
    assert len(draft_manifest.tensors) == 81
    assert draft_cfg.block_size == 8


def test_draft_headers_sha256_hashes_indexed_checkpoint_shards(tmp_path):
    from safetensors.torch import save_file

    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    save_file({"weight": torch.zeros((2, 2), dtype=torch.bfloat16)}, str(draft_dir / "model.safetensors"))

    digest = bootstrap_mod._draft_headers_sha256(draft_dir)
    indexed = inspect_indexed_checkpoint(draft_dir)
    expected = hashlib.sha256(
        indexed.shards[0].path.encode() + b"\0" + bytes.fromhex(indexed.shards[0].header_sha256)
    ).hexdigest()
    assert digest == expected
    assert bootstrap_mod._draft_headers_sha256(None) is None
    assert bootstrap_mod._draft_headers_sha256(tmp_path / "missing") is None
