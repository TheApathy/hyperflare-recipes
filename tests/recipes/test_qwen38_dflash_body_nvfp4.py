# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for opt-in NVFP4 DFlash2 draft body quantization on Qwen3.8 Flash Next."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ignition import planning
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

from hyperflare_recipes.components.dflash2 import _draft_activation_mode
from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
from hyperflare_recipes.components.dflash2_weights import DraftWeights, validate_metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.qwen38 import bootstrap as bootstrap_mod
from hyperflare_recipes.recipes.qwen38 import draft_config as draft_config_mod
from hyperflare_recipes.recipes.qwen38 import recipe as recipe_mod


import os
LOCAL_FLASH_DFLASH2 = Path(os.environ.get("FLARE_TEST_QWEN38_FLASH_DFLASH2") or "/nonexistent/qwen38-flash-dflash2")


def _gpu(capability=(12, 1), total_gib=128, free_gib=120, index=0):
    return planning.Gpu(
        index,
        "NVIDIA GB10" if capability == (12, 1) else "Test GPU",
        f"GPU-test-{index}",
        total_gib << 30,
        free_gib << 30,
        capability,
    )


def _flash_draft_config(*, num_layers: int = 5, vocab_size: int = 248320) -> DFlash2Config:
    expected = dict(draft_config_mod.EXPECTED)
    expected["num_hidden_layers"] = num_layers
    expected["vocab_size"] = vocab_size
    dflash_cfg = dict(expected["dflash_config"])
    if vocab_size <= dflash_cfg["mask_token_id"]:
        dflash_cfg["mask_token_id"] = vocab_size - 1
    expected["dflash_config"] = dflash_cfg
    text = {
        **expected,
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * num_layers,
        "dflash_config": dict(dflash_cfg),
    }
    return DFlash2Config.from_dict(
        text,
        target_hidden=2560,
        target_vocabulary=vocab_size,
        target_layers=48,
        expected=expected,
    )


def _flash_draft_shapes(config: DFlash2Config) -> dict[str, tuple[int, ...]]:
    c = config.text
    h, inter = c["hidden_size"], c["intermediate_size"]
    q = c["num_attention_heads"] * c["head_dim"]
    kv = c["num_key_value_heads"] * c["head_dim"]
    head = c["head_dim"]
    d = c["dflash_config"]
    shapes: dict[str, tuple[int, ...]] = {
        "fc.weight": (h, h * len(config.target_layers)),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (d["selector_rank"], h),
        "candidate_selector.predecessor_codebook": (c["vocab_size"], d["selector_rank"]),
        "candidate_selector.successor_codebook": (c["vocab_size"], d["selector_rank"]),
    }
    for layer in range(config.layers):
        p = f"layers.{layer}."
        for suffix, shape in (
            ("self_attn.q_proj.weight", (q, h)),
            ("self_attn.k_proj.weight", (kv, h)),
            ("self_attn.v_proj.weight", (kv, h)),
            ("self_attn.o_proj.weight", (h, q)),
            ("self_attn.q_norm.weight", (head,)),
            ("self_attn.k_norm.weight", (head,)),
            ("input_layernorm.weight", (h,)),
            ("post_attention_layernorm.weight", (h,)),
            ("mlp.gate_proj.weight", (inter, h)),
            ("mlp.up_proj.weight", (inter, h)),
            ("mlp.down_proj.weight", (h, inter)),
            ("attention_conv.base_kernel", (2, d["conv_kernel_size"], h)),
            (
                "attention_conv.kernel_projection.weight",
                (2 * d["conv_kernel_size"] * (h // d["conv_group_size"]), h),
            ),
            ("mlp_conv.base_kernel", (2, d["conv_kernel_size"], h)),
            (
                "mlp_conv.kernel_projection.weight",
                (2 * d["conv_kernel_size"] * (h // d["conv_group_size"]), h),
            ),
        ):
            shapes[p + suffix] = shape
    return shapes


@pytest.mark.parametrize("command", ["export", "debug-serve", "bench"])
def test_qwen38_flash_draft_body_nvfp4_cli_plan_and_combinations(command):
    model = resolve("qwen3.8-flash")
    gpus = (_gpu(),)

    default_args = parse_args([command, "qwen3.8-flash"], recipes=recipes())
    assert default_args.draft_body_quantization is None

    # --draft-body-quantization nvfp4 alone with --speculative-method dflash2.
    args = parse_args(
        [command, "qwen3.8-flash", "--speculative-method", "dflash2", "--draft-body-quantization", "nvfp4"],
        recipes=recipes(),
    )
    assert args.draft_body_quantization == "nvfp4"
    params = replace(resolve_parameters(model, args), max_concurrency=4)
    plan = planning.fit(model.recipe, model.checkpoint, gpus, parameters=params, reserve_bytes=0)
    assert plan.parameters.draft_quantization.draft_body_quantization == "nvfp4"
    assert plan.parameters.draft_quantization.draft_head_quantization is None
    assert plan.to_dict()["speculation"]["draft_body_quantization"] == "nvfp4"
    ctx = plan.parameter_context
    manifest = {key: (scope, value) for key, scope, value in plan.parameters.manifest_parameters(ctx)}
    assert manifest["speculation.draft_body_quantization"] == (ParameterScope.DRAFT_WEIGHT, "nvfp4")
    repro = plan.parameters.reproduction_args(ctx)
    assert repro[repro.index("--draft-body-quantization") + 1] == "nvfp4"
    assert any("draft body NVFP4" in part for part in plan.parameters.draft_quantization.status_parts(ctx))

    # Combined --draft-body-quantization nvfp4 + --draft-head-quantization nvfp4 + --online-mxfp8.
    combined_args = parse_args(
        [
            command,
            "qwen3.8-flash",
            "--speculative-method",
            "dflash2",
            "--online-mxfp8",
            "--draft-head-quantization",
            "nvfp4",
            "--draft-body-quantization",
            "nvfp4",
        ],
        recipes=recipes(),
    )
    combined_params = replace(resolve_parameters(model, combined_args), max_concurrency=4)
    combined_plan = planning.fit(model.recipe, model.checkpoint, gpus, parameters=combined_params, reserve_bytes=0)
    assert combined_plan.parameters.online_mxfp8.enabled is True
    assert combined_plan.parameters.draft_quantization.draft_head_quantization == "nvfp4"
    assert combined_plan.parameters.draft_quantization.draft_body_quantization == "nvfp4"
    assert combined_plan.to_dict()["speculation"]["draft_head_quantization"] == "nvfp4"
    assert combined_plan.to_dict()["speculation"]["draft_body_quantization"] == "nvfp4"
    combined_ctx = combined_plan.parameter_context
    body_entries = [
        entry
        for entry in combined_plan.parameters.manifest_parameters(combined_ctx)
        if entry[0] == "speculation.draft_body_quantization"
    ]
    assert body_entries == [("speculation.draft_body_quantization", ParameterScope.DRAFT_WEIGHT, "nvfp4")]
    head_entries = [
        entry
        for entry in combined_plan.parameters.manifest_parameters(combined_ctx)
        if entry[0] == "speculation.draft_head_quantization"
    ]
    assert head_entries == [("speculation.draft_head_quantization", ParameterScope.DRAFT_WEIGHT, "nvfp4")]
    status = combined_plan.parameters.draft_quantization.status_parts(combined_ctx)
    assert status == ["draft body NVFP4, draft head NVFP4"]


def test_qwen38_flash_draft_body_nvfp4_validation_rejections():
    model = resolve("qwen3.8-flash")
    recipe = model.recipe
    gpus = (_gpu(),)

    # Default method is mtp: --draft-body-quantization nvfp4 must be rejected.
    mtp_params = replace(
        recipe.parameters,
        max_concurrency=4,
        draft_quantization=replace(recipe.parameters.draft_quantization, draft_body_quantization="nvfp4"),
    )
    with pytest.raises(UsageError, match="--speculative-method dflash2"):
        planning.fit(recipe, model.checkpoint, gpus, parameters=mtp_params, reserve_bytes=0)

    # Disabled speculation (--no-mtp) must be rejected.
    with pytest.raises(UsageError, match="--no-mtp"):
        no_mtp_args = parse_args(
            ["export", "qwen3.8-flash", "--no-mtp", "--draft-body-quantization", "nvfp4"],
            recipes=recipes(),
        )
        resolve_parameters(model, no_mtp_args)
    with pytest.raises(UsageError, match="positive learned draft depth"):
        planning.fit(
            recipe,
            model.checkpoint,
            gpus,
            parameters=replace(mtp_params, speculation=None),
            reserve_bytes=0,
        )

    # Zero draft tokens with dflash2 must be rejected.
    with pytest.raises(UsageError, match="positive learned draft depth"):
        zero_depth = replace(
            mtp_params,
            speculation=replace(recipe.speculation, method="dflash2", draft_tokens=0, graph_budget=None),
        )
        planning.fit(recipe, model.checkpoint, gpus, parameters=zero_depth, reserve_bytes=0)

    # Unsupported format (mxfp8) must be rejected by draft_body_choices=("nvfp4",).
    with pytest.raises(UsageError, match="does not prepare this draft body format"):
        bad_fmt = replace(
            recipe.parameters,
            max_concurrency=4,
            speculation=replace(recipe.speculation, method="dflash2"),
            draft_quantization=replace(recipe.parameters.draft_quantization, draft_body_quantization="mxfp8"),
        )
        planning.fit(recipe, model.checkpoint, gpus, parameters=bad_fmt, reserve_bytes=0)

    # PreparationConfig mirrors recipe validation before weight loading.
    base = bootstrap_mod.PreparationConfig().parameters
    dflash = replace(base, speculation=replace(recipe.speculation, method="dflash2"))
    valid_cfg = bootstrap_mod.PreparationConfig(
        parameters=replace(
            dflash,
            online_mxfp8=replace(dflash.online_mxfp8, enabled=True),
            draft_quantization=replace(
                dflash.draft_quantization,
                draft_head_quantization="nvfp4",
                draft_body_quantization="nvfp4",
            ),
        ),
        draft_snapshot=Path("draft"),
    )
    assert valid_cfg.draft_body_quantization == "nvfp4"
    assert valid_cfg.draft_head_quantization == "nvfp4"
    assert valid_cfg.online_mxfp8 is True

    mtp_cfg_params = replace(base, speculation=recipe.speculation)
    with pytest.raises(ValueError, match="require DFlash2"):
        bootstrap_mod.PreparationConfig(
            parameters=replace(
                mtp_cfg_params,
                draft_quantization=replace(mtp_cfg_params.draft_quantization, draft_body_quantization="nvfp4"),
            )
        )
    with pytest.raises(ValueError, match="require DFlash2"):
        bootstrap_mod.PreparationConfig(
            parameters=replace(
                base,
                speculation=None,
                draft_quantization=replace(base.draft_quantization, draft_body_quantization="nvfp4"),
            )
        )
    for invalid in ("mxfp8", "fp8"):
        with pytest.raises(ValueError, match="draft body quantization must be nvfp4"):
            bootstrap_mod.PreparationConfig(
                parameters=replace(
                    dflash,
                    draft_quantization=replace(dflash.draft_quantization, draft_body_quantization=invalid),
                ),
                draft_snapshot=Path("draft"),
            )


def test_qwen38_flash_draft_body_nvfp4_weights_bytes_savings():
    recipe = recipe_mod.RECIPE
    checkpoint = recipe.checkpoints[0]
    expected_saving = draft_config_mod.WEIGHT_BYTES - draft_config_mod.NVFP4_WEIGHT_BYTES
    assert expected_saving == 644_719_120

    dflash_spec = replace(recipe.parameters.speculation, method="dflash2")
    for encoding in ("csf", None):
        scale_params = ExpertScaleCompressionParameters(encoding=encoding)
        bf16_params = replace(
            recipe.parameters,
            speculation=dflash_spec,
            expert_scale_compression=scale_params,
        )
        nvfp4_params = replace(
            bf16_params,
            draft_quantization=replace(bf16_params.draft_quantization, draft_body_quantization="nvfp4"),
        )
        for world_size in (1, 2, 4):
            bf16_bytes = recipe.weights_bytes(checkpoint, world_size, bf16_params)
            nvfp4_bytes = recipe.weights_bytes(checkpoint, world_size, nvfp4_params)
            assert bf16_bytes - nvfp4_bytes == expected_saving // world_size

        # SM103 GPU context preserves expanded expert scales while still applying NVFP4 draft savings.
        sm103 = (_gpu((10, 3), total_gib=192, free_gib=180),)
        base = recipe.base_weights_bytes(checkpoint, 1, dflash_spec)
        sm103_bf16 = bf16_params.adjust_weights_bytes(
            base,
            ParameterContext(
                recipe=recipe, checkpoint=checkpoint, root=bf16_params,
                defaults=recipe.parameters, world_size=1, gpus=sm103,
            ),
        )
        sm103_nvfp4 = nvfp4_params.adjust_weights_bytes(
            base,
            ParameterContext(
                recipe=recipe, checkpoint=checkpoint, root=nvfp4_params,
                defaults=recipe.parameters, world_size=1, gpus=sm103,
            ),
        )
        assert sm103_bf16 - sm103_nvfp4 == expected_saving

    # End-to-end GB10 planning.fit reclaims exact draft bytes and increases KV cache pages.
    gb10 = (_gpu((12, 1), total_gib=128, free_gib=120),)
    bf16_plan_params = replace(recipe.parameters, max_concurrency=4, speculation=dflash_spec)
    nvfp4_plan_params = replace(
        bf16_plan_params,
        draft_quantization=replace(bf16_plan_params.draft_quantization, draft_body_quantization="nvfp4"),
    )
    bf16_plan = planning.fit(recipe, checkpoint, gb10, parameters=bf16_plan_params)
    nvfp4_plan = planning.fit(recipe, checkpoint, gb10, parameters=nvfp4_plan_params)
    assert bf16_plan.weights_bytes - nvfp4_plan.weights_bytes == expected_saving
    assert nvfp4_plan.pages > bf16_plan.pages


def test_qwen38_flash_identity_separates_draft_body_and_head_quantization():
    manifest = SimpleNamespace(headers_sha256={"model": "h"}, metadata_sha256={"config.json": "c"})
    draft_cfg = SimpleNamespace(text={"hidden_size": 2560, "sliding_window": 2048})
    base = bootstrap_mod.PreparationConfig().parameters
    dflash = replace(base, speculation=replace(recipe_mod.RECIPE.speculation, method="dflash2"))

    def make_id(*, online=False, body=None, head=None):
        cfg = bootstrap_mod.PreparationConfig(
            parameters=replace(
                dflash,
                online_mxfp8=replace(dflash.online_mxfp8, enabled=online),
                draft_quantization=replace(
                    dflash.draft_quantization,
                    draft_body_quantization=body,
                    draft_head_quantization=head,
                ),
            ),
            draft_snapshot=Path("draft"),
        )
        return bootstrap_mod._identity(manifest, config=cfg, draft_config=draft_cfg)

    ids = [
        make_id(online=False, body=None, head=None),
        make_id(online=True, body=None, head=None),
        make_id(online=False, body="nvfp4", head=None),
        make_id(online=True, body="nvfp4", head=None),
        make_id(online=False, body="nvfp4", head="nvfp4"),
        make_id(online=False, body=None, head="nvfp4"),
    ]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("online_mxfp8", [False, True])
def test_qwen38_flash_draft_weights_load_nvfp4_geometry_and_no_double_quant(
    monkeypatch, world_size, online_mxfp8,
):
    from hyperflare_recipes.components import dflash2_weights

    config = _flash_draft_config(num_layers=5, vocab_size=64)
    shapes = _flash_draft_shapes(config)
    sources = {name: torch.ones(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}
    manifest = SimpleNamespace(
        tensors={name: SimpleNamespace(shape=shape, dtype="BF16") for name, shape in shapes.items()},
    )
    monkeypatch.setattr(dflash2_weights, "inspect_indexed_checkpoint", lambda snapshot: manifest)

    def enter(loader):
        loader._sources = sources
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)
    monkeypatch.setattr(dflash2_weights, "persistent_cat", lambda tensors: torch.cat(tensors))

    nvfp4_calls: list[tuple[int, int]] = []
    mxfp8_calls: list[tuple[int, int]] = []

    def nvfp4_stub(tensor):
        nvfp4_calls.append(tuple(tensor.shape))
        return SimpleNamespace(tag="nvfp4", out_features=tensor.shape[0], in_features=tensor.shape[1])

    def mxfp8_stub(tensor):
        mxfp8_calls.append(tuple(tensor.shape))
        return SimpleNamespace(tag="mxfp8", out_features=tensor.shape[0], in_features=tensor.shape[1])

    monkeypatch.setattr(dflash2_weights, "quantize_bf16_linear_as_nvfp4", nvfp4_stub)
    monkeypatch.setattr(dflash2_weights, "quantize_bf16_linear_as_mxfp8", mxfp8_stub)

    shard = TensorParallelShard(0, world_size)
    loaded = DraftWeights.load(
        "unused", config, "cpu", shard, online_mxfp8=online_mxfp8, body_quantization="nvfp4",
    )

    # online_mxfp8 must NOT double-quantize or invoke MXFP8 when body_quantization="nvfp4".
    assert mxfp8_calls == []
    # fc + context_kv + 5 layers * (qkv, output, mlp.gate_up, mlp.down) = 22 body projections.
    assert len(nvfp4_calls) == 22
    # Every Qwen3.8-Flash-Next DFlash2 body projection is 128-aligned in both dimensions across TP1/2/4.
    for rows, cols in nvfp4_calls:
        assert rows % 128 == 0 and cols % 128 == 0, (world_size, rows, cols)

    assert (loaded.projection.out_features, loaded.projection.in_features) == (2560 // world_size, 12800)
    assert (loaded.context_kv.out_features, loaded.context_kv.in_features) == (10240 // world_size, 2560)
    for layer in loaded.layers:
        assert (layer.qkv.out_features, layer.qkv.in_features) == (6144 // world_size, 2560)
        assert (layer.output.out_features, layer.output.in_features) == (2560, 4096 // world_size)
        assert (layer.mlp.gate_up.out_features, layer.mlp.gate_up.in_features) == (15360 // world_size, 2560)
        assert (layer.mlp.down.out_features, layer.mlp.down.in_features) == (2560, 7680 // world_size)
        for bf16_tensor in (
            layer.query_norm,
            layer.key_norm,
            layer.input_norm,
            layer.post_attention_norm,
            layer.attention_conv["base"],
            layer.attention_conv["projection"],
            layer.mlp_conv["base"],
            layer.mlp_conv["projection"],
        ):
            assert isinstance(bf16_tensor, torch.Tensor) and bf16_tensor.dtype == torch.bfloat16
    for bf16_tensor in (
        loaded.hidden_norm,
        loaded.norm,
        loaded.selector["projection"],
        loaded.selector["predecessor"],
        loaded.selector["successor"],
    ):
        assert isinstance(bf16_tensor, torch.Tensor) and bf16_tensor.dtype == torch.bfloat16


@pytest.mark.parametrize("online_mxfp8,body,head", [
    (False, None, None),
    (False, "nvfp4", None),
    (False, "nvfp4", "nvfp4"),
    (True, "nvfp4", "nvfp4"),
])
def test_qwen38_bootstrap_forwards_draft_body_head_and_session_namespace(
    tmp_path, monkeypatch, online_mxfp8, body, head,
):
    from hyperflare_recipes.components import dflash2_weights, vocabulary

    recorded: dict[str, object] = {}

    class StopAtSession(RuntimeError):
        pass

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(is_integrated=False),
    )
    monkeypatch.setattr(
        bootstrap_mod,
        "inspect_qwen38_checkpoint",
        lambda snapshot, **kw: SimpleNamespace(
            headers_sha256="h" * 64,
            metadata_sha256={"config.json": "c" * 64},
            shard_paths=(),
        ),
    )
    fake_head = torch.zeros((16, 16), dtype=torch.bfloat16)
    fake_embed = torch.zeros((16, 64), dtype=torch.bfloat16)
    fake_weights = SimpleNamespace(
        tree=SimpleNamespace(
            model=SimpleNamespace(language_model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=fake_embed))),
            lm_head=SimpleNamespace(weight=fake_head),
        ),
    )
    monkeypatch.setattr(bootstrap_mod.ModelWeights, "load", lambda *a, **kw: fake_weights)
    monkeypatch.setattr(draft_config_mod, "load", lambda snap: _flash_draft_config(num_layers=5, vocab_size=248320))
    monkeypatch.setattr(
        dflash2_weights.DraftWeights,
        "load",
        classmethod(lambda cls, snap, cfg, dev, shard, **kw: recorded.setdefault("draft_load_kwargs", kw) or SimpleNamespace()),
    )
    monkeypatch.setattr(
        vocabulary,
        "nvfp4_draft_head",
        lambda h: recorded.setdefault("nvfp4_head_called", True) and SimpleNamespace(tag="nvfp4_head"),
    )
    monkeypatch.setattr(bootstrap_mod.PLETable, "load", lambda *a, **kw: SimpleNamespace())

    def fake_session(**kw):
        recorded["session_namespace"] = kw["namespace"]
        raise StopAtSession()

    monkeypatch.setattr(bootstrap_mod, "preparation_session", fake_session)

    base = bootstrap_mod.PreparationConfig().parameters
    params = replace(
        base,
        speculation=replace(recipe_mod.RECIPE.speculation, method="dflash2"),
        online_mxfp8=replace(base.online_mxfp8, enabled=online_mxfp8),
        draft_quantization=replace(
            base.draft_quantization,
            draft_body_quantization=body,
            draft_head_quantization=head,
        ),
    )
    cfg = bootstrap_mod.PreparationConfig(parameters=params, draft_snapshot=tmp_path)

    with pytest.raises(StopAtSession):
        bootstrap_mod._prepare_model(tmp_path, cfg, transient=nullcontext())

    assert recorded["draft_load_kwargs"]["online_mxfp8"] is online_mxfp8
    assert recorded["draft_load_kwargs"]["body_quantization"] == body
    assert recorded.get("nvfp4_head_called", False) is (head == "nvfp4")
    ns = recorded["session_namespace"]
    assert ns["online_mxfp8"] is online_mxfp8
    assert ns["draft_head_quantization"] == head
    if body is None:
        assert "draft_body_quantization" not in ns
    else:
        assert ns["draft_body_quantization"] == body


def test_local_qwen38_flash_dflash2_tensors_and_nvfp4_resident_bytes():
    if not (LOCAL_FLASH_DFLASH2 / "model.safetensors").is_file():
        pytest.skip("local Qwen3.8-Flash-Next-DFlash2 checkpoint is unavailable")

    cfg = draft_config_mod.load(LOCAL_FLASH_DFLASH2)
    manifest = inspect_indexed_checkpoint(LOCAL_FLASH_DFLASH2)
    validate_metadata(manifest, cfg)
    assert len(manifest.tensors) == 81

    body_linear_names = {"fc.weight"}
    for layer in range(cfg.layers):
        for suffix in (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ):
            body_linear_names.add(f"layers.{layer}.{suffix}")

    body_bf16_bytes = 0
    non_body_bf16_bytes = 0
    context_kv_bf16_bytes = 0
    for name, meta in manifest.tensors.items():
        assert meta.dtype == "BF16"
        if name in body_linear_names:
            rows, cols = meta.shape
            # Every single body linear is 128-aligned in both dims at TP1, TP2, and TP4.
            assert rows % 128 == 0 and cols % 128 == 0, (name, meta.shape)
            body_bf16_bytes += meta.nbytes
            if name.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight")):
                context_kv_bf16_bytes += meta.nbytes
        else:
            non_body_bf16_bytes += meta.nbytes

    # NVFP4 uses 0.5 B/weight + 1/16 B/weight scale = 9/32 of BF16 bytes, plus 4 B FP32 gain per linear.
    num_nvfp4_linears = 2 + 4 * cfg.layers  # fc, context_kv, plus (qkv, o_proj, gate_up, down) per layer
    nvfp4_resident = (
        (body_bf16_bytes + context_kv_bf16_bytes) * 9 // 32
        + num_nvfp4_linears * 4
        + non_body_bf16_bytes
    )
    assert nvfp4_resident == draft_config_mod.NVFP4_WEIGHT_BYTES


def _decoded_nvfp4(weight):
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


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6))


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@torch.no_grad()
def test_qwen38_flash_1layer_nvfp4_draft_body_cuda_loading_and_forward_parity(tmp_path):
    """Verify 1-layer Qwen3.8-Flash-Next (hidden=2560, intermediate=7680) NVFP4 draft body parity on CUDA."""
    from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight
    from b12x.preparation import PreparationSession
    from safetensors.torch import save_file

    from hyperflare_recipes.components.dflash2 import DraftAttention, DraftScratch, PreparedContext, _draft_templates
    from hyperflare_recipes.components.mlp import PreparedMLP
    from hyperflare_recipes.components.paged_batch import Metadata
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from tests.components.dflash_readback_support import ProjectionReadback

    torch.manual_seed(6001)
    # Compact vocab keeps synthetic safetensors small while exercising exact Flash-Next body geometry.
    config = _flash_draft_config(num_layers=1, vocab_size=1024)
    shapes = _flash_draft_shapes(config)
    tensors = {}
    for name, shape in shapes.items():
        if name.endswith("norm.weight"):
            tensors[name] = (1.0 + 0.05 * torch.randn(shape)).bfloat16()
        else:
            tensors[name] = (0.04 * torch.randn(shape)).bfloat16()

    ckpt_dir = tmp_path / "flash-dflash2-1l"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(config.text))
    save_file(tensors, str(ckpt_dir / "model.safetensors"))

    shard = TensorParallelShard(0, 1)
    # Passing online_mxfp8=True alongside body_quantization="nvfp4" verifies no double-quantization.
    draft = DraftWeights.load(
        ckpt_dir, config, "cuda:0", shard, online_mxfp8=True, body_quantization="nvfp4",
    )
    layer = draft.layers[0]
    for weight, expected_shape in (
        (draft.projection, (2560, 12800)),
        (draft.context_kv, (2048, 2560)),
        (layer.qkv, (6144, 2560)),
        (layer.output, (2560, 4096)),
        (layer.mlp.gate_up, (15360, 2560)),
        (layer.mlp.down, (2560, 7680)),
    ):
        assert isinstance(weight, NVFP4LinearWeight)
        assert weight.activation_global_scale is None
        assert weight.global_scale_kind == "multiplier"
        assert (weight.out_features, weight.in_features) == expected_shape
        assert _draft_activation_mode(weight) == "a16"

    for actual, name in (
        (draft.hidden_norm, "hidden_norm.weight"),
        (draft.norm, "norm.weight"),
        (layer.query_norm, "layers.0.self_attn.q_norm.weight"),
        (layer.key_norm, "layers.0.self_attn.k_norm.weight"),
        (layer.input_norm, "layers.0.input_layernorm.weight"),
        (layer.post_attention_norm, "layers.0.post_attention_layernorm.weight"),
        (layer.attention_conv["base"], "layers.0.attention_conv.base_kernel"),
        (layer.attention_conv["projection"], "layers.0.attention_conv.kernel_projection.weight"),
        (layer.mlp_conv["base"], "layers.0.mlp_conv.base_kernel"),
        (layer.mlp_conv["projection"], "layers.0.mlp_conv.kernel_projection.weight"),
        (draft.selector["projection"], "candidate_selector.hidden_projection.weight"),
        (draft.selector["predecessor"], "candidate_selector.predecessor_codebook"),
        (draft.selector["successor"], "candidate_selector.successor_codebook"),
    ):
        assert actual.dtype == torch.bfloat16
        assert torch.equal(actual.cpu(), tensors[name]), name

    assert _relative_error(_decoded_nvfp4(draft.projection), tensors["fc.weight"].cuda()) < 0.12

    weights_facade = SimpleNamespace(
        config=SimpleNamespace(draft=config),
        shard=shard,
        draft=draft,
    )
    source = torch.randn((8, 2560), device="cuda:0", dtype=torch.bfloat16)
    ctx_source = torch.randn((16, 12800), device="cuda:0", dtype=torch.bfloat16)
    batch = Metadata.allocate(8, 1, 1, "cuda:0", samples=8)
    ctx_batch = Metadata.allocate(16, 2, 1, "cuda:0", samples=16)
    batch.set(
        torch.tensor([17], device="cuda:0"),
        torch.tensor([8], device="cuda:0", dtype=torch.int32),
        torch.tensor([1], device="cuda:0"),
        torch.zeros((1, 1), device="cuda:0", dtype=torch.int32),
        torch.zeros((1, 8), device="cuda:0", dtype=torch.int64),
        torch.tensor([1], device="cuda:0", dtype=torch.int32),
    )
    ctx_batch.set(
        torch.tensor([2047, 0], device="cuda:0"),
        torch.tensor([8, 0], device="cuda:0", dtype=torch.int32),
        torch.tensor([1, 2], device="cuda:0"),
        torch.zeros((2, 1), device="cuda:0", dtype=torch.int32),
        torch.zeros((2, 8), device="cuda:0", dtype=torch.int64),
        torch.tensor([2], device="cuda:0", dtype=torch.int32),
    )
    counts = torch.tensor([8, 0], device="cuda:0", dtype=torch.int32)
    history = {
        f"draft0.{kind}": torch.zeros((3, 2048, 8, 128), device="cuda:0", dtype=torch.float8_e4m3fn)
        for kind in ("key", "value")
    }
    arena = ScratchArena("cuda:0")
    with PreparationSession(device="cuda:0", autotune=False) as session:
        context = PreparedContext(
            weights_facade, ctx_source, ctx_batch, SimpleNamespace(reserved_region=history.__getitem__),
            session=session, name="flash_nvfp4.context", workspace=arena, runtime=None, coordinator=None,
        )
        projected_readback = torch.empty((16, 2560), dtype=torch.bfloat16, device="cuda:0")
        kv_readback = torch.empty((16, 2048), dtype=torch.bfloat16, device="cuda:0")
        context.project_kv = ProjectionReadback(context.project_kv, kv_readback, source=projected_readback)

        geometry = DraftScratch.allocate(config, shard, 8, "cuda:0")
        scratch = _draft_templates(config, shard, geometry, "cuda:0")
        attention = DraftAttention(
            0, layer, source, config, shard, scratch, batch,
            SimpleNamespace(reserved_region=history.__getitem__), runtime=None, coordinator=None,
            session=session, name="flash_nvfp4.attention0", workspace=arena,
        )
        mlp = PreparedMLP(
            source, layer.mlp, scratch.mlp.gate_up, scratch.mlp.intermediate, scratch.mlp.output,
            session=session, name="flash_nvfp4.mlp0", workspace=arena,
            activation_mode=_draft_activation_mode(layer.mlp.gate_up),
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
            scratch.qkv.copy_(projected)
            scratch.output.copy_(output)
            mlp(source)

        forward = compile_forward(body)
        forward()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            forward()

        ctx_source.normal_()
        source.normal_()
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        for stat in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
            assert before[stat] == after[stat], stat

        def ref(proj, x):
            return F.linear(x.float(), _decoded_nvfp4(proj.weight).float()).bfloat16()

        projected_expected = _rms(ref(context.project, ctx_source), draft.hidden_norm)
        assert _relative_error(projected_readback, projected_expected) < 0.015
        assert _relative_error(kv_readback, ref(context.project_kv, projected_readback)) < 0.015
        assert _relative_error(scratch.qkv, ref(attention.qkv, source)) < 0.015
        assert _relative_error(scratch.mlp.gate_up, ref(mlp.up_projection, source)) < 0.015
        gate, up = scratch.mlp.gate_up.chunk(2, -1)
        assert _relative_error(scratch.mlp.intermediate, F.silu(gate) * up) < 0.015
        assert _relative_error(scratch.mlp.output, ref(mlp.down_projection, scratch.mlp.intermediate)) < 0.015

        # Check end-to-end quantized MLP output matches decoded-NVFP4 SwiGLU tightly
        # and stays within compounded 3-projection NVFP4 tolerance of BF16 weights.
        decoded_gate_up = F.linear(source.float(), _decoded_nvfp4(mlp.up_projection.weight).float()).bfloat16()
        decoded_gate, decoded_up = decoded_gate_up.chunk(2, -1)
        decoded_down = F.linear(
            (F.silu(decoded_gate) * decoded_up).float(),
            _decoded_nvfp4(mlp.down_projection.weight).float(),
        ).bfloat16()
        assert _relative_error(scratch.mlp.output, decoded_down) < 0.015
        bf16_gate = F.linear(source.float(), tensors["layers.0.mlp.gate_proj.weight"].cuda().float())
        bf16_up = F.linear(source.float(), tensors["layers.0.mlp.up_proj.weight"].cuda().float())
        bf16_down = F.linear(F.silu(bf16_gate) * bf16_up, tensors["layers.0.mlp.down_proj.weight"].cuda().float()).bfloat16()
        assert _relative_error(scratch.mlp.output, bf16_down) < 0.20
        graph.reset()
