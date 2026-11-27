# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for 8.50 bpw INT8 block-32 BF16-scale LM head projection and Qwen3.8 wiring."""

from __future__ import annotations

import math
import pickle
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.cli import parse_args
from ignition.cli.config import Configuration
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_recipes.components.int8_projection import (
    Int8Block32Projection,
    Int8Block32Weight,
    int8_block32_lm_head,
)
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.recipes import ResolvedModel, recipes
from hyperflare_recipes.recipes.qwen38 import bootstrap as bootstrap_mod
from hyperflare_recipes.recipes.qwen38 import recipe as recipe_mod


def _gpu(capability=(12, 1), total_gib=128, free_gib=120):
    return planning.Gpu(
        0,
        "NVIDIA GB10" if capability == (12, 1) else "Test GPU",
        "GPU-test",
        total_gib << 30,
        free_gib << 30,
        capability,
    )


def test_int8_block32_lm_head_exactness_eager_functional_and_pickle():
    torch.manual_seed(42)
    rows, cols = 256, 256
    w = (torch.randn((rows, cols), dtype=torch.float32) * 0.015).to(torch.bfloat16)
    qw = int8_block32_lm_head(w, rows_per_chunk=64)
    assert isinstance(qw, Int8Block32Weight)
    assert qw.values.shape == (rows, cols)
    assert qw.scales.shape == (rows, cols // 32)

    x_raw = torch.randn((8, cols), dtype=torch.float32)
    x = (w[:8].float() / w[:8].float().pow(2).mean(-1, keepdim=True).sqrt() * 2.0 + x_raw * 0.5).to(torch.bfloat16)
    out = torch.empty((8, rows), dtype=torch.bfloat16)
    proj = Int8Block32Projection(x, qw, out, session=None, name="test.lm_head")
    y = proj(x)
    assert y is out

    ref = x.float() @ w.float().t()
    l_hat = y.float()
    sqnr = 10.0 * math.log10((ref.pow(2).sum() / (ref - l_hat).pow(2).sum().clamp_min(1e-30)).item())
    assert sqnr >= 42.0, f"expected >= 42 dB logit SQNR, got {sqnr:.2f} dB"
    assert (l_hat.argmax(-1) == ref.argmax(-1)).all()
    p_ref = torch.softmax(ref, dim=-1)
    kl = (p_ref * (torch.log_softmax(ref, dim=-1) - torch.log_softmax(l_hat, dim=-1))).sum(dim=-1)
    assert kl.max().item() < 1e-4

    # Functional mode allocates output per call and survives pickle round-trip cleanly.
    proj.functional(session=None)
    restored = pickle.loads(pickle.dumps(proj))
    y2 = restored(x)
    assert torch.equal(y, y2)

    # Aliasing input and output is rejected.
    alias = torch.empty((8, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="alias"):
        Int8Block32Projection(alias, qw, alias, session=None, name="alias.lm_head")


def test_prepare_projection_and_vocabulary_dispatch_int8_block32():
    w = (torch.randn((64, 128), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    qw = int8_block32_lm_head(w)
    x = torch.randn((4, 128), dtype=torch.bfloat16)
    out = torch.empty((4, 64), dtype=torch.bfloat16)

    p = prepare_projection(x, qw, out, session=None, name="head", workspace=None)
    assert isinstance(p, Int8Block32Projection)
    with pytest.raises(ValueError, match="bias is not supported"):
        prepare_projection(x, qw, out, session=None, name="head", workspace=None, bias=torch.zeros(64, dtype=torch.bfloat16))

    vocab = PreparedVocabularyProjection(
        x, qw, out, out, runtime=None, session=None, coordinator=None, name="vocab", gather=False
    )
    assert isinstance(vocab.projection, Int8Block32Projection)
    assert vocab(x).shape == (4, 64)


def test_qwen38_lm_head_quantization_cli_validation_memory_and_identity(tmp_path):
    reg = recipes()
    model = ResolvedModel(recipe_mod.RECIPE, recipe_mod.RECIPE.checkpoints[0])
    cfg = Configuration(tmp_path / "config.toml", {}, False)
    args = parse_args(["export", "qwen3.8-flash", "--lm-head-quantization", "int8-block32"], recipes=reg)
    params = resolve_parameters(model, args, cfg, multi_host=False)
    assert params.lm_head_quantization == "int8-block32"

    # Valid on SM121 GB10, rejected on non-SM120/121 and with --prompt-logprobs.
    ctx_gb10 = ParameterContext(recipe=recipe_mod.RECIPE, checkpoint=model.checkpoint, root=params, gpus=(_gpu((12, 1)),), world_size=1)
    params.validate(ctx_gb10)

    ctx_sm103 = ParameterContext(recipe=recipe_mod.RECIPE, checkpoint=model.checkpoint, root=params, gpus=(_gpu((10, 3)),), world_size=1)
    with pytest.raises(UsageError, match="SM120/121"):
        params.validate(ctx_sm103)

    args_lp = parse_args(
        ["export", "qwen3.8-flash", "--lm-head-quantization", "int8-block32", "--prompt-logprobs"], recipes=reg
    )
    with pytest.raises(UsageError, match="--prompt-logprobs"):
        params_lp = resolve_parameters(model, args_lp, cfg, multi_host=False)
        params_lp.validate(ParameterContext(recipe=recipe_mod.RECIPE, checkpoint=model.checkpoint, root=params_lp, gpus=(_gpu((12, 1)),), world_size=1))

    # Weight memory adjustment reflects exact 595,968,000 B savings on TP1 (and halved on TP2).
    default_params = recipe_mod.Qwen38Parameters()
    base = 70_000_000_000
    assert default_params.adjust_weights_bytes(base, ctx_gb10) - params.adjust_weights_bytes(base, ctx_gb10) == 595_968_000
    ctx_tp2 = ParameterContext(recipe=recipe_mod.RECIPE, checkpoint=model.checkpoint, root=params, gpus=(_gpu((12, 1)), _gpu((12, 1))), world_size=2)
    assert default_params.adjust_weights_bytes(base, ctx_tp2) - params.adjust_weights_bytes(base, ctx_tp2) == 595_968_000 // 2

    # Preparation identity separates INT8 block-32 LM head cores from BF16 cores.
    manifest = SimpleNamespace(headers_sha256="a" * 64, metadata_sha256={"config.json": "b" * 64})
    id_bf16 = bootstrap_mod._identity(manifest, 1, config=bootstrap_mod.PreparationConfig(parameters=default_params))
    id_int8 = bootstrap_mod._identity(manifest, 1, config=bootstrap_mod.PreparationConfig(parameters=params))
    assert id_bf16 != id_int8


def test_qwen38_dense_lm_head_quantization_cli_validation_memory_and_identity(tmp_path):
    from hyperflare_recipes.recipes.qwen38_dense import bootstrap as dense_boot
    from hyperflare_recipes.recipes.qwen38_dense import recipe as dense_recipe

    reg = recipes()
    model = ResolvedModel(dense_recipe.RECIPE, dense_recipe.RECIPE.checkpoints[0])
    cfg = Configuration(tmp_path / "config.toml", {}, False)
    args = parse_args(["export", "qwen3.8-27b", "--lm-head-quantization", "int8-block32"], recipes=reg)
    params = resolve_parameters(model, args, cfg, multi_host=False)
    assert params.lm_head_quantization == "int8-block32"

    ctx_gb10 = ParameterContext(recipe=dense_recipe.RECIPE, checkpoint=model.checkpoint, root=params, gpus=(_gpu((12, 1)),), world_size=1)
    params.validate(ctx_gb10)

    ctx_sm103 = ParameterContext(recipe=dense_recipe.RECIPE, checkpoint=model.checkpoint, root=params, gpus=(_gpu((10, 3)),), world_size=1)
    with pytest.raises(UsageError, match="SM120/121"):
        params.validate(ctx_sm103)

    default_params = dense_recipe.Qwen38DenseParameters()
    base = 24_000_000_000
    assert default_params.adjust_weights_bytes(base, ctx_gb10) - params.adjust_weights_bytes(base, ctx_gb10) == 1_191_936_000

    id_bf16 = dense_boot.session_identity(
        config={}, headers=["a"], draft=None, draft_headers=[], draft_block_size=8, study_widths=(),
        online_mxfp8=False, draft_head_quantization=None, lm_head_quantization=None,
    )
    id_int8 = dense_boot.session_identity(
        config={}, headers=["a"], draft=None, draft_headers=[], draft_block_size=8, study_widths=(),
        online_mxfp8=False, draft_head_quantization=None, lm_head_quantization="int8-block32",
    )
    assert id_bf16 != id_int8


def test_qwen38_deterministic_flag_propagates_to_identity_and_session(tmp_path, monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import tuning as qwen38_tuning

    reg = recipes()
    model = ResolvedModel(recipe_mod.RECIPE, recipe_mod.RECIPE.checkpoints[0])
    cfg = Configuration(tmp_path / "config.toml", {}, False)
    args = parse_args(["export", "qwen3.8-flash", "--deterministic"], recipes=reg)
    params = resolve_parameters(model, args, cfg, multi_host=False)
    assert params.deterministic is True

    default_params = recipe_mod.Qwen38Parameters()
    assert default_params.deterministic is False
    manifest = SimpleNamespace(headers_sha256="a" * 64, metadata_sha256={"config.json": "b" * 64})
    id_default = bootstrap_mod._identity(manifest, 1, config=bootstrap_mod.PreparationConfig(parameters=default_params))
    id_det = bootstrap_mod._identity(manifest, 1, config=bootstrap_mod.PreparationConfig(parameters=params))
    assert id_default != id_det

    captured = {}
    monkeypatch.setattr(
        qwen38_tuning,
        "RecordedPreparationSession",
        lambda **kwargs: captured.update(kwargs) or SimpleNamespace(**kwargs),
    )
    qwen38_tuning.preparation_session(device=torch.device("cpu"), checkpoint="rev", deterministic_output=False)
    assert captured["deterministic_output"] is False
    assert not captured["numerical_policy"].endswith("-deterministic")

    captured.clear()
    qwen38_tuning.preparation_session(device=torch.device("cpu"), checkpoint="rev", deterministic_output=True)
    assert captured["deterministic_output"] is True
    assert captured["numerical_policy"].endswith("-deterministic")


def test_gemma4_lm_head_quantization_cli_validation_and_memory(tmp_path):
    from hyperflare_recipes.recipes.gemma4 import bootstrap as gemma4_boot
    from hyperflare_recipes.recipes.gemma4 import recipe as gemma4_recipe

    reg = recipes()
    model = ResolvedModel(gemma4_recipe.RECIPE, gemma4_recipe.RECIPE.checkpoints[7])  # gemma-4-26b-a4b-nvfp4
    cfg = Configuration(tmp_path / "config.toml", {}, False)
    args = parse_args(["export", "gemma-4-26b-a4b-nvfp4", "--lm-head-quantization", "int8-block32"], recipes=reg)
    params = resolve_parameters(model, args, cfg, multi_host=False)
    assert params.lm_head_quantization == "int8-block32"

    ctx_gb10 = ParameterContext(recipe=gemma4_recipe.RECIPE, checkpoint=model.checkpoint, root=params, gpus=(_gpu((12, 1)),), world_size=1)
    params.validate(ctx_gb10)

    ctx_sm103 = ParameterContext(recipe=gemma4_recipe.RECIPE, checkpoint=model.checkpoint, root=params, gpus=(_gpu((10, 3)),), world_size=1)
    with pytest.raises(UsageError, match="SM120/121"):
        params.validate(ctx_sm103)

    args_lp = parse_args(
        ["export", "gemma-4-26b-a4b-nvfp4", "--lm-head-quantization", "int8-block32", "--prompt-logprobs"], recipes=reg
    )
    with pytest.raises(UsageError, match="--prompt-logprobs"):
        params_lp = resolve_parameters(model, args_lp, cfg, multi_host=False)
        params_lp.validate(ParameterContext(recipe=gemma4_recipe.RECIPE, checkpoint=model.checkpoint, root=params_lp, gpus=(_gpu((12, 1)),), world_size=1))

    default_params = gemma4_recipe.Gemma4Parameters()
    base = 18_476_148_292
    # Tied Gemma-4-26B head adds an 8.50 bpw [262144, 2816] copy (784,334,848 B) alongside BF16 embed_tokens.
    assert params.adjust_weights_bytes(base, ctx_gb10) - default_params.adjust_weights_bytes(base, ctx_gb10) == (262_144 * 2_816 * 17) // 16

    prep_cfg = gemma4_boot.PreparationConfig(parameters=params)
    assert prep_cfg.lm_head_quantization == "int8-block32"
