# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8 UMA page-cache release and batch-sized GDN recovery records."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.qwen38.decoder import gdn_records_for_rows
from ignition.components.sampling import DeviceRequestState
from ignition.preparation import host_memory


@pytest.mark.parametrize("integrated", [True, False])
@pytest.mark.parametrize("mtp", [False, True])
def test_qwen38_dense_bootstrap_releases_page_cache_on_integrated_gpus(tmp_path, monkeypatch, integrated, mtp):
    from hyperflare_recipes.recipes.qwen38_dense import bootstrap

    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    target_dir.mkdir()
    draft_dir.mkdir()
    target_shards = (target_dir / "model-00001.safetensors", target_dir / "model-00002.safetensors")
    draft_shards = (draft_dir / "draft-00001.safetensors",)

    manifests = {
        target_dir.resolve(): SimpleNamespace(
            shards=(SimpleNamespace(header_sha256="t1"), SimpleNamespace(header_sha256="t2")),
            shard_paths=target_shards,
        ),
        draft_dir.resolve(): SimpleNamespace(
            shards=(SimpleNamespace(header_sha256="d1"),),
            shard_paths=draft_shards,
        ),
    }

    released = []

    class StopAfterRelease(RuntimeError):
        pass

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(is_integrated=integrated),
    )
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda path: manifests[Path(path).resolve()])
    monkeypatch.setattr(bootstrap.ModelWeights, "load", lambda *args, **kwargs: SimpleNamespace(config=None))
    monkeypatch.setattr(host_memory, "release_page_cache", lambda paths: released.append(tuple(paths)))
    monkeypatch.setattr(bootstrap, "release_unused", lambda: (_ for _ in ()).throw(StopAfterRelease()))

    base = bootstrap.PreparationConfig(draft_snapshot=draft_dir).parameters
    params = base if mtp else replace(base, speculation=None)
    config = bootstrap.PreparationConfig(parameters=params, draft_snapshot=draft_dir if mtp else None)
    core_storage = SimpleNamespace(transient=nullcontext)

    with pytest.raises(StopAfterRelease):
        bootstrap.prepare(target_dir, config, core_storage=core_storage)

    if integrated:
        expected = [target_shards, draft_shards] if mtp else [target_shards]
        assert released == expected
    else:
        assert released == []


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_gdn_records_for_rows_returns_contiguous_batch_sized_views(batch):
    layers = tuple(i for i in range(64) if i % 4 != 3)
    capacity = 32
    width = 8
    full = GDNLayerRecords.allocate(layers, capacity, "cpu", key_heads=16, value_heads=48, width=width)

    sized = gdn_records_for_rows(full, batch)
    reference = GDNLayerRecords.allocate(layers, batch, "cpu", key_heads=16, value_heads=48, width=width)

    assert sized.layers == layers
    for field in ("delta", "keys", "decay"):
        actual, expected = getattr(sized, field), getattr(reference, field)
        assert actual.shape == expected.shape
        assert actual.stride() == expected.stride()
        assert actual.dtype == expected.dtype
        assert actual.is_contiguous()
        assert actual.storage_offset() == 0
        assert actual.untyped_storage().data_ptr() == getattr(full, field).untyped_storage().data_ptr()

    # Per-layer views match runtime PreparedRecoveredRecurrence indexing shapes and strides.
    layer_view = sized[layers[0]]
    layer_ref = reference[layers[0]]
    assert layer_view.delta.shape == (batch, 48, width, 128) == layer_ref.delta.shape
    assert layer_view.keys.shape == (batch, 16, width, 128) == layer_ref.keys.shape
    assert layer_view.decay.shape == (batch, 48, width) == layer_ref.decay.shape
    assert layer_view.delta.stride() == layer_ref.delta.stride()
    assert layer_view.keys.stride() == layer_ref.keys.stride()
    assert layer_view.decay.stride() == layer_ref.decay.stride()

    # Memory footprint scales strictly with batch / capacity.
    assert sized.delta.numel() * capacity == full.delta.numel() * batch
    assert sized.keys.numel() * capacity == full.keys.numel() * batch
    assert sized.decay.numel() * capacity == full.decay.numel() * batch


def test_gdn_records_for_rows_validates_bounds_and_type():
    full = GDNLayerRecords.allocate((0, 1), 32, "meta", key_heads=16, value_heads=48, width=8)
    assert gdn_records_for_rows(full, 32) is full
    for bad in (0, -1, 33, True, 1.5):
        with pytest.raises(ValueError, match="GDN record rows"):
            gdn_records_for_rows(full, bad)
    with pytest.raises(TypeError, match="GDNLayerRecords"):
        gdn_records_for_rows(object(), 1)


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_qwen38_dense_dflash_sizes_gdn_records_to_graph_batch(monkeypatch, batch):
    from hyperflare_recipes.recipes.qwen38_dense import dflash as dense_dflash
    from hyperflare_recipes.recipes.qwen38_dense import draft_config
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
    from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool
    from .test_qwen38_dense_dflash import DRAFT_CONFIG

    text = dict(
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=64,
        num_key_value_heads=4,
        head_dim=256,
        layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)],
    )
    target = ModelConfig(text, {})
    config = replace(target, draft=draft_config.from_dict(DRAFT_CONFIG, target))
    capacity = 32
    width = 8

    pool = ContinuationPool.for_model(config, capacity + 1, 2, "meta", mtp=True, verification_width=width)
    requests = DeviceRequestState.allocate("meta", vocab_size=config.vocabulary, capacity=capacity)
    weights = SimpleNamespace(
        config=config,
        shard=TensorParallelShard(0, 1),
        tree=SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.empty((config.vocabulary, config.hidden), device="meta"))),
        head=None,
        draft_head=None,
    )

    recorded = []
    monkeypatch.setattr(
        dense_dflash,
        "PreparedDecoder",
        lambda weights, scratch, metadata, pool, *, records=None, **kwargs: (
            recorded.append((kwargs.get("mode"), records)) or SimpleNamespace(records=records)
        ),
    )

    owner = dense_dflash.SpeculativePreparation(
        weights,
        pool,
        requests,
        None,
        None,
        completion=None,
        frame=None,
        sequence=None,
        session=None,
        workspace=None,
        verification_width=width,
    )
    assert owner.records.delta.shape == (48, capacity, 48, width, 128)

    verify_meta = Metadata.allocate(batch * width, batch, 4, "meta", samples=batch * width, max_query_tokens=width)
    owner.forwards.decoder(weights, None, None, verify_meta, pool, runtime=None, mode="verify")
    decode_meta = Metadata.allocate(batch, batch, 4, "meta", samples=batch, max_query_tokens=1)
    owner.forwards.decoder(weights, None, None, decode_meta, pool, runtime=None, mode="decode")

    verify_mode, verify_records = recorded[0]
    decode_mode, decode_records = recorded[1]
    assert verify_mode == "verify"
    assert verify_records.delta.shape == (48, batch, 48, width, 128)
    assert verify_records.keys.shape == (48, batch, 16, width, 128)
    assert verify_records.decay.shape == (48, batch, 48, width)
    assert verify_records.delta.is_contiguous()
    assert verify_records.keys.is_contiguous()
    assert verify_records.decay.is_contiguous()
    assert decode_mode == "decode" and decode_records is None


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_qwen38_dflash_prepared_target_sizes_decoder_and_commit_records_to_batch(monkeypatch, batch):
    from hyperflare_recipes.recipes.qwen38 import dflash as flash_dflash

    capacity = 32
    width = 8
    gdn_layers = tuple(i for i in range(48) if i % 4 != 3)
    full_records = GDNLayerRecords.allocate(gdn_layers, capacity, "meta", key_heads=16, value_heads=48, width=width)
    seen = {}

    class FakeTargetState:
        def __init__(self, owner, metadata):
            self.rows = metadata.starts.numel()
            self.tokens = metadata.token_ids.numel()
            self.gdn = SimpleNamespace(query_start_loc=torch.empty(self.rows + 1, dtype=torch.int32, device="meta"))

    class FakeDecoder:
        def __init__(self, *args, gdn_records=None, gdn_in_place=False, **kwargs):
            seen["decoder_records"] = gdn_records
            seen["decoder_in_place"] = gdn_in_place
            self.auxiliary = None
            self.scratch = SimpleNamespace(logits=None, sample_hidden=None)

        def capture_context(self, metadata, draft_config):
            pass

    def fake_commit(backing, states, records, gdn_meta, counts, *, key_heads, value_heads):
        seen["commit_records"] = records
        seen["commit_heads"] = (key_heads, value_heads)
        return SimpleNamespace()

    monkeypatch.setattr(flash_dflash, "PreparedTargetState", FakeTargetState)
    monkeypatch.setattr(flash_dflash, "PreparedDecoder", FakeDecoder)
    monkeypatch.setattr(flash_dflash, "PreparedGDNCommit", fake_commit)

    owner = SimpleNamespace(
        records=full_records,
        target_weights=SimpleNamespace(shard=TensorParallelShard(0, 1)),
        weights=SimpleNamespace(config=SimpleNamespace(draft=None)),
        cache=None,
        rotary=None,
        table=None,
        completion=None,
        frame=None,
        sequence=None,
        max_cache_pages=16,
        context=1024,
        pool=SimpleNamespace(
            backing=torch.empty((capacity + 1, 16), dtype=torch.uint8, device="meta"),
            gdn={layer: SimpleNamespace(recurrent=None) for layer in gdn_layers},
        ),
        decoders=[],
    )

    wide_meta = Metadata.allocate(batch * width, batch, 4, "meta", samples=batch * width, max_query_tokens=width)
    flash_dflash.PreparedTarget(owner, None, wide_meta, session=None, name="spec", workspace=None, mode="verify")

    assert seen["decoder_in_place"] is False
    assert seen["decoder_records"] is seen["commit_records"]
    assert seen["decoder_records"].delta.shape == (36, batch, 48, width, 128)
    assert seen["decoder_records"].keys.shape == (36, batch, 16, width, 128)
    assert seen["decoder_records"].decay.shape == (36, batch, 48, width)
    assert seen["decoder_records"].delta.is_contiguous()
    assert seen["commit_heads"] == (16, 48)

    # Width-1 target executes GDN in place with no recovery records.
    seen.clear()
    narrow_meta = Metadata.allocate(batch, batch, 4, "meta", samples=batch, max_query_tokens=1)
    target_w1 = flash_dflash.PreparedTarget(
        owner, None, narrow_meta, session=None, name="spec_w1", workspace=None, mode="decode",
    )
    assert seen["decoder_records"] is None and seen["decoder_in_place"] is True
    assert target_w1.replay is None


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_qwen38_decoder_record_layout_and_runtime_allocation_match_batch(batch):
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder

    capacity = 32
    width = 8
    gdn_layers = (0, 1, 2)
    full = GDNLayerRecords.allocate(gdn_layers, capacity, "cpu", key_heads=4, value_heads=12, width=width)
    sized = gdn_records_for_rows(full, batch)

    decoder = object.__new__(PreparedDecoder)
    decoder.record_layout = (
        sized.layers,
        sized.delta.shape[1],
        sized.keys.shape[2],
        sized.delta.shape[2],
        sized.delta.shape[3],
    )
    assert decoder.record_layout == (gdn_layers, batch, 4, 12, width)

    layers, rows, key_heads, value_heads, rec_width = decoder.record_layout
    runtime_records = GDNLayerRecords.allocate(
        layers, rows, torch.device("cpu"), key_heads=key_heads, value_heads=value_heads, width=rec_width,
    )
    for field in ("delta", "keys", "decay"):
        assert getattr(runtime_records, field).shape == getattr(sized, field).shape
        assert getattr(runtime_records, field).stride() == getattr(sized, field).stride()


def test_qwen38_decoder_rejects_undersized_or_noncontiguous_gdn_records(monkeypatch):
    from .test_qwen38_bootstrap import _build_stub_decoder_env

    decoder_mod, weights, scratch, state, qsa_states, _ = _build_stub_decoder_env(
        monkeypatch, tokens=32, rows=4, hc_lowrank=320, world_size=1,
    )
    full = GDNLayerRecords.allocate((0,), 8, "cpu", key_heads=4, value_heads=12, width=8)

    # Fewer rows than state.rows (2 < 4) is rejected.
    too_small = gdn_records_for_rows(full, 2)
    with pytest.raises(ValueError, match="cover every request row"):
        decoder_mod.PreparedDecoder(
            weights, scratch, state, qsa_states, None, None, None,
            None, None, None, session=None, name="bad_rows", verification=True,
            gdn_records=too_small,
        )

    # Non-contiguous slice along dim 1 is rejected so stride mismatch with _commit cannot occur.
    non_contig = GDNLayerRecords(
        full.layers, full.delta[:, :4], full.keys[:, :4], full.decay[:, :4],
    )
    # Multi-layer slice along dim 1 is non-contiguous.
    full2 = GDNLayerRecords.allocate((0, 1), 8, "cpu", key_heads=4, value_heads=12, width=8)
    non_contig = GDNLayerRecords(
        full2.layers, full2.delta[:, :4], full2.keys[:, :4], full2.decay[:, :4],
    )
    assert not non_contig.delta.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        decoder_mod.PreparedDecoder(
            weights, scratch, state, qsa_states, None, None, None,
            None, None, None, session=None, name="non_contig", verification=True,
            gdn_records=non_contig,
        )


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_qwen38_speculative_round_sizes_gdn_records_for_decoder_and_commit(monkeypatch, batch):
    from hyperflare_recipes.recipes.qwen38 import speculative_model

    capacity = 32
    width = 6
    gdn_layers = tuple(i for i in range(48) if i % 4 != 3)
    full_records = GDNLayerRecords.allocate(gdn_layers, capacity, "meta", key_heads=16, value_heads=48, width=width)
    seen = {}

    class FakeState:
        def __init__(self, *args, rows, **kwargs):
            self.rows = rows
            self.gdn = SimpleNamespace(query_start_loc=torch.empty(rows + 1, dtype=torch.int32, device="meta"))
            self.token_ids = torch.empty((rows * width,), dtype=torch.int64, device="meta")
            self._commit = ()

        def prepare_commit(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            pass

    def fake_decoder_factory(*args, gdn_records=None, gdn_in_place=False, **kwargs):
        seen["decoder_records"] = gdn_records
        seen["decoder_in_place"] = gdn_in_place
        return SimpleNamespace(
            scratch=SimpleNamespace(
                logits=torch.empty((batch * width, 16), dtype=torch.bfloat16, device="meta"),
                sample_hidden=torch.empty((batch * width, 16), dtype=torch.bfloat16, device="meta"),
            ),
            functional=lambda **kw: None,
        )

    class FakeOp:
        def __init__(self, *args, **kwargs):
            self.probabilities = None
            self.valid = None
            self.output = None
            self.emitted_count = torch.empty((batch,), dtype=torch.int32, device="meta")
            self.consumed_before = torch.empty((batch,), dtype=torch.int64, device="meta")

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

    def fake_commit(backing, states, records, gdn_meta, counts, *, key_heads, value_heads):
        seen["commit_records"] = records
        seen["commit_heads"] = (key_heads, value_heads)
        return SimpleNamespace(functional=lambda **kw: "functional_commit")

    monkeypatch.setattr(speculative_model, "PreparedVerificationState", FakeState)
    monkeypatch.setattr(speculative_model, "PreparedSpeculativeDistributions", FakeOp)
    monkeypatch.setattr(speculative_model, "PreparedDraftDistribution", FakeOp)
    monkeypatch.setattr(speculative_model, "PreparedStochasticVerification", FakeOp)
    monkeypatch.setattr(speculative_model, "PreparedSpeculativeCommit", FakeOp)
    monkeypatch.setattr(speculative_model, "PreparedGDNCommit", fake_commit)
    monkeypatch.setattr(
        "hyperflare_recipes.components.parallel_draft.prepare_sampling_broadcasts",
        lambda *args, **kwargs: None,
    )

    fake_mtp = lambda meta, name, cache_only=False: SimpleNamespace(
        scratch=SimpleNamespace(logits=torch.empty((batch, 16), dtype=torch.bfloat16, device="meta")),
        functional=lambda **kw: None,
        release_outputs=lambda: None,
    )
    owner = SimpleNamespace(
        verification_width=width,
        pool=SimpleNamespace(
            backing=torch.empty((capacity + 1, 16), dtype=torch.uint8, device="meta"),
            gdn={layer: SimpleNamespace(recurrent=None) for layer in gdn_layers},
        ),
        inputs=SimpleNamespace(
            query_lengths=torch.empty((capacity,), dtype=torch.int32, device="meta"),
            row_slot_ids=torch.empty((capacity,), dtype=torch.int32, device="meta"),
            row_generations=torch.empty((capacity,), dtype=torch.int64, device="meta"),
            live_rows=torch.empty((1,), dtype=torch.int32, device="meta"),
        ),
        requests=SimpleNamespace(vocab_size=16, capacity=capacity),
        candidates=torch.empty((capacity, 8), dtype=torch.int64, device="meta"),
        previous_accepted=torch.empty((capacity,), dtype=torch.int32, device="meta"),
        scratch=SimpleNamespace(rows=lambda t, s: None),
        verification_residual=torch.empty((capacity * width, 10240), dtype=torch.bfloat16, device="meta"),
        weights=SimpleNamespace(shard=TensorParallelShard(0, 1)),
        cache=None,
        rotary=None,
        table=None,
        workspaces=None,
        completion=None,
        frame=None,
        sequence=None,
        session=None,
        max_cache_pages=16,
        context=1024,
        collectives={},
        gdn_records=full_records,
        decoders=[],
        raw_backup={},
        rng=None,
        draft_metadata=lambda t, r: SimpleNamespace(functional=lambda: None),
        mtp=fake_mtp,
    )

    round_op = speculative_model.PreparedSpeculativeRound(
        owner, batch, width, f"spec{batch}x{width}", decoder_factory=fake_decoder_factory,
    )
    round_op.prepare()

    assert seen["decoder_in_place"] is False
    assert seen["decoder_records"] is seen["commit_records"]
    assert seen["decoder_records"].delta.shape == (36, batch, 48, width, 128)
    assert seen["decoder_records"].keys.shape == (36, batch, 16, width, 128)
    assert seen["decoder_records"].decay.shape == (36, batch, 48, width)
    assert seen["decoder_records"].delta.is_contiguous()
    assert seen["commit_heads"] == (16, 48)

    round_op.functional(session=None)
    assert round_op.gdn_records is None
    assert round_op.gdn_commit == "functional_commit"
