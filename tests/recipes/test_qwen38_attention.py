# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact-checkpoint QSA projection, position, paging, and replay qualification."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
from ignition.preparation.graphs import PreparedGraphBundle
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import TEXT_PREFIX
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.recipes.qwen38.attention import (
    PreparedAttention,
    QSAMetadata,
    QSAScratch,
    QSAState,
    RotaryTables,
)
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader
from hyperflare_recipes.reference.qwen38_quant import (
    CheckpointTensors,
    decode_mxfp8,
    quantize_mxfp8_activation,
)

CUDA = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                         reason="requires explicit GPU assignment and FLARE_RUN_CUDA_TESTS=1")
PREFIX = f"{TEXT_PREFIX}.layers.3.self_attn"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj")
NORMS = ("q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm")


@pytest.fixture(scope="module")
def manifest():
    path = Path("/data/checkpoint-releases/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD")
    path = Path(os.environ.get("FLARE_QWEN38_SNAPSHOT", path))
    if not path.exists():
        pytest.skip("exact checkpoint is unavailable")
    return inspect_qwen38_checkpoint(path)


def _module(manifest):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextAttention
    config = Qwen4ExpTextConfig.from_dict(json.loads((manifest.snapshot / "config.json").read_text())["text_config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        module = Qwen4ExpTextAttention(config, layer_idx=0)
    return module.eval().requires_grad_(False)


def test_qsa_metadata_and_state_geometry():
    state = QSAState.allocate(pages=3, slots=2, device=torch.device("cpu"))
    metadata = QSAMetadata.allocate(tokens=8, batch=2, context=128, device=torch.device("cpu"))
    assert state.main_k_cache.shape == (3, 64, 2, 256)
    assert state.main_k_cache.dtype == state.main_v_cache.dtype == torch.float8_e4m3fn
    assert state.compressed_k_cache.dtype == state.raw_k_ring.dtype == torch.bfloat16
    assert state.compressed_k_cache.shape == (3, 16, 128)
    assert state.raw_k_ring.shape == (2, 4, 128)
    assert state.raw_rope_positions.shape == (2, 4, 3)
    assert metadata.main_block_table.shape == (2, 2)
    assert (metadata.request_ids == -1).all()
    assert (metadata.query_start_loc == 0).all()
    assert (state.raw_interval_start_positions == -1).all()


def test_qk_head_norm_mrope_validates_inputs():
    """qk_head_norm_mrope rejects invalid geometry, eps, layouts, and cross-device operands before launch."""
    from hyperflare_recipes.components.head_norm_rope import qk_head_norm_mrope

    tokens, q_heads, kv_heads, head_dim = 4, 2, 1, 256
    qkv = torch.zeros((tokens, (q_heads + kv_heads) * 2 * head_dim), dtype=torch.bfloat16)
    qw = torch.zeros((head_dim,), dtype=torch.bfloat16)
    kw = torch.zeros((head_dim,), dtype=torch.bfloat16)
    pos = torch.zeros((tokens, 3), dtype=torch.int64)
    cos = torch.ones((16, 32), dtype=torch.float32)
    sin = torch.zeros((16, 32), dtype=torch.float32)

    base = dict(q_heads=q_heads, kv_heads=kv_heads, eps=1e-6)
    for bad in (
        dict(q_heads=0),
        dict(q_heads=True),
        dict(kv_heads=0),
        dict(kv_heads=False),
        dict(eps=None),
        dict(eps=-1e-6),
        dict(eps=float("nan")),
        dict(eps=True),
        dict(head_dim=192),
        dict(rotary_dim=0),
        dict(rotary_dim=63),
        dict(rotary_dim=512),
        dict(mrope_section=(11, 21)),
        dict(mrope_section=(-1, 17, 16)),
        dict(mrope_section=(11, 11, 11)),
    ):
        with pytest.raises(ValueError):
            qk_head_norm_mrope(qkv, qw, kw, pos, cos, sin, **{**base, **bad})

    for bad_qkv in (
        torch.zeros((), dtype=torch.bfloat16),
        torch.zeros((tokens,), dtype=torch.bfloat16),
        torch.zeros((0, qkv.shape[1]), dtype=torch.bfloat16),
        torch.zeros((tokens, qkv.shape[1] - 1), dtype=torch.bfloat16),
        torch.zeros_like(qkv, dtype=torch.float32),
        qkv.T.contiguous().T,
    ):
        with pytest.raises(ValueError):
            qk_head_norm_mrope(bad_qkv, qw, kw, pos, cos, sin, **base)

    with pytest.raises(ValueError):
        qk_head_norm_mrope(qkv, qw[::2], kw, pos, cos, sin, **base)
    with pytest.raises(ValueError):
        qk_head_norm_mrope(qkv, qw, torch.zeros((128,), dtype=torch.bfloat16), pos, cos, sin, **base)
    with pytest.raises(ValueError):
        qk_head_norm_mrope(qkv, qw, kw, torch.zeros((tokens, 2), dtype=torch.int64), cos, sin, **base)
    with pytest.raises(ValueError):
        qk_head_norm_mrope(qkv, qw, kw, pos, cos, torch.zeros((8, 32), dtype=torch.float32), **base)
    with pytest.raises(ValueError, match="same device"):
        qk_head_norm_mrope(qkv, qw.to("meta"), kw, pos, cos, sin, **base)


def test_prepared_attention_validates_qk_norms(monkeypatch):
    """PreparedAttention accepts matching ungrouped Qwen4ExpTextRMSNorm/RMSNorm and rejects invalid norms."""
    from types import SimpleNamespace
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm
    import hyperflare_recipes.recipes.qwen38.attention as attention_mod

    class DummyPlan:
        def request(self, **kwargs):
            return kwargs

    class DummySession:
        def declare(self, *args, **kwargs):
            pass

        def register_finalizer(self, *args, **kwargs):
            pass

    monkeypatch.setattr(attention_mod, "declare", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_mod, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_mod, "QuantizedProjection", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_mod.qsa, "Caps", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(attention_mod.qsa, "invocation_from_tensors", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(attention_mod.qsa, "plan", lambda *args, **kwargs: DummyPlan())

    device = torch.device("cpu")
    source = torch.zeros((16, 2560), dtype=torch.bfloat16)
    scratch = QSAScratch.allocate(16, device)
    state = QSAState.allocate(pages=1, slots=1, device=device)
    metadata = QSAMetadata.allocate(tokens=16, batch=1, context=128, device=device)
    rotary = RotaryTables(torch.ones(128, 32), torch.zeros(128, 32), torch.zeros(32, dtype=torch.int64))
    weights = {name: object() for name in ("qkv_proj", "o_proj", "indexer.index_qk_proj")}
    arena = ScratchArena("cpu")
    session = DummySession()

    def build(q_norm, k_norm):
        module = SimpleNamespace(
            config=SimpleNamespace(rms_norm_eps=1e-6),
            q_norm=q_norm,
            k_norm=k_norm,
            indexer=SimpleNamespace(
                q_layernorm=SimpleNamespace(weight=torch.zeros(128)),
                k_layernorm=SimpleNamespace(weight=torch.zeros(128)),
            ),
        )
        return PreparedAttention(
            module, weights, source, scratch, state, metadata, rotary,
            session=session, name="qsa", workspace=arena, max_cache_pages=2,
        )

    op_qwen = build(Qwen4ExpTextRMSNorm(256, eps=1e-6), Qwen4ExpTextRMSNorm(256, eps=1e-6))
    assert op_qwen._qk_norm_zero_centered is True

    op_torch = build(torch.nn.RMSNorm(256, eps=1e-6), torch.nn.RMSNorm(256, eps=1e-6))
    assert op_torch._qk_norm_zero_centered is False

    captured_caps = []
    monkeypatch.setattr(
        attention_mod.qsa,
        "Caps",
        lambda **kwargs: (captured_caps.append(kwargs) or SimpleNamespace(**kwargs)),
    )
    session.deterministic_output = False
    build(torch.nn.RMSNorm(256, eps=1e-6), torch.nn.RMSNorm(256, eps=1e-6))
    assert captured_caps[-1]["attention_splits"] == 0
    session.deterministic_output = True
    build(torch.nn.RMSNorm(256, eps=1e-6), torch.nn.RMSNorm(256, eps=1e-6))
    assert captured_caps[-1]["attention_splits"] == 16
    session.deterministic_output = False

    for bad_q, bad_k in (
        (torch.nn.RMSNorm(256), torch.nn.RMSNorm(256)),
        (torch.nn.RMSNorm(256, eps=-1e-6), torch.nn.RMSNorm(256, eps=-1e-6)),
        (torch.nn.RMSNorm(256, eps=float("nan")), torch.nn.RMSNorm(256, eps=float("nan"))),
        (torch.nn.RMSNorm(256, eps=1e-6), torch.nn.RMSNorm(256, eps=1e-5)),
        (Qwen4ExpTextRMSNorm(256, eps=1e-6), torch.nn.RMSNorm(256, eps=1e-6)),
        (Qwen4ExpTextRMSNorm(256, group_size=64, eps=1e-6), Qwen4ExpTextRMSNorm(256, group_size=64, eps=1e-6)),
        (SimpleNamespace(eps=1e-6, weight=torch.zeros(256)), SimpleNamespace(eps=1e-6, weight=torch.zeros(256))),
    ):
        with pytest.raises(ValueError, match="QSA fused Q/K RMSNorm"):
            build(bad_q, bad_k)


def test_rotary_tables_match_canonical_multimodal_positions(manifest):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRotaryEmbedding,
    )
    module = _module(manifest)
    tables = RotaryTables.allocate(module.config, 128, torch.device("cpu"))
    positions = torch.tensor([[0, 0, 0], [1, 2, 3], [80, 24, 73], [127, 126, 125]])
    reference = Qwen4ExpTextRotaryEmbedding(module.config)
    expected = reference(torch.empty(1, 4, 256, dtype=torch.bfloat16), positions.T[:, None])
    actual = tables.gather(positions)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want[0], atol=0, rtol=0)


class ReferenceProjection(torch.nn.Module):
    def __init__(self, weight, scales):
        super().__init__()
        self.register_buffer("weight", decode_mxfp8(weight, scales))
        self.activation_modes = ()

    def forward(self, source):
        value = quantize_mxfp8_activation(source)
        if self.activation_modes:
            a16 = torch.tensor([mode == "a16" for mode in self.activation_modes])
            value = torch.where(a16[:, None], source.float(), value)
        return (value @ self.weight.T).bfloat16()


class FP8ReferenceCache:
    def update_indexer(self, keys, layer):
        return keys

    def update(self, key, value, layer):
        return tuple(tensor.to(torch.float8_e4m3fn).to(tensor.dtype) for tensor in (key, value))


def _load_reference(manifest):
    module = _module(manifest)
    with CheckpointTensors(manifest, byte_budget=128 << 20) as reader:
        for name in NORMS:
            module.get_submodule(name).weight = torch.nn.Parameter(reader.read(f"{PREFIX}.{name}.weight"), requires_grad=False)
        for name in PROJECTIONS:
            parent, _, attribute = name.rpartition(".")
            reference = ReferenceProjection(reader.read(f"{PREFIX}.{name}.weight"),
                                            reader.read(f"{PREFIX}.{name}.weight_scale"))
            setattr(module.get_submodule(parent) if parent else module, attribute, reference)
    return module


def _set_metadata(metadata, starts, lengths, positions, *, prefill):
    boundaries = [0, lengths[0], sum(lengths)]
    count = sum(lengths)
    metadata.request_ids.fill_(-1)
    metadata.query_positions.fill_(-1)
    metadata.rope_positions.fill_(-1)
    metadata.slot_mapping.fill_(-1)
    metadata.query_start_loc.copy_(torch.tensor(boundaries, dtype=torch.int32))
    metadata.sequence_lengths.copy_(torch.tensor([a + b for a, b in zip(starts, lengths)], dtype=torch.int32))
    metadata.raw_state_slot_ids.copy_(torch.tensor([2, 0], dtype=torch.int64))
    metadata.main_block_table.copy_(torch.tensor([[1, 3], [0, 2]], dtype=torch.int32))
    metadata.compressed_block_table.copy_(metadata.main_block_table)
    metadata.num_accepted_tokens.fill_(1)
    metadata.is_prefilling.fill_(prefill)
    for request, (start, length) in enumerate(zip(starts, lengths)):
        span = slice(boundaries[request], boundaries[request + 1])
        logical = torch.arange(start, start + length)
        pages = torch.tensor([1, 3] if request == 0 else [0, 2])[logical // 64]
        metadata.request_ids[span].fill_(request)
        metadata.query_positions[span].copy_(logical)
        metadata.rope_positions[span].copy_(positions[request][start:start + length])
        metadata.slot_mapping[span].copy_(pages * 64 + logical % 64)
    return count


@CUDA
@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_checkpoint_qsa_chunked_prefill_native_decode(manifest, compiled):
    from b12x.preparation import PreparationSession
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRotaryEmbedding,
    )
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_capability(0) in ((12, 0), (12, 1))
    module = _module(manifest)
    with QwenWeightLoader(manifest, device, prefixes=(PREFIX + ".",)) as loader:
        for name in NORMS:
            module.get_submodule(name).weight = torch.nn.Parameter(loader.load_tensor(f"{PREFIX}.{name}.weight"), requires_grad=False)
        weights = loader.load_qsa_projections(PREFIX)
    reference = _load_reference(manifest)
    reference_rotary = Qwen4ExpTextRotaryEmbedding(module.config)
    rotary = RotaryTables.allocate(module.config, 128, device)
    state = QSAState.allocate(pages=4, slots=3, device=device)
    graphs, sources, scratch, metadata, prepared, calls = {}, {}, {}, {}, {}, {}
    pool = torch.cuda.graph_pool_handle()
    stream = torch.cuda.Stream(device=device)
    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        for label, capacity in (("prefill", 64), ("decode", 2)):
            sources[label] = torch.zeros((capacity, 2560), device=device, dtype=torch.bfloat16)
            scratch[label] = QSAScratch.allocate(capacity, device)
            metadata[label] = QSAMetadata.allocate(tokens=capacity, batch=2, context=128, device=device)
            prepared[label] = PreparedAttention(module, weights, sources[label], scratch[label], state,
                metadata[label], rotary, session=session, name=label,
                workspace=arena, projection_workspace=arena)
        arena.finalize()
        for attention in prepared.values():
            attention.functional(session=session)
        arena.freeze()
        session.freeze()
        for label, attention in prepared.items():
            def call(label=label, attention=attention):
                scratch[label].output.copy_(attention(sources[label], metadata[label]))
            if compiled:
                from ignition.preparation.compilation import compile_forward

                call = compile_forward(call)
            calls[label] = call
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                calls[label]()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                calls[label]()
            graphs[label] = graph
        session.freeze()
        assert (state.raw_logical_positions == -1).all()
        assert (state.raw_interval_start_positions == -1).all()
        worker = PreparedGraphBundle(device=0, graphs=graphs,
            buffers={label: value.output for label, value in scratch.items()},
            resources=(module, prepared, calls, state, sources, metadata, session, stream, rotary)).start_worker()
        generator = torch.Generator().manual_seed(9021)
        histories = [(torch.randn(65, 2560, generator=generator) * .15).bfloat16(),
                     (torch.randn(23, 2560, generator=generator) * .15).bfloat16()]
        positions = [torch.arange(65)[:, None].repeat(1, 3), torch.arange(23)[:, None].repeat(1, 3)]
        positions[0][4:12, 1] -= 2
        positions[0][4:12, 2] += 3
        consumed = [0, 0]
        projection_modes = {name: [[], []] for name in PROJECTIONS}
        try:
            for label, lengths in (("prefill", (17, 9)), ("decode", (1, 1)),
                                   ("prefill", (46, 12)), ("decode", (1, 1))):
                count = _set_metadata(metadata[label], consumed, lengths, positions, prefill=label == "prefill")
                sources[label].zero_()
                sources[label][:count].copy_(torch.cat([h[start:start + length] for h, start, length in
                                                       zip(histories, consumed, lengths)]))
                for example in scratch.values():
                    for tensor in vars(example).values():
                        if isinstance(tensor, torch.Tensor):
                            tensor.fill_(float("nan") if tensor.is_floating_point() else -37)
                torch.cuda.synchronize(device)
                allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                ticket = worker.submit(0 if label == "prefill" else 1)
                result = worker.poll(timeout_ms=30000)
                assert result is not None and result.ticket == ticket and result.error is None
                assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
                offset = 0
                for request, length in enumerate(lengths):
                    total = consumed[request] + length
                    for name in PROJECTIONS:
                        packed = "qkv_proj" if name in ("q_proj", "k_proj", "v_proj") else name
                        mode = prepared[label].projections[packed].plan.selection.config.mode
                        modes = projection_modes[name][request]
                        modes.extend([mode] * length)
                        reference.get_submodule(name).activation_modes = modes
                    value = histories[request][:total][None]
                    rope = reference_rotary(value, positions[request][:total].T[:, None])
                    mask = torch.full((total, total), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16).triu(1)[None, None]
                    unquantized, _ = reference(value, rope, mask)
                    expected, _ = reference(value, rope, mask, past_key_values=FP8ReferenceCache())
                    expected = expected[0, -length:].float()
                    actual = scratch[label].output[offset:offset + length].float().cpu()
                    baseline = unquantized[0, -length:].float()
                    assert (actual - baseline).norm() / baseline.norm().clamp_min(1e-12) < .08
                    relative = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
                    assert relative < .02, f"{label} request {request} at {total}: relative L2 {relative}"
                    torch.testing.assert_close(actual, expected, rtol=.035, atol=float(expected.abs().max()) * .02)
                    consumed[request] = total
                    offset += length
                assert torch.count_nonzero(scratch[label].output[count:]) == 0
                assert (state.raw_logical_positions[1] == -1).all()
                assert state.raw_interval_start_positions[1] == -1
        finally:
            worker.close()
