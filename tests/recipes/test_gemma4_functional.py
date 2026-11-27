"""CPU dataflow checks for Gemma's runtime metadata and local outputs."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.gemma4.attention import PreparedAttention, cache_bindings, declaration_tensor, rms_norm
from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder, Scratch, SoftcappedResume
from hyperflare_recipes.recipes.gemma4.speculative import PreparedAssistant


def test_declaration_examples_share_shapes_without_aliasing_operator_roles():
    examples = {}
    config = SimpleNamespace(hidden=16, vocabulary=32, vocabulary_partition=lambda shard: (0, 32, 32))
    first = Scratch.allocate(128, 1, config, device="cpu", examples=examples)
    second = Scratch.allocate(128, 1, config, device="cpu", examples=examples)
    assert first.activations is second.activations
    assert first.local_logits is second.local_logits
    assert first.logits is not first.local_logits
    left = declaration_tensor(examples, "layer.gate", (128, 64), torch.bfloat16, "cpu")
    right = declaration_tensor(examples, "layer.up", (128, 64), torch.bfloat16, "cpu")
    assert left is declaration_tensor(examples, "layer.gate", (128, 64), torch.bfloat16, "cpu")
    assert left is not right


@pytest.mark.parametrize("sliding", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_attention_passes_local_queries_and_runtime_cache_operands(sliding, shared):
    attention = PreparedAttention.__new__(PreparedAttention)
    attention.heads, attention.kv_heads, attention.dim, attention.q_cap = 2, 1, 4, 4
    attention.shared_kv, attention.is_sliding = shared, sliding
    attention.eps = 1e-6
    attention.q_norm = attention.k_norm = torch.ones(4)
    attention.q_proj = lambda source: source.clone()
    attention.k_proj = lambda source: source[:, :4].clone()
    attention.v_proj = None
    attention.o_proj = lambda source: source
    attention.reduce = lambda source: source
    written, queries = [], []
    def writer(key, value, slots):
        written.append((key.clone(), value.clone(), slots.clone()))
    attention.writer = attention.writer_v = attention.writer_k = writer
    metadata = SimpleNamespace(page_table=torch.tensor([[3, 4]]), query_start_loc=torch.tensor([0, 2]))
    bindings = SimpleNamespace(slots=torch.tensor([384, 385]), lengths=torch.tensor([2]))

    def attend(query, *, page_table, cache_seqlens, cu_seqlens_q):
        assert page_table is metadata.page_table
        assert cache_seqlens is bindings.lengths
        assert cu_seqlens_q is metadata.query_start_loc
        queries.append(query.clone())
        return query

    attention.attention = attend
    attention.attention_lo = lambda query, **kwargs: attend(query, **kwargs)[..., :2]
    attention.attention_hi = lambda query, **kwargs: attend(query, **kwargs)[..., 2:]
    source = torch.arange(16).reshape(2, 8).to(torch.bfloat16)
    output = attention(source, torch.ones(2, 4), torch.zeros(2, 4),
                       metadata=metadata, cache_metadata=bindings)
    expected = rms_norm(source.view(2, 2, 4), attention.q_norm, attention.eps)
    assert torch.equal(output, expected.flatten(1))
    assert len(written) == (0 if shared else 1 if sliding else 2)
    assert all(torch.equal(row[2], bindings.slots) for row in written)
    if not sliding:
        assert all(query[2:].count_nonzero() == 0 for query in queries)


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_cache_bindings_follow_runtime_lengths_and_pages(batch):
    starts = torch.arange(batch, dtype=torch.int64) * 128 + 127
    lengths = torch.ones(batch, dtype=torch.int32)
    states = torch.arange(1, batch + 1, dtype=torch.int64)
    pages = torch.arange(batch * 4, dtype=torch.int32).view(batch, 4)
    tokens = torch.ones(batch, 1, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    first = Metadata.pack(starts, lengths, states, pages, tokens, live,
                          token_capacity=batch, sample_count=batch)
    pack_cache = torch.compile(cache_bindings, backend="eager", fullgraph=True)
    bindings = pack_cache(first)
    assert torch.equal(bindings.lengths, (starts + 1).int())
    expected_pages = pages.gather(1, (starts // 128)[:, None]).flatten()
    assert torch.equal(bindings.slots, expected_pages.long() * 128 + 127)
    lengths[-1] = 0
    second = Metadata.pack(starts + 1, lengths, states, pages.flip(0), tokens, live,
                           token_capacity=batch, sample_count=batch)
    updated = pack_cache(second)
    assert updated.slots[-1] == -1
    assert updated.lengths[-1] == 0
    assert bindings.lengths[-1] > 0


def test_decoder_uses_runtime_ids_and_softcaps_prompt_and_completion_logits():
    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.sliding_inv_freq = decoder.full_inv_freq = torch.ones(1)
    decoder.embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16)
    decoder.embed_scale = torch.tensor(1, dtype=torch.bfloat16)
    decoder.ple_embedding = None
    decoder.layers = []
    decoder.weights = SimpleNamespace(norm=torch.ones(4))
    decoder.eps, decoder.softcap = 1e-6, 0.5
    decoder.head = lambda source: source.clone()
    prompt_logits = []
    decoder.scoring = SimpleNamespace(parts=((0, 2, lambda source: source.clone(), prompt_logits.append),))
    for ids in (torch.tensor([1, 2]), torch.tensor([3, 5])):
        m = Metadata.pack(torch.tensor([0]), torch.tensor([2], dtype=torch.int32), torch.tensor([1]),
                          torch.zeros((1, 1), dtype=torch.int32), ids[None], torch.tensor([1], dtype=torch.int32),
                          token_capacity=2, sample_count=1)
        hidden, logits, auxiliary, records = decoder(m)
        expected = rms_norm(ids[:, None].expand(-1, 4).to(torch.bfloat16), torch.ones(4), decoder.eps)
        capped = (torch.tanh(expected.float() / .5) * .5).to(expected.dtype)
        assert torch.equal(hidden, expected[-1:])
        assert torch.equal(logits, capped[-1:])
        assert torch.equal(prompt_logits[-1], capped)
        assert auxiliary is None and records is None


@pytest.mark.parametrize("ordered", [False, True])
def test_assistant_returns_recurrent_projection_and_runtime_logits(ordered):
    assistant = PreparedAssistant.__new__(PreparedAssistant)
    assistant.batch = 2
    assistant.target_config = SimpleNamespace(vocabulary=8)
    assistant.draft_config = SimpleNamespace(hidden=4)
    assistant.weights = SimpleNamespace(draft=SimpleNamespace(norm=torch.ones(4)))
    assistant.sliding_inv_freq = assistant.full_inv_freq = torch.ones(1)
    assistant.embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16)
    assistant.embed_scale = torch.tensor(1, dtype=torch.bfloat16)
    assistant.pre_projection = lambda source: source[:, :4] + source[:, 4:]
    assistant.post_projection = lambda source: source * 2
    assistant.layers = []
    assistant.eps, assistant.softcap = 1e-6, None
    if ordered:
        assistant.head = None
        assistant.centroid_proj = lambda source: source[:, :2]
        assistant.top_k, assistant.vocab_per_centroid = 1, 4
        assistant.canonical_table = torch.arange(8).view(2, 4)
        assistant.head_weight = torch.arange(32).view(8, 4).to(torch.bfloat16)
    else:
        assistant.head = lambda source: source.repeat(1, 2)
    previous = torch.arange(8).view(2, 4).to(torch.bfloat16)
    args = (torch.tensor([3, 4]), previous, torch.tensor([129, 130]), torch.tensor([1, 2]),
            torch.zeros((2, 4), dtype=torch.int32), torch.tensor([2], dtype=torch.int32), torch.ones(2, dtype=torch.bool))
    logits, projected = assistant.step(0, *args)
    normalized = rms_norm(args[0][:, None].to(torch.bfloat16) + previous, torch.ones(4), assistant.eps)
    assert torch.equal(projected, normalized * 2)
    assert logits.shape == (2, 8)
    assert torch.isfinite(logits).all()
    _, changed = assistant.step(1, args[0] + 1, projected, *args[2:])
    assert not torch.equal(changed, projected)


def test_resume_softcaps_runtime_projection():
    resume = SoftcappedResume.__new__(SoftcappedResume)
    resume.state = SimpleNamespace(validate=lambda: (torch.ones(1), torch.ones(1, dtype=torch.bool)),
                                   gather=lambda totals, *, present: totals.reshape(1, 1))
    resume.validation = lambda source: source
    resume.projection = lambda hidden: hidden * 100
    observed = []
    resume.completion = SimpleNamespace(run=observed.append)
    resume.softcap = 2
    resume()
    assert torch.equal(observed[0], torch.tensor([[2.]]))


def test_gemma4_moe_functional_layout_excludes_dead_and_producer_buffers():
    from hyperflare_recipes.recipes.gemma4.moe import PreparedMoE

    moe = PreparedMoE.__new__(PreparedMoE)
    for name in (
        "router_input", "router_logits", "moe_input", "top_k_index", "top_k_weights",
        "expert_counts", "expert_tile_starts", "expert_tile_counts", "pair_ranks",
        "sorted_pair_ids", "tile_expert_ids", "intermediate", "routed_out",
        "partial_out", "reduced_out", "num_valid_tokens",
    ):
        setattr(moe, name, torch.zeros((2, 2), dtype=torch.bfloat16))
    for op_name in ("init_bins", "count_routes", "scan_experts", "scatter_routes", "stage1", "stage2"):
        setattr(moe, op_name, SimpleNamespace(args=(moe.expert_counts, moe.moe_input)))
    moe.router_proj = SimpleNamespace(functional=lambda *, session: None)
    moe.reduce = SimpleNamespace(functional=lambda *, session: None)

    moe.functional(session=None)
    assert set(moe.layout) == {
        "expert_counts", "expert_tile_starts", "expert_tile_counts", "pair_ranks",
        "sorted_pair_ids", "tile_expert_ids", "intermediate", "routed_out",
    }
    for dead in ("router_input", "router_logits", "partial_out", "reduced_out", "moe_input", "top_k_index", "top_k_weights"):
        assert dead not in moe.layout
        assert getattr(moe, dead) is None


def test_gemma4_moe_direct_nvfp4_decode_functional_and_pickle():
    import pickle
    from hyperflare_recipes.recipes.gemma4.moe import PreparedMoE

    moe = PreparedMoE.__new__(PreparedMoE)
    moe.use_direct_nvfp4_decode = True
    moe._direct_compiled = lambda *args: None
    moe._direct_experts = "sentinel_experts"
    for name in ("router_input", "router_logits", "partial_out", "reduced_out", "num_valid_tokens"):
        setattr(moe, name, torch.zeros((2, 2), dtype=torch.bfloat16))
    moe.router_proj = SimpleNamespace(functional=lambda *, session: None)
    moe.reduce = SimpleNamespace(functional=lambda *, session: None)

    moe.functional(session=None)
    assert moe.layout == {}
    assert moe.router_input is None
    moe.router_proj = None
    moe.reduce = None
    restored = pickle.loads(pickle.dumps(moe))
    assert restored.use_direct_nvfp4_decode is True
    assert restored._direct_compiled is None
    assert restored._direct_experts == "sentinel_experts"


@pytest.mark.parametrize("has_v", [False, True])
def test_gemma4_fused_qkv_matches_separate_projections(has_v):
    from hyperflare_recipes.recipes.gemma4.attention import PreparedAttention, rms_norm, rms_norm_no_scale

    def make_attn(*, fused: bool):
        attn = PreparedAttention.__new__(PreparedAttention)
        attn.heads, attn.kv_heads, attn.dim, attn.q_cap = 2, 1, 4, 4
        attn.shared_kv, attn.is_sliding, attn.has_v = False, has_v, has_v
        attn.eps = 1e-6
        attn.q_norm = torch.linspace(0.5, 1.5, 4)
        attn.k_norm = torch.linspace(0.8, 1.2, 4)
        attn.o_proj = lambda source: source
        attn.reduce = lambda source: source
        attn.written = []
        attn.writer = attn.writer_v = attn.writer_k = lambda k, v, s: attn.written.append((k.clone(), v.clone()))
        attn.attention = lambda q, **kw: q
        attn.attention_lo = lambda q, **kw: q[..., :2]
        attn.attention_hi = lambda q, **kw: q[..., 2:]
        w_q = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8) * 0.05
        w_k = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8) * 0.03
        w_v = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8) * 0.07
        if fused:
            w_qkv = torch.cat((w_q, w_k, w_v), dim=0) if has_v else torch.cat((w_q, w_k), dim=0)
            attn.qkv_proj = lambda src, w=w_qkv: src @ w.T
            attn.q_proj = attn.k_proj = attn.v_proj = None
        else:
            attn.qkv_proj = None
            attn.q_proj = lambda src, w=w_q: src @ w.T
            attn.k_proj = lambda src, w=w_k: src @ w.T
            attn.v_proj = (lambda src, w=w_v: src @ w.T) if has_v else None
        return attn

    metadata = SimpleNamespace(page_table=torch.tensor([[3, 4]]), query_start_loc=torch.tensor([0, 2]))
    bindings = SimpleNamespace(slots=torch.tensor([384, 385]), lengths=torch.tensor([2]))
    source = (torch.arange(16, dtype=torch.float32).reshape(2, 8) * 0.25).to(torch.bfloat16)
    cos = torch.ones(2, 4, dtype=torch.bfloat16)
    sin = torch.zeros(2, 4, dtype=torch.bfloat16)

    separate = make_attn(fused=False)
    fused = make_attn(fused=True)
    out_sep = separate(source, cos, sin, metadata=metadata, cache_metadata=bindings)
    out_fus = fused(source, cos, sin, metadata=metadata, cache_metadata=bindings)
    assert torch.equal(out_sep, out_fus)
    assert len(separate.written) == len(fused.written)
    for (k0, v0), (k1, v1) in zip(separate.written, fused.written, strict=True):
        assert torch.equal(k0, k1)
        assert torch.equal(v0, v1)


def test_gemma4_fused_gate_up_matches_separate_projections():
    from hyperflare_recipes.recipes.gemma4.decoder import PreparedLayer

    def make_layer(*, fused: bool):
        layer = PreparedLayer.__new__(PreparedLayer)
        layer.eps = 1e-6
        layer.input_layernorm = torch.ones(8, dtype=torch.bfloat16)
        layer.post_attention_layernorm = torch.ones(8, dtype=torch.bfloat16)
        layer.pre_feedforward_layernorm = torch.ones(8, dtype=torch.bfloat16)
        layer.post_feedforward_layernorm = torch.ones(8, dtype=torch.bfloat16)
        layer.layer_scalar = torch.tensor([1.0], dtype=torch.bfloat16)
        layer.self_attn = lambda x, cos, sin, **kw: x
        layer.down_proj = lambda x: x.repeat(1, 2)
        layer.mlp_reduce = lambda x: x
        layer.moe = None
        layer.ple_gate = None
        w_g = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8) * 0.04
        w_u = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8) * 0.06
        if fused:
            w_gu = torch.cat((w_g, w_u), dim=0)
            layer.gate_up_proj = lambda src, w=w_gu: src @ w.T
            layer.gate_proj = layer.up_proj = None
        else:
            layer.gate_up_proj = None
            layer.gate_proj = lambda src, w=w_g: src @ w.T
            layer.up_proj = lambda src, w=w_u: src @ w.T
        return layer

    x = (torch.arange(16, dtype=torch.float32).reshape(2, 8) * 0.1).to(torch.bfloat16)
    out_sep = make_layer(fused=False)(x, None, None, metadata=None, cache_metadata=None)
    out_fus = make_layer(fused=True)(x, None, None, metadata=None, cache_metadata=None)
    assert torch.equal(out_sep, out_fus)


def test_gemma4_deterministic_parameter_and_nvfp4_tile_invariance():
    from hyperflare_recipes.recipes.gemma4.moe import _nvfp4_tile_config
    from hyperflare_recipes.recipes.gemma4.recipe import Gemma4Parameters

    assert Gemma4Parameters().deterministic is False
    assert Gemma4Parameters(deterministic=True).deterministic is True
    assert _nvfp4_tile_config(1, deterministic=False) == (16, 64, 64, 128, 4, 3)
    assert _nvfp4_tile_config(512, deterministic=False) == (64, 64, 128, 128, 8, 3)
    assert _nvfp4_tile_config(1, deterministic=True) == _nvfp4_tile_config(512, deterministic=True) == (
        16, 64, 64, 128, 4, 3
    )


def test_gemma4_weight_loader_fuses_bf16_fp8_and_matching_nvfp4_and_falls_back_on_mismatch(monkeypatch):
    import b12x.gemm.blockscaled as blockscaled
    from dataclasses import dataclass
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.gemma4.weights import Gemma4WeightLoader

    @dataclass(frozen=True)
    class _FakePacked:
        out_features: int
        in_features: int
        values: torch.Tensor
        global_scale: torch.Tensor
        activation_global_scale: torch.Tensor

    monkeypatch.setattr(
        blockscaled,
        "pack_weight",
        lambda values, scales, *, global_scale, activation_global_scale=None, **kw: _FakePacked(
            out_features=int(values.shape[0]),
            in_features=int(values.shape[1]) * 2,
            values=values,
            global_scale=global_scale,
            activation_global_scale=activation_global_scale,
        ),
    )

    class _DummySession:
        def flush(self):
            pass

    def make_loader(sources, quant):
        cfg = SimpleNamespace(text_prefix="model.language_model", quantization=quant)
        manifest = SimpleNamespace(tensors=sources)
        loader = Gemma4WeightLoader(manifest, "cpu", config=cfg, shard=TensorParallelShard(0, 1))
        loader._session = _DummySession()
        loader._sources = sources
        loader._copy = lambda dst, src, *, numeric=True: dst.copy_(src)
        return loader

    # 1. Plain BF16 fusion
    w_g = torch.randn((16, 128), dtype=torch.bfloat16)
    w_u = torch.randn((16, 128), dtype=torch.bfloat16)
    loader = make_loader({"g.weight": w_g, "u.weight": w_u}, {})
    fused_bf16 = loader._try_checked_fused_linear(("g", "u"), (32, 128), row_ranges=(None, None))
    assert isinstance(fused_bf16, torch.Tensor)
    assert torch.equal(fused_bf16, torch.cat((w_g, w_u), dim=0))

    # 2. FP8_CHANNEL fusion
    fp8_g = torch.ones((16, 128), dtype=torch.float8_e4m3fn)
    fp8_u = (torch.ones((16, 128)) * 2.0).to(torch.float8_e4m3fn)
    s_g = torch.full((16, 1), 0.5, dtype=torch.float32)
    s_u = torch.full((16, 1), 0.25, dtype=torch.float32)
    quant_fp8 = {"g": {"quant_algo": "FP8_CHANNEL"}, "u": {"quant_algo": "FP8_CHANNEL"}}
    loader = make_loader(
        {"g.weight": fp8_g, "g.weight_scale": s_g, "u.weight": fp8_u, "u.weight_scale": s_u},
        quant_fp8,
    )
    fused_fp8 = loader._try_checked_fused_linear(("g", "u"), (32, 128), row_ranges=(None, None))
    assert isinstance(fused_fp8, torch.Tensor) and fused_fp8.dtype == torch.bfloat16
    assert torch.allclose(fused_fp8[:16], torch.full((16, 128), 0.5, dtype=torch.bfloat16))
    assert torch.allclose(fused_fp8[16:], torch.full((16, 128), 0.5, dtype=torch.bfloat16))

    # 3. ModelOpt NVFP4: mismatched weight_scale_2 falls back cleanly to None; matching fuses.
    def nvfp4_sources(ws2_u: float):
        return {
            "g.weight": torch.full((16, 64), 0x11, dtype=torch.uint8),
            "g.weight_scale": torch.ones((16, 8), dtype=torch.float8_e4m3fn),
            "g.weight_scale_2": torch.tensor(0.25, dtype=torch.float32),
            "g.input_scale": torch.tensor(0.5, dtype=torch.float32),
            "u.weight": torch.full((16, 64), 0x22, dtype=torch.uint8),
            "u.weight_scale": torch.ones((16, 8), dtype=torch.float8_e4m3fn),
            "u.weight_scale_2": torch.tensor(ws2_u, dtype=torch.float32),
            "u.input_scale": torch.tensor(0.5, dtype=torch.float32),
        }

    quant_nvfp4 = {
        "g": {"quant_algo": "NVFP4", "group_size": 16},
        "u": {"quant_algo": "NVFP4", "group_size": 16},
    }
    mismatch = make_loader(nvfp4_sources(0.5), quant_nvfp4)
    assert mismatch._try_checked_fused_linear(("g", "u"), (32, 128), row_ranges=(None, None)) is None
    matched = make_loader(nvfp4_sources(0.25), quant_nvfp4)
    fused_nvfp4 = matched._try_checked_fused_linear(("g", "u"), (32, 128), row_ranges=(None, None))
    assert fused_nvfp4 is not None
    assert fused_nvfp4.out_features == 32 and fused_nvfp4.in_features == 128
    assert torch.all(fused_nvfp4.values[:16] == 0x11) and torch.all(fused_nvfp4.values[16:] == 0x22)

    # 4. COMPRESSED_NVFP4: mismatched global scale falls back cleanly; matching fuses.
    def compressed_sources(wgs_u: float):
        return {
            "g.weight_packed": torch.full((16, 64), 0x33, dtype=torch.uint8),
            "g.weight_scale": torch.ones((16, 8), dtype=torch.float8_e4m3fn),
            "g.weight_global_scale": torch.tensor(4.0, dtype=torch.float32),
            "g.input_global_scale": torch.tensor(2.0, dtype=torch.float32),
            "u.weight_packed": torch.full((16, 64), 0x44, dtype=torch.uint8),
            "u.weight_scale": torch.ones((16, 8), dtype=torch.float8_e4m3fn),
            "u.weight_global_scale": torch.tensor(wgs_u, dtype=torch.float32),
            "u.input_global_scale": torch.tensor(2.0, dtype=torch.float32),
        }

    quant_comp = {"g": {"quant_algo": "COMPRESSED_NVFP4"}, "u": {"quant_algo": "COMPRESSED_NVFP4"}}
    assert make_loader(compressed_sources(8.0), quant_comp)._try_checked_fused_linear(
        ("g", "u"), (32, 128), row_ranges=(None, None)
    ) is None
    fused_comp = make_loader(compressed_sources(4.0), quant_comp)._try_checked_fused_linear(
        ("g", "u"), (32, 128), row_ranges=(None, None)
    )
    assert fused_comp is not None
    assert fused_comp.out_features == 32 and fused_comp.in_features == 128
    assert torch.all(fused_comp.values[:16] == 0x33) and torch.all(fused_comp.values[16:] == 0x44)
    assert torch.allclose(fused_comp.global_scale, torch.tensor(0.25))
