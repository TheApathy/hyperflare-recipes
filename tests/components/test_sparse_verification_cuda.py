# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and compiled CUDA-graph checks for sparse-support maximal-coupling verification."""

from __future__ import annotations

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host",
)


def _make_cuda_sparse_support(batch: int, depth: int, vocab: int, k: int, generator: torch.Generator,
                              *, device: torch.device, greedy: bool = False):
    support_ids = torch.zeros((batch, depth, k), dtype=torch.int64)
    support_probs = torch.zeros((batch, depth, k), dtype=torch.float32)
    draft_ids = torch.zeros((batch, depth), dtype=torch.int64)
    dense = torch.zeros((batch, depth, vocab), dtype=torch.float32)
    for b in range(batch):
        for d in range(depth):
            if greedy:
                tok = int(torch.randint(0, vocab, (1,), generator=generator).item())
                zero_p = 1.0 if tok == 0 else 0.0
                support_ids[b, d].fill_(0)
                support_probs[b, d].fill_(zero_p)
                support_ids[b, d, 0] = tok
                support_probs[b, d, 0] = 1.0
                draft_ids[b, d] = tok
                dense[b, d, tok] = 1.0
            else:
                kept = min(k, max(2, int(torch.randint(2, min(k, 16) + 1, (1,), generator=generator).item())))
                perm = torch.randperm(vocab, generator=generator)[:kept]
                if (b + d) % 3 == 0 and 0 not in perm.tolist():
                    perm[0] = 0
                raw = torch.softmax(torch.randn(kept, generator=generator) * 1.5, dim=0)
                zero_mask = perm == 0
                zero_p = float(raw[zero_mask].sum().item()) if bool(zero_mask.any().item()) else 0.0
                support_ids[b, d].fill_(0)
                support_probs[b, d].fill_(zero_p)
                support_ids[b, d, :kept] = perm
                support_probs[b, d, :kept] = raw
                chosen_idx = int(torch.multinomial(raw, 1, generator=generator).item())
                draft_ids[b, d] = perm[chosen_idx]
                dense[b, d].scatter_(0, perm, raw)
    return (
        support_ids.to(device),
        support_probs.to(device),
        draft_ids.to(device),
        dense.to(device),
    )


def _assert_cuda_acceptance_equal(actual, expected, *, context: str = ""):
    for field in ("token_ids", "proposed_count", "accepted_drafts", "offered_drafts", "valid", "rng_increment"):
        assert torch.equal(getattr(actual, field), getattr(expected, field)), f"{context}: {field}"
    if actual.survival.numel():
        assert torch.equal(actual.survival.view(torch.int32), expected.survival.view(torch.int32)), (
            f"{context}: survival"
        )


@pytest.mark.parametrize("batch,width,vocab", [
    (1, 8, 248320),
    (4, 8, 248320),
    (16, 8, 248320),
    (4, 16, 10000),
    (4, 1, 10000),
])
@pytest.mark.parametrize("mode", ["greedy", "stochastic_minp0", "stochastic_minp_nonzero", "token_limits", "edge_cases"])
@torch.no_grad()
def test_cuda_sparse_verification_matches_flashinfer_dense(batch, width, vocab, mode):
    from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeDistributions,
        PreparedStochasticVerification,
        SpeculativeRngState,
    )
    from ignition.components.sampling import DeviceRequestState, RequestAdmission

    if mode == "token_limits" and width == 1:
        pytest.skip("token_limits variation applies to width > 1")

    device = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(404 + batch * 17 + width * 5)
    capacity = max(4, batch)
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=capacity)
    top_k = 1 if mode == "greedy" else 20
    top_p = 1.0 if mode == "greedy" else 0.95
    min_p = 0.05 if mode == "stochastic_minp_nonzero" else 0.0
    for slot in range(batch):
        state.admit(
            slot,
            RequestAdmission(
                generation=7 + slot,
                seed=(2**64 - 19 - slot * 97) if slot % 2 else (101 + slot * 31),
                max_new_tokens=256,
                temperature=1.0,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=1.2 if mode == "edge_cases" else 1.0,
                presence_penalty=0.1 if mode == "edge_cases" else 0.0,
                frequency_penalty=0.05 if mode == "edge_cases" else 0.0,
                eos_token_ids=(),
            ),
            [1, 2, 3],
            consumed_tokens=3,
        )
    if mode == "greedy":
        state.parameters[:, 0] = 0.0

    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.tensor([7 + slot for slot in range(batch)], dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=capacity)
    rng.generation[:batch].copy_(gens)
    rng.target_offset[:batch].copy_(torch.arange(batch, dtype=torch.int64, device=device) * 12)

    support_k = DRAFT_CANDIDATES if width > 1 else 1
    s_ids, s_probs, draft_ids, dense_draft = _make_cuda_sparse_support(
        batch, width - 1, vocab, support_k, gen, device=device, greedy=(mode == "greedy"),
    )
    logits = (torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32) * 2.5).to(device)
    if width > 1:
        for b in range(batch):
            for d in range(width - 1):
                if (b + d) % 2 == 0:
                    logits[b, d, int(draft_ids[b, d].item())] += 4.0

    limits = None
    if mode == "token_limits":
        limits = torch.tensor([max(1, width - (r % width)) for r in range(batch)], dtype=torch.int32, device=device)
    if mode == "edge_cases" and batch >= 4:
        live.fill_(batch - 1)
        gens[1] = 999
        logits[2, 0, 5] = float("nan")
        if width > 1:
            draft_ids[0, 0] = min(vocab - 1, 7777)  # likely out-of-shortlist

    dist = PreparedSpeculativeDistributions(
        logits, state, slots, gens, live, draft_ids, token_limits=limits,
    )
    dist.prepare()
    target_probs = dist()
    target_valid = dist.valid
    draft_valid = (
        torch.ones((batch, width - 1), dtype=torch.bool, device=device)
        if limits is None
        else (torch.arange(width - 1, device=device)[None, :] < limits[:, None] - 1)
    )

    dense_v = PreparedStochasticVerification(
        dense_draft, draft_ids, target_probs, state, slots, gens, live,
        rng=rng, draft_valid=draft_valid, target_valid=target_valid, token_limits=limits,
    )
    dense_v.prepare()
    expected = dense_v()

    for validate_target in (True, False):
        sparse_v = PreparedStochasticVerification(
            None, draft_ids, target_probs, state, slots, gens, live,
            rng=rng, draft_valid=draft_valid, target_valid=target_valid, token_limits=limits,
            draft_support_ids=s_ids, draft_support_probs=s_probs, validate_target_probs=validate_target,
        )
        sparse_v.prepare()
        actual = sparse_v()
        torch.cuda.synchronize()
        _assert_cuda_acceptance_equal(actual, expected, context=f"B={batch},W={width},mode={mode},val={validate_target}")
        assert torch.equal(sparse_v.independent_accepted, dense_v.independent_accepted)
        assert torch.equal(sparse_v.emitted_drafts, dense_v.emitted_drafts)


@torch.no_grad()
def test_cuda_compiled_graph_sparse_verification_and_dynamic_min_p_zero_allocations():
    """Compiled CUDA graph with skip_zero_min_p_renorm + sparse verification has zero steady-state allocations."""
    from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeDistributions,
        PreparedStochasticVerification,
        SpeculativeRngState,
    )
    from ignition.components.sampling import DeviceRequestState, RequestAdmission
    from ignition.preparation.compilation import compile_forward

    batch, width, vocab = 4, 8, 248320
    device = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(808)
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    for slot in range(batch):
        state.admit(slot, RequestAdmission(generation=7, seed=500 + slot, max_new_tokens=128,
                                           temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                                           eos_token_ids=()), [1, 2], consumed_tokens=2)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), 7, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    limits = torch.full((batch,), width, dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(7)

    s_ids, s_probs, draft_ids, dense_draft = _make_cuda_sparse_support(
        batch, width - 1, vocab, DRAFT_CANDIDATES, gen, device=device,
    )
    logits = (torch.randn((batch, width, vocab), generator=gen, dtype=torch.bfloat16) * 2.5).to(device)

    ref_dist = PreparedSpeculativeDistributions(logits, state, slots, gens, live, draft_ids, token_limits=limits)
    ref_dist.prepare()
    ref_verify = PreparedStochasticVerification(
        dense_draft, draft_ids, ref_dist.probabilities, state, slots, gens, live,
        rng=rng, target_valid=ref_dist.valid, token_limits=limits,
    )
    ref_verify.prepare()

    cand_dist = PreparedSpeculativeDistributions(
        logits, state, slots, gens, live, draft_ids, token_limits=limits, skip_zero_min_p_renorm=True,
    )
    cand_dist.prepare()
    cand_verify = PreparedStochasticVerification(
        None, draft_ids, cand_dist.probabilities, state, slots, gens, live,
        rng=rng, target_valid=cand_dist.valid, token_limits=limits,
        draft_support_ids=s_ids, draft_support_probs=s_probs, validate_target_probs=False,
    )
    cand_verify.prepare()

    def run_cand():
        cand_dist()
        cand_verify()

    compiled = compile_forward(run_cand)
    compiled()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    torch.cuda.synchronize()

    try:
        for min_p_values in ([0.0, 0.0, 0.0, 0.0], [0.0, 0.05, 0.0, 0.12], [0.0, 0.0, 0.0, 0.0]):
            state.parameters[:, 2].copy_(torch.tensor(min_p_values, device=device))
            ref_dist()
            ref_verify()
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            after = torch.cuda.memory_stats()["allocation.all.allocated"]
            assert before == after
            torch.testing.assert_close(cand_dist.probabilities, ref_dist.probabilities, rtol=2e-5, atol=1e-7)
            assert torch.equal(cand_dist.valid, ref_dist.valid)
            assert torch.equal(cand_verify.output.valid, ref_verify.output.valid)
            assert torch.equal(cand_verify.output.offered_drafts, ref_verify.output.offered_drafts)
            assert torch.equal(cand_verify.output.rng_increment, ref_verify.output.rng_increment)
            torch.testing.assert_close(cand_verify.output.survival, ref_verify.output.survival, rtol=2e-5, atol=1e-6)
            assert torch.equal(cand_verify.output.token_ids, ref_verify.output.token_ids)
    finally:
        graph.reset()
