# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU numerical equivalence and contract checks for sparse-support maximal-coupling verification."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ignition.components.sampling import DeviceRequestState, RequestAdmission, RUNNING
from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES, PreparedDraftBlockBroadcast
from hyperflare_recipes.components.parallel_draft import DraftProposalState, PreparedParallelDraftRound
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeAcceptance,
    SpeculativeRngState,
    TARGET_RNG_DOMAIN,
    _live,
    _philox4x32_10_uniform_cpu,
)


def _dense_reference_verify(
    draft_probs: torch.Tensor,
    draft_ids: torch.Tensor,
    target_probs: torch.Tensor,
    state: DeviceRequestState,
    slots: torch.Tensor,
    generations: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    rng: SpeculativeRngState,
    draft_valid: torch.Tensor | None = None,
    target_valid: torch.Tensor | None = None,
    token_limits: torch.Tensor | None = None,
) -> tuple[SpeculativeAcceptance, torch.Tensor, torch.Tensor]:
    """Reference dense maximal-coupling chain verification matching FlashInfer ChainSpeculativeSampling."""
    batch, width, vocab = target_probs.shape
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool) if draft_valid is None else draft_valid
    target_valid = torch.ones((batch, width), dtype=torch.bool) if target_valid is None else target_valid
    rows = torch.arange(batch)
    columns = torch.arange(width)
    dummy = (torch.arange(vocab) == 0).float()
    safe, live = _live(state, slots, generations, live_rows, rows)
    if token_limits is None:
        valid = live & draft_valid.all(-1) & target_valid.all(-1)
        valid &= ((draft_ids >= 0) & (draft_ids < vocab)).all(-1)
        safe_draft_in = draft_probs
        safe_target_in = target_probs
        ids = draft_ids
    else:
        target_used = columns[None, :] < token_limits[:, None]
        draft_used = columns[None, :-1] < token_limits[:, None] - 1
        valid = live & (draft_valid | ~draft_used).all(-1) & (target_valid | ~target_used).all(-1)
        valid &= (((draft_ids >= 0) & (draft_ids < vocab)) | ~draft_used).all(-1)
        valid &= (token_limits >= 1) & (token_limits <= width)
        safe_draft_in = torch.where(draft_used[:, :, None], draft_probs, dummy)
        safe_target_in = torch.where(target_used[:, :, None], target_probs, dummy)
        ids = torch.where(draft_used, draft_ids, 0)
    for probs in (safe_draft_in, safe_target_in):
        entries = (torch.isfinite(probs) & (probs >= 0)).all(-1)
        mass = probs.sum(-1)
        valid &= (entries & torch.isfinite(mass) & ((mass - 1.0).abs() <= 1e-4)).all(-1)

    safe_draft = torch.where(valid[:, None, None], safe_draft_in, dummy)
    safe_target = torch.where(valid[:, None, None], safe_target_in, dummy)
    safe_ids = torch.where(valid[:, None], ids, 0)
    seed_bits = state.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN
    offsets = torch.where(rng.generation[safe] == generations, rng.target_offset[safe], 0)

    out = SpeculativeAcceptance.allocate(batch, width, torch.device("cpu"))
    out.valid.copy_(valid)
    draw_reservation = 4 * ((width + 1 + 3) // 4)
    independent_accepted = torch.zeros(batch, dtype=torch.int32)
    emitted_drafts = torch.zeros(batch, dtype=torch.int32)

    for row in range(batch):
        seed_val = int(seed_bits[row].item())
        off_val = int(offsets[row].item())
        pos = width - 1
        draw_idx = 0
        for i in range(width - 1):
            did = int(safe_ids[row, i].item())
            p = float(safe_draft[row, i, did].item())
            q = float(safe_target[row, i, did].item())
            u = _philox4x32_10_uniform_cpu(seed_val, off_val, draw_idx)
            draw_idx += 1
            if (p > 0.0 and q >= p) or bool((torch.tensor(u, dtype=torch.float32) * torch.tensor(p, dtype=torch.float32) < torch.tensor(q, dtype=torch.float32)).item()):
                out.token_ids[row, i] = did
            else:
                pos = i
                break
        ind = pos
        for i in range(pos, width - 1):
            did = int(safe_ids[row, i].item())
            p = float(safe_draft[row, i, did].item())
            q = float(safe_target[row, i, did].item())
            u = _philox4x32_10_uniform_cpu(seed_val, off_val, draw_idx)
            draw_idx += 1
            if i != pos and ((p > 0.0 and q >= p) or bool((torch.tensor(u, dtype=torch.float32) * torch.tensor(p, dtype=torch.float32) < torch.tensor(q, dtype=torch.float32)).item())):
                ind += 1
        independent_accepted[row] = ind
        emitted_drafts[row] = pos

        q_vec = safe_target[row, pos]
        if pos != width - 1:
            residual = torch.clamp(q_vec - safe_draft[row, pos], min=0.0)
        else:
            residual = torch.clamp(q_vec, min=0.0)
        sum_res = residual.sum()
        u_res = _philox4x32_10_uniform_cpu(seed_val, off_val, draw_idx)
        u_target = torch.tensor(u_res, dtype=torch.float32) * sum_res
        cdf = torch.cumsum(residual, 0)
        nz = torch.nonzero(residual > 0.0, as_tuple=False)
        last_valid = int(nz[-1].item()) if nz.numel() else -1
        hits = (residual > 0.0) & (cdf > u_target)
        sampled = int(torch.nonzero(hits, as_tuple=False)[0].item()) if bool(hits.any().item()) else last_valid
        out.token_ids[row, pos] = sampled
        out.token_ids[row, pos + 1:] = -1

    accepted = emitted_drafts.clone()
    if token_limits is None:
        out.offered_drafts.fill_(width - 1)
    else:
        out.offered_drafts.copy_((token_limits - 1).clamp(0, width - 1))
        accepted = torch.minimum(accepted, out.offered_drafts)
    out.accepted_drafts.copy_(torch.where(valid, accepted, 0))
    out.proposed_count.copy_(torch.where(valid, accepted + 1, 0))
    out.rng_increment.copy_(torch.where(valid, draw_reservation, 0))
    out.token_ids.masked_fill_(~valid[:, None], -1)
    if width > 1:
        indices = safe_ids.long().unsqueeze(-1)
        draft = safe_draft.gather(-1, indices).squeeze(-1)
        target = safe_target[:, :-1].gather(-1, indices).squeeze(-1)
        ratio = torch.where(draft > 0, (target / draft).clamp(max=1.0), (target > 0).float())
        prefixes = [ratio[:, 0]]
        for depth in range(1, width - 1):
            prefixes.append(prefixes[-1] * ratio[:, depth])
        out.survival.fill_(-1.0)
        out.survival[:, :width - 1].copy_(torch.where(valid[:, None], torch.stack(prefixes, -1), -1.0))
    return out, independent_accepted, emitted_drafts


def _filter_target_cpu(logits: torch.Tensor, state: DeviceRequestState, slots: torch.Tensor,
                       generations: torch.Tensor, live_rows: torch.Tensor, candidates: torch.Tensor,
                       *, token_limits: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU target score + top-k + softmax + top-p + min-p filtering matching PreparedSpeculativeDistributions."""
    batch, width, vocab = logits.shape
    op = PreparedSpeculativeDistributions(logits, state, slots, generations, live_rows, candidates,
                                          token_limits=token_limits)
    op.prepare_scores()
    scores = op.scores.clone()
    valid = op.valid.clone()
    safe = slots.long().clamp(0, state.capacity - 1)
    params = state.parameters[safe]
    top_k_arr = state.top_k[safe]
    probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    for row in range(batch):
        tk = int(top_k_arr[row].item())
        tk = tk if tk > 0 else vocab
        tp = float(params[row, 1].item())
        mp = float(params[row, 2].item())
        for col in range(width):
            if not bool(valid[row, col].item()):
                probs[row, col, 0] = 1.0
                continue
            row_scores = scores[row, col]
            if tk < vocab:
                kth = torch.topk(row_scores, tk).values[-1]
                row_scores = torch.where(row_scores >= kth, row_scores, -torch.inf)
            p = torch.softmax(row_scores, dim=-1)
            if tp < 1.0:
                ordered, _ = p.sort(descending=True)
                before = ordered.cumsum(0) - ordered
                keep_ord = before < tp
                cutoff = ordered[keep_ord][-1] if bool(keep_ord.any().item()) else ordered[0]
                p = torch.where(p >= cutoff, p, 0.0)
                p = p / p.sum()
            if mp != 0.0:
                largest = p.max()
                p = torch.where((p > 0.0) & (p >= largest * mp), p, 0.0)
                mass = p.sum()
                if not (bool(torch.isfinite(mass).item()) and float(mass.item()) > 0.0):
                    valid[row, col] = False
                    probs[row, col, 0] = 1.0
                    continue
                p = p / mass
            probs[row, col] = p
    return probs, valid


def _make_sparse_support(batch: int, depth: int, vocab: int, k: int, generator: torch.Generator,
                         *, style: str = "select_and_sample", greedy: bool = False):
    """Build sparse draft supports and their exact materialized dense counterpart."""
    support_ids = torch.zeros((batch, depth, k), dtype=torch.int64)
    support_probs = torch.zeros((batch, depth, k), dtype=torch.float32)
    draft_ids = torch.zeros((batch, depth), dtype=torch.int64)
    dense = torch.zeros((batch, depth, vocab), dtype=torch.float32)
    for b in range(batch):
        for d in range(depth):
            if greedy:
                tok = int(torch.randint(0, vocab, (1,), generator=generator).item())
                if style == "select_and_sample":
                    zero_p = 1.0 if tok == 0 else 0.0
                    support_ids[b, d].fill_(0)
                    support_probs[b, d].fill_(zero_p)
                    support_ids[b, d, 0] = tok
                    support_probs[b, d, 0] = 1.0
                else:
                    support_ids[b, d].fill_(-1)
                    support_ids[b, d, 0] = tok
                    support_probs[b, d, 0] = 1.0
                draft_ids[b, d] = tok
                dense[b, d, tok] = 1.0
            else:
                kept = min(k, max(2, int(torch.randint(2, min(k, 16) + 1, (1,), generator=generator).item())))
                perm = torch.randperm(vocab, generator=generator)[:kept]
                # Ensure token 0 appears in some rows to exercise repeated-zero padding.
                if (b + d) % 3 == 0 and 0 not in perm.tolist():
                    perm[0] = 0
                raw = torch.softmax(torch.randn(kept, generator=generator) * 1.5, dim=0)
                if style == "select_and_sample":
                    zero_mask = perm == 0
                    zero_p = float(raw[zero_mask].sum().item()) if bool(zero_mask.any().item()) else 0.0
                    support_ids[b, d].fill_(0)
                    support_probs[b, d].fill_(zero_p)
                    support_ids[b, d, :kept] = perm
                    support_probs[b, d, :kept] = raw
                else:
                    support_ids[b, d].fill_(-1)
                    support_ids[b, d, :kept] = perm
                    support_probs[b, d, :kept] = raw
                chosen_idx = int(torch.multinomial(raw, 1, generator=generator).item())
                draft_ids[b, d] = perm[chosen_idx]
                dense[b, d].scatter_(0, perm, raw)
    return support_ids, support_probs, draft_ids, dense


def _assert_acceptance_equal(actual: SpeculativeAcceptance, expected: SpeculativeAcceptance, *, context: str = ""):
    for field in ("token_ids", "proposed_count", "accepted_drafts", "offered_drafts", "valid", "rng_increment"):
        assert torch.equal(getattr(actual, field), getattr(expected, field)), (
            f"{context}: mismatch in {field}: actual={getattr(actual, field)} expected={getattr(expected, field)}"
        )
    if actual.survival.numel():
        torch.testing.assert_close(actual.survival, expected.survival, rtol=0, atol=0,
                                   msg=f"{context}: mismatch in survival")


def _build_state(batch: int, vocab: int, *, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                 repetition=1.0, presence=0.0, frequency=0.0):
    capacity = max(4, batch)
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    for slot in range(batch):
        state.admit(
            slot,
            RequestAdmission(
                generation=7 + slot,
                seed=(2**64 - 17 - slot * 1009) if slot % 2 else (131 + slot * 409),
                max_new_tokens=128,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition,
                presence_penalty=presence,
                frequency_penalty=frequency,
                eos_token_ids=(),
            ),
            [1, 2, 3],
            consumed_tokens=3,
        )
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.tensor([7 + slot for slot in range(batch)], dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    rng = SpeculativeRngState.allocate("cpu", capacity=capacity)
    rng.generation[:batch].copy_(generations)
    rng.target_offset[:batch].copy_(torch.arange(batch, dtype=torch.int64) * 12)
    return state, slots, generations, live_rows, rng


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("width", [1, 8, 16])
@pytest.mark.parametrize("mode", ["greedy", "stochastic_minp0", "stochastic_minp_nonzero", "penalties"])
def test_sparse_verification_matches_dense_reference_across_modes_and_shapes(batch, width, mode):
    vocab = 5000 if batch <= 4 else 1024
    gen = torch.Generator().manual_seed(1000 + batch * 31 + width * 7)
    if mode == "greedy":
        state, slots, gens, live, rng = _build_state(batch, vocab, temperature=1.0, top_k=1, top_p=1.0, min_p=0.0)
        state.parameters[:, 0] = 0.0  # Explicit T=0 greedy path
    elif mode == "stochastic_minp0":
        state, slots, gens, live, rng = _build_state(batch, vocab, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0)
    elif mode == "stochastic_minp_nonzero":
        state, slots, gens, live, rng = _build_state(batch, vocab, temperature=0.8, top_k=32, top_p=0.95, min_p=0.08)
    else:
        state, slots, gens, live, rng = _build_state(
            batch, vocab, temperature=0.9, top_k=20, top_p=0.95, min_p=0.02,
            repetition=1.25, presence=0.3, frequency=0.15,
        )
        state.histogram[:batch, :16] = torch.randint(0, 4, (batch, 16), generator=gen, dtype=torch.int32)

    s_ids, s_probs, draft_ids, dense_draft = _make_sparse_support(
        batch, width - 1, vocab, DRAFT_CANDIDATES if width > 1 else 1, gen,
        style="select_and_sample", greedy=(mode == "greedy"),
    )
    logits = torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32) * 2.5
    # Encourage realistic draft acceptance by boosting draft tokens in target logits.
    if width > 1:
        for b in range(batch):
            for d in range(width - 1):
                if (b + d) % 2 == 0:
                    logits[b, d, draft_ids[b, d]] += 4.0

    target_probs, target_valid = _filter_target_cpu(logits, state, slots, gens, live, draft_ids)
    expected, exp_ind, exp_emit = _dense_reference_verify(
        dense_draft, draft_ids, target_probs, state, slots, gens, live, rng=rng, target_valid=target_valid,
    )

    for validate_target in (True, False):
        verify = PreparedStochasticVerification(
            None, draft_ids, target_probs, state, slots, gens, live,
            rng=rng, target_valid=target_valid,
            draft_support_ids=s_ids, draft_support_probs=s_probs,
            validate_target_probs=validate_target,
        )
        verify.prepare()
        actual = verify()
        _assert_acceptance_equal(actual, expected, context=f"B={batch},W={width},mode={mode},val={validate_target}")
        assert torch.equal(verify.independent_accepted, exp_ind)
        assert torch.equal(verify.emitted_drafts, exp_emit)


@pytest.mark.parametrize("width", [8, 16])
@pytest.mark.parametrize("bonus_token", [0, 4200])
def test_sparse_verification_token_limits_and_poisoned_tails(width, bonus_token):
    batch, vocab = 8, 5000
    gen = torch.Generator().manual_seed(2026 + width + bonus_token)
    state, slots, gens, live, rng = _build_state(batch, vocab, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0)
    limits = torch.tensor([1, 2, 3, width - 1, width, 1, 4, width], dtype=torch.int32)
    s_ids, s_probs, draft_ids, dense_draft = _make_sparse_support(batch, width - 1, vocab, DRAFT_CANDIDATES, gen)
    target_probs = torch.softmax(torch.randn((batch, width, vocab), generator=gen) * 2.0, dim=-1)
    # Force some rows to accept all offered drafts and exercise the bonus column at limit - 1.
    for b in range(batch):
        lim = int(limits[b].item())
        for d in range(lim - 1):
            did = int(draft_ids[b, d].item())
            target_probs[b, d].zero_()
            target_probs[b, d, did] = 1.0
        if b % 2 == 0:
            target_probs[b, lim - 1].zero_()
            target_probs[b, lim - 1, bonus_token] = 1.0
        else:
            # Stochastic bonus with nonzero probability on token 0 and an out-of-tile token.
            target_probs[b, lim - 1].zero_()
            target_probs[b, lim - 1, 0] = 0.35
            target_probs[b, lim - 1, bonus_token if bonus_token > 0 else 4321] = 0.65
        # Poison unused tails beyond token_limits with NaN/Inf and invalid IDs.
        if lim < width:
            target_probs[b, lim:] = float("nan")
            dense_draft[b, lim - 1:] = float("inf")
            s_probs[b, lim - 1:] = float("nan")
            s_ids[b, lim - 1:] = 999999
            draft_ids[b, lim - 1:] = -7

    draft_valid = torch.arange(width - 1)[None, :] < limits[:, None] - 1
    target_valid = torch.arange(width)[None, :] < limits[:, None]
    expected, exp_ind, exp_emit = _dense_reference_verify(
        dense_draft, draft_ids, target_probs, state, slots, gens, live,
        rng=rng, draft_valid=draft_valid, target_valid=target_valid, token_limits=limits,
    )
    verify = PreparedStochasticVerification(
        None, draft_ids, target_probs, state, slots, gens, live,
        rng=rng, draft_valid=draft_valid, target_valid=target_valid, token_limits=limits,
        draft_support_ids=s_ids, draft_support_probs=s_probs, validate_target_probs=True,
    )
    verify.prepare()
    actual = verify()
    _assert_acceptance_equal(actual, expected, context=f"token_limits W={width} bonus={bonus_token}")
    assert torch.equal(verify.independent_accepted, exp_ind)
    assert torch.equal(verify.emitted_drafts, exp_emit)


def test_sparse_verification_duplicate_support_and_out_of_shortlist_tokens():
    """Duplicate support entries (last-wins), -1 padding, and out-of-shortlist drafts match dense reference."""
    batch, width, vocab, k = 4, 8, 9000, 16
    gen = torch.Generator().manual_seed(777)
    state, slots, gens, live, rng = _build_state(batch, vocab, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0)
    s_ids = torch.full((batch, width - 1, k), -1, dtype=torch.int64)
    s_probs = torch.zeros((batch, width - 1, k), dtype=torch.float32)
    dense_draft = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_ids = torch.zeros((batch, width - 1), dtype=torch.int64)

    for b in range(batch):
        for d in range(width - 1):
            # Include repeated token 0 (select_and_sample style), a repeated non-zero token (last-wins),
            # and -1 padding slots.
            s_ids[b, d, 0] = 0
            s_probs[b, d, 0] = 0.25
            s_ids[b, d, 1] = 17
            s_probs[b, d, 1] = 0.99  # overwritten by slot 4
            s_ids[b, d, 2] = 0
            s_probs[b, d, 2] = 0.25
            s_ids[b, d, 3] = 4500 + d
            s_probs[b, d, 3] = 0.50
            s_ids[b, d, 4] = 17
            s_probs[b, d, 4] = 0.25
            s_ids[b, d, 5] = 0
            s_probs[b, d, 5] = 0.25
            dense_draft[b, d, 0] = 0.25
            dense_draft[b, d, 17] = 0.25
            dense_draft[b, d, 4500 + d] = 0.50
            if b == 0 and d == 0:
                # Out-of-shortlist draft token with q > 0 (must accept with survival ratio 1.0).
                draft_ids[b, d] = 8500
            elif b == 1 and d == 1:
                # Out-of-shortlist draft token with q == 0 (must reject with survival ratio 0.0).
                draft_ids[b, d] = 8600
            elif b == 2:
                # Token 0 chosen as draft token.
                draft_ids[b, d] = 0
            else:
                draft_ids[b, d] = 4500 + d

    target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    for b in range(batch):
        for col in range(width):
            # Spread target probability across multiple 4096-token blocks, including outside draft shortlist.
            target_probs[b, col, 0] = 0.10
            target_probs[b, col, 17] = 0.15
            target_probs[b, col, 4500 + min(col, width - 2)] = 0.20
            target_probs[b, col, 8500] = 0.30
            target_probs[b, col, 8999] = 0.25
    # Ensure out-of-shortlist draft 8600 has q == 0 on row 1, col 1.
    assert target_probs[1, 1, 8600].item() == 0.0

    expected, exp_ind, exp_emit = _dense_reference_verify(
        dense_draft, draft_ids, target_probs, state, slots, gens, live, rng=rng,
    )
    verify = PreparedStochasticVerification(
        None, draft_ids, target_probs, state, slots, gens, live, rng=rng,
        draft_support_ids=s_ids, draft_support_probs=s_probs, validate_target_probs=True,
    )
    verify.prepare()
    actual = verify()
    _assert_acceptance_equal(actual, expected, context="duplicate_and_out_of_shortlist")
    assert torch.equal(verify.independent_accepted, exp_ind)
    assert torch.equal(verify.emitted_drafts, exp_emit)
    assert actual.survival[0, 0].item() == 1.0
    assert actual.survival[1, 1].item() == 0.0
    assert actual.accepted_drafts[1].item() <= 1


def test_sparse_verification_inactive_duplicate_stale_and_nonfinite_cases():
    """Inactive rows, stale generations, duplicate slots, NaN/Inf logits, and bad masses match dense reference."""
    batch, width, vocab = 8, 8, 512
    gen = torch.Generator().manual_seed(909)
    state, slots, gens, live, rng = _build_state(batch, vocab)
    # Row 0: healthy
    # Row 1: duplicate slot with row 2
    slots[2] = slots[1]
    gens[2] = gens[1]
    # Row 3: stale generation
    gens[3] = 999
    # Row 4: NaN target logit -> target_valid False
    # Row 5: +Inf target probability injected directly
    # Row 6: bad draft support mass (0.5 instead of 1.0)
    # Row 7: inactive (live_rows = 7)
    live[0] = 7

    s_ids, s_probs, draft_ids, dense_draft = _make_sparse_support(batch, width - 1, vocab, 16, gen)
    logits = torch.randn((batch, width, vocab), generator=gen) * 2.0
    logits[4, 2, 10] = float("nan")
    target_probs, target_valid = _filter_target_cpu(logits, state, slots, gens, live, draft_ids)
    assert not bool(target_valid[4, 2].item())

    # Direct non-finite target prob on row 5 (only caught when validate_target_probs=True).
    target_probs[5, 1, 3] = float("inf")
    # Bad draft mass on row 6.
    s_probs[6, 0] *= 0.5
    dense_draft[6, 0] *= 0.5

    expected, exp_ind, exp_emit = _dense_reference_verify(
        dense_draft, draft_ids, target_probs, state, slots, gens, live,
        rng=rng, target_valid=target_valid,
    )
    verify = PreparedStochasticVerification(
        None, draft_ids, target_probs, state, slots, gens, live, rng=rng,
        target_valid=target_valid, draft_support_ids=s_ids, draft_support_probs=s_probs,
        validate_target_probs=True,
    )
    verify.prepare()
    actual = verify()
    _assert_acceptance_equal(actual, expected, context="inactive_duplicate_nonfinite")
    assert actual.valid.tolist() == [True, False, False, False, False, False, False, False]
    assert actual.token_ids[1:].eq(-1).all()
    assert actual.proposed_count[1:].eq(0).all()
    assert actual.rng_increment[1:].eq(0).all()
    assert actual.survival[1:].eq(-1.0).all()
    assert torch.equal(verify.independent_accepted, exp_ind)
    assert torch.equal(verify.emitted_drafts, exp_emit)


def test_sparse_verification_row_lane_independence_and_functional_parity():
    """Each row's RNG stream is independent of batch packing, and functional execution releases scratch."""
    batch, width, vocab = 8, 8, 4500
    gen = torch.Generator().manual_seed(31415)
    state, slots, gens, live, rng = _build_state(batch, vocab)
    s_ids, s_probs, draft_ids, _ = _make_sparse_support(batch, width - 1, vocab, DRAFT_CANDIDATES, gen)
    target_probs = torch.softmax(torch.randn((batch, width, vocab), generator=gen) * 1.5, dim=-1)
    target_valid = torch.ones((batch, width), dtype=torch.bool)
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)

    bound = PreparedStochasticVerification(
        None, draft_ids, target_probs, state, slots, gens, live, rng=rng,
        draft_valid=draft_valid, target_valid=target_valid,
        draft_support_ids=s_ids, draft_support_probs=s_probs, validate_target_probs=True,
    )
    bound.prepare()
    bound_out = bound()

    # Functional mode with empty example tensors released before invocation.
    functional = PreparedStochasticVerification(
        None, torch.zeros_like(draft_ids), torch.zeros_like(target_probs), state, slots, gens, live, rng=rng,
        draft_support_ids=torch.zeros_like(s_ids), draft_support_probs=torch.ones_like(s_probs),
        validate_target_probs=True,
    )
    functional.prepare()
    functional.functional()
    assert functional.draft_support_ids is functional.draft_support_probs is functional.target_probs is None
    assert functional.output is functional.drafts is functional.draft_valid is None
    assert functional.probability_masks == ()
    scratch = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in functional.layout.items()}
    func_out = functional.run(
        scratch, None, target_probs, target_valid,
        drafts=draft_ids, draft_valid=draft_valid,
        draft_support_ids=s_ids, draft_support_probs=s_probs,
    )
    _assert_acceptance_equal(func_out, bound_out, context="functional_vs_bound")

    # Verify single-row B=1 execution matches row 5 of B=8 bit-for-bit.
    row = 5
    one = PreparedStochasticVerification(
        None, draft_ids[row:row + 1].contiguous(), target_probs[row:row + 1].contiguous(),
        state, slots[row:row + 1].contiguous(), gens[row:row + 1].contiguous(),
        torch.tensor([1], dtype=torch.int32), rng=rng,
        draft_support_ids=s_ids[row:row + 1].contiguous(),
        draft_support_probs=s_probs[row:row + 1].contiguous(),
    )
    one.prepare()
    one_out = one()
    assert torch.equal(one_out.token_ids[0], bound_out.token_ids[row])
    assert one_out.proposed_count[0].item() == bound_out.proposed_count[row].item()
    assert one_out.accepted_drafts[0].item() == bound_out.accepted_drafts[row].item()
    assert torch.equal(one_out.survival[0], bound_out.survival[row])


def test_sparse_verification_scratch_footprint_eliminates_dense_buffers():
    """Sparse verification layout allocates no [B,W-1,V] or [B,W,V] buffers."""
    batch, width, vocab = 16, 8, 248320
    dense_layout = PreparedStochasticVerification.scratch_layout(batch, width, vocab)
    sparse_layout_val = PreparedStochasticVerification.sparse_scratch_layout(
        batch, width, vocab, DRAFT_CANDIDATES, validate_target_probs=True,
    )
    sparse_layout_noval = PreparedStochasticVerification.sparse_scratch_layout(
        batch, width, vocab, DRAFT_CANDIDATES, validate_target_probs=False,
    )
    def total_bytes(layout):
        return sum(torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
                   for shape, dtype in layout.values())

    dense_bytes = total_bytes(dense_layout)
    sparse_val_bytes = total_bytes(sparse_layout_val)
    sparse_noval_bytes = total_bytes(sparse_layout_noval)
    assert "safe_draft_probs" not in sparse_layout_val and "safe_target_probs" not in sparse_layout_val
    assert dense_bytes > 220 * 1024 * 1024
    assert sparse_val_bytes < 64 * 1024
    assert sparse_noval_bytes < 32 * 1024


def test_draft_block_broadcast_finish_without_dense_probabilities_returns_sparse_support():
    """PreparedDraftBlockBroadcast.finish(probabilities=None) returns [B,depth,K] without dense allocation."""
    batch, depth = 4, 7
    bound = []

    class FakeProposal:
        broadcast = None

        def __init__(self):
            self.proposal = SimpleNamespace(
                bind_support=lambda ids, probs, *, write_dense=True: bound.append((tuple(ids.shape), tuple(probs.shape), write_dense))
            )

    proposals = tuple(FakeProposal() for _ in range(depth))
    drafts = torch.zeros((batch, depth), dtype=torch.int64)
    valid = torch.zeros((batch, depth), dtype=torch.bool)
    sampled = torch.zeros((batch,), dtype=torch.int64)
    block = PreparedDraftBlockBroadcast(
        proposals, drafts, None, valid, sampled,
        runtime=None, session=None, coordinator=None, name="sparse_block",
    )
    assert len(bound) == depth and all(wd is False for _, _, wd in bound)
    state = block.begin(torch.device("cpu"))
    state["support_ids"].copy_(torch.arange(depth * batch * DRAFT_CANDIDATES, dtype=torch.int64).view(depth, batch, DRAFT_CANDIDATES))
    state["support_probabilities"].fill_(1.0 / DRAFT_CANDIDATES)
    state["sampled"].copy_(torch.arange(depth * batch, dtype=torch.int64).view(depth, batch))
    state["valid"].fill_(True)
    active = torch.tensor([True, True, False, True])
    limits = torch.tensor([8, 4, 8, 1], dtype=torch.int32)
    result = block.finish(state, drafts, None, valid, sampled, active, limits)
    assert result is not None
    sup_ids, sup_probs = result
    assert sup_ids.shape == (batch, depth, DRAFT_CANDIDATES) and sup_ids.is_contiguous()
    assert sup_probs.shape == (batch, depth, DRAFT_CANDIDATES) and sup_probs.is_contiguous()
    assert torch.equal(sup_ids, state["support_ids"].permute(1, 0, 2))
    assert torch.equal(drafts, state["sampled"].T)
    assert valid[0].all()
    assert valid[1].tolist() == [True, True, True, False, False, False, False]
    assert not valid[2].any() and not valid[3].any()


def test_parallel_draft_round_sparse_wiring_avoids_dense_draft_probabilities():
    """PreparedParallelDraftRound._round passes sparse support directly without allocating [B,W-1,V]."""
    batch, width, vocab = 2, 4, 128
    state, slots, gens, live, rng = _build_state(batch, vocab)
    inputs = SimpleNamespace(
        row_slot_ids=slots, row_generations=gens, live_rows=live,
        query_lengths=torch.full((batch,), width, dtype=torch.int32),
        request_state_rows=torch.zeros((4, 1), dtype=torch.int64),
        page_tables=torch.zeros((4, 1), dtype=torch.int32),
    )
    pool = SimpleNamespace(last_hidden=torch.zeros((4, 4)))
    owner = SimpleNamespace(
        requests=state, inputs=inputs, pool=pool, rng=rng,
        block_size=4, logit_offset=1,
        weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": 4}, draft=SimpleNamespace(noise_token=0))),
        generation=torch.zeros(4, dtype=torch.int64), offset=torch.zeros(4, dtype=torch.int64),
    )

    op = object.__new__(PreparedParallelDraftRound)
    op.owner, op.batch, op.width, op.target_token_capacity = owner, batch, width, batch * width
    op.vocabulary_parallel = False
    op.generate_proposals = True
    op.sparse_draft_verification = True
    op.probability_shape = (batch, width - 1, vocab)
    op.draft_mass_shape = (batch, width - 1, 1)
    op.target_mass_shape = (batch, width, 1)

    sup_ids = torch.zeros((batch, width - 1, DRAFT_CANDIDATES), dtype=torch.int64)
    sup_probs = torch.ones((batch, width - 1, DRAFT_CANDIDATES), dtype=torch.float32)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    valid = torch.ones((batch, width - 1), dtype=torch.bool)
    proposal = DraftProposalState(
        torch.zeros(batch, dtype=torch.int64), torch.ones(batch, dtype=torch.bool),
        torch.zeros((batch, width), dtype=torch.int64), drafts, valid,
        torch.zeros(batch, dtype=torch.int64), None,
        support_ids=sup_ids, support_probabilities=sup_probs,
    )
    seen = {}

    def fake_propose(advance_rng=True, allowed=None, *, probabilities=None):
        seen["propose_probabilities"] = probabilities
        return proposal

    class FakeTarget:
        layout = {"probabilities": ((batch, width, vocab), torch.float32), "valid": ((batch, width), torch.bool)}

        def run(self, scratch, logits, *, candidates):
            scratch["probabilities"].zero_()
            scratch["probabilities"][:, :, 0] = 1.0
            scratch["valid"].fill_(True)

    verify = PreparedStochasticVerification(
        None, drafts, torch.zeros((batch, width, vocab)), state, slots, gens, live, rng=rng,
        token_limits=inputs.query_lengths[:batch],
        draft_support_ids=sup_ids, draft_support_probs=sup_probs, validate_target_probs=False,
    )
    verify.prepare()
    verify.functional()

    class FakeDecoder:
        def __call__(self, metadata):
            return torch.zeros((batch * width, 4)), torch.zeros((batch * width, vocab)), None, None

        def commit(self, counts, records, metadata):
            pass

    def fake_commit(logits, *, acceptance, inputs):
        seen["acceptance"] = acceptance
        return SimpleNamespace(emitted_count=acceptance.proposed_count)

    op.propose = fake_propose
    op.decoder = FakeDecoder()
    op.context = None
    op.operations = (FakeTarget(), (), verify, fake_commit)

    _, (_, acceptance, _) = op._round()
    assert seen["propose_probabilities"] is None
    assert acceptance.valid.all()
    assert acceptance.proposed_count.tolist() == [width, width]
    assert acceptance.accepted_drafts.tolist() == [width - 1, width - 1]


def test_sparse_verification_zero_residual_fallback_never_emits_minus_one():
    """Zero positive residual (e.g., draft p[7]=1.0, target q[7]=0.99991) falls back to target support, never -1."""
    batch, width, vocab, k = 1, 2, 64, 4
    state, slots, gens, live, rng = _build_state(batch, vocab, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0)
    # Seed 16549 reproduces u >= q/p = 0.99991 on draw 0 so draft token 7 is rejected while q - p <= 0 everywhere.
    state.seed[0] = 16549
    rng.target_offset[0] = 0

    s_ids = torch.full((batch, width - 1, k), -1, dtype=torch.int64)
    s_probs = torch.zeros((batch, width - 1, k), dtype=torch.float32)
    s_ids[0, 0, 0] = 7
    s_probs[0, 0, 0] = 1.0
    draft_ids = torch.tensor([[7]], dtype=torch.int64)

    target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    target_probs[0, 0, 7] = 0.99991  # within 1e-4 mass tolerance, strictly < p[7] = 1.0
    target_probs[0, 1, 7] = 1.0

    verify = PreparedStochasticVerification(
        None, draft_ids, target_probs, state, slots, gens, live, rng=rng,
        draft_support_ids=s_ids, draft_support_probs=s_probs, validate_target_probs=True,
    )
    verify.prepare()
    actual = verify()
    assert bool(actual.valid[0].item())
    assert int(actual.proposed_count[0].item()) >= 1
    assert int(actual.token_ids[0, 0].item()) == 7


@pytest.mark.parametrize("width", [1, 8, 16])
@pytest.mark.parametrize("validate_target", [False, True])
@pytest.mark.parametrize("with_limits", [False, True])
def test_cuda_sparse_verification_and_normalization_trace_without_graph_breaks(
    monkeypatch, width, validate_target, with_limits
):
    """CUDA Triton sparse verification and normalization bind valid kernel signatures and trace with fullgraph=True."""
    import inspect
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.probability_normalization import PreparedProbabilityNormalization

    from hyperflare_recipes.components import probability_normalization as pn
    from hyperflare_recipes.components import speculation as sp

    torch._dynamo.reset()
    batch, vocab = 4, 248320
    support_k = DRAFT_CANDIDATES if width > 1 else 1
    recorded = []
    kernels_by_name = {
        k.fn.__name__: k
        for k in (
            pn._maxima, pn._filter, pn._totals, pn._apply,
            sp._validate_target_probs_kernel, sp._sparse_chain_accept_kernel,
            sp._sparse_residual_blocks_kernel, sp._sparse_residual_sample_kernel,
        )
    }

    @torch.compiler.allow_in_graph
    def record_launch(kernel_name, grid, *args, **kwargs):
        kernel = kernels_by_name[kernel_name]
        sig = inspect.signature(kernel.fn)
        kernel_kwargs = {k: v for k, v in kwargs.items() if k not in ("enable_fp_fusion", "num_warps", "num_stages")}
        bound = sig.bind(*args, **kernel_kwargs)
        bound.apply_defaults()
        recorded.append((kernel_name, grid, bound.arguments))

    class _Launcher:
        def __init__(self, kernel):
            self.kernel_name = kernel.fn.__name__

        def __getitem__(self, grid):
            name = self.kernel_name
            return lambda *args, **kwargs: record_launch(name, grid, *args, **kwargs)

    monkeypatch.setattr(torch.library, "wrap_triton", _Launcher)

    with FakeTensorMode():
        device = torch.device("cuda:0")
        state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
        slots = torch.arange(batch, dtype=torch.int32, device=device)
        gens = torch.ones(batch, dtype=torch.int64, device=device)
        live = torch.tensor([batch], dtype=torch.int32, device=device)
        limits = torch.full((batch,), width, dtype=torch.int32, device=device) if with_limits else None
        rng = SpeculativeRngState.allocate(device, capacity=batch)
        drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)
        target_probs = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
        target_valid = torch.ones((batch, width), dtype=torch.bool, device=device)
        s_ids = torch.zeros((batch, width - 1, support_k), dtype=torch.int64, device=device)
        s_probs = torch.ones((batch, width - 1, support_k), dtype=torch.float32, device=device)
        params = torch.zeros((batch, 6), dtype=torch.float32, device=device)

        norm = PreparedProbabilityNormalization(target_probs, target_valid, unit_normalized_input=True).functional()
        verify = PreparedStochasticVerification(
            None, drafts, target_probs, state, slots, gens, live, rng=rng,
            token_limits=limits, draft_support_ids=s_ids, draft_support_probs=s_probs,
            validate_target_probs=validate_target,
        )
        verify._prepared = True
        verify.functional()

        def step(tp, tv, d_ids, d_val, sup_ids, sup_probs, p):
            norm.run(tp, p, tp, tv)
            scratch = {name: torch.empty(shape, dtype=dtype, device=tp.device)
                       for name, (shape, dtype) in verify.layout.items()}
            acc = verify.run(
                scratch, None, tp, tv, drafts=d_ids, draft_valid=d_val,
                draft_support_ids=sup_ids, draft_support_probs=sup_probs,
            )
            return acc.token_ids, acc.accepted_drafts, acc.valid, acc.survival

        compiled = torch.compile(step, backend="eager", fullgraph=True)
        compiled(target_probs, target_valid, drafts, draft_valid, s_ids, s_probs, params)
        recorded.clear()
        toks, acc, val, surv = compiled(target_probs, target_valid, drafts, draft_valid, s_ids, s_probs, params)
        assert toks.shape == (batch, width) and toks.dtype == torch.int64
        assert acc.shape == (batch,) and acc.dtype == torch.int32
        assert val.shape == (batch,) and val.dtype == torch.bool
        assert surv.shape == (batch, width - 1) and surv.dtype == torch.float32

    names = [name for name, _, _ in recorded]
    expected_names = ["_maxima", "_filter", "_totals", "_apply"]
    if validate_target:
        expected_names.append("_validate_target_probs_kernel")
    expected_names.extend([
        "_sparse_chain_accept_kernel",
        "_sparse_residual_blocks_kernel",
        "_sparse_residual_sample_kernel",
    ])
    assert names == expected_names
    # Verify unit_normalized_input and in_place flags propagated to all 4 normalization kernels.
    for _, _, bound_args in recorded[:4]:
        assert bound_args["IN_PLACE"] is True
        assert bound_args["UNIT_NORMALIZED_INPUT"] is True
