# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured chain acceptance and request-state commit.

Model verification produces one row for the pending input and each draft.
Commit emits a clipped prefix and consumes the equally long prefix of those
inputs. Model checkpoints and MTP history are selected by the caller using the
returned counts; these operations never reconstruct model state.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ignition.components.flashinfer_sampling import filter_probabilities_out, probability_filter_workspace_size, verify_chain

from ignition.components.capacity import BATCH_CAPACITIES
from ignition.components.completion import VECTOR_TOKENS_FIELD, validate_completion_buffers
from ignition.components.logprobs import PreparedLogprobs
from ignition.components.sampling import (
    DUPLICATE_SLOT,
    ERROR,
    FINISHED,
    INVALID_DISTRIBUTION,
    RUNNING,
)

from ignition.components.sampling import DeviceRequestState
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.scratch import bind_scratch

INVALID_SPECULATION = 6
TARGET_RNG_DOMAIN = 0x4D54505F56455249
DRAFT_RNG_DOMAIN = 0x4D54505F44524146
# Vocabulary-wide checks reduce each row in slices first, so compiled forwards spread
# them over many programs instead of one serial program per row.
VOCABULARY_SLICES = 128
_SCORE_BLOCK = 4096
_SPARSE_BLOCK = 4096
_TARGET_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)
_MAX_SPARSE_SUPPORT = 64


@triton.jit
def _target_scores_kernel(
    Logits, Histogram, Candidates, Slots, Params, GrammarMask, GrammarEnabled,
    Scores, BlockMax,
    hist_stride, mask_row_stride, mask_col_stride, candidate_stride,
    CAPACITY: tl.constexpr, WIDTH: tl.constexpr, V: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    prefix = col + PREFIX_OFFSET
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    score = tl.load(Logits + pid0.to(tl.int64) * V + token, mask=inside, other=0.).to(tl.float32)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, mask=inside, other=0)
        for idx in tl.static_range(MAX_PREFIX):
            if idx < prefix:
                cand = tl.load(Candidates + row * candidate_stride + idx)
                count += ((token == cand) & (cand >= 0) & (cand < V)).to(tl.int32)
        adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.))
    if tl.load(GrammarEnabled + safe) != 0:
        if HAS_3D_GRAMMAR:
            word = tl.load(
                GrammarMask + safe * mask_row_stride + prefix.to(tl.int64) * mask_col_stride + token // 32,
                mask=inside, other=0,
            )
        else:
            word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, score, mask=inside)
    has_nan = tl.max((inside & (score != score)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, score, -float("inf")), 0))
    tl.store(BlockMax + pid0 * BLOCKS + block, maximum)


@triton.jit
def _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (row < live_rows) & (live_rows >= 0) & (live_rows <= BATCH) & (slot >= 0) & (slot < CAPACITY)
    return selected & (tl.load(Generation + safe) == tl.load(Generations + row)), slot, safe


@triton.jit
def _target_scores_finish(
    BlockMax, Candidates, Slots, Generations, LiveRows, Generation, Status, TopK,
    Params, GrammarEnabled, GrammarMaskCount, TokenLimits, Maximum, Valid, PackedTopK, PackedTopP,
    candidate_stride, CAPACITY: tl.constexpr, BATCH: tl.constexpr, WIDTH: tl.constexpr,
    V: tl.constexpr, PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, GRAMMAR_ROWS: tl.constexpr, HAS_TOKEN_LIMITS: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK_COUNT: tl.constexpr, RUNNING_STATE: tl.constexpr,
):
    pid0 = tl.program_id(0)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    prefix = col + PREFIX_OFFSET
    block = tl.arange(0, BLOCK_COUNT)
    maxima = tl.load(BlockMax + pid0 * BLOCKS + block, mask=block < BLOCKS, other=-float("inf"))
    has_nan = tl.max(((block < BLOCKS) & (maxima != maxima)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(maxima, 0))
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY, BATCH)
    sharing = 0
    for other in tl.static_range(BATCH):
        other_selected, other_slot, _ = _selected_row(Slots, Generations, Generation, live_rows, other, CAPACITY, BATCH)
        sharing += (other_selected & (other_slot == slot)).to(tl.int32)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    prefix_valid = True
    for idx in tl.static_range(MAX_PREFIX):
        if idx < prefix:
            cand = tl.load(Candidates + row * candidate_stride + idx)
            prefix_valid &= (cand >= 0) & (cand < V)
    finite = (maximum == maximum) & (tl.abs(maximum) < float("inf"))
    valid = live & prefix_valid & finite
    if HAS_TOKEN_LIMITS:
        valid &= col < tl.load(TokenLimits + row)
    gram_en = tl.load(GrammarEnabled + safe) != 0
    if HAS_3D_GRAMMAR:
        cnt = tl.load(GrammarMaskCount + safe)
        valid &= (~gram_en) | ((prefix < cnt) & (cnt <= GRAMMAR_ROWS))
    elif WIDTH > 1:
        valid &= (~gram_en) | (prefix == 0)
    tl.store(Maximum + pid0, maximum)
    tl.store(Valid + pid0, valid)
    top_k = tl.load(TopK + safe)
    tl.store(PackedTopK + pid0, tl.where(top_k > 0, top_k, V))
    tl.store(PackedTopP + pid0, tl.load(Params + safe * 6 + 1))


@triton.jit
def _mask_invalid_scores(Scores, Valid, V: tl.constexpr, BLOCK: tl.constexpr):
    pid0 = tl.program_id(0)
    if tl.load(Valid + pid0) != 0:
        return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    val = tl.where(token == 0, 0., -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, val, mask=inside)


@triton.jit
def _curand_philox_uniform(seed, offset, draw_idx):
    # Exact match to cuRAND Philox4_32_10 (subsequence 0) and curand_uniform.
    total = offset.to(tl.uint64) + draw_idx.to(tl.uint64)
    block = total >> 2
    lane = (total & 3).to(tl.int32)
    r0, r1, r2, r3 = tl.philox(
        seed,
        (block & 0xFFFFFFFF).to(tl.uint32),
        (block >> 32).to(tl.uint32),
        tl.full((), 0, tl.uint32),
        tl.full((), 0, tl.uint32),
    )
    bits = tl.where(lane == 0, r0, tl.where(lane == 1, r1, tl.where(lane == 2, r2, r3)))
    return bits.to(tl.uint32).to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10


@triton.jit
def _validate_target_probs_kernel(
    TargetProbs, TargetValid, TokenLimits, TargetBlockMass,
    WIDTH: tl.constexpr, V: tl.constexpr, BLOCKS: tl.constexpr, BLOCK: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    if HAS_TOKEN_LIMITS:
        if col >= tl.load(TokenLimits + row):
            tl.store(TargetBlockMass + pid0 * BLOCKS + block, 0.0)
            return
    if tl.load(TargetValid + pid0) == 0:
        tl.store(TargetBlockMass + pid0 * BLOCKS + block, float("nan"))
        return
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    val = tl.load(TargetProbs + pid0.to(tl.int64) * V + token, mask=inside, other=0.0)
    bad = tl.sum((inside & ((val != val) | (val < 0.0) | (val == float("inf")))).to(tl.int32), 0) != 0
    total = tl.sum(tl.where(inside, val, 0.0), 0)
    tl.store(TargetBlockMass + pid0 * BLOCKS + block, tl.where(bad, float("nan"), total))


@triton.jit
def _sparse_chain_accept_kernel(
    DraftSupportIds, DraftSupportProbs, DraftIds, TargetProbs, DraftValid, TargetValid,
    TargetBlockMass, Slots, Generations, LiveRows, Generation, Status, Seeds,
    RngGeneration, RngOffset, TokenLimits,
    OutTokens, OutProposed, OutAccepted, OutOffered, OutValid, OutRngInc, OutSurvival,
    SeedBits, Offset, IndependentAccepted, EmittedDrafts, RowPos, RowU,
    PosSupportIds, PosSupportProbs,
    CAPACITY: tl.constexpr, BATCH: tl.constexpr, WIDTH: tl.constexpr, V: tl.constexpr,
    K: tl.constexpr, K_PAD: tl.constexpr, POS_PAD: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr, RESERVATION: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr, VALIDATE_TARGET: tl.constexpr,
):
    row = tl.program_id(0)
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY, BATCH)
    sharing = tl.full((), 0, tl.int32)
    for other in range(BATCH):
        other_selected, other_slot, _ = _selected_row(Slots, Generations, Generation, live_rows, other, CAPACITY, BATCH)
        sharing += (other_selected & (other_slot == slot)).to(tl.int32)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    limit = tl.load(TokenLimits + row) if HAS_TOKEN_LIMITS else tl.full((), WIDTH, tl.int32)
    valid = live
    if HAS_TOKEN_LIMITS:
        valid = valid & (limit >= 1) & (limit <= WIDTH)

    b_idx = tl.arange(0, BLOCK_PAD)
    for col in range(WIDTH):
        t_used = (col < limit) if HAS_TOKEN_LIMITS else tl.full((), True, tl.int1)
        t_ok = tl.load(TargetValid + row * WIDTH + col) != 0
        if VALIDATE_TARGET:
            bmass = tl.load(TargetBlockMass + (row * WIDTH + col) * BLOCKS + b_idx,
                            mask=b_idx < BLOCKS, other=0.0)
            has_nan = tl.sum(((b_idx < BLOCKS) & (bmass != bmass)).to(tl.int32), 0) != 0
            tmass = tl.sum(bmass, 0)
            t_ok = t_ok & (~has_nan) & (tmass == tmass) & (tl.abs(tmass - 1.0) <= 1e-4)
        valid = valid & (t_ok | (~t_used))

    pos_idx = tl.arange(0, POS_PAD)
    p_arr = tl.full((POS_PAD,), 1.0, tl.float32)
    q_arr = tl.full((POS_PAD,), 1.0, tl.float32)
    id_arr = tl.full((POS_PAD,), 0, tl.int64)
    surv_arr = tl.full((POS_PAD,), -1.0, tl.float32)
    surv_prefix = tl.full((), 1.0, tl.float32)
    k_idx = tl.arange(0, K_PAD)

    if WIDTH > 1:
        for col in range(WIDTH - 1):
            d_used = (col < limit - 1) if HAS_TOKEN_LIMITS else tl.full((), True, tl.int1)
            t_used = (col < limit) if HAS_TOKEN_LIMITS else tl.full((), True, tl.int1)
            draft_id = tl.load(DraftIds + row * (WIDTH - 1) + col)
            d_valid = tl.load(DraftValid + row * (WIDTH - 1) + col) != 0
            id_ok = (draft_id >= 0) & (draft_id < V)
            base = (row.to(tl.int64) * (WIDTH - 1) + col) * K
            s_ids = tl.load(DraftSupportIds + base + k_idx, mask=k_idx < K, other=-1)
            s_probs = tl.load(DraftSupportProbs + base + k_idx, mask=k_idx < K, other=0.0)
            bad_id = (k_idx < K) & (s_ids != -1) & ((s_ids < 0) | (s_ids >= V))
            active_slot = (k_idx < K) & (s_ids >= 0) & (s_ids < V)
            later_dup = (s_ids[:, None] == s_ids[None, :]) & active_slot[None, :] & (k_idx[None, :] > k_idx[:, None])
            is_last = active_slot & (tl.sum(later_dup.to(tl.int32), axis=1) == 0)
            bad_prob = is_last & ((s_probs != s_probs) | (s_probs < 0.0) | (s_probs == float("inf")))
            q_mass = tl.sum(tl.where(is_last, s_probs, 0.0), 0)
            d_ok = (
                d_valid
                & id_ok
                & (tl.sum(bad_id.to(tl.int32), 0) == 0)
                & (tl.sum(bad_prob.to(tl.int32), 0) == 0)
                & (q_mass == q_mass)
                & (tl.abs(q_mass - 1.0) <= 1e-4)
            )
            valid = valid & (d_ok | (~d_used))
            p_sparse = tl.sum(tl.where(is_last & (s_ids == draft_id), s_probs, 0.0), 0)
            p_val = tl.where(d_used, p_sparse, 1.0)
            safe_id = tl.where(d_used & id_ok, draft_id, tl.full((), 0, tl.int64))
            q_val = tl.load(TargetProbs + (row.to(tl.int64) * WIDTH + col) * V + safe_id,
                            mask=t_used, other=1.0)
            p_arr = tl.where(pos_idx == col, p_val, p_arr)
            q_arr = tl.where(pos_idx == col, q_val, q_arr)
            id_arr = tl.where(pos_idx == col, safe_id, id_arr)
            ratio = tl.where(p_val > 0.0, tl.minimum(tl.math.div_rn(q_val, p_val), 1.0),
                             (q_val > 0.0).to(tl.float32))
            surv_prefix = tl.where(col == 0, ratio, surv_prefix * ratio)
            surv_arr = tl.where(pos_idx == col, surv_prefix, surv_arr)

    p_arr = tl.where(valid, p_arr, 1.0)
    q_arr = tl.where(valid, q_arr, 1.0)
    seed = tl.load(Seeds + safe) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + safe) == tl.load(Generations + row),
                      tl.load(RngOffset + safe), tl.full((), 0, tl.int64))
    tl.store(SeedBits + row, seed)
    tl.store(Offset + row, offset)

    pos = tl.full((), WIDTH - 1, tl.int32)
    rejected = tl.full((), False, tl.int1)
    draw_idx = tl.full((), 0, tl.int64)
    if WIDTH > 1:
        for i in range(WIDTH - 1):
            p_i = tl.sum(tl.where(pos_idx == i, p_arr, 0.0), 0)
            q_i = tl.sum(tl.where(pos_idx == i, q_arr, 0.0), 0)
            if not rejected:
                u = _curand_philox_uniform(seed, offset, draw_idx)
                draw_idx = draw_idx + 1
                accept_i = ((p_i > 0.0) & (q_i >= p_i)) | (u * p_i < q_i)
                if not accept_i:
                    pos = tl.full((), i, tl.int32)
                    rejected = tl.full((), True, tl.int1)
    independent_accepted = pos
    if WIDTH > 1:
        for i in range(WIDTH - 1):
            if i >= pos:
                p_i = tl.sum(tl.where(pos_idx == i, p_arr, 0.0), 0)
                q_i = tl.sum(tl.where(pos_idx == i, q_arr, 0.0), 0)
                u = _curand_philox_uniform(seed, offset, draw_idx)
                draw_idx = draw_idx + 1
                if (i != pos) & (((p_i > 0.0) & (q_i >= p_i)) | (u * p_i < q_i)):
                    independent_accepted = independent_accepted + 1
    u_res = _curand_philox_uniform(seed, offset, draw_idx)

    if HAS_TOKEN_LIMITS:
        offered = tl.minimum(tl.maximum(limit - 1, 0), WIDTH - 1)
        accepted = tl.minimum(pos, offered)
    else:
        offered = tl.full((), WIDTH - 1, tl.int32)
        accepted = pos

    tl.store(IndependentAccepted + row, independent_accepted)
    tl.store(EmittedDrafts + row, pos)
    tl.store(RowPos + row, pos)
    tl.store(RowU + row, u_res)
    tl.store(OutValid + row, valid)
    tl.store(OutOffered + row, offered)
    tl.store(OutAccepted + row, tl.where(valid, accepted, 0))
    tl.store(OutProposed + row, tl.where(valid, accepted + 1, 0))
    tl.store(OutRngInc + row, tl.where(valid, tl.full((), RESERVATION, tl.int64), tl.full((), 0, tl.int64)))
    tok_out = tl.where(valid & (pos_idx < pos), id_arr, tl.full((POS_PAD,), -1, tl.int64))
    tl.store(OutTokens + row * WIDTH + pos_idx, tok_out, mask=pos_idx < WIDTH)
    if WIDTH > 1:
        surv_out = tl.where(valid, surv_arr, -1.0)
        tl.store(OutSurvival + row * (WIDTH - 1) + pos_idx, surv_out, mask=pos_idx < WIDTH - 1)
        use_real_draft = valid & (pos < limit - 1) & (pos < WIDTH - 1)
        use_dummy_draft = valid & (pos == limit - 1) & (pos < WIDTH - 1)
        safe_pos = tl.where(use_real_draft, pos, 0)
        pos_base = (row.to(tl.int64) * (WIDTH - 1) + safe_pos.to(tl.int64)) * K
        ps_ids = tl.load(DraftSupportIds + pos_base + k_idx, mask=use_real_draft & (k_idx < K), other=-1)
        ps_probs = tl.load(DraftSupportProbs + pos_base + k_idx, mask=use_real_draft & (k_idx < K), other=0.0)
        p_active = use_real_draft & (k_idx < K) & (ps_ids >= 0) & (ps_ids < V)
        p_later = (ps_ids[:, None] == ps_ids[None, :]) & p_active[None, :] & (k_idx[None, :] > k_idx[:, None])
        p_last = p_active & (tl.sum(p_later.to(tl.int32), axis=1) == 0)
        out_ids = tl.where(
            p_last,
            ps_ids,
            tl.where(use_dummy_draft & (k_idx == 0),
                     tl.full((K_PAD,), 0, tl.int64),
                     tl.full((K_PAD,), -1, tl.int64)),
        )
        out_probs = tl.where(p_last, ps_probs, tl.where(use_dummy_draft & (k_idx == 0), 1.0, 0.0))
        tl.store(PosSupportIds + row.to(tl.int64) * K + k_idx, out_ids, mask=k_idx < K)
        tl.store(PosSupportProbs + row.to(tl.int64) * K + k_idx, out_probs, mask=k_idx < K)


@triton.jit
def _sparse_residual_blocks_kernel(
    TargetProbs, PosSupportIds, PosSupportProbs, RowValid, RowPos, TokenLimits,
    BlockSum, BlockLastValid,
    WIDTH: tl.constexpr, V: tl.constexpr, K: tl.constexpr, K_PAD: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK: tl.constexpr, HAS_TOKEN_LIMITS: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    out_idx = row * BLOCKS + block
    if tl.load(RowValid + row) == 0:
        tl.store(BlockSum + out_idx, 0.0)
        tl.store(BlockLastValid + out_idx, -1)
        return
    pos = tl.load(RowPos + row)
    if HAS_TOKEN_LIMITS:
        if pos >= tl.load(TokenLimits + row):
            tl.store(BlockSum + out_idx, 0.0)
            tl.store(BlockLastValid + out_idx, -1)
            return
    t0 = block * BLOCK
    token = t0 + tl.arange(0, BLOCK)
    inside = token < V
    q_val = tl.load(TargetProbs + (row.to(tl.int64) * WIDTH + pos.to(tl.int64)) * V + token,
                    mask=inside, other=0.0)
    r_val = tl.where(inside & (q_val > 0.0), q_val, 0.0)
    if WIDTH > 1:
        k_idx = tl.arange(0, K_PAD)
        s_ids = tl.load(PosSupportIds + row.to(tl.int64) * K + k_idx, mask=k_idx < K, other=-1)
        s_probs = tl.load(PosSupportProbs + row.to(tl.int64) * K + k_idx, mask=k_idx < K, other=0.0)
        in_tile = (k_idx < K) & (s_ids >= t0) & (s_ids < t0 + BLOCK) & (s_probs > 0.0)
        if tl.sum(in_tile.to(tl.int32), 0) > 0:
            for k in range(K):
                sid = tl.load(PosSupportIds + row.to(tl.int64) * K + k)
                if (sid >= t0) & (sid < t0 + BLOCK):
                    sprob = tl.load(PosSupportProbs + row.to(tl.int64) * K + k)
                    r_val = tl.where(token == sid, tl.maximum(q_val - sprob, 0.0), r_val)
    tl.store(BlockSum + out_idx, tl.sum(r_val, 0))
    last_r = tl.max(tl.where(inside & (r_val > 0.0), token, -1), 0)
    last_q = tl.max(tl.where(inside & (q_val > 0.0), token, -1), 0)
    # Encode fallback target-support token as -(last_q + 2) when residual mass rounds to 0.
    encoded_last = tl.where(last_r >= 0, last_r, tl.where(last_q >= 0, -(last_q + 2), -1))
    tl.store(BlockLastValid + out_idx, encoded_last)


@triton.jit
def _sparse_residual_sample_kernel(
    TargetProbs, PosSupportIds, PosSupportProbs, RowValid, RowPos, RowU, TokenLimits,
    BlockSum, BlockLastValid, OutTokens,
    WIDTH: tl.constexpr, V: tl.constexpr, K: tl.constexpr, K_PAD: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK_PAD: tl.constexpr, BLOCK: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(RowValid + row) == 0:
        return
    pos = tl.load(RowPos + row)
    if HAS_TOKEN_LIMITS:
        if pos >= tl.load(TokenLimits + row):
            tl.store(OutTokens + row * WIDTH + pos, tl.full((), 0, tl.int64))
            return
    b_idx = tl.arange(0, BLOCK_PAD)
    block_sums = tl.load(BlockSum + row * BLOCKS + b_idx, mask=b_idx < BLOCKS, other=0.0)
    block_last = tl.load(BlockLastValid + row * BLOCKS + b_idx, mask=b_idx < BLOCKS, other=-1)
    total_sum = tl.sum(block_sums, 0)
    u_target = tl.load(RowU + row) * total_sum
    block_cdf = tl.cumsum(block_sums, 0)
    hits = (b_idx < BLOCKS) & (block_cdf > u_target) & (block_last >= 0)
    any_hit = tl.sum(hits.to(tl.int32), 0) > 0
    global_last = tl.max(block_last, 0)
    if not any_hit:
        target_fallback = tl.max(tl.where(block_last <= -2, -(block_last + 2), -1), 0)
        chosen = tl.where(global_last >= 0, global_last, tl.maximum(target_fallback, 0))
        tl.store(OutTokens + row * WIDTH + pos, chosen.to(tl.int64))
        return
    win_block = tl.min(tl.where(hits, b_idx, BLOCKS), 0)
    prefix_before = tl.sum(tl.where(b_idx == win_block - 1, block_cdf, 0.0), 0)
    win_last = tl.sum(tl.where(b_idx == win_block, block_last, 0), 0)
    t0 = win_block * BLOCK
    token = t0 + tl.arange(0, BLOCK)
    inside = token < V
    q_val = tl.load(TargetProbs + (row.to(tl.int64) * WIDTH + pos.to(tl.int64)) * V + token,
                    mask=inside, other=0.0)
    r_val = tl.where(inside & (q_val > 0.0), q_val, 0.0)
    if WIDTH > 1:
        k_idx = tl.arange(0, K_PAD)
        s_ids = tl.load(PosSupportIds + row.to(tl.int64) * K + k_idx, mask=k_idx < K, other=-1)
        s_probs = tl.load(PosSupportProbs + row.to(tl.int64) * K + k_idx, mask=k_idx < K, other=0.0)
        in_tile = (k_idx < K) & (s_ids >= t0) & (s_ids < t0 + BLOCK) & (s_probs > 0.0)
        if tl.sum(in_tile.to(tl.int32), 0) > 0:
            for k in range(K):
                sid = tl.load(PosSupportIds + row.to(tl.int64) * K + k)
                if (sid >= t0) & (sid < t0 + BLOCK):
                    sprob = tl.load(PosSupportProbs + row.to(tl.int64) * K + k)
                    r_val = tl.where(token == sid, tl.maximum(q_val - sprob, 0.0), r_val)
    local_cdf = tl.cumsum(r_val, 0)
    tok_hits = inside & (r_val > 0.0) & (prefix_before + local_cdf > u_target)
    sampled = tl.min(tl.where(tok_hits, token, V), 0)
    sampled = tl.where(sampled < V, sampled, win_last)
    tl.store(OutTokens + row * WIDTH + pos, sampled.to(tl.int64))


def _philox4x32_10_uniform_cpu(seed: int, offset: int, draw_idx: int) -> float:
    """Exact CPU match to cuRAND Philox4_32_10 (subsequence 0) and curand_uniform."""
    mask32 = 0xFFFFFFFF
    seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF
    k0 = seed_u64 & mask32
    k1 = (seed_u64 >> 32) & mask32
    total = (int(offset) & 0xFFFFFFFFFFFFFFFF) + int(draw_idx)
    block = total >> 2
    lane = total & 3
    c0 = block & mask32
    c1 = (block >> 32) & mask32
    c2 = 0
    c3 = 0
    for _ in range(10):
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        lo0, hi0 = p0 & mask32, (p0 >> 32) & mask32
        lo1, hi1 = p1 & mask32, (p1 >> 32) & mask32
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + 0x9E3779B9) & mask32
        k1 = (k1 + 0xBB67AE85) & mask32
    bits = (c0, c1, c2, c3)[lane]
    f_bits = torch.tensor(float(bits), dtype=torch.float32)
    return float((f_bits * 2.3283064365386963e-10 + 1.1641532182693481e-10).item())


def _sliced(values: torch.Tensor) -> torch.Tensor:
    slices = VOCABULARY_SLICES if values.shape[-1] % VOCABULARY_SLICES == 0 else 1
    return values.unflatten(-1, (slices, values.shape[-1] // slices))


def _tensor(value, shape, dtype, device, name):
    if value.shape != torch.Size(shape) or value.dtype != dtype or value.device != device or not value.is_contiguous():
        raise ValueError(f"{name} requires contiguous {dtype} {tuple(shape)} on {device}")


def _geometry(batch, width):
    if type(batch) is not int or batch not in BATCH_CAPACITIES or type(width) is not int or not 1 <= width < 1 << 31:
        raise ValueError("speculation requires power-of-two batch capacity through 64 and positive Int32 verification width")


def _metadata(state, slots, generations, live_rows, batch, device):
    if state.generation.device != device:
        raise ValueError("request state and speculative operands must share a device")
    _tensor(slots, (batch,), torch.int32, device, "slots")
    _tensor(generations, (batch,), torch.int64, device, "generations")
    _tensor(live_rows, (1,), torch.int32, device, "live_rows")


def _live(state, slots, generations, live_rows, rows):
    safe = slots.long().clamp(0, state.capacity - 1)
    selected = (rows < live_rows[0]) & (live_rows[0] >= 0) & (live_rows[0] <= slots.numel())
    selected &= (slots >= 0) & (slots < state.capacity) & (state.generation[safe] == generations)
    duplicates = ((slots[:, None] == slots[None, :]) & selected[None, :]).sum(-1) > 1
    return safe, selected & ~duplicates & (state.status[safe] == RUNNING)


def _idle_completion_record(fields, *, device, draft_context_lag):
    record = torch.zeros(fields, dtype=torch.int64, device=device)
    record[4:5].fill_(-1)
    record[12:13].fill_(-1)
    record[VECTOR_TOKENS_FIELD:].fill_(-1)
    if draft_context_lag is None:
        record[13:14].fill_(-1)
    return record


@dataclass
class SpeculativeAcceptance:
    token_ids: torch.Tensor
    proposed_count: torch.Tensor
    accepted_drafts: torch.Tensor
    offered_drafts: torch.Tensor
    valid: torch.Tensor
    rng_increment: torch.Tensor
    survival: torch.Tensor

    @classmethod
    def storage_layout(cls, batch, width):
        _geometry(batch, width)
        return dict(token_ids=((batch, width), torch.int64),
                    proposed_count=((batch,), torch.int32), accepted_drafts=((batch,), torch.int32),
                    offered_drafts=((batch,), torch.int32), valid=((batch,), torch.bool),
                    rng_increment=((batch,), torch.int64), survival=((batch, width - 1), torch.float32))

    @classmethod
    def broadcast_layout(cls, batch, width):
        return cls.storage_layout(batch, width)

    @classmethod
    def allocate(cls, batch, width, device):
        return cls(**{name: torch.full(shape, -1 if name in ("token_ids", "survival") else 0, dtype=dtype, device=device)
                      for name, (shape, dtype) in cls.storage_layout(batch, width).items()})

    def validate(self, batch, width, device):
        for name, (shape, dtype) in self.storage_layout(batch, width).items():
            _tensor(getattr(self, name), shape, dtype, device, name)


@dataclass
class SpeculativeRngState:
    """Physical-slot target-verification stream, independent of proposal draws."""

    generation: torch.Tensor
    target_offset: torch.Tensor

    @classmethod
    def allocate(cls, device, *, capacity=4):
        return cls(torch.zeros(capacity, dtype=torch.int64, device=device),
                   torch.zeros(capacity, dtype=torch.int64, device=device))


class PreparedSpeculativeDistributions:
    """Conditional request filtering using the ordinary FlashInfer policy.

    Row j includes candidate IDs before j+prefix_offset in its penalty counts.
    The committed histogram already contains the incoming pending token.
    Optional physical-slot grammar masks describe each conditional prefix.
    """

    @staticmethod
    def scratch_layout(batch, width, vocab):
        return dict(scores=((batch, width, vocab), torch.float32),
            probabilities=((batch, width, vocab), torch.float32),
            maximum=((batch, width), torch.float32), valid=((batch, width), torch.bool),
            packed_top_k=((batch * width,), torch.int32), packed_top_p=((batch * width,), torch.float32),
            top_p_workspace=((probability_filter_workspace_size(batch * width, vocab),), torch.uint8))

    def __init__(self, logits, requests, slots, generations, live_rows, candidate_prefix_ids,
                 *, prefix_offset=0, grammar_masks=None, grammar_mask_count=None, token_limits=None,
                 workspace=None, skip_zero_min_p_renorm=False):
        batch, width, vocab = logits.shape
        _geometry(batch, width)
        device = logits.device
        if logits.dtype not in (torch.float32, torch.bfloat16) or not logits.is_contiguous() or vocab != requests.vocab_size:
            raise ValueError("conditional logits require contiguous FP32/BF16 [B,W,vocabulary]")
        _metadata(requests, slots, generations, live_rows, batch, device)
        if candidate_prefix_ids.ndim != 2 or candidate_prefix_ids.shape[0] != batch:
            raise ValueError("candidate_prefix_ids requires [B,K]")
        _tensor(candidate_prefix_ids, candidate_prefix_ids.shape, torch.int64, device, "candidate_prefix_ids")
        if type(prefix_offset) is not int or prefix_offset < 0 or width - 1 + prefix_offset > candidate_prefix_ids.shape[1]:
            raise ValueError("prefix_offset must keep every conditional prefix within candidate IDs")
        self.logits, self.state, self.slots, self.generations, self.live_rows = logits, requests, slots, generations, live_rows
        self.candidates, self.prefix_offset = candidate_prefix_ids, prefix_offset
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        if (grammar_masks is None) != (grammar_mask_count is None):
            raise ValueError("conditional grammar masks and counts must be provided together")
        if grammar_masks is not None:
            if grammar_masks.ndim != 3 or not 1 <= grammar_masks.shape[1] < 1 << 31:
                raise ValueError("conditional grammar requires a positive Int32 mask-row capacity")
            _tensor(grammar_masks, (requests.capacity, grammar_masks.shape[1], (vocab + 31) // 32), torch.int32, device, "grammar_masks")
            _tensor(grammar_mask_count, (requests.capacity,), torch.int32, device, "grammar_mask_count")
            if width + prefix_offset > grammar_masks.shape[1]:
                raise ValueError("conditional grammar prefix exceeds prepared mask rows")
        self.grammar_masks, self.grammar_mask_count = grammar_masks, grammar_mask_count
        self.rows = torch.arange(batch, device=device)
        self.columns = torch.arange(width, device=device)
        self.vocab_ids = requests.vocab_ids
        for tensor in (self.rows, self.columns, self.vocab_ids):
            record_numeric_tensor(tensor)
        self.layout = self.scratch_layout(batch, width, vocab)
        for name, tensor in bind_scratch(self.layout,
                                        device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        from hyperflare_recipes.components.probability_normalization import PreparedProbabilityNormalization
        self.normalization = PreparedProbabilityNormalization(
            self.probabilities, self.valid, unit_normalized_input=skip_zero_min_p_renorm)
        self._prepared = False

    def prepare_scores(self):
        return self._prepare_scores({name: getattr(self, name) for name in self.layout}, self.logits)

    def _prepare_scores(self, scratch, logits, *, candidates=None, slots=None, generations=None, live_rows=None, token_limits=None):
        state = self.state
        candidates = self.candidates if candidates is None else candidates
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("distribution token limits must match the prepared contract")
        if logits.device.type == "cuda":
            batch, width, vocab = logits.shape
            blocks = triton.cdiv(vocab, _SCORE_BLOCK)
            block_count = max(16, triton.next_power_of_2(blocks))
            max_prefix = width - 1 + self.prefix_offset
            has_3d = self.grammar_masks is not None
            gmask = self.grammar_masks if has_3d else state.grammar_mask
            gcount = self.grammar_mask_count if has_3d else slots
            g_row_stride = gmask.stride(0)
            g_col_stride = gmask.stride(1) if has_3d else 0
            g_rows = gmask.shape[1] if has_3d else 0
            block_max = torch.empty((batch * width, blocks), dtype=torch.float32, device=logits.device)
            torch.library.wrap_triton(_target_scores_kernel)[(batch * width, blocks)](
                logits, state.histogram, candidates, slots, state.parameters,
                gmask, state.grammar_enabled, scratch["scores"], block_max,
                state.histogram.stride(0), g_row_stride, g_col_stride, candidates.stride(0),
                CAPACITY=state.capacity, WIDTH=width, V=vocab,
                PREFIX_OFFSET=self.prefix_offset, MAX_PREFIX=max_prefix,
                HAS_3D_GRAMMAR=has_3d, BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
                enable_fp_fusion=False,
            )
            torch.library.wrap_triton(_target_scores_finish)[(batch * width,)](
                block_max, candidates, slots, generations, live_rows,
                state.generation, state.status, state.top_k, state.parameters,
                state.grammar_enabled, gcount,
                slots if token_limits is None else token_limits,
                scratch["maximum"], scratch["valid"],
                scratch["packed_top_k"], scratch["packed_top_p"],
                candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
                WIDTH=width, V=vocab, PREFIX_OFFSET=self.prefix_offset,
                MAX_PREFIX=max_prefix, HAS_3D_GRAMMAR=has_3d, GRAMMAR_ROWS=g_rows,
                HAS_TOKEN_LIMITS=token_limits is not None,
                BLOCKS=blocks, BLOCK_COUNT=block_count, RUNNING_STATE=RUNNING,
            )
            safe = slots.long().clamp(0, state.capacity - 1)
            return safe, state.parameters[safe]
        rows = self.rows if self.rows is not None else torch.arange(logits.shape[0], device=logits.device)
        columns = self.columns if self.columns is not None else torch.arange(logits.shape[1], device=logits.device)
        safe, live = _live(state, slots, generations, live_rows, rows)
        counts = state.histogram[safe, None, :]
        prefix = columns + self.prefix_offset
        prefix_valid = torch.ones_like(scratch["valid"])
        for index in range(columns.numel() - 1 + self.prefix_offset):
            ids = candidates[:, index]
            used = index < prefix
            valid = (ids >= 0) & (ids < state.vocab_size)
            prefix_valid &= valid[:, None] | ~used[None, :]
            matches = self.vocab_ids[None, None, :] == ids[:, None, None]
            additions = matches & valid[:, None, None] & used[None, :, None]
            counts = counts + additions.to(torch.int32)
        params = state.parameters[safe]
        scores = logits.float()
        penalty = params[:, None, 3:4]
        adjusted = torch.where(scores > 0, scores / penalty, scores * penalty)
        scores = torch.where(counts > 0, adjusted, scores)
        scores = scores - (counts > 0) * params[:, None, 4:5] - counts * params[:, None, 5:6]
        temperature = params[:, None, :1]
        scores = scores / torch.where(temperature > 0, temperature, 1)
        if self.grammar_masks is None:
            words = state.grammar_mask[safe][:, None, self.vocab_ids // 32]
        else:
            words = self.grammar_masks[safe][:, prefix][:, :, self.vocab_ids // 32]
        allowed = ((words >> (self.vocab_ids % 32)) & 1).bool() | ~state.grammar_enabled[safe, None, None].bool()
        scratch["scores"].copy_(torch.where(allowed, scores, -torch.inf))
        scratch["maximum"].copy_(_sliced(scratch["scores"]).amax(-1).amax(-1))
        scratch["valid"].copy_(live[:, None] & prefix_valid & torch.isfinite(scratch["maximum"]))
        if token_limits is not None:
            scratch["valid"].logical_and_(columns[None, :] < token_limits[:, None])
        if self.grammar_masks is not None:
            count = self.grammar_mask_count[safe, None]
            scratch["valid"].logical_and_(~state.grammar_enabled[safe, None].bool()
                                    | ((prefix[None, :] < count) & (count <= self.grammar_masks.shape[1])))
        elif columns.numel() > 1:
            scratch["valid"].logical_and_(~state.grammar_enabled[safe, None].bool() | (prefix[None, :] == 0))
        scratch["packed_top_k"].copy_(torch.where(state.top_k[safe] > 0, state.top_k[safe], state.vocab_size)[:, None].expand_as(scratch["valid"]).reshape(-1))
        scratch["packed_top_p"].copy_(params[:, 1:2].expand_as(scratch["valid"]).reshape(-1))
        return safe, params

    def prepare(self):
        if self.logits.device.type != "cuda":
            raise ValueError("FlashInfer probability filtering requires CUDA")
        from flashinfer import sampling
        self._flashinfer = sampling
        self.library_scratch = (
            torch.zeros(1024 * 1024, dtype=torch.uint8, device=self.logits.device),
            torch.empty(1024 * 1024, dtype=torch.uint8, device=self.logits.device),
        )
        self._prepared = True
        self()

    def __call__(self):
        scratch = {name: getattr(self, name) for name in self.layout}
        return self.run(scratch, self.logits)

    def release_scratch(self):
        for name in self.layout:
            setattr(self, name, None)
        self.normalization.output = None
        self.normalization.valid = None
        self.library_scratch = None
        self.logits = None

    def functional(self, *, session=None, dynamic_inputs=False):
        self.release_scratch()
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = self.token_limits = None
        self.normalization.functional()
        self.candidates = self.rows = self.columns = None
        return self

    def run(self, scratch, logits, *, candidates=None, slots=None, generations=None, live_rows=None, token_limits=None):
        if not self._prepared:
            raise RuntimeError("probability filtering requires prepare() before capture")
        _, params = self._prepare_scores(scratch, logits, candidates=candidates, slots=slots, generations=generations, live_rows=live_rows, token_limits=token_limits)
        scores, valid = scratch["scores"], scratch["valid"]
        probabilities = scratch["probabilities"]
        if logits.device.type == "cuda":
            batch, width, vocab = logits.shape
            torch.library.wrap_triton(_mask_invalid_scores)[(batch * width, triton.cdiv(vocab, _SCORE_BLOCK))](
                scores, valid, V=vocab, BLOCK=_SCORE_BLOCK,
            )
        else:
            dummy = torch.where(self.vocab_ids == 0, 0., -torch.inf)
            scores.copy_(torch.where(valid[:, :, None], scores, dummy))
        flat = scores.view(-1, self.state.vocab_size)
        library_scratch = self.library_scratch
        if library_scratch is None:
            library_scratch = (torch.zeros(1024 * 1024, dtype=torch.uint8, device=logits.device),
                               torch.empty(1024 * 1024, dtype=torch.uint8, device=logits.device))
        filter_probabilities_out(flat, scratch["packed_top_k"], scratch["packed_top_p"],
            *library_scratch, probabilities.view_as(flat), scratch["top_p_workspace"])
        return self.normalization.run(probabilities, params, probabilities, valid)


class PreparedStochasticVerification:
    """Fixed-width one-row FlashInfer calls with device-owned RNG offsets.

    K+2 bounds scalar Philox draws, including the independent-acceptance metric.
    Reservations are rounded to four draws. The bound interface retains its
    acceptance buffers; functional execution returns invocation-local results.
    """

    @staticmethod
    def scratch_layout(batch, width, vocab):
        return dict(safe_draft_probs=((batch, width - 1, vocab), torch.float32),
            safe_target_probs=((batch, width, vocab), torch.float32),
            safe_ids=((batch, width - 1), torch.int32), seed_bits=((batch,), torch.int64),
            offset=((batch,), torch.int64), independent_accepted=((batch,), torch.int32),
            emitted_drafts=((batch,), torch.int32))

    @staticmethod
    def sparse_scratch_layout(batch, width, vocab, support_size, *, validate_target_probs=True):
        blocks = triton.cdiv(vocab, _SPARSE_BLOCK)
        layout = dict(
            seed_bits=((batch,), torch.int64),
            offset=((batch,), torch.int64),
            independent_accepted=((batch,), torch.int32),
            emitted_drafts=((batch,), torch.int32),
            row_pos=((batch,), torch.int32),
            row_u=((batch,), torch.float32),
            pos_support_ids=((batch, support_size), torch.int64),
            pos_support_probs=((batch, support_size), torch.float32),
            block_sum=((batch, blocks), torch.float32),
            block_last_valid=((batch, blocks), torch.int32),
        )
        if validate_target_probs:
            layout["target_block_mass"] = ((batch * width, blocks), torch.float32)
        return layout

    def __init__(self, draft_probs, draft_token_ids, target_probs, requests, slots, generations,
                 live_rows, *, rng, draft_valid=None, target_valid=None, output=None, token_limits=None,
                 workspace=None, dummy=None, draft_support_ids=None, draft_support_probs=None,
                 validate_target_probs=True):
        batch, width, vocab = target_probs.shape
        _geometry(batch, width)
        device = target_probs.device
        sparse = draft_support_ids is not None or draft_support_probs is not None
        if sparse:
            if draft_probs is not None or draft_support_ids is None or draft_support_probs is None:
                raise ValueError("sparse verification requires draft_support_ids and draft_support_probs without dense draft_probs")
            if (draft_support_ids.ndim != 3 or not 1 <= draft_support_ids.shape[2] <= _MAX_SPARSE_SUPPORT):
                raise ValueError("sparse draft support requires [B,W-1,K] with 1 <= K <= 64")
            support_size = draft_support_ids.shape[2]
            for value, shape, dtype, name in (
                    (draft_support_ids, (batch, width - 1, support_size), torch.int64, "draft_support_ids"),
                    (draft_support_probs, (batch, width - 1, support_size), torch.float32, "draft_support_probs"),
                    (draft_token_ids, (batch, width - 1), torch.int64, "draft_token_ids"),
                    (target_probs, (batch, width, vocab), torch.float32, "target_probs")):
                _tensor(value, shape, dtype, device, name)
        else:
            if draft_probs is None:
                raise ValueError("dense verification requires draft_probs")
            support_size = 0
            for value, shape, dtype, name in ((draft_probs, (batch, width - 1, vocab), torch.float32, "draft_probs"),
                    (draft_token_ids, (batch, width - 1), torch.int64, "draft_token_ids"),
                    (target_probs, (batch, width, vocab), torch.float32, "target_probs")):
                _tensor(value, shape, dtype, device, name)
        _metadata(requests, slots, generations, live_rows, batch, device)
        if vocab != requests.vocab_size:
            raise ValueError("verification vocabulary must match request state")
        for name in ("generation", "target_offset"):
            _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.sparse = sparse
        self.support_size = support_size
        self.validate_target_probs = bool(validate_target_probs)
        self.draft_probs, self.drafts, self.target_probs = draft_probs, draft_token_ids, target_probs
        self.draft_support_ids, self.draft_support_probs = draft_support_ids, draft_support_probs
        self.state, self.slots, self.generations, self.live_rows, self.rng = requests, slots, generations, live_rows, rng
        self.draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device) if draft_valid is None else draft_valid
        self.target_valid = torch.ones((batch, width), dtype=torch.bool, device=device) if target_valid is None else target_valid
        _tensor(self.draft_valid, (batch, width - 1), torch.bool, device, "draft_valid")
        _tensor(self.target_valid, (batch, width), torch.bool, device, "target_valid")
        self.output = SpeculativeAcceptance.allocate(batch, width, device) if output is None else output
        self.output.validate(batch, width, device)
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        if sparse:
            self.dummy = None
            self.layout = self.sparse_scratch_layout(
                batch, width, vocab, support_size, validate_target_probs=self.validate_target_probs)
        else:
            self.dummy = (torch.arange(vocab, device=device) == 0).float() if dummy is None else dummy
            _tensor(self.dummy, (vocab,), torch.float32, device, "dummy probability distribution")
            self.layout = self.scratch_layout(batch, width, vocab)
        for name, tensor in bind_scratch(self.layout,
                                        device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        self.draw_reservation = 4 * ((width + 1 + 3) // 4)
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        self._prepared = False
        self.broadcast = None
        if sparse:
            self.probability_masks = ()
        else:
            from .probability_mask import PreparedProbabilityMask

            outputs = (self.safe_draft_probs, self.safe_target_probs)
            self.probability_masks = (
                PreparedProbabilityMask(self.draft_probs, self.safe_draft_probs, self.output.valid,
                    token_limits, self.dummy, limit_offset=1, outputs=outputs),
                PreparedProbabilityMask(self.target_probs, self.safe_target_probs, self.output.valid,
                    token_limits, self.dummy, limit_offset=0, outputs=outputs),
            )

    def prepare_broadcast(self, **kwargs):
        from ignition.components.collectives import PreparedBroadcast

        self.broadcast = PreparedBroadcast(tuple(vars(self.output).values()), **kwargs)

    def prepare(self):
        if self.sparse:
            self._prepared = True
            if self.target_probs.device.type == "cuda":
                self()
            return
        if self.target_probs.device.type != "cuda":
            raise ValueError("FlashInfer chain verification requires CUDA")
        from flashinfer import sampling
        self._flashinfer = sampling
        for mask in self.probability_masks:
            mask.prepare()
        self._prepared = True
        self()

    def __call__(self):
        scratch = {name: getattr(self, name) for name in self.layout}
        return self.run(scratch, self.draft_probs, self.target_probs, self.target_valid)

    def release_scratch(self):
        for name in self.layout:
            setattr(self, name, None)
        self.draft_probs = None
        self.draft_support_ids = None
        self.draft_support_probs = None
        self.target_probs = None
        self.target_valid = None
        for mask in self.probability_masks:
            mask.source = None
            mask.destination = None
            mask.snapshot = None
            if mask.kernel is not None:
                mask.kernel.args = ()

    def functional(self, *, session=None, dynamic_inputs=False):
        self.release_scratch()
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = self.token_limits = None
        self.output = self.drafts = self.draft_valid = None
        self.rows = self.columns = self.dummy = None
        for mask in self.probability_masks:
            mask.valid = mask.dummy = None
            if dynamic_inputs:
                mask.limits = None
        self._functional = True
        if self.broadcast is not None:
            self.broadcast.functional(session=session)
        return self

    def _run_sparse_cuda(self, scratch, out, draft_support_ids, draft_support_probs, drafts, draft_valid,
                         target_probs, target_valid, slots, generations, live_rows, token_limits):
        batch, width, vocab = target_probs.shape
        blocks = triton.cdiv(vocab, _SPARSE_BLOCK)
        block_pad = max(2, triton.next_power_of_2(blocks))
        k = self.support_size
        k_pad = max(2, triton.next_power_of_2(k))
        pos_pad = max(2, triton.next_power_of_2(width))
        has_limits = token_limits is not None
        limits_arg = slots if token_limits is None else token_limits
        mass_arg = scratch["target_block_mass"] if self.validate_target_probs else scratch["block_sum"]
        if self.validate_target_probs:
            torch.library.wrap_triton(_validate_target_probs_kernel)[(batch * width, blocks)](
                target_probs, target_valid, limits_arg, mass_arg,
                WIDTH=width, V=vocab, BLOCKS=blocks, BLOCK=_SPARSE_BLOCK,
                HAS_TOKEN_LIMITS=has_limits,
            )
        torch.library.wrap_triton(_sparse_chain_accept_kernel)[(batch,)](
            draft_support_ids, draft_support_probs, drafts, target_probs, draft_valid, target_valid,
            mass_arg, slots, generations, live_rows, self.state.generation, self.state.status,
            self.state.seed.view(torch.int64), self.rng.generation, self.rng.target_offset, limits_arg,
            out.token_ids, out.proposed_count, out.accepted_drafts, out.offered_drafts,
            out.valid, out.rng_increment, out.survival,
            scratch["seed_bits"], scratch["offset"], scratch["independent_accepted"],
            scratch["emitted_drafts"], scratch["row_pos"], scratch["row_u"],
            scratch["pos_support_ids"], scratch["pos_support_probs"],
            CAPACITY=self.state.capacity, BATCH=batch, WIDTH=width, V=vocab,
            K=k, K_PAD=k_pad, POS_PAD=pos_pad, BLOCKS=blocks, BLOCK_PAD=block_pad,
            RUNNING_STATE=RUNNING, RESERVATION=self.draw_reservation,
            HAS_TOKEN_LIMITS=has_limits, VALIDATE_TARGET=self.validate_target_probs,
            enable_fp_fusion=False,
        )
        torch.library.wrap_triton(_sparse_residual_blocks_kernel)[(batch, blocks)](
            target_probs, scratch["pos_support_ids"], scratch["pos_support_probs"],
            out.valid, scratch["row_pos"], limits_arg,
            scratch["block_sum"], scratch["block_last_valid"],
            WIDTH=width, V=vocab, K=k, K_PAD=k_pad, BLOCKS=blocks, BLOCK=_SPARSE_BLOCK,
            HAS_TOKEN_LIMITS=has_limits, enable_fp_fusion=False,
        )
        torch.library.wrap_triton(_sparse_residual_sample_kernel)[(batch,)](
            target_probs, scratch["pos_support_ids"], scratch["pos_support_probs"],
            out.valid, scratch["row_pos"], scratch["row_u"], limits_arg,
            scratch["block_sum"], scratch["block_last_valid"], out.token_ids,
            WIDTH=width, V=vocab, K=k, K_PAD=k_pad, BLOCKS=blocks, BLOCK_PAD=block_pad,
            BLOCK=_SPARSE_BLOCK, HAS_TOKEN_LIMITS=has_limits, enable_fp_fusion=False,
        )

    def _run_sparse_cpu(self, scratch, out, draft_support_ids, draft_support_probs, drafts, draft_valid,
                        target_probs, target_valid, slots, generations, live_rows, token_limits):
        batch, width, vocab = target_probs.shape
        rows = torch.arange(batch, device=target_probs.device)
        safe, live = _live(self.state, slots, generations, live_rows, rows)
        seed_bits = self.state.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN
        offsets = torch.where(self.rng.generation[safe] == generations, self.rng.target_offset[safe], 0)
        scratch["seed_bits"].copy_(seed_bits)
        scratch["offset"].copy_(offsets)

        out.token_ids.fill_(-1)
        if width > 1:
            out.survival.fill_(-1.0)

        for row in range(batch):
            limit = int(token_limits[row].item()) if token_limits is not None else width
            valid = bool(live[row].item())
            if token_limits is not None:
                valid = valid and (1 <= limit <= width)
            for col in range(width):
                if col < limit:
                    if not bool(target_valid[row, col].item()):
                        valid = False
                    elif self.validate_target_probs:
                        trow = target_probs[row, col]
                        if not bool((torch.isfinite(trow) & (trow >= 0.0)).all().item()):
                            valid = False
                        else:
                            tmass = float(trow.sum().item())
                            if not (tmass == tmass and abs(tmass - 1.0) <= 1e-4):
                                valid = False

            p_vals = [1.0] * (width - 1)
            q_vals = [1.0] * (width - 1)
            safe_ids = [0] * (width - 1)
            surv_vals = [-1.0] * (width - 1)
            dedup_supports: list[dict[int, float]] = [{} for _ in range(width - 1)]
            surv_prefix = 1.0

            for col in range(width - 1):
                d_used = col < limit - 1
                t_used = col < limit
                if d_used:
                    draft_id = int(drafts[row, col].item())
                    d_ok = bool(draft_valid[row, col].item()) and (0 <= draft_id < vocab)
                    s_ids = draft_support_ids[row, col].tolist()
                    s_probs = draft_support_probs[row, col].tolist()
                    support_map: dict[int, float] = {}
                    for sid, sprob in zip(s_ids, s_probs, strict=True):
                        if sid == -1:
                            continue
                        if not (0 <= sid < vocab):
                            d_ok = False
                            continue
                        support_map[sid] = sprob
                    dedup_supports[col] = support_map
                    q_mass = 0.0
                    for sprob in support_map.values():
                        if not (sprob == sprob and sprob >= 0.0 and sprob != float("inf")):
                            d_ok = False
                        else:
                            q_mass += sprob
                    if not (q_mass == q_mass and abs(q_mass - 1.0) <= 1e-4):
                        d_ok = False
                    if not d_ok:
                        valid = False
                    p_val = float(torch.tensor(support_map.get(draft_id, 0.0), dtype=torch.float32).item())
                    safe_id = draft_id if (0 <= draft_id < vocab) else 0
                else:
                    p_val = 1.0
                    safe_id = 0
                q_val = float(target_probs[row, col, safe_id].item()) if t_used else 1.0
                p_vals[col] = p_val
                q_vals[col] = q_val
                safe_ids[col] = safe_id
                if p_val > 0.0:
                    ratio = min(float(torch.tensor(q_val, dtype=torch.float32) / torch.tensor(p_val, dtype=torch.float32)), 1.0)
                else:
                    ratio = 1.0 if q_val > 0.0 else 0.0
                surv_prefix = ratio if col == 0 else float(
                    (torch.tensor(surv_prefix, dtype=torch.float32) * torch.tensor(ratio, dtype=torch.float32)).item()
                )
                surv_vals[col] = surv_prefix

            if not valid:
                p_vals = [1.0] * (width - 1)
                q_vals = [1.0] * (width - 1)

            seed_val = int(seed_bits[row].item())
            off_val = int(offsets[row].item())
            pos = width - 1
            draw_idx = 0
            for i in range(width - 1):
                u = _philox4x32_10_uniform_cpu(seed_val, off_val, draw_idx)
                draw_idx += 1
                p_i = torch.tensor(p_vals[i], dtype=torch.float32)
                q_i = torch.tensor(q_vals[i], dtype=torch.float32)
                u_t = torch.tensor(u, dtype=torch.float32)
                if (p_vals[i] > 0.0 and q_vals[i] >= p_vals[i]) or bool((u_t * p_i < q_i).item()):
                    continue
                pos = i
                break
            independent_accepted = pos
            for i in range(pos, width - 1):
                u = _philox4x32_10_uniform_cpu(seed_val, off_val, draw_idx)
                draw_idx += 1
                p_i = torch.tensor(p_vals[i], dtype=torch.float32)
                q_i = torch.tensor(q_vals[i], dtype=torch.float32)
                u_t = torch.tensor(u, dtype=torch.float32)
                if i != pos and ((p_vals[i] > 0.0 and q_vals[i] >= p_vals[i]) or bool((u_t * p_i < q_i).item())):
                    independent_accepted += 1
            u_res = _philox4x32_10_uniform_cpu(seed_val, off_val, draw_idx)

            offered = min(max(limit - 1, 0), width - 1) if token_limits is not None else width - 1
            accepted = min(pos, offered)
            scratch["independent_accepted"][row] = independent_accepted
            scratch["emitted_drafts"][row] = pos
            scratch["row_pos"][row] = pos
            scratch["row_u"][row] = u_res
            out.valid[row] = valid
            out.offered_drafts[row] = offered
            out.accepted_drafts[row] = accepted if valid else 0
            out.proposed_count[row] = (accepted + 1) if valid else 0
            out.rng_increment[row] = self.draw_reservation if valid else 0
            if not valid:
                continue
            for col in range(pos):
                out.token_ids[row, col] = safe_ids[col]
            for col in range(width - 1):
                out.survival[row, col] = surv_vals[col]
            if pos >= limit:
                out.token_ids[row, pos] = 0
                continue
            q_raw = target_probs[row, pos].clamp_min(0.0)
            q_row = q_raw.clone()
            if pos < width - 1:
                if pos < limit - 1:
                    for sid, sprob in dedup_supports[pos].items():
                        q_row[sid] = max(float(q_row[sid].item()) - sprob, 0.0)
                elif pos == limit - 1:
                    q_row[0] = max(float(q_row[0].item()) - 1.0, 0.0)
            blocks = triton.cdiv(vocab, _SPARSE_BLOCK)
            block_sums = torch.zeros(blocks, dtype=torch.float32)
            block_last = torch.full((blocks,), -1, dtype=torch.int32)
            for b_idx in range(blocks):
                start = b_idx * _SPARSE_BLOCK
                end = min(start + _SPARSE_BLOCK, vocab)
                tile = q_row[start:end]
                block_sums[b_idx] = tile.sum()
                nz = torch.nonzero(tile > 0.0, as_tuple=False)
                if nz.numel():
                    block_last[b_idx] = start + int(nz[-1].item())
            total_sum = block_sums.sum()
            u_target = torch.tensor(u_res, dtype=torch.float32) * total_sum
            block_cdf = torch.cumsum(block_sums, 0)
            hits = (block_cdf > u_target) & (block_last >= 0)
            if not bool(hits.any().item()):
                chosen = int(block_last.max().item())
                if chosen < 0:
                    q_nz = torch.nonzero(q_raw > 0.0, as_tuple=False)
                    chosen = int(q_nz[-1].item()) if q_nz.numel() else 0
                out.token_ids[row, pos] = chosen
            else:
                win_block = int(torch.nonzero(hits, as_tuple=False)[0].item())
                prefix_before = block_cdf[win_block - 1] if win_block > 0 else torch.tensor(0.0, dtype=torch.float32)
                start = win_block * _SPARSE_BLOCK
                end = min(start + _SPARSE_BLOCK, vocab)
                tile = q_row[start:end]
                local_cdf = torch.cumsum(tile, 0)
                tok_hits = (tile > 0.0) & (prefix_before + local_cdf > u_target)
                if bool(tok_hits.any().item()):
                    sampled = start + int(torch.nonzero(tok_hits, as_tuple=False)[0].item())
                else:
                    sampled = int(block_last[win_block].item())
                out.token_ids[row, pos] = sampled

    def run(self, scratch, draft_probs, target_probs, target_valid, *, drafts=None, draft_valid=None,
            draft_support_ids=None, draft_support_probs=None, disjoint=False, slots=None,
            generations=None, live_rows=None, token_limits=None):
        if not self._prepared:
            raise RuntimeError("chain verification requires prepare() before capture")
        functional = getattr(self, "_functional", False)
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("verification token limits must match the prepared mask contract")
        out = (SpeculativeAcceptance.allocate(target_probs.shape[0], target_probs.shape[1], target_probs.device)
               if functional else self.output)
        drafts = self.drafts if drafts is None else drafts
        draft_valid = self.draft_valid if draft_valid is None else draft_valid
        if self.sparse:
            support_ids = self.draft_support_ids if draft_support_ids is None else draft_support_ids
            support_probs = self.draft_support_probs if draft_support_probs is None else draft_support_probs
            if target_probs.device.type == "cuda":
                self._run_sparse_cuda(scratch, out, support_ids, support_probs, drafts, draft_valid,
                                      target_probs, target_valid, slots, generations, live_rows, token_limits)
            else:
                self._run_sparse_cpu(scratch, out, support_ids, support_probs, drafts, draft_valid,
                                     target_probs, target_valid, slots, generations, live_rows, token_limits)
            if self.broadcast is not None:
                if functional:
                    self.broadcast(tuple(vars(out).values()))
                else:
                    self.broadcast()
            return out
        rows = torch.arange(target_probs.shape[0], device=target_probs.device) if functional else self.rows
        columns = torch.arange(target_probs.shape[1], device=target_probs.device) if functional else self.columns
        dummy = (torch.arange(target_probs.shape[-1], device=target_probs.device) == 0).float() if functional else self.dummy
        draft_source, target_source = draft_probs, target_probs
        safe, live = _live(self.state, slots, generations, live_rows, rows)
        if token_limits is None:
            valid = live & draft_valid.all(-1) & target_valid.all(-1)
            valid &= ((drafts >= 0) & (drafts < self.state.vocab_size)).all(-1)
            draft_used = target_used = None
            ids = drafts
        else:
            target_used = columns[None, :] < token_limits[:, None]
            draft_used = columns[None, :-1] < token_limits[:, None] - 1
            valid = live & (draft_valid | ~draft_used).all(-1) & (target_valid | ~target_used).all(-1)
            valid &= (((drafts >= 0) & (drafts < self.state.vocab_size)) | ~draft_used).all(-1)
            valid &= (token_limits >= 1) & (token_limits <= target_probs.shape[1])
            ids = torch.where(draft_used, drafts, 0)
        for probabilities, used in ((draft_probs, draft_used), (target_probs, target_used)):
            slices = _sliced(probabilities)
            entries = (torch.isfinite(slices) & (slices >= 0)).all(-1).all(-1)
            mass = slices.sum(-1).sum(-1)
            col_ok = entries & torch.isfinite(mass) & ((mass - 1).abs() <= 1e-4)
            if used is not None:
                col_ok = col_ok | ~used
            valid &= col_ok.all(-1)
        out.valid.copy_(valid)
        if disjoint or functional:
            self.probability_masks[0].run_disjoint(draft_source, scratch["safe_draft_probs"],
                out.valid, token_limits, dummy)
            self.probability_masks[1].run_disjoint(target_source, scratch["safe_target_probs"],
                out.valid, token_limits, dummy)
        else:
            if token_limits is not None:
                for mask in self.probability_masks:
                    mask.stage()
            for mask in self.probability_masks:
                if token_limits is None:
                    mask.stage()
                mask()
        scratch["safe_ids"].copy_(torch.where(valid[:, None], ids, 0))
        scratch["seed_bits"].copy_(self.state.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN)
        scratch["offset"].copy_(torch.where(self.rng.generation[safe] == generations, self.rng.target_offset[safe], 0))
        scratch["independent_accepted"].zero_()
        scratch["emitted_drafts"].zero_()
        tokens, _, _ = verify_chain(scratch["safe_draft_probs"], scratch["safe_ids"], scratch["safe_target_probs"],
            scratch["independent_accepted"], scratch["emitted_drafts"], seed=scratch["seed_bits"], offset=scratch["offset"])
        accepted = scratch["emitted_drafts"]
        if token_limits is None:
            out.offered_drafts.fill_(drafts.shape[1])
        else:
            # The fixed-width library may accept dummy columns beyond a short
            # tail. Only the real prefix belongs to the commit contract.
            out.offered_drafts.copy_((token_limits - 1).clamp(0, drafts.shape[1]))
            accepted = torch.minimum(accepted, out.offered_drafts)
        out.token_ids.copy_(tokens)
        out.accepted_drafts.copy_(torch.where(valid, accepted, 0))
        out.proposed_count.copy_(torch.where(valid, accepted + 1, 0))
        out.rng_increment.copy_(torch.where(valid, self.draw_reservation, 0))
        out.token_ids.masked_fill_(~valid[:, None], -1)
        if drafts.shape[1]:
            indices = scratch["safe_ids"].long().unsqueeze(-1)
            draft = scratch["safe_draft_probs"].gather(-1, indices).squeeze(-1)
            target = scratch["safe_target_probs"][:, :-1].gather(-1, indices).squeeze(-1)
            ratio = torch.where(draft > 0, (target / draft).clamp(max=1.), (target > 0).float())
            # Serial products preserve monotonicity despite FP32 rounding at unit ratios.
            prefixes = [ratio[:, 0]]
            for depth in range(1, drafts.shape[1]):
                prefixes.append(prefixes[-1] * ratio[:, depth])
            out.survival.fill_(-1.)
            out.survival[:, :drafts.shape[1]].copy_(torch.where(valid[:, None], torch.stack(prefixes, -1), -1.))
        if self.broadcast is not None:
            if functional:
                self.broadcast(tuple(vars(out).values()))
            else:
                self.broadcast()
        return out


@dataclass
class SpeculativeCommitOutput:
    emitted_ids: torch.Tensor
    committed_input_ids: torch.Tensor
    emitted_count: torch.Tensor
    accepted_count: torch.Tensor
    accepted_drafts: torch.Tensor
    commit_column: torch.Tensor
    consumed_before: torch.Tensor
    generated_before: torch.Tensor
    history_before: torch.Tensor


class PreparedSpeculativeStateCommit:
    """Commit a verified chain prefix, optionally publishing native completion vectors.

    A round emitting t tokens commits verification input t-1, leaving emitted
    token t-1 pending. Exact snapshot maintenance selects the committed state
    column after the request's model submissions have drained.
    """

    def __init__(self, requests: DeviceRequestState, acceptance: SpeculativeAcceptance,
                 input_ids, slots, generations, live_rows, completion, frame_index,
                 submission_sequence, *, logits=None, logprobs=None, rng=None, copy_offered_mask=None, draft_context_lag=1, token_limits=None, buffers=None):
        records = None if completion is None else completion.records
        batch, width = input_ids.shape
        tokens = width if completion is None else completion.token_capacity
        if width > tokens:
            raise ValueError("native speculative width exceeds completion token capacity")
        self.token_capacity = tokens
        record_fields = VECTOR_TOKENS_FIELD + tokens
        _geometry(batch, width)
        device = input_ids.device
        if draft_context_lag is not None and (type(draft_context_lag) is not int or draft_context_lag < 0):
            raise ValueError("draft_context_lag must be a nonnegative token count or None")
        self.draft_context_lag = draft_context_lag
        self.history = getattr(requests, "ple_history", None)
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        if completion is None:
            if logits is not None or logprobs is not None:
                raise ValueError("private state commit does not publish logprobs")
        elif logprobs is None:
            if logits is None or logits.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError("target_logits requires BF16 or FP32 storage")
            _tensor(logits, (batch, width, requests.vocab_size), logits.dtype, device, "target_logits")
        elif logits is not None:
            raise ValueError("raw target logits and a prepared logprob reduction are mutually exclusive")
        elif not callable(logprobs) or not callable(getattr(logprobs, "prepare", None)):
            raise TypeError("the logprob reduction requires prepare() and captured execution")
        _tensor(input_ids, (batch, width), torch.int64, device, "input_ids")
        _metadata(requests, slots, generations, live_rows, batch, device)
        acceptance.validate(batch, width, device)
        if completion is not None:
            validate_completion_buffers(completion.buffers(), requests.capacity, tokens)
            _tensor(records, (2, requests.capacity, record_fields), torch.int64, device, "completion_records")
            _tensor(frame_index, (1,), torch.int32, device, "frame_index")
            _tensor(submission_sequence, (1,), torch.int64, device, "submission_sequence")
        self._default_copy_offered_mask = copy_offered_mask is None
        self.copy_offered_mask = torch.zeros(batch, dtype=torch.int64, device=device) if copy_offered_mask is None else copy_offered_mask
        _tensor(self.copy_offered_mask, (batch,), torch.int64, device, "copy_offered_mask")
        if rng is not None:
            for name in ("generation", "target_offset"):
                _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.logprobs = None if completion is None else (PreparedLogprobs(logits, completion, slots, generations, live_rows, frame_index)
                        if logprobs is None else logprobs)
        self.state, self.acceptance, self.inputs, self.slots = requests, acceptance, input_ids, slots
        self.generations, self.live, self.records, self.frame, self.sequence = generations, live_rows, records, frame_index, submission_sequence
        self.rng = rng
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        self.eos_columns = torch.arange(requests.eos_token_ids.shape[1], device=device)
        self.history_columns = torch.arange(2, device=device)
        def zeros(shape, dtype=torch.int64):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)
        self.emitted_ids = zeros(input_ids.shape).fill_(-1)
        self.committed_input_ids = zeros(input_ids.shape).fill_(-1)
        self.emitted_count = zeros((batch,), torch.int32)
        self.accepted_count = zeros((batch,), torch.int32)
        self.accepted_drafts = zeros((batch,), torch.int32)
        self.commit_column = zeros((batch,), torch.int32).fill_(-1)
        self.consumed_before = zeros((batch,))
        self.generated_before = zeros((batch,))
        self.history_before = zeros((batch, 2))
        # Pool-backed request state is staged here, so compiled commits write the pool without copying it.
        self.consumed_after = zeros((requests.capacity,))
        self.history_after = zeros((requests.capacity, 2))
        # One extra entry receives the rows that own no slot.
        self.owners = zeros((requests.capacity + 1,))
        self._records = zeros((requests.capacity, record_fields))
        self.survival = None if completion is None else completion.speculative_survival
        self._survival = zeros((requests.capacity, tokens - 1), torch.float32) if self.survival is not None else None
        self.survival_columns = torch.arange(tokens - 1, device=device)
        self.idle_record = _idle_completion_record(
            record_fields, device=device, draft_context_lag=draft_context_lag)

    def prepare(self):
        if self.logprobs is not None:
            self.logprobs.prepare()

    _output_names = ("emitted_ids", "committed_input_ids", "emitted_count", "accepted_count",
                     "accepted_drafts", "commit_column", "consumed_before", "generated_before", "history_before")
    _temporary_names = ("owners", "consumed_after", "history_after", "_records", "_survival")

    def functional(self, *, session=None, dynamic_inputs=False):
        if getattr(self, "_functional", False):
            return self
        def layout(names):
            return {name: (tuple(tensor.shape), tensor.stride(), tensor.dtype)
                    for name in names if (tensor := getattr(self, name)) is not None}
        self._output_layout = layout(self._output_names)
        self._temporary_layout = layout(self._temporary_names)
        self._record_fields = self.idle_record.numel()
        for name in (*self._output_names, *self._temporary_names, "acceptance", "inputs",
                     "rows", "columns", "eos_columns", "history_columns", "survival_columns", "idle_record"):
            setattr(self, name, None)
        self.copy_offered_mask = None
        if dynamic_inputs:
            self.slots = self.generations = self.live = self.token_limits = None
        if self.logprobs is not None:
            self.logprobs.functional(session=session, dynamic_inputs=dynamic_inputs)
        self._functional = True
        return self

    def __call__(self, logits=None, *, acceptance=None, inputs=None, copy_offered_mask=None,
                 slots=None, generations=None, live_rows=None, token_limits=None):
        functional = getattr(self, "_functional", False)
        state = self.state
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        acceptance = self.acceptance if acceptance is None else acceptance
        inputs = self.inputs if inputs is None else inputs
        if functional:
            output = {name: torch.empty_strided(shape, stride, dtype=dtype, device=inputs.device)
                      for name, (shape, stride, dtype) in self._output_layout.items()}
            out = SpeculativeCommitOutput(**output)
            if self.history is None:
                out.history_before.zero_()
            scratch = {name: torch.empty_strided(shape, stride, dtype=dtype, device=inputs.device)
                       for name, (shape, stride, dtype) in self._temporary_layout.items()}
            rows = torch.arange(inputs.shape[0], device=inputs.device)
            columns = torch.arange(inputs.shape[1], device=inputs.device)
            eos_columns = torch.arange(state.eos_token_ids.shape[1], device=inputs.device)
            history_columns = torch.arange(2, device=inputs.device)
            survival_columns = torch.arange(self.token_capacity - 1, device=inputs.device)
            idle_record = _idle_completion_record(
                self._record_fields, device=inputs.device, draft_context_lag=self.draft_context_lag)
        else:
            out = self
            scratch = {name: getattr(self, name) for name in self._temporary_names}
            rows, columns = self.rows, self.columns
            eos_columns, history_columns = self.eos_columns, self.history_columns
            survival_columns, idle_record = self.survival_columns, self.idle_record
        owners = scratch["owners"]
        consumed_after, history_after = scratch["consumed_after"], scratch["history_after"]
        record_output, survival_output = scratch.get("_records"), scratch.get("_survival")
        if copy_offered_mask is None:
            if functional and not self._default_copy_offered_mask:
                raise ValueError("speculative commit requires its runtime offered-token mask")
            copy_offered_mask = (torch.zeros(inputs.shape[0], dtype=torch.int64, device=inputs.device)
                                 if self.copy_offered_mask is None else self.copy_offered_mask)
        width = columns.numel()
        safe = slots.long().clamp(0, state.capacity - 1)
        selected = ((rows < live_rows[0]) & (live_rows[0] >= 0) & (live_rows[0] <= rows.numel())
            & (slots >= 0) & (slots < state.capacity) & (state.generation[safe] == generations))
        out.consumed_before.copy_(state.consumed_tokens[safe])
        out.generated_before.copy_(state.generated_tokens[safe])
        if self.history is not None:
            out.history_before.copy_(self.history[safe])

        # Every row commits from its slot's last selected row, which alone writes the slot's state.
        # Rows are evaluated together from the state before the round; each slot then takes its
        # owner's values in one update, so no slot is written twice whatever the core capacity.
        matches = selected[:, None] & selected[None, :] & (slots[:, None] == slots[None, :])
        count = matches.sum(1)
        row = torch.where(matches, rows[None, :], 0).amax(1)
        leader = selected & (row == rows)
        ids = acceptance.token_ids[row]
        inputs = inputs[row]
        proposed = acceptance.proposed_count[row].long()
        accepted = acceptance.accepted_drafts[row].long()
        offered = acceptance.offered_drafts[row].long()
        valid = acceptance.valid[row]
        increment = acceptance.rng_increment[row]
        status_before, error_before = state.status[safe], state.error_code[safe]
        generated_before, pending_before = state.generated_tokens[safe], state.pending_token[safe]
        max_new_tokens = state.max_new_tokens[safe]
        remaining = (max_new_tokens - generated_before).clamp_min(0)
        enabled = (count == 1) & (status_before == RUNNING) & (remaining > 0)
        proposal = columns[None, :] < proposed[:, None]
        shape_valid = ((proposed >= 1) & (proposed <= width) & (accepted == proposed - 1)
            & (offered >= accepted) & (offered <= width - 1))
        shape_valid &= (((ids >= 0) & (ids < state.vocab_size)) | ~proposal).all(-1)
        shape_valid &= (((inputs >= 0) & (inputs < state.vocab_size)) | ~proposal).all(-1)
        shape_valid &= (pending_before >= 0) & (inputs[:, 0] == pending_before)
        shape_valid &= ((ids[:, :-1] == inputs[:, 1:]) | ~(columns[None, :-1] < accepted[:, None])).all(-1)
        if self.rng is None:
            shape_valid &= increment == 0
        else:
            shape_valid &= increment >= 0
        valid = valid & shape_valid
        eos = ((ids[:, :, None] == state.eos_token_ids[safe][:, None, :])
            & (eos_columns[None, None, :] < state.eos_count[safe][:, None, None])).any(-1)
        eos_position = torch.where(eos & proposal, columns[None, :] + 1, width).amin(-1)
        emitted = torch.minimum(torch.minimum(proposed, remaining), eos_position)
        if token_limits is not None:
            emitted = torch.minimum(emitted, token_limits[row])
        emitted = torch.where(enabled & valid, emitted, 0)
        emitted_drafts = torch.minimum(accepted.clamp_min(0), emitted)
        take = columns[None, :] < emitted[:, None]
        pending = ids.gather(1, (emitted - 1).clamp(0, width - 1)[:, None])[:, 0]
        consumed = state.consumed_tokens[safe] + emitted
        generated = generated_before + emitted
        terminal = (generated >= max_new_tokens) | (eos & take).any(-1)
        failed = enabled & ~valid
        duplicate = count > 1
        status = torch.where(duplicate | failed, ERROR,
            torch.where((count == 1) & (status_before == RUNNING) & (terminal | (remaining == 0)), FINISHED, status_before))
        error = torch.where(duplicate, DUPLICATE_SLOT,
            torch.where(failed, torch.where(shape_valid, INVALID_DISTRIBUTION, INVALID_SPECULATION), error_before))
        generation = state.generation[safe]
        counter = state.rng_counter.view(torch.int64)
        counters = counter[safe] + emitted.view(-1, *([1] * (counter.dim() - 1)))
        if self.history is not None:
            history = self.history[safe]
            tail = torch.cat((history, inputs), 1).gather(1, emitted[:, None] + history_columns[None, :])
            history = torch.where((emitted > 0)[:, None], tail, history)
        if self.rng is not None:
            offset = self.rng.target_offset[safe]
            base = torch.where(self.rng.generation[safe] == generation, offset, 0)
            advance = (emitted > 0) & (increment > 0)
            rng_offset = torch.where(advance, base + increment, offset)
            rng_generation = torch.where(advance, generation, self.rng.generation[safe])
        live = enabled & valid
        if self.records is not None:
            record = torch.cat((torch.stack((generation, self.sequence.expand_as(generation), consumed, generated,
                torch.where(emitted > 0, pending, -1), status.long(), error.long(), torch.zeros_like(emitted), emitted,
                torch.where(live, offered, 0), emitted_drafts, torch.where(live, copy_offered_mask[row], 0),
                torch.full_like(emitted, -1),
                ((consumed - self.draft_context_lag).clamp_min(0) if self.draft_context_lag is not None
                 else torch.full_like(emitted, -1)),
                torch.zeros_like(emitted), torch.full_like(emitted, width)), 1),
                torch.where(take, ids, -1), torch.full((emitted.numel(), self.token_capacity - width), -1, dtype=torch.int64, device=ids.device)), 1)

        # Records and per-row outputs precede request-state mutation: compiled graphs must not
        # re-derive enabled/valid fields from the status and token counts this round rewrites.
        out.emitted_ids.copy_(torch.where(selected[:, None] & take, ids, -1))
        out.committed_input_ids.copy_(torch.where(selected[:, None] & take, inputs, -1))
        out.emitted_count.copy_(torch.where(selected, emitted, 0))
        out.accepted_count.copy_(torch.where(selected, emitted, 0))
        out.accepted_drafts.copy_(torch.where(selected, emitted_drafts, 0))
        out.commit_column.copy_(torch.where(selected, emitted - 1, -1))
        owners.fill_(-1)
        owners.scatter_(0, torch.where(leader, safe, state.capacity), rows)
        owner = owners[:state.capacity]
        owned, source = owner >= 0, owner.clamp_min(0)
        if survival_output is not None:
            logical = torch.minimum(offered, (remaining - 1).clamp_min(0))
            if token_limits is not None:
                logical = torch.minimum(logical, (token_limits[row] - 1).clamp_min(0))
            extent = torch.minimum(logical, torch.where(emitted > emitted_drafts, logical, emitted_drafts))
            observed = owned[:, None] & live[source, None] & (survival_columns < extent[source, None])
            values = torch.cat((acceptance.survival[row][source],
                torch.full((state.capacity, self.token_capacity - width), -1., device=ids.device)), 1)
            survival_output.copy_(torch.where(observed, values, -1.))
            self.survival.index_copy_(0, self.frame.long(), survival_output.unsqueeze(0))

        def updated(tensor, values):
            mask = owned.view(-1, *([1] * (tensor.dim() - 1)))
            return torch.where(mask, values[source].to(tensor.dtype), tensor)

        def commit(tensor, values):
            tensor.copy_(updated(tensor, values))

        # Consumed tokens and history may be views of the state pool: both are read before
        # either is written, so compiled commits never materialize an updated pool.
        consumed_after.copy_(updated(state.consumed_tokens, consumed))
        if self.history is not None:
            history_after.copy_(updated(self.history, history))
        if self.records is not None:
            record_output.copy_(torch.where(owned[:, None], record[source], idle_record))
        state.histogram.view(-1).scatter_add_(0, (safe[:, None] * state.vocab_size
            + ids.clamp(0, state.vocab_size - 1)).view(-1), (take & leader[:, None]).to(torch.int32).view(-1))
        commit(state.generated_tokens, generated)
        commit(state.pending_token, torch.where(emitted > 0, pending, pending_before))
        commit(counter, counters)
        commit(state.status, status)
        commit(state.error_code, error)
        if self.rng is not None:
            commit(self.rng.target_offset, rng_offset)
            commit(self.rng.generation, rng_generation)
        state.consumed_tokens.copy_(consumed_after)
        if self.history is not None:
            self.history.copy_(history_after)
        if self.records is not None:
            self.records.index_copy_(0, self.frame.long(), record_output.unsqueeze(0))
            if logits is None:
                self.logprobs()
            else:
                self.logprobs.run(logits, slots=slots, generations=generations, live_rows=live_rows)
        return out


class PreparedSpeculativeCommit(PreparedSpeculativeStateCommit):
    """Commit a verified prefix and publish the prepared completion token vector."""

    def __init__(self, requests, acceptance, input_ids, slots, generations, live_rows,
                 completion, frame_index, submission_sequence, **kwargs):
        if completion is None:
            raise ValueError("native speculative commit requires completion storage")
        super().__init__(requests, acceptance, input_ids, slots, generations, live_rows,
                         completion, frame_index, submission_sequence, **kwargs)
