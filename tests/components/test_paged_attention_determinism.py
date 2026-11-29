# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic output disables batch-dependent split-KV in paged GQA."""

from types import SimpleNamespace

import pytest
import torch


def _build_prepared(monkeypatch, *, mode, deterministic_output, selected_blocks=None, schedules=None):
    from hyperflare_recipes.components import paged_attention as module

    capacity_calls = []
    plan_calls = []
    registered = []

    monkeypatch.setattr(module.paged_decode, "supports", lambda **kwargs: False)
    monkeypatch.setattr(
        module.paged,
        "decode_graph_capacity",
        lambda **kwargs: capacity_calls.append(("decode", kwargs))
        or SimpleNamespace(max_work_items=8, max_partial_rows=0 if kwargs.get("force_split_kv") is False else 16),
    )
    monkeypatch.setattr(
        module.paged,
        "verify_graph_capacity",
        lambda **kwargs: capacity_calls.append(("verify", kwargs))
        or SimpleNamespace(max_work_items=16, max_partial_rows=16),
    )
    monkeypatch.setattr(module.paged, "Caps", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(module.paged, "invocation_from_tensors", lambda caps, **kwargs: {"operands": {}})

    def record_plan(caps, *, invocation):
        plan_calls.append((caps, dict(invocation)))
        return SimpleNamespace(request=lambda **kwargs: kwargs)

    monkeypatch.setattr(module.paged, "plan", record_plan)
    monkeypatch.setattr(module, "declare", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "register_finalizer", lambda *args, **kwargs: None)

    batch = 4
    width = 2 if mode == "verify" else 1
    total_q = batch * width
    q = torch.zeros(total_q, 16, 512, dtype=torch.bfloat16)
    key = torch.zeros(8, 64, 2, 512, dtype=torch.bfloat16)
    value = torch.zeros(8, 64, 2, 512, dtype=torch.bfloat16)
    pages = torch.zeros(batch, 8, dtype=torch.int32)
    lengths = torch.full((batch,), 64, dtype=torch.int32)
    cu = torch.arange(batch + 1, dtype=torch.int32) * width
    output = torch.zeros_like(q)
    if selected_blocks is True:
        selected_blocks = torch.zeros(2, total_q, 16, dtype=torch.int32)

    schedule_obj = None
    if schedules:
        schedule_obj = SimpleNamespace(register=lambda op, caps: registered.append((op, caps)))

    session = SimpleNamespace(deterministic_output=deterministic_output)
    module.PreparedPagedAttention(
        q,
        key,
        value,
        pages,
        lengths,
        cu,
        output,
        mode=mode,
        width=width,
        selected_blocks=selected_blocks,
        session=session,
        workspace=None,
        name="full_attention",
        schedules=schedule_obj,
    )
    return capacity_calls, plan_calls, registered


@pytest.mark.parametrize("deterministic_output", [False, True])
def test_paged_gqa_decode_disables_split_kv_only_when_deterministic(monkeypatch, deterministic_output):
    capacity_calls, plan_calls, _ = _build_prepared(
        monkeypatch,
        mode="decode",
        deterministic_output=deterministic_output,
    )
    assert len(capacity_calls) == 1
    assert capacity_calls[0][0] == "decode"
    assert len(plan_calls) == 1
    caps, invocation = plan_calls[0]
    if deterministic_output:
        assert capacity_calls[0][1]["force_split_kv"] is False
        assert caps.max_partial_rows == 0
        assert invocation["force_split_kv"] is False
        assert invocation["disable_split_kv"] is True
    else:
        assert capacity_calls[0][1]["force_split_kv"] is None
        assert "force_split_kv" not in invocation
        assert "disable_split_kv" not in invocation


@pytest.mark.parametrize("with_schedules", [False, True])
def test_paged_gqa_verify_respects_external_schedule_contract(monkeypatch, with_schedules):
    _, plan_calls, registered = _build_prepared(
        monkeypatch,
        mode="verify",
        deterministic_output=True,
        schedules=with_schedules,
    )
    assert len(plan_calls) == 1
    _, invocation = plan_calls[0]
    if with_schedules:
        assert len(registered) == 1
        assert "force_split_kv" not in invocation
        assert "disable_split_kv" not in invocation
    else:
        assert registered == []
        assert invocation["force_split_kv"] is False
        assert invocation["disable_split_kv"] is True


def test_paged_gqa_block_sparse_keeps_forced_split_kv_under_deterministic(monkeypatch):
    _, plan_calls, _ = _build_prepared(
        monkeypatch,
        mode="decode",
        deterministic_output=True,
        selected_blocks=True,
    )
    assert len(plan_calls) == 1
    _, invocation = plan_calls[0]
    assert invocation["force_split_kv"] is True
    assert "disable_split_kv" not in invocation
