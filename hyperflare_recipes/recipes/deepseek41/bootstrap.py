# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare DeepSeek text weights, file-backed Engram tables, and native graph catalogs."""

import contextlib
import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
)

from ignition.components.capacity import (
    speculative_token_capacity, batch_capacities, prefill_capacities,
    request_capacity, serving_modes,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from .contract import prepare as prepare_contract, PATCH_CAPACITIES, INPUT_VOCABULARY
from hyperflare_recipes.components.deepseek_vision import (PreparedVision, VisionInputs, VisionScratch,
    PrefillVisionInputs, PreparedVisionGeneration, VisionState)
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import (CollectivePreparation, create_all_gather_runtime,
    create_all_reduce_runtime, create_dma_all_reduce_runtime, create_result_broadcast_runtime, create_roce_runtime)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import virtual_device_memory, release_unused
from ignition.preparation.frontend import PromptEncoder, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.progress import phase

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from .recipe import RECIPE
from .attention import INDEXER_QUERY_ROWS
from .config import DFly2Config
from .decoder import PreparedDecoder, Scratch, DraftScratch
from .dfly2 import PreparedDFly2Context, PreparedDFly2Draft
from .dfly2_weights import DFly2Weights
from hyperflare_recipes.components.dspark import PreparedContext, PreparedMarkov
from .dspark import PreparedDraft
from .engram import Tables
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from .pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
from hyperflare_recipes.components.paged_resume import PreparedResume
from .weights import ModelWeights
from ignition.preparation.bootstrap import BasePreparationConfig


_CONTEXT = partial(PreparedContext, compact_prefill=True)
_CONTEXT_DFLY2 = partial(PreparedDFly2Context, compact_prefill=True)


def _prepare_draft(*args, draft_vocabulary_runtime, vocabulary_runtime=None, **kwargs):
    # Fixed-width PCIe channels distinguish FP32 target words from BF16 proposals.
    runtime = vocabulary_runtime if draft_vocabulary_runtime is None else draft_vocabulary_runtime
    return PreparedDraft(*args, vocabulary_runtime=runtime, **kwargs)


def _forward_factories(mla_compute_mode, *, vision,
                       draft_vocabulary_runtime=None, kv_runtime=None, examples=None,
                       row_shard_prefill=False, row_shard_attention=False, dfly2=False):
    """Bind attention arithmetic and the proposal head's BF16 gather channel."""
    draft_factory = (
        partial(PreparedDFly2Draft, mla_compute_mode=mla_compute_mode, examples=examples)
        if dfly2 else
        partial(_prepare_draft, draft_vocabulary_runtime=draft_vocabulary_runtime,
                mla_compute_mode=mla_compute_mode, examples=examples)
    )
    return (partial(PreparedDecoder, vision=vision, mla_compute_mode=mla_compute_mode,
                    kv_runtime=kv_runtime, examples=examples, row_shard_prefill=row_shard_prefill,
                    row_shard_attention=row_shard_attention),
            draft_factory)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    prompt_logprobs: bool = False
    image_concurrency: int | None = None
    devices: tuple[int, ...] = (0, 1, 2, 3)
    # Device ordinals are host-local when each rank runs on its own Spark.
    hosts: tuple[str, ...] | None = None
    roce_ring: bool = False
    roce_chain: bool = False
    context: int = 1048576
    max_active: int = 32
    minimum_pages: int = 8
    # An explicit cache capacity makes memory comparisons independent of automatic sizing.
    kv_pages: int | None = None
    dspark: bool = True
    speculative_method: str | None = None
    draft_checkpoint: str | None = None
    draft_body_quantization: str | None = None
    draft_head_quantization: str | None = None
    markov_head_quantization: str | None = None
    vocabulary_parallel_sampling: bool = False
    speculative_token_capacity: int | None = 128
    speculative_graph_budget: int = 64
    # Overlap shared and routed experts within each eligible text graph.
    stream_overlap: bool = True
    expert_scale_compression: str | None = None
    mla_compute_mode: str = "auto"
    row_shard_prefill: bool = False
    row_shard_attention: bool = False
    packed_verification: bool | None = None
    draft_prefix_selection: str | None = None
    speculation_reference_graphs: bool = False

    def __post_init__(self):
        if self.speculative_method not in (None, "dspark", "dfly2"):
            raise ValueError("DeepSeek V4.1 speculative method must be None, 'dspark', or 'dfly2'")
        if self.mtp_only and (not self.dspark
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.is_dfly2:
            if not self.draft_tokens:
                raise ValueError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if max(self.speculative_widths) > 6:
                raise ValueError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.draft_checkpoint:
                raise ValueError("DeepSeek V4.1 DFly2 requires a resolved draft checkpoint")
            if not self.vocabulary_parallel_sampling:
                raise ValueError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.markov_head_quantization is not None:
                raise ValueError("DeepSeek V4.1 DFly2 has no Markov transition head")
            if self.draft_body_quantization not in (None, "mxfp8"):
                raise ValueError("DeepSeek V4.1 DFly2 draft body quantization must be None or 'mxfp8'")
        else:
            if self.speculative_widths and max(self.speculative_widths) > 8:
                raise ValueError("DeepSeek V4.1 draft model supports at most seven draft tokens")
            if self.draft_body_quantization is not None:
                raise ValueError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        from ignition.components.capacity import image_capacity
        from hyperflare_recipes.components.compressed_mla import validate_mla_compute_mode

        validate_mla_compute_mode(self.mla_compute_mode)
        from ignition.declaration import Speculation
        Speculation(self.draft_tokens, method=self.speculative_method,
                    draft_body_quantization=self.draft_body_quantization,
                    draft_head_quantization=self.draft_head_quantization,
                    markov_head_quantization=self.markov_head_quantization,
                    vocabulary_parallel_sampling=self.vocabulary_parallel_sampling)
        self.speculative_shapes
        self.packed_speculative_shapes
        drafting = self.dspark and self.draft_tokens > 0
        for name in ("packed_verification",):
            value = getattr(self, name)
            if value is None:
                object.__setattr__(self, name, drafting)
            elif type(value) is not bool:
                raise TypeError(f"{name} must be a boolean")
        if self.draft_prefix_selection is None:
            object.__setattr__(self, "draft_prefix_selection", "gpu" if drafting else "cpu")
        if self.draft_prefix_selection not in ("cpu", "gpu"):
            raise ValueError("draft prefix selection must be cpu or gpu")
        if drafting:
            if not self.packed_verification or self.draft_prefix_selection != "gpu":
                raise ValueError("DeepSeek V4.1 DSpark requires packed GPU draft prefix selection")
            if self.speculative_fixed_width is not None or self.speculation_reference_graphs:
                raise ValueError("DeepSeek V4.1 DSpark requires adaptive packed GPU rounds")
        elif self.packed_verification or self.draft_prefix_selection != "cpu" or self.speculation_reference_graphs:
            raise ValueError("packed GPU speculation requires positive DSpark draft depth")
        object.__setattr__(self, "image_concurrency", image_capacity(self.max_active, self.image_concurrency))
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("DeepSeek V4.1 expert scale compression must be None or 'csf'")
        if type(self.stream_overlap) is not bool:
            raise TypeError("stream_overlap must be a boolean")
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise ValueError("row_shard_attention requires row_shard_prefill")
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if (not isinstance(self.devices, tuple) or len(self.devices) not in (3, 4, 6)
                or len(set(placements)) != len(self.devices)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or any(type(d) is not int or d < 0 for d in self.devices)):
            raise ValueError("DeepSeek V4.1 Flash preparation requires three, four, or six distinct GPUs")
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("DeepSeek context must be 128-aligned in [128,1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        request_capacity(self.max_active)
        self.speculative_shapes
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared widths")
        if self.minimum_pages <= 0 or self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("page and snapshot budgets must be positive and headroom nonnegative")
        if self.kv_pages is not None and (type(self.kv_pages) is not int or self.kv_pages < self.minimum_pages):
            raise ValueError("kv_pages must cover the minimum page capacity")

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self):
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self):
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def speculative_shapes(self):
        from ignition.components.capacity import speculative_shapes

        return tuple((batch, width) for batch, width in
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if width == 1) if self.dspark else ()

    @property
    def packed_speculative_shapes(self):
        from ignition.components.capacity import packed_speculative_shapes

        return packed_speculative_shapes(self.max_active, max(self.speculative_widths),
            self.speculative_token_capacity, self.speculative_graph_budget) if self.draft_tokens else ()

    @property
    def decode_tokens(self):
        return max(self.request_capacity, max((tokens for _, tokens in self.packed_speculative_shapes), default=0))

    @property
    def is_dfly2(self):
        return self.dspark and self.speculative_method == "dfly2"

    @property
    def draft_tokens(self):
        return max(self.speculative_widths) - 1 if self.dspark else 0

    @property
    def draft_block_size(self):
        return (self.draft_tokens + 1) if self.is_dfly2 else self.draft_tokens

    @property
    def all_reduce_tokens(self):
        return max(self.decode_tokens, self.request_capacity * self.draft_block_size,
                   *(capacity for capacity in self.prefill_capacities if capacity < 512))

    @property
    def completion_token_capacity(self):
        return max(self.speculative_widths) if self.dspark else 1


def _prepare_speculation_catalog(config, speculation, *, add, buffers,
                                 forward_inputs, host_allocate, device):
    if speculation is None:
        return None
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    confidence = None
    if config.draft_tokens:
        from ignition.components.capacity import proposal_shapes
        from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound

        slots = config.request_capacity
        confidence = host_allocate("proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
        buffers["proposal_confidence"] = confidence.device_view
        prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)
        buffers["speculative_prefix_limits"] = prefix_limits
        packed_inputs = tuple(field for field in forward_inputs if field != "query_lengths")
        packed_inputs += ("speculative_prefix_limits",)
        packed_batches = {batch for batch, _ in config.packed_speculative_shapes}
        proposals = {}
        for batch, depth in sorted(proposal_shapes(config.max_active, config.draft_tokens), reverse=True):
            if batch not in packed_batches:
                continue
            name = f"proposal{batch}x{depth + 1}"
            source = PreparedParallelDraftRound(speculation, batch, depth + 1, name,
                proposal_only=True)
            source.prepare()
            proposals[batch] = source
    for batch, _ in reversed(config.speculative_shapes):
        name = f"speculative{batch}x1"
        forward = PreparedParallelDraftRound(speculation, batch, 1, name)
        forward.prepare()
        add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
    for batch, packed_tokens in sorted(config.packed_speculative_shapes,
            key=lambda shape: (shape[1], shape[0]), reverse=True):
        logical_width = max(config.speculative_widths)
        target_name = f"verification{batch}x{logical_width}-tokens{packed_tokens}"
        target = PreparedParallelDraftRound(speculation, batch, logical_width, target_name,
            generate_proposals=False, target_token_capacity=packed_tokens)
        target.prepare()
        name = f"packed-speculative{batch}x{logical_width}-drafts{config.draft_tokens}-tokens{packed_tokens}"
        forward = PreparedPackedSpeculativeRound(proposals[batch], target, prefix_limits, confidence.device_view,
            name=name)
        add(name, forward, "speculative", batch, logical_width, packed_inputs,
            enabled=True, packed_tokens=packed_tokens, draft_tokens=config.draft_tokens)
    return confidence


def _collective_runtimes(config, group, device, *, coordinator, core_storage, verification_samples):
    """Share one RoCE channel across ordered graph collectives on separate hosts."""
    tokens = max(config.prefill_chunk_size, config.decode_tokens, config.request_capacity * config.draft_block_size)
    sample_rows = max(verification_samples, config.request_capacity * config.draft_block_size)
    layouts = ()
    if config.dspark:
        from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        batch = max(config.batch_capacities)
        layouts = (SpeculativeAcceptance.broadcast_layout(batch, max(config.speculative_widths)),)
        if config.draft_tokens:
            layouts += (PreparedDraftBlockBroadcast.broadcast_layout(batch, config.draft_tokens),)
    if coordinator.spans_hosts:
        from ignition.components.collectives import packed_broadcast_layout

        # Vocabulary partitions and packed sampling results use the same serial gather channel.
        result_bytes = max((packed_broadcast_layout(layout.values())[1] for layout in layouts), default=0)
        _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
        gather_bytes = max(sample_rows * local_vocab * 4,
                           (result_bytes + 15) // 16 * 16)
        decode_tokens = config.all_reduce_tokens
        runtime = create_roce_runtime(group, device, max_tokens=decode_tokens, pipe_tokens=tokens,
            hidden_size=5120, gather_bytes=gather_bytes, ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage)
        return runtime, runtime, runtime, runtime if layouts else None, runtime if config.dspark else None
    ipc = core_storage.peer_storage
    collective = create_all_reduce_runtime(group, device, max_tokens=config.all_reduce_tokens, hidden_size=5120, ipc=ipc)
    dma_tokens = ((config.prefill_chunk_size * 6 + 4) // 5 + 63) // 64 * 64
    prefill = create_dma_all_reduce_runtime(group, device,
        max_tokens=dma_tokens, hidden_size=5120, ipc=ipc)
    _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
    vocabulary = create_all_gather_runtime(group, device, max_rows=sample_rows,
        columns=local_vocab * len(config.devices) * 2, ipc=ipc)
    draft_vocabulary = (create_all_gather_runtime(group, device, max_rows=sample_rows,
        columns=local_vocab * len(config.devices), ipc=ipc) if (config.dspark and not config.is_dfly2) else None)
    result = create_result_broadcast_runtime(group, device, layouts=layouts, ipc=ipc) if layouts else None
    return collective, prefill, vocabulary, result, draft_vocabulary


def _kv_gather_runtime(config, group, device, *, coordinator, core_storage):
    """Allocate a peer-to-peer KV gather channel for single-host row-sharded attention."""
    if (coordinator.spans_hosts
            or not config.row_shard_attention
            or len(config.devices) < 2
            or config.prefill_chunk_size < 1024):
        return None
    from b12x.comm.pcie.pcie_dcp_a2a import (
        DCP_A2A_REQUIRED_SMS, SUPPORTED_WORLD_SIZES as _DCP_WORLD_SIZES,
    )

    world = len(config.devices)
    max_kv_shard_rows = config.prefill_chunk_size // (2 * world)
    if (world not in _DCP_WORLD_SIZES
            or max_kv_shard_rows <= 0
            or torch.cuda.get_device_properties(device).multi_processor_count < DCP_A2A_REQUIRED_SMS):
        return None
    return create_all_gather_runtime(
        group, device, max_rows=max_kv_shard_rows,
        columns=512 * world, ipc=core_storage.peer_storage)


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    metadata_path = manifest.metadata_path
    coordinator = CollectivePreparation(group)
    load_engram_full = (
        shard.world_size > 1
        and not coordinator.spans_hosts
        and max(config.prefill_capacities, default=0) >= 512
    )
    dfly_identity = None
    with core_storage.transient():
        weights = ModelWeights.load(manifest, device, shard=shard, progress=progress,
                                    dspark=config.dspark and not config.is_dfly2,
                                    confidence=config.draft_tokens > 0 and not config.is_dfly2,
                                    expert_scale_compression=config.expert_scale_compression,
                                    draft_head_quantization=None if config.is_dfly2 else config.draft_head_quantization,
                                    markov_head_quantization=None if config.is_dfly2 else config.markov_head_quantization,
                                    vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
                                    engram_full_projection=load_engram_full,
                                    row_shard_attention=config.row_shard_attention)
        if config.is_dfly2:
            dfly_snapshot = Path(config.draft_checkpoint).resolve()
            dfly_manifest = inspect_indexed_checkpoint(dfly_snapshot)
            dfly_identity = {
                "config": json.loads((dfly_manifest.metadata_path / "config.json").read_text()),
                "headers": [s.header_sha256 for s in dfly_manifest.shards],
                "body_quantization": config.draft_body_quantization,
                "head_quantization": config.draft_head_quantization,
            }
            del dfly_manifest
            dfly_cfg = DFly2Config.load(dfly_snapshot, weights.config)
            dfly_model_cfg = replace(weights.config, draft_override=dfly_cfg)
            dfly_weights = DFly2Weights.load(
                dfly_snapshot, dfly_model_cfg, device, shard=shard, target_head=weights.head,
                progress=progress, expert_scale_compression=config.expert_scale_compression,
                draft_head_quantization=config.draft_head_quantization,
                draft_body_quantization=config.draft_body_quantization,
            )
            weights = replace(
                weights,
                config=dfly_model_cfg,
                draft=dfly_weights,
                allocated_bytes=weights.allocated_bytes + dfly_weights.allocated_bytes,
            )
        release_unused()
    if progress is not None:
        progress("Target head: BF16 checkpoint weights with FP32 accumulation and logits")
    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient())
    if progress is not None:
        progress(f"Resident model tensors: {weights.allocated_bytes / (1 << 30):.3f} GiB per rank")
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    tables = Tables.prepare(manifest, weights.config, tokens=max(config.prefill_chunk_size, config.decode_tokens),
        device=device, sequence=sequence, frame=frame, host_allocator=core_storage.host_allocate, progress=progress, shard=shard)
    with phase(progress, "Allocate model state and collectives"):
        layout = continuation_layout(weights.config, dspark=config.dspark and not config.is_dfly2, dfly2=config.is_dfly2)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots * (max(config.speculative_widths) if config.dspark else 1)
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = page_bytes(weights.config)
        total_memory = virtual_device_memory(device, group, tuning_replica=config.tuning_replica)
        pool = ContinuationPool.allocate(weights.config, state_rows + 1, pages, device,
            storage=core_storage, maximum_pages=total_memory // bytes_per_page,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots),
            dspark=config.dspark and not config.is_dfly2, dfly2=config.is_dfly2)
        requests = DeviceRequestState.allocate(device, vocab_size=129280, capacity=slots)
        inputs = BatchInputs.allocate(config.prefill_chunk_size, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=129280, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        verification_samples = (slots * max(config.speculative_widths)
                                if config.packed_verification else config.decode_tokens)
        collective, prefill_collective, vocabulary_collective, result_collective, draft_vocabulary_collective = _collective_runtimes(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            verification_samples=verification_samples)
        kv_collective = _kv_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage)
        sampling_collective = logprob_collective = None
        if config.vocabulary_parallel_sampling and shard.world_size > 1:
            sampling_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=64 * shard.world_size,
                ipc=core_storage.peer_storage))
            logprob_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=512 * shard.world_size,
                ipc=core_storage.peer_storage))
        tables = replace(tables, readiness_runtime=collective)
        identity_payload = {"config": json.loads((metadata_path / "config.json").read_text()),
            "headers": [s.header_sha256 for s in manifest.shards], "world_size": shard.world_size,
            "contract": "deepseek41.graph-inputs.v1"}
        if dfly_identity is not None:
            identity_payload["speculative_method"] = "dfly2"
            identity_payload["dfly2"] = dfly_identity
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=identity,
            workload_schema="deepseek41-text", numerical_policy="default", coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples = {}
        candidate_tokens = config.prefill_chunk_size
        if (weights.config.decoder_start is not None
                and weights.config.text["candidate_source_layer_id"] >= weights.config.decoder_start):
            candidate_tokens = min(candidate_tokens, 128)
        prefill_storage = Scratch.allocate(config.prefill_chunk_size, 1, shard.world_size, device,
            candidate_tokens=candidate_tokens)
        scored_storage = (Scratch.allocate(config.prefill_chunk_size, 1, shard.world_size, device,
            candidate_tokens=config.prefill_chunk_size)
            if config.prompt_logprobs else None)
        decoder_storage = Scratch.allocate(config.decode_tokens, verification_samples, shard.world_size, device)
        vision_state = vision_inputs = vision_prefill = vision_max = vision_storage = feature_pool = None
        if weights.vision is not None:
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            with feature_pool:
                feature_arena = torch.zeros((config.image_concurrency, 4096,
                    weights.vision["image_start"].numel()), dtype=torch.bfloat16, device=device)
            vision_state = VisionState(weights.vision, inputs, vision_prefill, requests, features=4096,
                token_base=129280, sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)
            vision_storage = {}
        decoder_factory, draft_factory = _forward_factories(config.mla_compute_mode,
            vision=vision_state,
            draft_vocabulary_runtime=draft_vocabulary_collective,
            kv_runtime=kv_collective, examples=examples,
            row_shard_prefill=config.row_shard_prefill,
            row_shard_attention=config.row_shard_attention,
            dfly2=config.is_dfly2)
        buffers = dict(inputs.buffers(), **tables.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        forwards, signatures, metadata, scratch = {}, {}, {}, {}
        speculation = None
        if config.dspark:
            from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation

            speculation = SpeculativePreparation(weights, tables, pool, requests, inputs, decoder_storage,
                draft_tokens=config.draft_tokens, completion=completion, frame=frame, sequence=sequence,
                session=session, workspace=arena,
                runtime=collective, vocabulary_runtime=vocabulary_collective,
                markov_runtime=None, coordinator=coordinator, result_runtime=result_collective,
                block_proposal_broadcast=True,
                vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
                sampling_runtime=sampling_collective, logprob_runtime=logprob_collective,
                forwards=DSparkForwards(
                    decoder_factory, DraftScratch,
                    _CONTEXT_DFLY2 if config.is_dfly2 else _CONTEXT,
                    draft_factory,
                    None if config.is_dfly2 else PreparedMarkov,
                ),
                block_size=config.draft_block_size if config.is_dfly2 else None,
                logit_offset=1 if config.is_dfly2 else 0)

    scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group,
        ipc=core_storage.peer_storage, runtime=collective, coordinator=coordinator)
    del manifest
    from ignition.preparation import runtime_core_pb2 as _pb2

    modes = serving_modes(config.dspark, config.mtp_only)
    has_terminal_prefill = hasattr(_pb2, "TERMINAL_PREFILL") and weights.config.decoder_start is not None
    terminal_prefill_count = sum(1 for capacity in config.prefill_capacities if capacity > 128) if has_terminal_prefill else 0
    count = (len(modes) * (prefill_graph_count(config.prefill_capacities, scoring)
                           + terminal_prefill_count
                           + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + len(config.packed_speculative_shapes)
             + (len(config.batch_capacities) if False in modes else 0))
    count += len(PATCH_CAPACITIES) if vision_state is not None else 0
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            nonlocal catalog_previous
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                                              packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, scoring):
                for capacity in capacities:
                    variants = (
                        (("prefill", True, False), ("terminal_prefill", False, True))
                        if has_terminal_prefill and kind == "prefill" and capacity > 128
                        else ((kind, False, True),)
                    )
                    for graph_kind, encoder_only, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                        storage = prefill_storage if mode == "prefill" else decoder_storage
                        if graph_kind == "scored_prefill":
                            storage = scored_storage
                        scratch[name] = storage.rows(capacity, rows)
                        decoder = decoder_factory(mode_weights, tables, scratch[name], metadata[name], pool,
                            mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            runtime=prefill_collective if mode == "prefill" and capacity >= 512 else collective,
                            suffix_runtime=collective if mode == "prefill" and capacity >= 512 else None,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator, session=session, name=name, workspace=arena,
                            encoder_only=encoder_only)
                        batch = PreparedBatch(inputs, requests, metadata[name], mode=mode, shard=shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill if vision_state is not None and mode == "prefill" else None,
                            )
                        ctx_factory = (
                            (PreparedDFly2Context if graph_kind == "scored_prefill" else _CONTEXT_DFLY2)
                            if config.is_dfly2 else
                            (PreparedContext if graph_kind == "scored_prefill" else _CONTEXT)
                        )
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=ctx_factory,
                            sample=sample)
                        fields = (*forward_inputs, "vision_token_indices", "vision_feature_slot") if mode == "prefill" and vision_state is not None else forward_inputs
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)
        confidence = _prepare_speculation_catalog(config, speculation, add=add, buffers=buffers,
            forward_inputs=forward_inputs,
            host_allocate=core_storage.host_allocate, device=device)
        if vision_state is not None:
            vision_max = VisionScratch.allocate(max(PATCH_CAPACITIES), device, hidden=5120)
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                vision_storage[capacity] = vision_max.rows(capacity)
                encoder = PreparedVision(weights.vision, vision_storage[capacity], vision_inputs,
                    session=session, workspace=arena, name=name)
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, logits_dtype=torch.float32,
                    workspace=arena)
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)
    transient.close()
    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        progress(f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
                 f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
                 f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        progress(f"Graph operand allocation by operation: {catalog_bytes}")
    def materialize():
        if feature_pool is not None:
            feature_pool.materialize()
        pool.clear_for_preparation()

    if feature_pool is not None:
        feature_pool.release_backing()
    try:
        with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
            tuning = session.tune(show_progress=progress is not None and rank == 0,
                                  console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        if speculation is not None:
            speculation.release_examples()
        metadata.clear()
        scratch.clear()
        examples.clear()
        vision_max = vision_storage = None
        prefill_storage = decoder_storage = scored_storage = storage = decoder = batch = None
        arena.release_preparation()
        release_unused()
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=collective, coordinator=coordinator, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision"))
    finally:
        if feature_pool is not None:
            feature_pool.materialize()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)
    free, total = torch.cuda.mem_get_info(device)
    assets = {role: {"path": str(path)}
        for role, path in (("tokenizer", metadata_path / "tokenizer.json"),)}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot.name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_profile="deepseek_row_major" if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool, image_slots=config.image_concurrency,
            page_tokens=PAGE_TOKENS, draft_lag=0 if config.dspark else None, rows=None,
            embedding_tables=range(len(tables.sources)))}
    memory = {"rank": rank, "world_size": shard.world_size, "device": config.devices[rank],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights.allocated_bytes, "mapped_host_bytes": 0,
        "expert_scale_compression": config.expert_scale_compression,
        "mla_compute_mode": config.mla_compute_mode,
        "row_shard_prefill": config.row_shard_prefill,
        "row_shard_attention": config.row_shard_attention,
        "speculative_method": config.speculative_method,
        "draft_body_quantization": config.draft_body_quantization,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": config.vocabulary_parallel_sampling,
        "target_logits_dtype": "float32",
        "draft_logits_dtype": "bfloat16" if config.dspark else None,
        "offloaded_bytes": sum(tables.partition(ordinal, shard.rank).rows * 264
                               for ordinal in range(len(tables.sources))),
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "indexer_query_rows": INDEXER_QUERY_ROWS,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder}
    if scoring is not None:
        memory.update(scoring.memory_report())
    memory["draft_prefix_selection"] = config.draft_prefix_selection
    if config.dspark:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(config.packed_speculative_shapes))
    disposable = [tables.buffers()]
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
    weight_components = ("embedding", "norm", "head", "vision", "draft")
    if weights.replicated_attention is not None:
        weight_components += ("replicated_attention",)
    model = PreparedModel(rebuild_weights=declare_weights(weights, components=weight_components), device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges(disposable), *completion.zero_ranges()),
        export_events=tables.events(),
        embedding_catalog=tables.resident_catalog(),
        core_data=tables if rank == 0 else None,
        resources=(scoring, weights, tables, pool, requests, inputs, admission, commands, forwards,
            compiled, stream, graph_pool, session,
            collective, prefill_collective, vocabulary_collective, draft_vocabulary_collective, result_collective, sampling_collective, logprob_collective, kv_collective, coordinator, speculation, confidence,
            vision_state, vision_inputs, vision_prefill, feature_pool),
        close_resources=tuple(dict.fromkeys(c for c in
            (scoring, sampling_collective, logprob_collective, result_collective, prefill_collective, kv_collective, vocabulary_collective, draft_vocabulary_collective, collective) if c is not None)))
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    return model
