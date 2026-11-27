# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a single-GPU dense Qwen text and image graph catalog with device-resident state."""

import contextlib
from dataclasses import dataclass, field, fields as dataclass_fields, replace
from functools import partial
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_modes,
)

from hyperflare_recipes.components.dflash2 import PreparedContext
from ignition.components.capacity import (
    parallel_speculative_shapes, batch_capacities, prefill_capacities,
    request_capacity, speculative_token_capacity, serving_modes,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, RotaryBatchInputs, prepare_batch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import annotated_template_asset, prepare_frontend
from ignition.preparation import runtime_core_pb2 as contract_proto
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.selection import BenchmarkSelection
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.progress import phase

from ignition.components.vision_state import PrefillVisionInputs, VisionState
from hyperflare_recipes.recipes.qwen38.vision import PreparedVision, VisionMetadata, VisionScratch

from .config import PAGE_TOKENS
from .contract import PATCH_CAPACITIES, prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .pool import ContinuationPool, continuation_layout, page_bytes
from .vision_state import (
    FEATURES, IMAGE_TOKEN_ID, PreparedVisionGeneration, VisionInputs, vision_math_mode,
)
from .weights import ModelWeights
from .dflash import SpeculativePreparation
from .recipe import Qwen38DenseParameters, RECIPE
from ignition.parameters import VisionParameters
from ignition.preparation.bootstrap import BasePreparationConfig


def _default_parameters() -> Qwen38DenseParameters:
    return replace(
        RECIPE.parameters,
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
    )


def _terminal_prefill_capacities(prefill_capacities: tuple[int, ...], *, has_terminal_op: bool) -> tuple[int, ...]:
    """Select chunk capacities that split into non-terminal prefill and terminal_prefill graphs."""
    if not has_terminal_op or not prefill_capacities or prefill_capacities[-1] < 512:
        return ()
    return (prefill_capacities[-1],)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Qwen38DenseParameters = field(default_factory=_default_parameters)
    device: int = 0
    benchmark_selection: BenchmarkSelection | None = None
    draft_snapshot: Path | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def draft_body_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_body_quantization

    @property
    def lm_head_quantization(self) -> str | None:
        return self.parameters.lm_head_quantization

    @property
    def deterministic(self) -> bool:
        return bool(self.parameters.deterministic)

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    def __post_init__(self):
        if not isinstance(self.parameters, Qwen38DenseParameters):
            raise TypeError("Qwen 3.8 Dense PreparationConfig requires Qwen38DenseParameters")
        if self.mtp_only and (not self.mtp
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.speculative_widths and max(self.speculative_widths) > 16:
            raise ValueError("Qwen dense supports at most fifteen draft tokens")
        request_capacity(self.max_active)
        selection = self.benchmark_selection
        if type(self.image_concurrency) is not int or self.image_concurrency < 0:
            raise ValueError("image concurrency must be a non-negative integer")
        if selection is not None and self.image_concurrency:
            raise ValueError("benchmark preparation prepares text graphs only and takes no image slots")
        if self.image_concurrency:
            from ignition.components.capacity import image_capacity

            image_capacity(self.max_active, self.image_concurrency)
        if selection is not None:
            if (not self.mtp and not selection.prefill_chunk) or self.prompt_logprobs:
                raise ValueError("benchmark preparation requires speculative unscored text graphs")
            if selection.max_batch > self.max_active or (not selection.prefill_chunk and not selection.speculation_study
                    and not set(selection.selected_verification_widths) <= set(self.speculative_widths)):
                raise ValueError("benchmark shapes exceed the configured request or width capacities")
            if selection.required_context > self.context:
                raise ValueError("benchmark workload and output allowance must fit the context")
            if selection.prefill_chunk and selection.prefill_chunk != self.prefill_chunk_size:
                raise ValueError("benchmark chunk must match the prepared prefill chunk")
            if (not selection.prefill_chunk and self.speculative_token_capacity is not None
                    and selection.max_batch * selection.width > self.speculative_token_capacity):
                raise ValueError("benchmark shapes exceed the speculative token capacity")
        if not PAGE_TOKENS <= self.context <= 262144 or self.context % PAGE_TOKENS:
            raise ValueError("Qwen dense context must be 128-aligned in [128,262144]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("Qwen dense prefill chunk must be 128-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if type(self.mtp) is not bool:
            raise TypeError("MTP selection must be a boolean")
        if type(self.online_mxfp8) is not bool:
            raise TypeError("online MXFP8 selection must be a boolean")
        if self.draft_head_quantization not in (None, "mxfp8", "nvfp4"):
            raise ValueError("draft head quantization must be mxfp8 or nvfp4")
        if self.draft_head_quantization is not None and not self.mtp:
            raise ValueError("draft head quantization requires DFlash2")
        if self.draft_body_quantization not in (None, "mxfp8", "nvfp4"):
            raise ValueError("draft body quantization must be mxfp8 or nvfp4")
        if self.draft_body_quantization is not None and not self.mtp:
            raise ValueError("draft body quantization requires DFlash2")
        if self.lm_head_quantization not in (None, "int8-block32"):
            raise ValueError("LM head quantization must be int8-block32")
        if self.lm_head_quantization is not None and self.prompt_logprobs:
            raise ValueError("--lm-head-quantization cannot accompany --prompt-logprobs")
        if self.mtp and self.draft_snapshot is None:
            raise ValueError("Qwen DFlash2 preparation requires a draft checkpoint")
        parallel_speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity,
            self.speculative_graph_budget or 64, fixed_width=self.speculative_fixed_width)
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared catalog")

    @property
    def speculative_round_shapes(self):
        if self.benchmark_selection is not None:
            if self.benchmark_selection.speculation_study:
                return ((1, 8, 8),)
            return self.benchmark_selection.speculative_round_shapes
        return (parallel_speculative_shapes(self.max_active, self.speculative_widths,
            self.speculative_token_capacity, self.speculative_graph_budget or 64,
            fixed_width=self.speculative_fixed_width) if self.mtp else ())

    @property
    def speculative_shapes(self):
        return tuple(sorted({(b, w) for b, w, _ in self.speculative_round_shapes}))

    @property
    def verification_width(self):
        return max(self.speculative_widths) if self.mtp else 1

    @property
    def decode_tokens(self):
        if self.benchmark_selection is not None and self.benchmark_selection.speculation_study:
            return self.benchmark_selection.width
        return max((p for _, _, p in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def decode_samples(self):
        samples = max((b * w for b, w, _ in self.speculative_round_shapes), default=request_capacity(self.max_active))
        if self.benchmark_selection is not None and self.benchmark_selection.speculation_study:
            return max(samples, self.benchmark_selection.width)
        return samples

    @property
    def completion_token_capacity(self):
        return max((width for _, width, _ in self.speculative_round_shapes), default=1)


def session_identity(*, config, headers, draft, draft_headers, draft_block_size, study_widths,
                     online_mxfp8, draft_head_quantization, draft_body_quantization=None,
                     lm_head_quantization=None, deterministic=False, vision=None):
    """Tuning identity of one preparation.

    ``vision`` is the prepared image declaration, or ``None`` for a text-only
    preparation. A text-only identity has no ``vision`` entry and names the
    version-1 graph inputs; an image identity records its slots and patch
    capacities and names the version-2 graph inputs, which add prompt positions
    and vision graphs.
    """
    inherited_draft_body = "mxfp8" if online_mxfp8 else None
    effective_draft_body = inherited_draft_body if draft_body_quantization is None else draft_body_quantization
    return hashlib.sha256(json.dumps({
        "config": config, "headers": headers,
        "draft": draft,
        "draft_headers": draft_headers,
        "draft_block_size": draft_block_size,
        **({} if not study_widths else {"speculation_study_blocks": study_widths}),
        "online_mxfp8": online_mxfp8,
        "draft_head_quantization": draft_head_quantization,
        **({} if effective_draft_body == inherited_draft_body
           else {"draft_body_quantization": effective_draft_body}),
        **({} if lm_head_quantization is None else {"lm_head_quantization": lm_head_quantization}),
        **({} if not deterministic else {"deterministic": True}),
        **({} if vision is None else {"vision": vision}),
        "contract": ("qwen38-dense.graph-inputs.v1" if vision is None
                     else "qwen38-dense.graph-inputs.v2")}, sort_keys=True).encode()).hexdigest()


def _declared_weight_roots(weights):
    """One semantic root per decoder layer: its canonical module and prepared projections.

    A single `projections` payload would hold every layer's packed projections,
    so one layer's change would rename the whole model. Each layer's prepared
    projections are grouped with that layer instead; keys are matched by their
    declared `layers.N.` prefix here, never by native path inference.
    """
    roots = {'embedding': weights.tree.embed_tokens, 'norm': weights.tree.norm,
             'head': weights.head, 'draft': weights.draft, 'draft_head': weights.draft_head}
    vision = getattr(weights, 'vision', None)
    if vision is not None:
        roots['vision'] = vision
    components = {name: name for name in roots}
    prepared = dict(weights.projections)
    for index, layer in enumerate(weights.tree.layers):
        prefix = f'layers.{index}.'
        owned = {name: value for name, value in prepared.items() if name.startswith(prefix)}
        for name in owned:
            del prepared[name]
        group = f'layer-{index:03d}'
        roots[group] = (layer, owned)
        components[group] = group
    if prepared:
        raise ValueError(f"unassigned prepared projections: {sorted(prepared)}")
    return roots, components


@torch.no_grad()
@with_autotune_effort
def prepare(snapshot, config, *, progress=None, core_storage):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        draft_manifest = inspect_indexed_checkpoint(config.draft_snapshot) if config.mtp else None
        draft_headers = [s.header_sha256 for s in draft_manifest.shards] if draft_manifest is not None else []
    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient())
    weights = ModelWeights.load(manifest, device, progress=progress, mtp=config.mtp,
        draft_snapshot=config.draft_snapshot, online_mxfp8=config.online_mxfp8,
        draft_head_quantization=config.draft_head_quantization,
        draft_body_quantization=config.draft_body_quantization,
        lm_head_quantization=config.lm_head_quantization,
        vision=config.image_concurrency > 0)
    if torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
        if draft_manifest is not None:
            release_page_cache(draft_manifest.shard_paths)
    release_unused()
    study_widths = (() if config.benchmark_selection is None
                    else config.benchmark_selection.selected_study_widths)
    verification_width = max((config.verification_width, *study_widths))
    patches = PATCH_CAPACITIES if config.image_concurrency else ()
    layout = continuation_layout(weights.config, mtp=config.mtp,
        verification_width=verification_width, rotary_offset=bool(patches))
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete Qwen dense continuation")
    slots, blocks = request_capacity(config.max_active), config.context // PAGE_TOKENS
    shapes = config.speculative_shapes
    decode_tokens = config.decode_tokens
    state_rows = slots + snapshots
    pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    total_memory = torch.cuda.mem_get_info(device)[1]
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(weights.config, state_rows + 1, pages, device,
            mtp=config.mtp, verification_width=verification_width, rotary_offset=bool(patches),
            storage=core_storage, maximum_pages=total_memory // page_bytes(weights.config, mtp=config.mtp),
            maximum_rows=total_memory // layout.row_bytes, backed_slots=min(state_rows + 1, 1 + 2 * slots))
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = (RotaryBatchInputs if patches else BatchInputs).allocate(
            max(config.prefill_chunk_size, slots), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        coordinator = None
        identity = session_identity(config=weights.config.text,
            headers=[s.header_sha256 for s in manifest.shards],
            draft=None if weights.config.draft is None else weights.config.draft.text,
            draft_headers=draft_headers,
            draft_block_size=config.verification_width if config.mtp else None,
            study_widths=study_widths, online_mxfp8=config.online_mxfp8,
            draft_head_quantization=config.draft_head_quantization,
            draft_body_quantization=config.draft_body_quantization,
            lm_head_quantization=config.lm_head_quantization,
            deterministic=config.deterministic,
            vision=(None if not patches else {"image_slots": config.image_concurrency,
                                              "patch_capacities": patches}))
        numerical_policy = "default-deterministic" if config.deterministic else "default"
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            deterministic_output=config.deterministic,
            device=device, checkpoint=identity,
            workload_schema="qwen38-dense", numerical_policy=numerical_policy, coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        register_benchmark_state(session, pool.reserved_backing, storage=pool.reserved_backing,
                                 restore=pool.clear_for_preparation)
        arena = ScratchArena(device)
        session.register_scratch(arena)
        prefill_storage = Scratch.allocate(config.prefill_chunk_size, 1, weights.config, device)
        decode_storage = Scratch.allocate(decode_tokens, config.decode_samples, weights.config, device)
        vision_state = vision_inputs = vision_prefill = None
        if patches:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(inputs, vision_prefill, requests, image_token=IMAGE_TOKEN_ID,
                features=FEATURES, hidden=weights.config.hidden, image_slots=config.image_concurrency)
        buffers = dict(inputs.buffers(), **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers(),
            **({} if not patches else {**vision_inputs.buffers(), **vision_prefill.buffers()}))
        speculation = None
        if config.mtp and config.speculative_round_shapes:
            speculation = SpeculativePreparation(weights, pool, requests, inputs, decode_storage,
                completion=completion, frame=frame, sequence=sequence, session=session, workspace=arena,
                verification_width=config.verification_width)
        study_owners = {}
        for study_width in study_widths:
            study_owners[study_width] = SpeculativePreparation(weights, pool, requests, inputs, decode_storage,
                completion=completion, frame=frame, sequence=sequence, session=session, workspace=arena,
                study_width=study_width)
    scoring = PromptScoring.allocate(config, device, buffers, frame=frame)
    forwards, signatures = {}, {}
    prefill_sizes, batch_sizes = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    if config.benchmark_selection is not None:
        prefill_sizes = config.benchmark_selection.prefill_capacities(config.prefill_chunk_size)
        batch_sizes = config.benchmark_selection.batches
    terminal_capacities = _terminal_prefill_capacities(
        prefill_sizes, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
    )
    modes = (config.mtp,) if config.benchmark_selection is not None else serving_modes(config.mtp, config.mtp_only)
    prefill_only = config.benchmark_selection is not None and config.benchmark_selection.prefill_chunk
    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, tokens, fields, enabled, packed=0):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled, packed_token_capacity=packed)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        decode_inputs = tuple(name for name in forward_inputs if name != "prefill_positions")
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, sizes in prefill_modes(prefill_sizes, () if enabled or prefill_only else reversed(batch_sizes), scoring):
                for capacity in sizes:
                    variants = (
                        (("prefill", False), ("terminal_prefill", True))
                        if kind == "prefill" and capacity in terminal_capacities
                        else ((kind, True),)
                    )
                    for graph_kind, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        m = Metadata.allocate(capacity, rows, blocks, device)
                        scratch = (prefill_storage if mode == "prefill" else decode_storage).rows(capacity, rows)
                        prefill_vision = vision_state if mode == "prefill" else None
                        decoder = PreparedDecoder(mode_weights, scratch, m, pool, mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            vocabulary_runtime=None, coordinator=coordinator, session=session, name=name, workspace=arena,
                            vision_state=prefill_vision, sample=sample)
                        batch = prepare_batch(inputs, requests, m, mode=mode, shard=weights.shard, pool=pool,
                            validate_prefill=None if prefill_vision is None else prefill_vision.validate_prefill)
                        context = (partial(PreparedContext, runtime=None, coordinator=None,
                            compact_prefill=mode == "prefill") if enabled else None)
                        # Retain DFlash2 prefill absorption on non-terminal chunks so draft KV rings
                        # remain complete at any dynamically selected prefix checkpoint cut.
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=None,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=context, sample=sample, absorb_context=enabled)
                        fields = forward_inputs if mode == "prefill" else decode_inputs
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1,
                            (*fields, *(vision_prefill.buffers() if prefill_vision is not None else ())), enabled)
        vision_owners = ()
        if patches:
            vision_fields = (*vision_inputs.buffers(), "vision_feature_slot")
            from transformers import Qwen3_5VisionConfig, Qwen3_5VisionModel

            owners = []
            for capacity in reversed(patches):
                s = VisionScratch.allocate(capacity, device, weights.config.vision["out_hidden_size"])
                with torch.device("meta"):
                    module = Qwen3_5VisionModel(Qwen3_5VisionConfig.from_dict(weights.config.vision))
                module.eval().requires_grad_(False)
                encoder = PreparedVision(module, s, VisionMetadata.allocate(capacity, 1, device), weights.vision,
                    session=session, name=f"vision{capacity}", projection_workspace=arena, attention_workspace=arena,
                    math_mode=vision_math_mode(device))
                encoder.functional(session=session)
                add(f"vision{capacity}", PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion,
                    frame, sequence), "vision", 1, capacity, vision_fields, None)
                owners.append(encoder)
            del s
            vision_owners = tuple(owners)
        if speculation is not None:
            for batch, width, packed in sorted(config.speculative_round_shapes,
                    key=lambda shape: (shape[2], shape[0]), reverse=True):
                name = f"speculative{batch}x{width}p{packed}"
                forward = speculation.round(batch, width, name, target_token_capacity=packed)
                add(name, forward, "speculative", batch, width, decode_inputs, True, packed)
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in reversed(batch_sizes):
                if not prefill_only:
                    name = f"resume{capacity}" + suffix
                    forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                        rows=capacity, runtime=None, vocabulary_runtime=None, coordinator=coordinator,
                        session=session, name=name, activation_mode="auto", workspace=arena)
                    add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled)
                for mode in (("init",) if prefill_only else ("init", "restore", "snapshot")):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=None, coordinator=coordinator, session=session, name=name, capacity=capacity,
                        admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1,
                        (*fields, "page_tables", *commands.buffers()), enabled)
    studies = {}
    if study_owners:
        from ignition.bench.study import SpeculationStudy

        studies = {width: SpeculationStudy(owner, width)
                   for width, owner in study_owners.items()}
    for owner in (() if speculation is None else (speculation,)) + tuple(study_owners.values()):
        owner.release_examples()
    del prefill_storage, decode_storage, m, scratch
    with phase(progress, "Prepare and tune kernels") as stage, transient:
        tuning = session.tune(show_progress=progress is not None, console=stage.console)
    arena.release_preparation()
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device,
        stream=stream, pool=graph_pool, collective=None, coordinator=coordinator,
        compile_decoder=config.compile_decoder, progress=progress, cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs, materialize=pool.clear_for_preparation, warmup_storage=core_storage,
        compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "init", "restore", "snapshot", "vision"))
    for study in studies.values():
        study.capture(session=session, device=device, stream=stream, pool=graph_pool,
            compile_decoder=config.compile_decoder, progress=progress, cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs, materialize=pool.clear_for_preparation, warmup_storage=core_storage)
    observers = None
    if config.benchmark_selection is not None:
        from ignition.bench.observations import capture_observers

        selected = {name: forward for name, forward in forwards.items()
                    if signatures[name].kind in ("prefill", "terminal_prefill", "speculative")}
        observers = capture_observers(selected, signatures, session=session, device=device,
            stream=stream, pool=graph_pool, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=pool.clear_for_preparation, warmup_storage=core_storage)
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()
    assets = {role: {"path": str(snapshot / file)}
              for role, file in (("tokenizer", "tokenizer.json"),)}
    assets["chat_template"] = annotated_template_asset(
        (snapshot / "chat_template.jinja").read_bytes(), Path(__file__).parents[1] / "qwen38" / "assets" / "chat_template.patch.json")
    eos = weights.config.text["eos_token_id"]
    tokenizer = json.loads((snapshot / "tokenizer_config.json").read_text())
    eos_text = tokenizer["eos_token"]
    if isinstance(eos_text, dict):
        eos_text = eos_text["content"]
    from tokenizers import Tokenizer
    tokenizer_eos = Tokenizer.from_file(str(snapshot / "tokenizer.json")).token_to_id(eos_text)
    eos_ids = list(dict.fromkeys([*(eos if isinstance(eos, list) else [eos]), tokenizer_eos]))
    frontend = prepare_frontend(snapshot, eos_token_ids=eos_ids, image_profile="qwen" if patches else None,
        qwen_model_type="qwen3_5")
    server_config = dict(identity=identity, model_id=snapshot.name, max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size, pages=pages, state_rows=state_rows, snapshots=snapshots,
        page_tokens=PAGE_TOKENS, frontend=frontend,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(), assets=assets,
        model_contract=prepare_contract(signatures, buffers, pool, vocabulary=vocabulary,
            image_slots=config.image_concurrency))
    if config.mtp and config.speculative_round_shapes:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_fixed_width=config.speculative_fixed_width,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity))
    if config.benchmark_selection is not None:
        pages = max(pages, config.benchmark_selection.physical_pages(PAGE_TOKENS))
        core_storage.grow("KV_PAGES", pages)
        pool.memory_capacity[1] = pages
        pool.clear_for_preparation()
        server_config["pages"] = pages
        torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(rank=0, world_size=1, device=config.device, weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0, offloaded_bytes=0, continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages, page_bytes=page_bytes(weights.config, mtp=config.mtp), page_tokens=PAGE_TOKENS,
        kv_bytes=pages * page_bytes(weights.config, mtp=config.mtp), completion_output_bytes=completion.nbytes, operator_scratch_bytes=arena.nbytes, graphs=len(graphs),
        prefill_capacities=prefill_sizes, free_device_bytes=free, total_device_bytes=total,
        headroom_bytes=config.headroom_bytes, tuning=tuning, compiled_decoder=config.compile_decoder,
        speculative_shapes=shapes, speculative_round_shapes=config.speculative_round_shapes,
        speculative_graph_budget=config.speculative_graph_budget,
        graph_buffer_bytes=0, private_buffer_bytes=0,
        **({} if vision_state is None else {"vision_feature_bytes": vision_state.arena.nbytes}))
    if scoring is not None:
        memory.update(scoring.memory_report())
    state = None
    if config.benchmark_selection is not None:
        state = {name: tensor for name, tensor in buffers.items() if name != "state_pool"}
        state["state_pool"] = pool.backing[:int(pool.memory_capacity[0].item())]
        state.update((f"cache.{name}", tensor[:pages]) for name, tensor in pool.pages.items())
        state.update((f"request.{field.name}", getattr(requests, field.name)) for field in dataclass_fields(requests))
        if speculation is not None:
            state.update((f"speculation.rng.{field.name}", getattr(speculation.rng, field.name))
                         for field in dataclass_fields(speculation.rng))
            state.update({"speculation.generation": speculation.generation, "speculation.offset": speculation.offset})
    for width, study_owner in study_owners.items():
        state.update((f"study{width}.rng.{field.name}", getattr(study_owner.rng, field.name))
                     for field in dataclass_fields(study_owner.rng))
        state.update({f"study{width}.generation": study_owner.generation, f"study{width}.offset": study_owner.offset})
    roots, components = _declared_weight_roots(weights)
    prepared = PreparedModel(rebuild_weights=declare_weights(roots, components=components, layers=()), device=config.device, graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        benchmark_state=state, benchmark_pool=pool if state is not None else None,
        benchmark_requests=requests if state is not None else None,
        benchmark_observers=None if observers is None else observers.observers,
        benchmark_rounds=None if state is None else {name: forward for name, forward in forwards.items()
            if signatures[name].kind == "speculative"},
        close_resources=(() if scoring is None else (scoring,)),
        graph_resources=(() if observers is None else (observers,)),
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges([arena.tensor,
                                            [f.scratch_tensors() for f in forwards.values() if hasattr(f, "scratch_tensors")],
                                            *(() if vision_state is None else (vision_state.arena,))]),
                           *completion.zero_ranges()),
        resources=(scoring, weights, pool, requests, inputs, admission, commands, arena, forwards, compiled, stream, graph_pool, session, coordinator,
                   speculation, studies, observers, vision_state, vision_inputs, vision_prefill, vision_owners))

    if studies:
        from ignition.bench.study import StudyModel

        return StudyModel(prepared, studies)
    return prepared
