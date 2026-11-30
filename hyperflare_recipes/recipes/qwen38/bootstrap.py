# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the complete Qwen graph catalog before starting native serving."""

from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass, field, fields as dataclass_fields, replace
from pathlib import Path

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
)

from ignition.parameters import (
    MixedPrefillParameters,
    PromptLogprobsParameters,
    VisionParameters,
)
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.preparation.tuning import with_autotune_effort

from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.preparation.collectives import (
    CollectivePreparation,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    create_result_broadcast_runtime,
    create_roce_runtime,
)
from ignition.components.capacity import speculative_token_capacity, batch_capacities, request_capacity, serving_modes
from ignition.components.sampling import AdmissionBuffers
from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
from ignition.preparation.capture import capture_forwards
from .contract import prepare as prepare_contract
from ignition.preparation.contract import history_region
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import device_memory_info
from ignition.preparation.deferred import deferred_mode
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation.frontend import annotated_template_asset, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from .checkpoint_schema import (
    FRONTEND_SHA256,
    MODEL_ID,
    REVISION,
)
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.selection import BenchmarkSelection
from ignition.progress import phase

from .recipe import Qwen38Parameters, RECIPE
from .attention import QSAState, RotaryTables
from .decoder import DecoderScratch, ModelWeights, PreparedDecoder
from .decoder_state import DecoderInputs, PreparedDecoderState, PreparedResume
from .maintenance import PreparedMaintenance
from .ple import PLETable
from .sampling import DeviceRequestState
from .state import (
    HybridStateLayout,
    HybridStatePool,
    StateTransferMetadata,
)
from .tuning import preparation_session
from .vision import PreparedVision, VisionScratch
from ignition.preparation.bootstrap import BasePreparationConfig


# Prefill chunks of at least this many tokens all-reduce through the copy-engine ring.
_DMA_PREFILL_TOKENS = 1024


def _default_parameters() -> Qwen38Parameters:
    return Qwen38Parameters(
        max_concurrency=4,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=None,
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    )


def _chat_template_asset(snapshot: Path) -> dict:
    """Annotate the checkpoint's chat template using the matching bundled patch."""
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    assets_dir = Path(__file__).with_name("assets")
    for patch_path in sorted(assets_dir.glob("chat_template*.patch.json")):
        if json.loads(patch_path.read_text())["source_sha256"] == digest:
            return annotated_template_asset(source, patch_path)
    return annotated_template_asset(source, assets_dir / "chat_template.patch.json")


def _terminal_prefill_capacities(prefill_capacities: tuple[int, ...], *, has_terminal_op: bool) -> tuple[int, ...]:
    """Select chunk capacities that split into non-terminal prefill and terminal_prefill graphs."""
    if not has_terminal_op or not prefill_capacities or prefill_capacities[-1] < 512:
        return ()
    return (prefill_capacities[-1],)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Qwen38Parameters = field(default_factory=_default_parameters)
    device: int = 0
    devices: tuple[int, ...] | None = None
    # Each rank's host when ranks run on separate hosts; devices are then host-local ordinals.
    hosts: tuple[str, ...] | None = None
    pages: int | None = None
    benchmark_selection: BenchmarkSelection | None = None
    draft_snapshot: Path | None = None
    strict_frontend_hashes: bool = True

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def force_moe_decode_a16(self) -> bool:
        return self.parameters.force_moe_decode_a16

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def packed_verification(self) -> bool:
        return bool(self.parameters.speculation and self.parameters.speculation.packed_verification)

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
        return self.parameters.deterministic

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def shard_hyperconnections(self) -> bool:
        return self.parameters.shard_hyperconnections

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str:
        if self.parameters.speculation is None or self.parameters.speculation.method is None:
            return "mtp"
        return self.parameters.speculation.method

    def __post_init__(self):
        if not isinstance(self.parameters, Qwen38Parameters):
            raise TypeError("Qwen3.8 PreparationConfig requires Qwen38Parameters")
        if self.mtp_only and (not self.mtp
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError("draft head quantization must be nvfp4 or mxfp8")
        if self.draft_body_quantization not in (None, "nvfp4"):
            raise ValueError("draft body quantization must be nvfp4")
        if self.lm_head_quantization not in (None, "int8-block32"):
            raise ValueError("LM head quantization must be int8-block32")
        if self.lm_head_quantization is not None and self.prompt_logprobs:
            raise ValueError("--lm-head-quantization cannot accompany --prompt-logprobs")
        if (
            self.online_mxfp8
            or self.draft_head_quantization is not None
            or self.draft_body_quantization is not None
        ) and (not self.mtp or self.speculative_method != "dflash2"):
            raise ValueError("Flash Next online MXFP8 and draft quantization require DFlash2")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("Qwen3.8 expert scale compression must be None or 'csf'")
        if self.speculative_method not in ("mtp", "dflash2"):
            raise ValueError("speculative method must be mtp or dflash2")
        if self.mtp and self.speculative_method == "dflash2":
            if self.draft_snapshot is None:
                raise ValueError("DFlash2 preparation requires its pinned draft checkpoint")
            if self.mixed_prefill:
                raise ValueError("DFlash2 requires separate prefill and verification graphs")

        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if self.devices is not None and (
                not isinstance(self.devices, tuple) or len(self.devices) not in (1, 2, 4)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or len(set(zip(self.hosts or ("",) * len(self.devices), self.devices))) != len(self.devices)
                or any(type(device) is not int or device < 0 for device in self.devices)):
            raise ValueError("tensor parallelism requires one, two or four distinct CUDA devices")
        if self.hosts is not None and self.devices is None:
            raise ValueError("ranks on separate hosts require their devices")
        if self.force_moe_decode_a16:
            if self.mixed_prefill:
                raise ValueError("force_moe_decode_a16 requires separate prefill and decode graphs")
            if (640 // len(self.devices or (self.device,))) % 64:
                raise ValueError("force_moe_decode_a16 requires rank-local expert intermediate width divisible by 64")
        if self.shard_hyperconnections and len(self.devices or (self.device,)) < 2:
            raise ValueError("--shard-hyperconnections requires tensor parallelism")
        request_capacity(self.max_active)
        for name in ("device", "context", "prefill_chunk_size", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if self.device < 0 or not 64 <= self.context <= 262144 or self.context % 64:
            raise ValueError("device must be nonnegative and context must be 64-aligned in [64,262144]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        if self.pages is not None and (type(self.pages) is not int or self.pages <= 0):
            raise ValueError("explicit page capacity must be a positive integer")
        if type(self.stream_overlap) is not bool:
            raise TypeError("stream_overlap must be a boolean")
        if type(self.mixed_prefill) is not bool:
            raise TypeError("mixed_prefill must be a boolean")
        if type(self.language_model_only) is not bool:
            raise TypeError("language_model_only must be a boolean")
        if type(self.strict_frontend_hashes) is not bool:
            raise TypeError("strict_frontend_hashes must be a boolean")
        if self.language_model_only and self.image_concurrency:
            raise ValueError("language_model_only requires zero image concurrency")
        world_size = 1 if self.devices is None else len(self.devices)
        minimum_snapshot = (RECIPE.speculative_methods["dflash2"].ranks[world_size].state_row_bytes
            if self.mtp and self.speculative_method == "dflash2" else
            HybridStateLayout.build(speculative_tokens=7 if self.mtp else 0, world_size=world_size).row_bytes)
        if self.snapshot_budget_bytes < minimum_snapshot or self.headroom_bytes < 0:
            raise ValueError("snapshot budget requires at least one state row; headroom must be nonnegative")
        widths = self.speculative_widths
        if (not isinstance(widths, tuple) or not widths or widths[0] != 1
                or any(type(width) is not int or not 1 <= width <= 8 for width in widths)
                or tuple(sorted(set(widths))) != widths):
            raise ValueError("speculative widths must be an increasing subset of 1 through 8 including one")
        if self.speculative_fixed_width is not None and (
                type(self.speculative_fixed_width) is not int or self.speculative_fixed_width not in widths):
            raise ValueError("fixed verification width must belong to the prepared catalog")
        selection = self.benchmark_selection
        if selection is not None:
            if (not self.mtp and not selection.prefill_chunk) or self.prompt_logprobs or self.mixed_prefill:
                raise ValueError("benchmark preparation requires speculative unscored text graphs")
            if not selection.prefill_chunk:
                if not self.mtp or self.speculative_method != "dflash2":
                    raise ValueError("Qwen3.8 round and study benchmarks require --speculative-method dflash2")
                widths = selection.selected_study_widths if selection.speculation_study else (selection.width,)
                if any(width > 8 for width in widths):
                    raise ValueError("Qwen3.8 benchmark supports verification width 8")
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
        _ = self.speculative_round_shapes

    @property
    def preparation_pages(self):
        # One prefill chunk plus partial and verification-boundary pages for each row.
        pages = self.pages if self.pages is not None else self.prefill_chunk_size // 64 + 2 * self.request_capacity
        if self.benchmark_selection is not None:
            pages = max(pages, self.benchmark_selection.physical_pages(64))
        return pages

    @property
    def preparation_state_rows(self):
        # Null row, live request rows, and disjoint snapshot destinations for tuning and capture.
        return 1 + 2 * self.request_capacity

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def batch_capacities(self):
        return batch_capacities(self.max_active)

    @property
    def decode_tokens(self):
        if self.benchmark_selection is not None and self.benchmark_selection.speculation_study:
            return self.benchmark_selection.width
        return max((packed for _, _, packed in self.speculative_round_shapes), default=self.request_capacity)

    @property
    def decode_samples(self):
        samples = max((batch * width for batch, width, _ in self.speculative_round_shapes), default=self.request_capacity)
        if self.benchmark_selection is not None and self.benchmark_selection.speculation_study:
            return max(samples, self.benchmark_selection.width)
        return samples

    @property
    def token_capacity(self):
        return max(self.prefill_chunk_size,
                   self.decode_tokens if self.mtp else self.request_capacity,
                   max((p + (b - 1) * w for _, b, w, p in self.mixed_shapes), default=0))

    @property
    def mixed_shapes(self):
        from ignition.components.capacity import mixed_shapes

        if not self.mixed_prefill:
            return ()
        modes = serving_modes(self.mtp, self.mtp_only)
        return tuple((enabled, b, w, p) for enabled in modes
            for b, w, p in mixed_shapes(self.max_active, self.prefill_chunk_size,
                                        self.speculative_widths if enabled else (1,),
                                        self.speculative_token_capacity if enabled else None))

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        from ignition.components.capacity import parallel_speculative_shapes, speculative_shapes

        if not self.mtp:
            return ()
        if self.benchmark_selection is not None:
            if self.benchmark_selection.speculation_study:
                return ((1, 8, 8),)
            return self.benchmark_selection.speculative_round_shapes
        if self.packed_verification and self.speculative_method == "dflash2":
            return parallel_speculative_shapes(
                self.max_active, self.speculative_widths, self.speculative_token_capacity,
                self.speculative_graph_budget or 64, fixed_width=self.speculative_fixed_width,
            )
        return tuple(
            (batch, width, batch * width)
            for batch, width in speculative_shapes(
                self.max_active, self.speculative_widths, self.speculative_token_capacity
            )
        )

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if self.benchmark_selection is not None or (self.packed_verification and self.speculative_method == "dflash2"):
            return tuple(sorted({(batch, width) for batch, width, _ in self.speculative_round_shapes}))
        from ignition.components.capacity import speculative_shapes

        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        from ignition.components.capacity import prefill_capacities

        return prefill_capacities(self.prefill_chunk_size)

    @property
    def completion_token_capacity(self):
        return max((width for _, width, _ in self.speculative_round_shapes), default=1) if self.mtp else 1


def _draft_headers_sha256(snapshot):
    if snapshot is None:
        return None
    path = Path(snapshot)
    if not path.is_dir():
        return None
    if not ((path / "model.safetensors.index.json").is_file() or (path / "model.safetensors").is_file()):
        return None
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    indexed = inspect_indexed_checkpoint(path)
    digest = hashlib.sha256()
    for shard in indexed.shards:
        digest.update(shard.path.encode() + b"\0" + bytes.fromhex(shard.header_sha256))
    return digest.hexdigest()


def _identity(manifest, world_size=1, *, config=None, draft_config=None):
    sources = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(Path(__file__).parent.glob("*.py"))}
    components = Path(__file__).parents[2] / "components"
    sources.update({f"components/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(components.glob("*.py"))})
    value = {"checkpoint": REVISION, "headers": manifest.headers_sha256,
             "config": manifest.metadata_sha256["config.json"], "recipe": sources, "kv_dtype": "float8_e4m3fn", "page_size": 64, "world_size": world_size}
    if config is not None:
        value["arithmetic"] = dict(native_dense_activations=config.native_dense_activations,
            force_moe_decode_a16=config.force_moe_decode_a16,
            shard_hyperconnections=config.shard_hyperconnections,
            expert_scale_compression=config.expert_scale_compression)
        if config.language_model_only:
            value["language_model_only"] = True
        if config.lm_head_quantization is not None:
            value["lm_head_quantization"] = config.lm_head_quantization
        if config.deterministic:
            value["deterministic"] = True
        value["draft"] = None
        if config.mtp:
            inherited_draft_body = "mxfp8" if config.online_mxfp8 else None
            effective_draft_body = (
                inherited_draft_body if config.draft_body_quantization is None else config.draft_body_quantization
            )
            value["draft"] = dict(
                method=config.speculative_method,
                online_mxfp8=config.online_mxfp8,
                draft_head_quantization=config.draft_head_quantization,
                **({} if effective_draft_body == inherited_draft_body
                   else {"draft_body_quantization": effective_draft_body}),
            )
            if draft_config is not None:
                from .draft_config import REPOSITORY, REVISION as draft_revision

                draft_info = dict(repository=REPOSITORY, revision=draft_revision, config=draft_config.text)
                draft_headers = _draft_headers_sha256(config.draft_snapshot)
                if draft_headers is not None:
                    draft_info["headers"] = draft_headers
                value["draft"].update(draft_info)
            if config.benchmark_selection is not None and config.benchmark_selection.selected_study_widths:
                value["speculation_study_blocks"] = config.benchmark_selection.selected_study_widths
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _benchmark_state(buffers, state, cache, requests, speculation, study_owners, *, pages):
    snapshot = {name: tensor for name, tensor in buffers.items() if name != "state_pool"}
    snapshot["state_pool"] = state.backing[:int(state.memory_capacity[0].item())]
    for layer, value in cache.items():
        for name in ("main_k_cache", "main_v_cache", "compressed_k_cache"):
            snapshot[f"cache.{layer}.{name}"] = getattr(value, name)[:pages]
        for name in ("raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions"):
            snapshot[f"cache.{layer}.{name}"] = getattr(value, name)
    snapshot.update((f"request.{item.name}", getattr(requests, item.name)) for item in dataclass_fields(requests))
    if speculation is not None:
        snapshot.update((f"speculation.rng.{item.name}", getattr(speculation.rng, item.name))
                        for item in dataclass_fields(speculation.rng))
        snapshot["speculation.previous_accepted"] = speculation.previous_accepted
        if hasattr(speculation, "generation"):
            snapshot["speculation.generation"] = speculation.generation
            snapshot["speculation.offset"] = speculation.offset
        else:
            snapshot["speculation.draft_rng_generation"] = speculation.draft_rng_generation
            snapshot["speculation.draft_rng_offset"] = speculation.draft_rng_offset
    for width, study_owner in study_owners.items():
        snapshot.update((f"study{width}.rng.{item.name}", getattr(study_owner.rng, item.name))
                        for item in dataclass_fields(study_owner.rng))
        snapshot[f"study{width}.previous_accepted"] = study_owner.previous_accepted
        snapshot[f"study{width}.generation"] = study_owner.generation
        snapshot[f"study{width}.offset"] = study_owner.offset
    return snapshot


def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    return prepare_model(snapshot, config, progress=progress, compile_decoder=config.compile_decoder,
                         rank=rank, group=group, core_storage=core_storage)


@torch.no_grad()
def prepare_model(snapshot: Path, config: PreparationConfig | None = None, *, progress=None,
                  compile_decoder: bool = True, rank: int = 0, group=None, core_storage=None) -> PreparedModel:
    config = PreparationConfig() if config is None else config
    transient = contextlib.ExitStack()
    try:
        prepared = _prepare_model(snapshot, config, progress=progress, compile_decoder=compile_decoder,
            rank=rank, group=group, core_storage=core_storage, transient=transient)
    except BaseException as error:
        try:
            transient.close()
        except BaseException as cleanup_error:
            error.add_note(f"transient allocation scope cleanup failed: {cleanup_error!r}")
        raise
    else:
        transient.close()
        return prepared


@with_autotune_effort
def _prepare_model(snapshot: Path, config: PreparationConfig | None = None, *, transient,
                   progress=None, compile_decoder: bool = True, rank: int = 0,
                   group=None, core_storage=None) -> PreparedModel:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

    from .vision_state import (
        PreparedEmbeddingInjection,
        PreparedVisionGeneration,
        PreparedVisionHandoff,
        VisionFeatureState,
        VisionInputs,
    )

    def report(message):
        if progress is not None:
            progress(message)

    config = PreparationConfig() if config is None else config
    has_vision = not config.language_model_only
    shard = TensorParallelShard(rank, 1 if config.devices is None else len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("tensor parallel preparation requires an established control group")
    device = torch.device("cuda", config.device if config.devices is None else config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        inspect_kwargs = {}
        if config.language_model_only:
            inspect_kwargs["language_model_only"] = True
        if not config.strict_frontend_hashes:
            inspect_kwargs["strict_frontend_hashes"] = False
        manifest = inspect_qwen38_checkpoint(snapshot, **inspect_kwargs)
    # Loading, construction and tuning free most of what they allocate; a transient core pool returns
    # that memory to the device once tuning completes, before compiled forwards are bound.
    if core_storage is not None:
        transient.enter_context(core_storage.transient())
    nvfp4_dense = (
        not config.deterministic
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
        and torch.cuda.get_device_properties(device).multi_processor_count <= 64
    )
    weights = ModelWeights.load(manifest, device, progress=progress, shard=shard,
        shard_hyperconnections=config.shard_hyperconnections,
        force_moe_decode_a16=config.force_moe_decode_a16,
        expert_scale_compression=config.expert_scale_compression,
        language_model_only=config.language_model_only,
        nvfp4_dense=nvfp4_dense)
    if torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
    mtp_weights = None
    has_mtp = config.mtp and config.speculative_method == "mtp"
    has_dflash = config.mtp and config.speculative_method == "dflash2"
    draft_config = draft_weights = draft_head = draft_embedding = None
    if has_mtp:
        from .mtp_weights import MTPWeights

        mtp_weights = MTPWeights.load(manifest, device,
            embedding_weight=weights.tree.model.language_model.embed_tokens.weight,
            lm_head_weight=weights.tree.lm_head.weight, progress=progress, shard=shard,
            shard_hyperconnections=config.shard_hyperconnections)
    if has_dflash:
        from .draft_config import load as load_draft_config
        from hyperflare_recipes.components.dflash2_weights import DraftWeights

        draft_config = load_draft_config(config.draft_snapshot)
        draft_weights = DraftWeights.load(config.draft_snapshot, draft_config, device, shard,
                                          progress=progress, online_mxfp8=config.online_mxfp8,
                                          body_quantization=config.draft_body_quantization)
        if torch.cuda.get_device_properties(device).is_integrated:
            from ignition.preparation.checkpoint import inspect_indexed_checkpoint
            from ignition.preparation.host_memory import release_page_cache

            release_page_cache(inspect_indexed_checkpoint(config.draft_snapshot).shard_paths)
        from .dflash import draft_embedding as rank_draft_embedding

        draft_embedding = rank_draft_embedding(weights.tree.model.language_model.embed_tokens.weight, shard)
        if config.draft_head_quantization is not None:
            from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

            head = weights.tree.lm_head.weight
            if head.dtype != torch.bfloat16:
                raise ValueError("draft head conversion requires BF16 checkpoint vocabulary weights")
            converters = {"mxfp8": mxfp8_draft_head, "nvfp4": nvfp4_draft_head}
            draft_head = converters[config.draft_head_quantization](head)
    if config.lm_head_quantization == "int8-block32":
        from hyperflare_recipes.components.int8_projection import int8_block32_lm_head

        head = weights.tree.lm_head.weight
        if head.dtype != torch.bfloat16:
            raise ValueError("INT8 block-32 LM head conversion requires BF16 checkpoint vocabulary weights")
        quantized_head = int8_block32_lm_head(head)
        weights.tree.lm_head.weight = torch.nn.Parameter(
            torch.empty_like(head, device="meta"), requires_grad=False
        )
        weights = replace(weights, lm_head_weight=quantized_head)
        del head
    host_storage = {} if core_storage is None else {"host_allocator": core_storage.host_allocate}
    table = PLETable.load(manifest, device, tokens=config.token_capacity, progress=progress, **host_storage)
    sample_rows = config.decode_samples if config.mtp else config.request_capacity
    sample_rows += bool(config.mixed_shapes)
    draft_rows = config.request_capacity * draft_config.block_size if has_dflash else 0
    vocabulary_rows = max(sample_rows, draft_rows)
    hidden_rows = (max(sample_rows, draft_rows, min(config.token_capacity, draft_config.attention.window))
                   if has_dflash else 0)
    coordinator = CollectivePreparation(group) if group is not None else None
    ipc = None if core_storage is None else core_storage.peer_storage
    collective = prefill_collective = vocabulary_collective = hidden_gather_collective = result_collective = shortlist_gather_collective = None
    qsa_decode_gather_collective = qsa_prefill_gather_collective = None
    reduction_width = 10240 if config.shard_hyperconnections else 2560
    result_layouts = ()
    if group is not None:
        slots_capacity = config.request_capacity
        result_layouts = (dict(sampled=((slots_capacity,), torch.int64), valid=((slots_capacity,), torch.bool),
                               maximum=((slots_capacity,), torch.float32), mass=((slots_capacity, 1), torch.float32)),)
        if config.mtp:
            from hyperflare_recipes.components.draft_sampling import (
                PreparedDraftBlockBroadcast,
                PreparedDraftDistribution,
            )
            from hyperflare_recipes.components.speculation import SpeculativeAcceptance

            max_width = max(config.speculative_widths)
            result_layouts += (SpeculativeAcceptance.broadcast_layout(slots_capacity, max_width),)
            if max_width > 1:
                result_layouts += (
                    PreparedDraftDistribution.broadcast_layout(slots_capacity),
                    PreparedDraftBlockBroadcast.broadcast_layout(slots_capacity, max_width - 1),
                )
    if coordinator is not None and coordinator.spans_hosts:
        from ignition.components.collectives import packed_broadcast_layout

        # Ranks on separate Sparks reduce and gather through one RoCEnante runtime: decode rows
        # one-shot, prefill chunks through the pipelined two-shot path.
        result_bytes = max((packed_broadcast_layout(layout.values())[1] for layout in result_layouts), default=0)
        collective = prefill_collective = vocabulary_collective = result_collective = create_roce_runtime(group, device,
            max_tokens=max(config.request_capacity, vocabulary_rows, hidden_rows), pipe_tokens=config.token_capacity, hidden_size=reduction_width,
            gather_bytes=max(vocabulary_rows * (248320 // shard.world_size) * 2,
                             hidden_rows * (2560 // shard.world_size) * 2,
                             (result_bytes + 15) // 16 * 16), core_storage=core_storage, ring=config.roce_ring, ring_open=config.roce_chain)
        hidden_gather_collective = collective if has_dflash else None
        shortlist_gather_collective = collective if has_dflash else None
    elif group is not None:
        collective = create_all_reduce_runtime(group, device, max_tokens=max(config.token_capacity, draft_rows), hidden_size=reduction_width, ipc=ipc)
        if config.prefill_chunk_size >= _DMA_PREFILL_TOKENS:
            prefill_collective = create_dma_all_reduce_runtime(
                group, device, max_tokens=config.prefill_chunk_size, hidden_size=reduction_width, ipc=ipc
            )
        vocabulary_collective = create_all_gather_runtime(group, device, max_rows=vocabulary_rows, columns=248320, ipc=ipc)
        result_collective = create_result_broadcast_runtime(group, device, layouts=result_layouts, ipc=ipc)
        if has_dflash:
            hidden_gather_collective = create_all_gather_runtime(group, device,
                max_rows=hidden_rows, columns=2560, ipc=ipc)
            shortlist_top_k = draft_config.text["dflash_config"]["selector_top_k"]
            shortlist_cols = ((shortlist_top_k * 4 + 63) // 64) * 64
            shortlist_gather_collective = create_all_gather_runtime(group, device,
                max_rows=draft_rows, columns=shortlist_cols * shard.world_size, ipc=ipc)
        if shard.world_size in (2, 4):
            qsa_decode_max_rows = min(128, max(config.request_capacity,
                config.decode_tokens if config.mtp else config.request_capacity))
            if config.context % (64 * shard.world_size) == 0 and qsa_decode_max_rows > 0:
                qsa_decode_gather_collective = create_all_gather_runtime(
                    group, device, max_rows=qsa_decode_max_rows, columns=2048 * shard.world_size, ipc=ipc
                )
            if config.prefill_chunk_size >= 512 and config.prefill_chunk_size % (32 * shard.world_size) == 0:
                qsa_prefill_gather_collective = create_all_gather_runtime(
                    group, device,
                    max_rows=config.prefill_chunk_size // shard.world_size,
                    columns=1024 * shard.world_size, ipc=ipc,
                )
    collectives = dict(runtime=collective, vocabulary_runtime=vocabulary_collective, coordinator=coordinator)
    draft_headers = _draft_headers_sha256(config.draft_snapshot) if has_dflash else None
    session = preparation_session(
        compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
        native_dense_activations=config.native_dense_activations, deterministic_output=config.deterministic,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device, checkpoint=REVISION, coordinator=coordinator,
        namespace={"config": manifest.metadata_sha256["config.json"], "headers": manifest.headers_sha256, "world_size": shard.world_size,
                   "shard_hyperconnections": config.shard_hyperconnections,
                   "force_moe_decode_a16": config.force_moe_decode_a16,
                   "expert_scale_compression": config.expert_scale_compression,
                   "speculative_method": config.speculative_method,
                   "online_mxfp8": config.online_mxfp8, "draft_head_quantization": config.draft_head_quantization,
                   **({"draft_headers": draft_headers} if draft_headers is not None else {}),
                   **({"draft_body_quantization": config.draft_body_quantization}
                      if config.draft_body_quantization is not None else {}),
                   **({"lm_head_quantization": config.lm_head_quantization}
                      if config.lm_head_quantization is not None else {}),
                   **({"deterministic": True} if config.deterministic else {}),
                   **({"language_model_only": True} if config.language_model_only else {})},
        headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
    session.__enter__()
    graphs, studies, observers = {}, {}, None
    try:
        with phase(progress, "Allocate model state"):
            speculative_tokens = 7 if config.mtp else 0
            layout = HybridStateLayout.build(speculative_tokens=speculative_tokens, world_size=shard.world_size, draft_config=draft_config)
            snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
            slots = config.request_capacity
            # Verification commits into each request's live row, so a request holds one row.
            state_rows = snapshots + slots
            state = HybridStatePool.allocate(state_rows + 1, device,
                speculative_tokens=speculative_tokens, world_size=shard.world_size, storage=core_storage,
                backed_slots=(min(state_rows + 1, config.preparation_state_rows) if core_storage is not None else None),
                draft_config=draft_config)
            register_benchmark_state(
                session, next(iter(state.gdn.values())).recurrent,
                storage=state.backing, restore=state.reset_for_preparation,
            )
            requests = DeviceRequestState.allocate(device, capacity=slots)
            sampling_workspace = None
            inputs = DecoderInputs.allocate(device, context=config.context, tokens=config.token_capacity, capacity=slots)
            pack_ba = any("in_proj_qkvzba" in layer.attention for layer in weights.layers)
            scratch = DecoderScratch.allocate(config.token_capacity, device, sample_rows=sample_rows,
                world_size=shard.world_size,
                hyperconnection_lowrank=320 // shard.world_size if config.shard_hyperconnections else 320,
                pack_ba=pack_ba)
            workspaces = ScratchArena(device, overlap=config.stream_overlap)
            rotary = RotaryTables.allocate(weights.tree.config.text_config, config.context, device)
            cache = {index: QSAState.allocate(pages=1, slots=slots + 1, device=device, draft_tokens=speculative_tokens, kv_heads=max(1, 2 // shard.world_size))
                     for index in (*range(3, 48, 4), *((48,) if has_mtp else ()))}
            page_bytes = sum(sum(getattr(value, name).nbytes for name in
                ("main_k_cache", "main_v_cache", "compressed_k_cache")) for value in cache.values())
            planned_pages = minimum_across_ranks(torch.cuda.mem_get_info(device)[1] // page_bytes, group)
            admission = AdmissionBuffers.allocate(device, vocab_size=248320, capacity=slots)
            transfer = StateTransferMetadata.allocate(slots, device)
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            sequence = torch.zeros(1, dtype=torch.int64, device=device)
            table.sequence = sequence
            from ignition.components.readiness import ReadinessTimings
            table.timings = ReadinessTimings.allocate(frame, 1)
            completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
            features = (
                VisionFeatureState.allocate(device, capacity=slots, image_slots=config.image_concurrency,
                    feature_slot=inputs.vision_feature_slot)
                if has_vision else None
            )
            vision_inputs = VisionInputs.allocate(device) if has_vision else None
            vision_scratch = {}
            buffers = {**inputs.buffers(), **table.buffers(), **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
                **{f"state_{name}": getattr(transfer, name) for name in transfer.__dataclass_fields__},
                **({} if vision_inputs is None else {name: getattr(vision_inputs, name) for name in vision_inputs.__dataclass_fields__}),
                "frame_index": frame, "submission_sequence": sequence, **completion.buffers(),
                "sampling_grammar_mask": requests.grammar_mask, "state_pool": state.backing, "memory_capacity": state.memory_capacity}
            functions, signatures, decoders, owners = {}, {}, [], []
            speculation = None
            study_owners = {}
            study_widths = (
                config.benchmark_selection.selected_study_widths
                if config.benchmark_selection is not None
                else ()
            )
            if config.mtp:
                if has_dflash:
                    from .dflash import SpeculativePreparation
                    draft_options = dict(draft_weights=draft_weights, draft_config=draft_config, draft_head=draft_head,
                                         draft_embedding=draft_embedding, gather_runtime=hidden_gather_collective,
                                         result_runtime=result_collective, shortlist_runtime=shortlist_gather_collective,
                                         qsa_gather_runtime=qsa_decode_gather_collective,
                                         block_proposal_broadcast=True, shortlist_only=True)
                else:
                    from .speculative_model import SpeculativePreparation
                    draft_options = dict(mtp_weights=mtp_weights, result_runtime=result_collective,
                                         qsa_gather_runtime=qsa_decode_gather_collective)

                speculation = SpeculativePreparation(weights=weights, **draft_options,
                    pool=state, requests=requests, inputs=inputs, scratch=scratch, workspaces=workspaces,
                    rotary=rotary, cache=cache, table=table, session=session, completion=completion,
                    frame=frame, sequence=sequence, context=config.context,
                    prefill_capacity=config.token_capacity, max_cache_pages=planned_pages,
                    sampling_workspace=sampling_workspace,
                    verification_width=max(config.speculative_widths), **collectives)
                buffers.update(speculation.buffers())
                if has_dflash and study_widths:
                    for study_width in study_widths:
                        study_owners[study_width] = SpeculativePreparation(weights=weights, **draft_options,
                            pool=state, requests=requests, inputs=inputs, scratch=scratch, workspaces=workspaces,
                            rotary=rotary, cache=cache, table=table, session=session, completion=completion,
                            frame=frame, sequence=sequence, context=config.context,
                            prefill_capacity=config.token_capacity, max_cache_pages=planned_pages,
                            sampling_workspace=sampling_workspace,
                            study_width=study_width, **collectives)
        scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group, ipc=ipc,
            runtime=collective, coordinator=coordinator)
        prefill_sizes = config.prefill_capacities
        batch_sizes = config.batch_capacities
        prefill_only = False
        vision_capacities = (16384, 4096, 1024, 256) if has_vision else ()
        if config.benchmark_selection is not None:
            prefill_sizes = config.benchmark_selection.prefill_capacities(config.prefill_chunk_size)
            batch_sizes = config.benchmark_selection.batches
            prefill_only = bool(config.benchmark_selection.prefill_chunk)
            vision_capacities = ()
        graph_modes = (
            (config.mtp,)
            if config.benchmark_selection is not None
            else serving_modes(config.mtp, config.mtp_only)
        )
        terminal_capacities = _terminal_prefill_capacities(
            prefill_sizes, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
        )
        maintenance_modes = ("init",) if prefill_only else ("init", "restore", "snapshot")
        round_shapes = config.speculative_round_shapes if speculation is not None else ()
        graph_count = (len(vision_capacities)
                       + len(graph_modes) * (prefill_graph_count(prefill_sizes, scoring)
                                             + len(terminal_capacities)
                                             + (len(maintenance_modes) + (0 if prefill_only else 1)) * len(batch_sizes))
                       + (len(batch_sizes) if False in graph_modes and not prefill_only else 0)
                       + len(round_shapes)
                       + len(config.mixed_shapes))
        with phase(progress, "Construct graph catalog", total=graph_count) as stage:
            def add(name, function, kind, batch, tokens, fields, *, enabled=None, prefill_capacity=0, packed=0):
                if kind == "scored_prefill":
                    function = PreparedScoredPrefill(function, requests, inputs)
                    fields = (*fields, "prompt_target_tokens")
                functions[name] = function
                signatures[name] = GraphSignature(kind, batch, tokens, tuple(fields), speculation_enabled=enabled,
                                                  prefill_capacity=prefill_capacity, packed_token_capacity=packed)
                stage.update(advance=1)

            if vision_capacities:
                vision_fields = (*vision_inputs.__dataclass_fields__, "vision_feature_slot")
                for capacity in vision_capacities:
                    s = vision_scratch[capacity] = VisionScratch.allocate(capacity, device)
                    handoff = PreparedVisionHandoff(vision_inputs, features, requests, s.output, completion, frame, sequence,
                                                   pixels=s.patches)
                    handoff.prepare()
                    with torch.device("meta"):
                        module = Qwen4ExpVisionModel(weights.tree.config.vision_config)
                    module.eval().requires_grad_(False)
                    encoder = PreparedVision(module, s, handoff.metadata, weights.vision, session=session,
                        name=f"vision{capacity}", projection_workspace=workspaces,
                        attention_workspace=workspaces)
                    handoff.functional()
                    encoder.functional(session=session)
                    add(f"vision{capacity}", PreparedVisionGeneration(handoff, encoder), "vision", 1, capacity, vision_fields)
                    owners.extend((handoff, encoder))

            base_input_fields = tuple(
                name for name in inputs.buffers()
                if has_vision or name not in ("vision_token_indices", "vision_feature_slot")
            )
            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                forward_fields = (*base_input_fields, "sampling_grammar_mask",
                                  *(("draft_page_tables",) if enabled and has_mtp else ()))
                modes = prefill_modes(prefill_sizes,
                    () if enabled or prefill_only else reversed(batch_sizes), scoring)
                for kind, mode, capacities in modes:
                    for capacity in capacities:
                        variants = (
                            (("prefill", False), ("terminal_prefill", True))
                            if kind == "prefill" and capacity in terminal_capacities
                            else ((kind, True),)
                        )
                        for graph_kind, sample in variants:
                            rows = 1 if mode == "prefill" else capacity
                            name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                            metadata = PreparedDecoderState(inputs, requests, state, tokens=capacity, rows=rows, mode=mode,
                                maintain_draft_state=enabled and has_mtp)
                            s = scratch.rows(capacity, rows)
                            injection = None
                            if mode == "prefill" and features is not None:
                                injection = PreparedEmbeddingInjection(features, requests, inputs.vision_token_indices[:capacity],
                                    inputs.row_slot_ids, inputs.row_generations, inputs.query_lengths, inputs.live_rows,
                                    s.embedding, rows=rows)
                                injection.prepare()
                            decoder_collectives = (
                                {**collectives, "runtime": prefill_collective, "barrier_runtime": collective}
                                if prefill_collective is not None and mode == "prefill" and capacity >= _DMA_PREFILL_TOKENS
                                else dict(collectives)
                            )
                            if (mode == "prefill" and qsa_prefill_gather_collective is not None
                                    and capacity >= 512 and capacity % (32 * shard.world_size) == 0):
                                decoder_collectives.update(
                                    qsa_gather_runtime=qsa_prefill_gather_collective, qsa_shard_mode="row"
                                )
                            elif mode == "decode" and qsa_decode_gather_collective is not None and capacity <= 128:
                                decoder_collectives.update(
                                    qsa_gather_runtime=qsa_decode_gather_collective, qsa_shard_mode="group"
                                )
                            decoder = PreparedDecoder(weights, s, metadata, cache, rotary, table, workspaces,
                                completion, frame, sequence, session=session, name=name,
                                embedding_injection=injection, max_cache_pages=planned_pages,
                                sampling_workspace=sampling_workspace, result_runtime=result_collective,
                                scoring=scoring if graph_kind == "scored_prefill" else None,
                                sample=sample, **decoder_collectives)
                            # Retain speculative prefill absorption on non-terminal chunks so
                            # classic MTP Layer-48 KV and DFlash2 draft KV rings remain complete
                            # at any dynamically selected prefix checkpoint cut.
                            if enabled:
                                forward = speculation.prefill(decoder, name)
                                if has_mtp:
                                    forward.functional(session=session)
                            else:
                                from .decoder import PreparedDecoderForward
                                decoder.functional(session=session)
                                decoder.release_outputs()
                                forward = PreparedDecoderForward(decoder)
                            add(name, forward, graph_kind, rows,
                                capacity if mode == "prefill" else 1,
                                forward_fields, enabled=enabled)
                            decoders.append(decoder)

            if speculation is not None:
                if round_shapes:
                    forward_fields = (*base_input_fields, "sampling_grammar_mask",
                                      *(("draft_page_tables",) if has_mtp else ()))
                    fields = (*forward_fields, *(name for name in speculation.buffers() if name != "draft_page_tables"))
                    for batch, width, packed in sorted(round_shapes, key=lambda shape: (shape[2], shape[0]), reverse=True):
                        if has_dflash:
                            name = f"speculative{batch}x{width}p{packed}"
                            operation = speculation.round(batch, width, name, target_token_capacity=packed)
                        else:
                            name = f"speculative{batch}x{width}"
                            operation = speculation.round(batch, width, name)
                            operation.prepare()
                            operation.functional(session=session)
                        add(name, operation, "speculative", batch, width, fields, enabled=True, packed=packed)
                decoders.extend(speculation.decoders)
                owners.append(speculation)

            if config.mixed_shapes:
                from types import SimpleNamespace
                from .mixed_model import PreparedMixedRound
                from .mixed_state import MixedScratch

                mixed_scratch = MixedScratch.allocate(config.prefill_chunk_size,
                    max(b * w for _, b, w, _ in config.mixed_shapes), device, world_size=shard.world_size)
                owners.append(mixed_scratch)
                mixed_owner = speculation if speculation is not None else SimpleNamespace(
                    weights=weights, pool=state, requests=requests, inputs=inputs, scratch=scratch,
                    workspaces=workspaces, rotary=rotary, cache=cache, table=table, session=session,
                    completion=completion, frame=frame, sequence=sequence, max_cache_pages=planned_pages,
                    collectives=collectives, result_runtime=result_collective, sampling_workspace=sampling_workspace)
                for enabled, batch, width, prefill in config.mixed_shapes:
                    name = f"mixed{batch}x{width}p{prefill}" + ("" if enabled else "-no-mtp")
                    operation = PreparedMixedRound(mixed_owner, batch, width, prefill, name,
                        scratch=mixed_scratch, features=features, enabled=enabled)
                    operation.functional(session=session)
                    fields = (*base_input_fields, "sampling_grammar_mask",
                              *(speculation.buffers() if enabled else ()))
                    add(name, operation, "mixed", batch, width, fields, enabled=enabled, prefill_capacity=prefill)
                    decoders.append(operation.decoder)
                    owners.append(operation)

            state_fields = tuple(f"state_{name}" for name in transfer.__dataclass_fields__ if name != "errors")
            admission_fields = tuple(admission.__dataclass_fields__)
            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                forward_fields = (*base_input_fields, "sampling_grammar_mask",
                                  *(("draft_page_tables",) if enabled and has_mtp else ()))
                for capacity in reversed(batch_sizes):
                    if not prefill_only:
                        name = f"resume{capacity}" + suffix
                        resume = PreparedResume(inputs, requests, state, scratch.sample_hidden[:capacity],
                            scratch.logits[:capacity], weights.head_weight, completion, frame, sequence,
                            session=session, name=name, vocabulary_runtime=vocabulary_collective,
                            result_runtime=result_collective,
                            local_logits=None if scratch.local_logits is None else scratch.local_logits[:capacity],
                            coordinator=coordinator, sampling_workspace=sampling_workspace)
                        resume.functional(session=session)
                        forward = speculation.resume(resume) if enabled else resume
                        add(name, forward, "resume", capacity, 1, forward_fields, enabled=enabled)
                        owners.append(resume)
                    for mode in maintenance_modes:
                        maintenance = PreparedMaintenance(mode, requests, state, transfer, completion, frame, sequence,
                            admission_buffers=admission, forward_inputs=inputs,
                            qsa_states=tuple(value for index, value in cache.items() if index < 48), capacity=capacity,
                            speculation=speculation if enabled else None)
                        maintenance.prepare()
                        fields = state_fields + (forward_fields if mode == "snapshot" else ("request_state_rows", *admission_fields))
                        if mode == "restore":
                            fields += ("page_tables", *(("draft_page_tables",) if enabled and has_mtp else ()))
                        add(f"{mode}{capacity}" + suffix, maintenance, mode, capacity, 1, fields, enabled=enabled)
                        owners.append(maintenance)
        if study_owners:
            from ignition.bench.study import SpeculationStudy

            studies = {width: SpeculationStudy(owner, width) for width, owner in study_owners.items()}
            for owner in study_owners.values():
                decoders.extend(owner.decoders)
        for owner in (() if speculation is None else (speculation,)) + tuple(study_owners.values()):
            owner.release_examples()
        if config.mixed_shapes and speculation is None:
            mixed_owner.scratch = mixed_owner.sampling_workspace = None
        session.register_scratch(workspaces)
        with phase(progress, "Prepare and tune kernels") as stage, transient:
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        workspaces.release_preparation()
        scratch = s = None
        vision_scratch.clear()
        if config.mixed_shapes:
            owners.remove(mixed_scratch)
            mixed_scratch = None
        report(f"selected prepared kernels: {tuning['selection_counts']}")
        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
        compiled_functions = {}
        def capture_catalog(*, compile_decoder, materialize=None, label="Prepare serving graphs"):
            captured, compiled = capture_forwards(functions, signatures, session=session, device=device,
                stream=stream, pool=graph_pool, compile_decoder=compile_decoder, materialize=materialize,
                progress=progress, label=label, cache_root=config.kernel_cache,
                collective=collective, coordinator=coordinator, retain_graphs=config.retain_graphs,
                warmup_storage=core_storage)
            graphs.update(captured)
            compiled_functions.clear()
            compiled_functions.update(compiled)

        page_capacity = config.preparation_pages

        def rebind_cache(pages):
            for decoder in decoders:
                for index in range(3, 48, 4):
                    decoder.layers[index][1].rebind_pages_for_preparation(pages[index])
                decoder.qsa_states = pages
            if speculation is not None:
                speculation.rebind_pages_for_preparation(pages)
            for owner in study_owners.values():
                owner.rebind_pages_for_preparation(pages)

        if compile_decoder:
            from b12x._lib.compile_plan import compile_only_launches

            mode = deferred_mode()
            with compile_only_launches():
                rebind_cache({index: value.resize_pages_for_preparation(planned_pages if core_storage is not None else page_capacity, metadata_mode=mode)
                              for index, value in cache.items()})

        final_cache = None
        def materialize_cache():
            nonlocal final_cache
            with phase(progress, "Allocate preparation KV cache"):
                free = minimum_across_ranks(device_memory_info(device)[0], group)
                if page_capacity * page_bytes + config.headroom_bytes > free:
                    raise MemoryError("insufficient memory for preparation KV pages and configured headroom")
                if core_storage is not None:
                    final_cache = {index: value.resize_pages_for_preparation(planned_pages, storage=core_storage,
                        prefix=f"kv-{index}-", backed_pages=page_capacity) for index, value in cache.items()}
                else:
                    final_cache = {index: value.resize_pages_for_preparation(page_capacity)
                                   for index, value in cache.items()}
                report(f"{page_capacity * page_bytes / (1 << 20):.1f} MiB per GPU · {page_capacity:,} pages")
                rebind_cache(final_cache)
                for owner in owners:
                    if isinstance(owner, PreparedMaintenance):
                        owner.rebind_pages_for_preparation(final_cache)
                state.memory_capacity[1] = page_capacity

        capture_catalog(compile_decoder=compile_decoder, materialize=materialize_cache)
        for study in studies.values():
            study.capture(session=session, device=device, stream=stream, pool=graph_pool,
                compile_decoder=compile_decoder, progress=progress, cache_root=config.kernel_cache,
                retain_graphs=config.retain_graphs, materialize=state.reset_for_preparation,
                warmup_storage=core_storage)
        if config.benchmark_selection is not None:
            from ignition.bench.observations import capture_observers

            selected = {name: function for name, function in functions.items()
                        if signatures[name].kind in ("prefill", "terminal_prefill", "speculative")}
            observers = capture_observers(selected, signatures, session=session, device=device,
                stream=stream, pool=graph_pool, compile_decoder=compile_decoder,
                progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
                materialize=state.reset_for_preparation, warmup_storage=core_storage)
        session.freeze()
        if config.benchmark_selection is not None:
            state.reset_for_preparation()
            torch.cuda.synchronize(device)
        free, total = device_memory_info(device)
        memory = {"weights_bytes": weights.allocated_bytes, "ngram_request_bytes": table.mailbox.host_view.nbytes,
            "hybrid_state_bytes": state.backing.nbytes, "state_rows": state_rows,
            "preparation_state_bytes": state.backed_slots * layout.row_bytes,
            "preparation_state_rows": state.backed_slots,
            "pages": page_capacity, "page_bytes": page_bytes, "kv_bytes": page_capacity * page_bytes,
            "cached_token_capacity": page_capacity * 64, "headroom_bytes": config.headroom_bytes, "page_tokens": 64,
            "free_device_bytes": free, "total_device_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
            "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": workspaces.nbytes, "graphs": len(graphs), "tuning": tuning,
            "prefill_chunk_size": config.prefill_chunk_size, "prefill_capacities": prefill_sizes,
            "mixed_shapes": config.mixed_shapes,
            "mixed_prefill": config.mixed_prefill,
            "compiled_decoder": compile_decoder, "rank": rank, "world_size": shard.world_size,
            "shard_hyperconnections": config.shard_hyperconnections,
            "force_moe_decode_a16": config.force_moe_decode_a16,
            "expert_scale_compression": config.expert_scale_compression,
            **({"lm_head_quantization": config.lm_head_quantization}
               if config.lm_head_quantization is not None else {}),
            **({"deterministic": True} if config.deterministic else {})}
        if scoring is not None:
            memory.update(scoring.memory_report())
        if speculation is not None:
            memory.update(mtp_weights_bytes=0 if mtp_weights is None else mtp_weights.allocated_bytes,
                speculative_widths=config.speculative_widths,
                speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
                speculative_shapes=config.speculative_shapes,
                speculative_round_shapes=round_shapes,
                speculative_graph_budget=config.speculative_graph_budget,
                speculative_method=config.speculative_method,
                draft_body_quantization=config.draft_body_quantization,
                draft_head_quantization=config.draft_head_quantization,
                speculative_state_columns=8, draft_raw_ring_capacity=layout.draft_ring_capacity if has_mtp else 0,
                speculative_fixed_width=config.speculative_fixed_width)
        hashes = {"tokenizer": ("tokenizer.json", manifest.metadata_sha256.get("tokenizer.json", FRONTEND_SHA256["tokenizer.json"]))}
        active_cache = final_cache or cache
        cache_regions = [history_region(buffers, f"cache.{layer}.{name}", getattr(value, name), contract_proto.PAGED_KEY_VALUE,
            tokens_per_record=4 if name == "compressed_k_cache" else 1)
            for layer, value in active_cache.items()
            for name in ("main_k_cache", "main_v_cache", "compressed_k_cache")]
        buffers["request_pending_token"] = requests.pending_token
        server_config = {"model_id": MODEL_ID, "identity": _identity(manifest, shard.world_size, config=config, draft_config=draft_config),
            "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
            "pages": page_capacity, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": 64,
            "frontend": prepare_frontend(manifest.snapshot, eos_token_ids=[248046, 248044],
                                         image_profile="qwen" if has_vision else None),
            "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
            "model_contract": prepare_contract(signatures, buffers, state, image_slots=config.image_concurrency, page_tokens=64, draft_lag=1 if has_mtp else (0 if has_dflash else None), embedding_tables=(0,), regions=cache_regions),
            "assets": {name: {"path": str((manifest.snapshot / filename).resolve()), "sha256": digest}
                       for name, (filename, digest) in hashes.items()}}
        server_config["assets"]["chat_template"] = _chat_template_asset(manifest.snapshot)
        if speculation is not None and round_shapes:
            server_config.update(speculative_widths=config.speculative_widths,
                speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
                speculative_fixed_width=config.speculative_fixed_width)
        bench_state = (
            _benchmark_state(buffers, state, active_cache, requests, speculation, study_owners, pages=page_capacity)
            if config.benchmark_selection is not None
            else None
        )
        resources = (scoring, weights, table, session, state, requests, inputs, workspaces, rotary,
            cache, final_cache, admission, transfer, features, vision_inputs,
            functions, compiled_functions, decoders, owners, stream, graph_pool, speculation,
            study_owners, studies, observers, mtp_weights, draft_weights, draft_head, draft_config,
            collective, prefill_collective, vocabulary_collective, hidden_gather_collective, result_collective,
            shortlist_gather_collective, qsa_decode_gather_collective, qsa_prefill_gather_collective, coordinator)
        report(f"prepared {len(graphs)} graphs with {page_capacity} preparation KV pages")
        from .export import disposable_ranges

        export_zero_ranges = disposable_ranges(cache=final_cache)
        weight_roots = {'weights': weights, 'mtp': mtp_weights, 'draft': draft_weights, 'draft_head': draft_head}
        weight_components = {
            'tree.model.language_model.embed_tokens': 'embedding',
            'tree.model.language_model.hyper_connection_mixer': 'hyper-connection',
            'tree.lm_head': 'head',
            'vision': 'vision',
            'mtp': 'mtp',
            'draft': 'draft',
            'draft_head': 'head',
        }
        if weights.lm_head_weight is not None:
            weight_roots['lm_head'] = weights.lm_head_weight
            weight_components['lm_head'] = 'head'
        prepared = PreparedModel(rebuild_weights=declare_weights(weight_roots, components=weight_components, layers=('layers', 'tree.model.language_model.layers')), device=device.index, max_active=config.max_active, graphs=graphs, buffers=buffers, signatures=signatures,
            benchmark_state=bench_state, benchmark_pool=state if bench_state is not None else None,
            benchmark_requests=requests if bench_state is not None else None,
            benchmark_observers=None if observers is None else observers.observers,
            benchmark_rounds=None if bench_state is None else {name: function for name, function in functions.items()
                if signatures[name].kind == "speculative"},
            graph_resources=(() if observers is None else (observers,)),
            export_zero_ranges=(*export_zero_ranges, *(() if scoring is None else scoring.zero_ranges()), *completion.zero_ranges(),
                                *((t.data_ptr(), t.nbytes) for t in table.buffers().values())),
            export_events=table.events(), core_data=table if rank == 0 else None,
            resources=resources, server_config=server_config, memory_report=memory, session=session,
            close_resources=(table, *((scoring,) if scoring is not None else ()),
                             *tuple(runtime for runtime in (prefill_collective, hidden_gather_collective, result_collective, shortlist_gather_collective, qsa_decode_gather_collective, qsa_prefill_gather_collective)
                                    if runtime is not None and runtime is not collective),
                             *((vocabulary_collective, collective) if collective is not None else ())))
        if studies:
            from ignition.bench.study import StudyModel

            return StudyModel(prepared, studies)
        return prepared
    except BaseException:
        torch.cuda.synchronize(device)
        for graph in graphs.values():
            graph.reset()
        for study in studies.values():
            study.close()
        if observers is not None:
            observers.close()
        session.close()
        table.close()
        raise
