# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation policy for the Qwen 3.8 operator catalog."""

from ignition.preparation.tuning import RecordedPreparationSession


def preparation_session(*, device, checkpoint, namespace=None, coordinator=None, headroom_bytes=0,
                        benchmark_storage=None, compile_workers=None, tuning_replica=None, autotune_effort="default",
                        native_dense_activations=False, deterministic_output=False, lock_gpu_clocks=False):
    policy = "qsa16-gdn-auto-dense-mxfp8-auto-vision-nvfp4-a16-moe-a4-route-fp32"
    if deterministic_output:
        policy = f"{policy}-deterministic"
    return RecordedPreparationSession(
        device=device, checkpoint=checkpoint, compile_workers=compile_workers, tuning_replica=tuning_replica,
        autotune_effort=autotune_effort, lock_gpu_clocks=lock_gpu_clocks,
        native_dense_activations=native_dense_activations, deterministic_output=deterministic_output,
        namespace=namespace, coordinator=coordinator,
        headroom_bytes=headroom_bytes, benchmark_storage=benchmark_storage,
        workload_schema="qwen38-active-operators-v1",
        numerical_policy=policy,
        search_limits={
            "bf16_projection": "all eligible b12x backends and rows_per_tile configurations",
            "mxfp8_projection": "BF16 or quantized activations with eligible b12x projection configurations",
            "qsa": "fixed attention_splits=16; eligible direct-KV warp configurations",
            "gdn_prefill": (
                "FP32 sequential_k1 recurrence (bit-exact with decode)"
                if deterministic_output
                else "auto recurrence policy; sequential and chunk_parallel algorithms, k_split, v_split, stages, segment_tokens, and window_tiles remain tunable"
            ),
            "operator_scratch": "one arena sized to the complete candidate envelope",
        },
    )
