"""Serve Muse Glimmer 1.5 on four Blackhole chips via libtt and torch_tpu."""

from copy import deepcopy

from benchmark.tpu.recipe.configs.base import CONFIG as BASE_CONFIG

CONFIG = deepcopy(BASE_CONFIG)
CONFIG["server_args"].update(
    model_path="meta-models/Muse-Glimmer-1.5-30B",
    revision="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
    served_model_name="muse-glimmer-1.5",
    load_format="safetensors",
    tp_size=4,
    quantization="fp8",
    tpu_fp8_runtime="channelwise",
    kv_cache_dtype="bfloat16",
    enable_multimodal=True,
    mm_attention_backend="sdpa",
    reasoning_parser="muse",
    tool_call_parser="muse",
    mem_fraction_static=0.75,
    context_length=10240,
    max_total_tokens=16384,
    page_size=64,
    chunked_prefill_size=512,
    max_prefill_tokens=512,
    prefill_max_requests=1,
    max_running_requests=4,
    enable_cache_report=True,
    enable_torch_compile=True,
    torch_compile_max_bs=4,
    tpu_compile_tokens=[64, 128, 256, 512],
    tpu_compile_bs=[1, 2, 4],
    watchdog_timeout=600,
)
CONFIG["extra_args"] = ["--no-allow-local-media-files"]
CONFIG["runtime_env"].update(
    SGLANG_PLATFORM="tpu_oot",
    LIBTT_TPU_COMPAT="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="2",
    TT_METAL_OPERATION_TIMEOUT_SECONDS="120",
    TORCH_TPU_INTERNAL_XLA_OPTIONS="enable_trace=true",
    # Run the variable-size vision encoder eagerly. Compile only the decoder.
    SGLANG_TPU_VIT_PRECOMPILE_SIZES="",
    SGLANG_VLM_CACHE_SIZE_MB="256",
    SGLANG_SWA_EVICTION_INTERVAL="4096",
    # Online FP8 for MLPs only. BF16 QKV replicates Glimmer's two KV heads.
    SGLANG_FP8_IGNORED_LAYERS=(
        "self_attn,vision_tower,vision_adapter,vision_projection,lm_head"
    ),
    SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL="1",
)
