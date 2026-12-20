# Muse Glimmer 1.5 on Blackhole

This recipe serves [Meta’s 30B checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
on four Blackhole chips using libtt, the SGLang TPU plugin and torch_tpu 0.3.
It compiles the text decoder and runs the variable-size vision encoder eagerly.
Use a fresh Python 3.12 environment with this checkout's TPU dependencies and
the libtt wheel built from [94492ddc](https://github.com/pcmoritz/libtt/commit/94492ddcf298fb518c85242bd896abe1b8144652).

## Serve

From the repository root, with the environment active, run

```sh
unset TT_VISIBLE_DEVICES TT_MESH_GRAPH_DESC_PATH TPU_LIBRARY_PATH
HOST=127.0.0.1 PORT=30000 python -m benchmark.tpu.launch_server \
  --config recipe/configs/muse_glimmer_15/blackhole.py
```

The recipe pins the checkpoint revision. To use a local copy, set `MODEL` to
the snapshot directory including the tokenizer, processor and chat template.
Add `--dry-run` to inspect the resolved command. Wait for `/health` to return
HTTP 200 before sending requests.

The loader quantizes the BF16 decoder MLP weights to FP8 once, with one scale
per output channel. Keep `self_attn` in `SGLANG_FP8_IGNORED_LAYERS` so the
fused BF16 QKV projection replicates Glimmer's two KV heads across four
ranks. The vision path, KV cache and output head also stay in BF16.

The context limit of 10,240 tokens includes media, timestamps, reasoning and
the response. Requests share a 16,384-token KV cache. The server prefills one
request at a time in chunks of up to 512 tokens and decodes up to four at once.

## Send media

In another terminal, run the client from the same checkout. With no files, it
generates a blue video and a red image and asks for the two colors in order.

```sh
python benchmark/tpu/recipe/configs/muse_glimmer_15/chat.py
```

For a short MP4, a PNG or JPEG, or both, pass the corresponding options.

```sh
python benchmark/tpu/recipe/configs/muse_glimmer_15/chat.py \
  --video clip.mp4 --image still.png --prompt "When does this scene appear?"
```

The client sends inline data URLs to `/v1/chat/completions`. It uses
`reasoning_effort="low"` for short answers. The server processes sampled
video frames with timestamps and ignores audio.

## Check the integration

Run the CPU tests with pytest and hardware plugin auto-detection disabled.

```sh
SGLANG_PLUGINS=none python -m pytest -q test/registered/unit/models/test_muse_glimmer_15.py
```

To check a running instance with the registered server tests, run

```sh
SGLANG_TPU_USE_LIVE_SERVER=1 BASE_URL=http://127.0.0.1:30000 \
  python -m pytest -q test/registered/tpu/e2e/test_tpu_muse_glimmer_15_singlehost.py::TestGlimmer15Fp8
```

The tests check text, images, video, mixed prompts, media token counts and
finite log probabilities. By default the test file launches reduced randomly
initialized checkpoints on one TPU for BF16 and online FP8. Use the real
checkpoint and the color check above to verify the content of answers.
