"""Exercise the Glimmer 1.5 decoder and both media paths with a small HF checkpoint."""

import base64
import io
import json
import math
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

import av
import requests
from PIL import Image

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    popen_launch_server,
)
from sglang_tpu.testing.utils.server_test_suite import (
    chip_pin_for_test,
    chip_url_for_test,
    resolve_tpu_model_path,
)

register_tpu_ci(
    est_time=300,
    suite="stage-b-test-tpu-4-v7",
    chips=1,
    labels=["singlehost", "muse-glimmer-1.5", "smoke", "compile", "multimodal"],
)

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"


def _tiny_checkpoint(path: Path):
    """Keep the shipped tokenizer, processor and one local/global decoder cycle."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    files = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "processor_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ]
    source = resolve_tpu_model_path(MODEL)
    if source == MODEL:
        source = snapshot_download(MODEL, revision=REVISION, allow_patterns=files)
    for filename in files:
        shutil.copyfile(Path(source) / filename, path / filename)

    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    text = config["text_config"]
    text.update(
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=4,
        num_hidden_layers=4,
        max_position_embeddings=4096,
        sliding_window=256,
        layer_types=text["layer_types"][:4],
        layer_rope_theta=text["layer_rope_theta"][:4],
    )
    config["vision_config"].update(
        hidden_size=384,
        intermediate_size=1024,
        num_attention_heads=4,
        num_hidden_layers=2,
        layer_types=["window_attention", "full_attention"],
    )
    config.update(out_hidden_size=1536, projector_hidden_size=512)
    config_path.write_text(json.dumps(config))
    # Exercise the real HF weight names, fused QKV packing and projection widths.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        model = MuseGlimmerForConditionalGeneration(
            MuseGlimmerConfig.from_pretrained(path)
        )
    save_file(model.bfloat16().state_dict(), path / "model.safetensors")


def _media_part(kind, video_frames, index):
    buffer = io.BytesIO()
    size = (112, 56)
    if kind == "image":
        # Use distinct pixels so the embedding cache cannot collapse a batch.
        Image.new("RGB", size, (255, 30 * index, 0)).save(buffer, format="PNG")
        mime = "image/png"
    else:
        with av.open(buffer, "w", format="mp4") as container:
            stream = container.add_stream("mpeg4", rate=2)
            stream.codec_context.width, stream.codec_context.height = size
            for i in range(video_frames):
                color = (10 * i % 256, 0, 21)
                frame = av.VideoFrame.from_image(Image.new("RGB", size, color))
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        mime = "video/mp4"
    url = f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode()
    key = kind + "_url"
    return {"type": key, key: {"url": url}}


class TestGlimmer15(CustomTestCase):
    online_fp8 = False

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if os.environ.get("SGLANG_TPU_USE_LIVE_SERVER") == "1":
            cls.url = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
            info = requests.get(f"{cls.url}/server_info", timeout=30)
            info.raise_for_status()
            if (info.json()["quantization"] == "fp8") != cls.online_fp8:
                raise unittest.SkipTest("Live server uses the other precision")
        else:
            root = tempfile.TemporaryDirectory()
            cls.addClassCleanup(root.cleanup)
            _tiny_checkpoint(Path(root.name))
            cls.url = chip_url_for_test()
            env, pin_args = chip_pin_for_test()
            env["SGLANG_PLATFORM"] = os.environ.get("SGLANG_PLATFORM", "tpu")
            quant_args = []
            if cls.online_fp8:
                env["SGLANG_FP8_IGNORED_LAYERS"] = (
                    "self_attn,vision_tower,vision_adapter,vision_projection,lm_head"
                )
                env["SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL"] = "1"
                quant_args = [
                    "--quantization",
                    "fp8",
                    "--tpu-fp8-runtime",
                    "channelwise",
                    "--mm-attention-backend",
                    "sdpa",
                ]
            process = popen_launch_server(
                root.name,
                cls.url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                env=env,
                device="tpu",
                other_args=[
                    "--device",
                    "tpu",
                    "--tp-size",
                    "1",
                    "--dtype",
                    "bfloat16",
                    "--grammar-backend",
                    "none",
                    "--kv-cache-dtype",
                    "bfloat16",
                    "--page-size",
                    "64",
                    "--context-length",
                    "2048",
                    "--max-total-tokens",
                    "4096",
                    "--chunked-prefill-size",
                    "256",
                    "--max-prefill-tokens",
                    "256",
                    "--max-running-requests",
                    "1",
                    "--disable-radix-cache",
                    "--enable-multimodal",
                    "--enable-torch-compile",
                    "--torch-compile-max-bs",
                    "1",
                    "--tpu-compile-bs",
                    "1",
                    "--tpu-compile-tokens",
                    "64",
                    "256",
                    *quant_args,
                    *pin_args,
                ],
            )
            cls.addClassCleanup(kill_process_tree, process.pid)
        models = requests.get(f"{cls.url}/v1/models", timeout=30)
        models.raise_for_status()
        cls.model = models.json()["data"][0]["id"]

    # Each image contributes (112 / 28) * (56 / 28) = 8 tokens. The two
    # temporal groups contribute 2 tokens each after 4x spatial compression.
    def test_text(self):
        self._check_chat(())

    def test_image(self):
        self._check_chat(("image",), image_tokens=8)

    def test_six_images(self):
        self._check_chat(("image",) * 6, image_tokens=48)

    def test_video(self):
        self._check_chat(("video",), video_tokens=4)

    def test_mixed(self):
        self._check_chat(("video", "image"), image_tokens=8, video_tokens=4)

    def test_mixed_across_prefill_chunks(self):
        # Timestamped groups straddle both the 256 and 512 token boundaries.
        usage = self._check_chat(
            ("video", "image"), image_tokens=8, video_tokens=80, video_frames=80
        )
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        self.assertGreater(usage["prompt_tokens"] - cached, 512)

    def _check_chat(self, media, image_tokens=0, video_tokens=0, video_frames=4):
        content = [_media_part(kind, video_frames, i) for i, kind in enumerate(media)]
        content.append({"type": "text", "text": "Which color do you see?"})
        response = requests.post(
            f"{self.url}/v1/chat/completions",
            json={
                "model": self.model,
                # Always exercise prefill, even when reusing a live server.
                "cache_salt": uuid.uuid4().hex,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
                "max_tokens": 3,
                "logprobs": True,
                "ignore_eos": True,
            },
            timeout=300,
        )
        response.raise_for_status()
        body = response.json()
        self.assertEqual(body["usage"]["completion_tokens"], 3)
        logprobs = body["choices"][0]["logprobs"]["content"]
        self.assertEqual(len(logprobs), 3)
        self.assertTrue(all(math.isfinite(item["logprob"]) for item in logprobs))
        details = body["usage"].get("prompt_tokens_details") or {}
        self.assertEqual(details.get("image_tokens", 0), image_tokens)
        self.assertEqual(details.get("video_tokens", 0), video_tokens)
        return body["usage"]


class TestGlimmer15Fp8(TestGlimmer15):
    online_fp8 = True


if __name__ == "__main__":
    unittest.main()
