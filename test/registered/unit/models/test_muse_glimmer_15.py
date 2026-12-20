"""Glimmer vision geometry, temporal sampling and prompt placement, on CPU."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from sglang.srt.configs.muse_glimmer import MuseGlimmerConfig, MuseGlimmerVisionConfig
from sglang.srt.configs.muse_glimmer_processing import (
    MuseGlimmerImageProcessor,
    MuseGlimmerProcessor,
    MuseGlimmerVideoProcessor,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.muse_glimmer import (
    MuseGlimmerDecoderLayer,
    MuseGlimmerVisionModel,
    muse_glimmer_bilinear_pos_embed_lookup,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.executor import MultimodalProcessorExecutor
from sglang.srt.multimodal.processors.muse_glimmer import MuseGlimmerMultimodalProcessor
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _decoder_config():
    return MuseGlimmerConfig(
        vocab_size=512,
        bos_token_id=0,
        eos_token_id=1,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["full_attention"],
        no_rope_layers=[0],
    )


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_online_fp8_preserves_replicated_kv(rank, monkeypatch):
    monkeypatch.setenv("SGLANG_FP8_IGNORED_LAYERS", "self_attn")
    config = _decoder_config()
    with get_parallel().override(tp_size=4, tp_rank=rank):
        layer = MuseGlimmerDecoderLayer(
            config, 0, quant_config=Fp8Config(), prefix="model.layers.0"
        )
        attn = layer.self_attn
        assert not attn.unfused_qkv
        assert isinstance(attn.qkv_proj.quant_method, UnquantizedLinearMethod)
        assert isinstance(attn.o_proj.quant_method, UnquantizedLinearMethod)
        assert isinstance(attn.output_gate_proj.quant_method, UnquantizedLinearMethod)
        assert isinstance(layer.mlp.gate_up_proj.quant_method, Fp8LinearMethod)
        assert isinstance(layer.mlp.down_proj.quant_method, Fp8LinearMethod)

        # Q is sharded four ways. Adjacent ranks share each K and V head.
        q = torch.arange(64 * 64, dtype=torch.float32).view(64, 64)
        k, v = q[:32] + 4096, q[:32] + 8192
        weight = attn.qkv_proj.weight
        weight.weight_loader(weight, q, "q")
        weight.weight_loader(weight, k, "k")
        weight.weight_loader(weight, v, "v")
        expected = torch.cat(
            [q.chunk(4)[rank], k.chunk(2)[rank // 2], v.chunk(2)[rank // 2]]
        )
        torch.testing.assert_close(weight, expected.to(weight.dtype))


@pytest.mark.parametrize("serialized,ignored", [(False, "mlp"), (True, "self_attn")])
def test_unfused_quantization_still_rejects_replicated_kv(
    serialized, ignored, monkeypatch
):
    monkeypatch.setenv("SGLANG_FP8_IGNORED_LAYERS", ignored)
    config = Fp8Config(is_checkpoint_fp8_serialized=serialized)
    with get_parallel().override(tp_size=4, tp_rank=0):
        with pytest.raises(ValueError, match="unfused q/k/v"):
            MuseGlimmerDecoderLayer(
                _decoder_config(), 0, quant_config=config, prefix="model.layers.0"
            )


@pytest.mark.parametrize("use_ij", [False, True])
def test_non_square_position_embeddings(use_ij):
    # The original checkpoint samples a transposed grid. 1.5 uses row-major IJ.
    grid = torch.tensor([[2, 2, 6]])
    table = torch.arange(16, dtype=torch.float32)
    indices, weights = muse_glimmer_bilinear_pos_embed_lookup(grid, 4, use_ij)
    actual = (table[indices] * weights).sum(0)
    h, w = (2, 6) if use_ij else (6, 2)
    coords = F.affine_grid(torch.eye(2, 3)[None], (1, 1, h, w), align_corners=False)
    expected = F.grid_sample(table.view(1, 1, 4, 4), coords, align_corners=False)
    torch.testing.assert_close(actual, expected.flatten().repeat(2))


@pytest.mark.parametrize("ratio", [-1, 0, 2, 5])
def test_invalid_compression(ratio):
    with pytest.raises(ValueError, match="positive perfect square"):
        MuseGlimmerVisionConfig(video_compression_ratio=ratio)


@pytest.mark.parametrize("disable_grouping", [False, True])
@pytest.mark.parametrize("widths", [(56,), (56, 56), (56, 84, 56)])
def test_image_patches_preserve_order_and_temporal_copies(disable_grouping, widths):
    generator = torch.Generator().manual_seed(12)
    images = [torch.rand(3, 28, w, generator=generator) for w in widths]
    processor = MuseGlimmerImageProcessor(
        do_resize=False, do_rescale=False, do_normalize=False
    )
    result = processor(
        images=images, disable_grouping=disable_grouping, return_tensors="pt"
    )
    patches = torch.cat(
        [F.unfold(image, kernel_size=14, stride=14).T for image in images]
    )
    torch.testing.assert_close(result.pixel_values, patches.repeat(1, 2))
    assert result.pixel_values.is_contiguous()
    assert result.image_grid_thw.tolist() == [[1, 2, w // 14] for w in widths]


@pytest.mark.parametrize("width", [4, 6])
def test_batched_vision_matches_independent_images(width, monkeypatch):
    from sglang.srt.layers.attention import vision

    # Exercise both the native grid and a batch containing multiple windows.
    monkeypatch.setattr(
        vision, "apply_rotary_pos_emb", vision.apply_rotary_pos_emb_native_eager
    )
    config = MuseGlimmerVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_hidden_layers=2,
        attention_types=["window_attention", "full_attention"],
        pos_emb_height=4,
        pos_emb_width=4,
        patch_size=2,
        use_ij_pos_encoding=True,
    )
    with (
        get_context().override_server_args(mm_attention_backend="sdpa"),
        get_parallel().override(
            tp_group=None, tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0
        ),
        torch.random.fork_rng(devices=[]),
        torch.inference_mode(),
    ):
        torch.manual_seed(71)
        tower = MuseGlimmerVisionModel(config)
        for parameter in tower.parameters():
            torch.nn.init.uniform_(parameter, -0.2, 0.2)
        grid = torch.tensor([[1, 4, 4], [1, 4, width]])
        pixels = torch.randn(16 + 4 * width, 24)
        together = tower(pixels, grid)
        separate = torch.cat(
            [tower(pixels[:16], grid[:1]), tower(pixels[16:], grid[1:])]
        )
        torch.testing.assert_close(together, separate)


def test_legacy_defaults():
    config = MuseGlimmerVisionConfig()
    assert config.use_ij_pos_encoding is False
    assert config.video_compression_ratio == 1


@pytest.mark.parametrize("pool", [1, 2])
def test_pool_before_pixel_shuffle(pool):
    # Compare to independent NCHW operations. Pooling must never mix frames.
    frames = torch.arange(2 * 4 * 8 * 3).float().view(2, 4, 8, 3)
    actual = MuseGlimmerVisionModel.pixel_shuffle(
        SimpleNamespace(merge_size=2),
        frames.flatten(0, 2),
        torch.tensor([[2, 4, 8]]),
        pool,
    )
    pooled = F.avg_pool2d(frames.permute(0, 3, 1, 2), pool)
    expected = F.pixel_unshuffle(pooled, 2).permute(0, 2, 3, 1).flatten(0, 2)
    torch.testing.assert_close(actual, expected)


def test_video_grid_must_support_pool_and_merge():
    with pytest.raises(ValueError, match="divisible by 4"):
        MuseGlimmerVisionModel.pixel_shuffle(
            SimpleNamespace(merge_size=2),
            torch.zeros(24, 3),
            torch.tensor([[1, 4, 6]]),
            2,
        )


def test_vision_chunks_preserve_group_boundaries_and_order():
    def encode(x, grid, pool_factor):
        assert pool_factor == 2
        assert grid.prod() == x.shape[0]
        return x

    tower = SimpleNamespace(_forward_chunk=Mock(side_effect=encode))
    pixels = torch.arange(5 * 64 * 64 + 32).view(-1, 1)
    grid = torch.tensor([[5, 64, 64], [1, 4, 8]])
    output = MuseGlimmerVisionModel.forward(tower, pixels, grid, 2)
    assert [c.args[1].tolist()[0] for c in tower._forward_chunk.call_args_list] == [
        [4, 64, 64],
        [1, 64, 64],
        [1, 4, 8],
    ]
    torch.testing.assert_close(output, pixels)


@pytest.mark.parametrize("count,expected", [(1, [0, 0]), (16, [0, 5, 10, 15])])
def test_decoder_frame_sampling(count, expected):
    decoder = Mock(frame_shape=(56, 112), avg_fps=4.0)
    decoder.__len__ = Mock(return_value=count)
    decoder.get_frames_at.side_effect = lambda ids: torch.tensor(
        ids, dtype=torch.uint8
    )[:, None, None, None].expand(-1, 56, 112, 3)
    processor = MuseGlimmerVideoProcessor(
        video_compression_ratio=4, num_frames=4, do_rescale=False, do_normalize=False
    )
    pixels, grid, times = processor.preprocess_video(decoder)
    decoder.get_frames_at.assert_called_once_with(expected)
    assert times == [i / 4 for i in expected[::2]]
    assert grid.tolist() == [[len(expected) // 2, 4, 8]]
    assert (
        pixels.view(-1, 32, 2, 3, 14, 14)[:, 0, :, 0, 0, 0].flatten().tolist()
        == expected
    )


def test_predecoded_odd_frame_padding_and_normalization():
    frames = torch.zeros(3, 3, 56, 112, dtype=torch.uint8)
    frames[1] = 255
    frames[2] = 128
    pixels, grid, times = MuseGlimmerVideoProcessor(
        video_compression_ratio=4
    ).preprocess_video(frames)
    assert grid.tolist() == [[2, 4, 8]]
    assert times == [0, 1]
    patches = pixels.view(2, 32, 2, -1)
    assert torch.all(patches[0, :, 0] == -1)
    assert torch.all(patches[0, :, 1] == 1)
    torch.testing.assert_close(patches[1, :, 0], patches[1, :, 1])


@pytest.mark.parametrize("ratio", [1, 4, 16])
def test_image_delimiters_are_outside_the_patch_run(ratio):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    vocab = {"<|patch|>": 0, "<|image_start|>": 1, "<|image_end|>": 2}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab=vocab)),
        additional_special_tokens=list(vocab),
    )
    processor = MuseGlimmerProcessor(
        tokenizer=tokenizer,
        image_processor=MuseGlimmerImageProcessor(),
        video_processor=MuseGlimmerVideoProcessor(video_compression_ratio=ratio),
    )
    result = processor.replace_image_token(
        {"image_grid_thw": torch.tensor([[1, 4, 8]])}, 0
    )
    expected = [0] * 8
    if ratio > 1:
        expected = [1, *expected, 2]
    assert tokenizer.encode(result, add_special_tokens=False) == expected


class _Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"Time: 0.0s": [10], "Time: 1.0s": [11]}[text]


def _media():
    handler = MuseGlimmerMultimodalProcessor.__new__(MuseGlimmerMultimodalProcessor)
    handler.image_token_id, handler.video_token_id = 1, 2
    (
        handler.vid_start_token_id,
        handler.vid_end_token_id,
        handler.vid_frame_separator_token_id,
    ) = 3, 4, 5
    handler.merge_size, handler.video_compression_ratio = 2, 4
    processor = SimpleNamespace(
        tokenizer=_Tokenizer(),
        image_start_token_id=12,
        image_end_token_id=13,
        video_processor=MuseGlimmerVideoProcessor(),
        image_processor=MuseGlimmerImageProcessor(),
    )
    image = Image.new("RGB", (112, 56), "red")
    data = SimpleNamespace(
        images=[image], videos=[[image] * 4], input_ids=torch.tensor([7, 2, 8, 1, 9])
    )
    return handler, processor, data


def test_worker_expands_mixed_media_in_prompt_order():
    handler, processor, data = _media()
    pool = MultimodalProcessorExecutor(lambda: processor, max_workers=1)
    try:
        output = asyncio.run(pool.run(handler._preprocess_video_and_build_output, data))
    finally:
        pool.shutdown()
    assert output.input_ids == [7, 3, 10, 2, 2, 5, 11, 2, 2, 4, 8, 12] + [1] * 8 + [
        13,
        9,
    ]
    video, image = output.mm_items
    assert video.modality == Modality.VIDEO
    assert video.offsets == [(3, 4), (7, 8)]
    assert video.video_grid_thw.tolist() == [[2, 4, 8]]
    assert image.modality == Modality.IMAGE
    assert image.offsets == [(12, 19)]
    torch.testing.assert_close(video.feature[:32], image.feature.bfloat16())


@pytest.mark.parametrize("ids", [[1], [2], [1, 2, 2], [1, 1, 2]])
def test_reject_mismatched_placeholders(ids):
    handler, processor, data = _media()
    data.input_ids = ids
    with pytest.raises(ValueError, match="placeholders"):
        handler._preprocess_video_and_build_output(data, processor=processor)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
