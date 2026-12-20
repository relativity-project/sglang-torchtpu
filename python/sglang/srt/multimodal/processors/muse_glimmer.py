# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""SGLang multimodal processor for Muse Glimmer (images and videos)."""

from typing import Dict, List, Union

import torch

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.muse_glimmer import MuseGlimmerForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)


class MuseGlimmerMultimodalProcessor(SGLangBaseProcessor):
    models = [MuseGlimmerForConditionalGeneration]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)

        self.image_token_id = _processor.image_token_id
        self.video_token_id = getattr(_processor, "video_token_id", None)
        self.vid_start_token_id = getattr(_processor, "vid_start_token_id", None)
        self.vid_end_token_id = getattr(_processor, "vid_end_token_id", None)
        self.vid_frame_separator_token_id = getattr(
            _processor, "vid_frame_separator_token_id", None
        )
        vision_cfg = getattr(hf_config, "vision_config", None)
        self.merge_size = int(getattr(vision_cfg, "merge_size", 2))
        self.video_compression_ratio = int(
            getattr(vision_cfg, "video_compression_ratio", 1)
        )

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=_processor.image_token,
            image_token_id=self.image_token_id,
            video_token=getattr(_processor, "video_token", "<|video|>"),
            video_token_id=self.video_token_id,
        ).build(_processor)

    def _preprocess_video_and_build_output(self, base_output, *, processor):
        tokenizer = processor.tokenizer
        video_processor = processor.video_processor
        image_processor = processor.image_processor
        if None in (
            self.video_token_id,
            self.vid_start_token_id,
            self.vid_end_token_id,
            self.vid_frame_separator_token_id,
        ):
            raise ValueError(
                "Glimmer video inputs require a tokenizer with video special tokens"
            )

        prompt_ids = base_output.input_ids
        if prompt_ids is None:
            prompt_ids = tokenizer.encode(
                base_output.input_text, add_special_tokens=False
            )
        elif isinstance(prompt_ids, torch.Tensor):
            prompt_ids = prompt_ids.tolist()

        if prompt_ids.count(self.image_token_id) != len(
            base_output.images or []
        ) or prompt_ids.count(self.video_token_id) != len(base_output.videos):
            raise ValueError(
                "Glimmer media placeholders do not match the supplied images and videos"
            )

        image_items: list[MultimodalDataItem] = []
        image_token_counts: list[int] = []
        merge_length = self.merge_size**2
        if base_output.images:
            img_out = image_processor(images=base_output.images, return_tensors="pt")
            pixel_values = img_out["pixel_values"]
            image_grid_thw = img_out["image_grid_thw"]
            offset = 0
            for idx in range(image_grid_thw.shape[0]):
                grid = image_grid_thw[idx : idx + 1]
                n_patches = int(grid.prod().item())
                image_items.append(
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        feature=pixel_values[offset : offset + n_patches],
                        model_specific_data={"image_grid_thw": grid},
                    )
                )
                image_token_counts.append(n_patches // merge_length)
                offset += n_patches

        videos = iter(base_output.videos)
        video_merge_length = merge_length * self.video_compression_ratio
        input_ids: list[int] = []
        mm_items: list[MultimodalDataItem] = []
        img_idx = 0
        for tok in prompt_ids:
            if tok == self.image_token_id:
                n_toks = image_token_counts[img_idx]
                # Offsets cover only patch tokens. The delimiters use ordinary
                # token embeddings, including when the image follows a video.
                if processor.image_start_token_id is not None:
                    input_ids.append(processor.image_start_token_id)
                start = len(input_ids)
                input_ids.extend([self.image_token_id] * n_toks)
                if processor.image_end_token_id is not None:
                    input_ids.append(processor.image_end_token_id)
                item = image_items[img_idx]
                item.offsets = [(start, start + n_toks - 1)]
                mm_items.append(item)
                img_idx += 1
            elif tok == self.video_token_id:
                pixels, grid, timestamps = video_processor.preprocess_video(
                    next(videos), video_compression_ratio=self.video_compression_ratio
                )
                num_groups, height, width = grid[0].tolist()
                tokens_per_group = height * width // video_merge_length
                group_offsets: list[tuple[int, int]] = []
                input_ids.append(self.vid_start_token_id)
                for g, timestamp in enumerate(timestamps):
                    ts_text = f"Time: {timestamp:.1f}s"
                    input_ids.extend(
                        tokenizer.encode(ts_text, add_special_tokens=False)
                    )
                    start = len(input_ids)
                    input_ids.extend([self.video_token_id] * tokens_per_group)
                    group_offsets.append((start, start + tokens_per_group - 1))
                    input_ids.append(
                        self.vid_frame_separator_token_id
                        if g < num_groups - 1
                        else self.vid_end_token_id
                    )
                mm_items.append(
                    MultimodalDataItem(
                        modality=Modality.VIDEO,
                        feature=pixels,
                        model_specific_data={"video_grid_thw": grid},
                        offsets=group_offsets,
                    )
                )
            else:
                input_ids.append(tok)

        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=mm_items,
            im_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
        )

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes, Dict]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        video_data = getattr(request_obj, "video_data", None)
        if video_data is not None and not isinstance(video_data, list):
            video_data = [video_data]

        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            video_data=video_data,
            multimodal_tokens=self.mm_tokens,
        )
        if not video_data:
            mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
                base_output, self.mm_tokens
            )
            return MultimodalProcessorOutput(
                input_ids=input_ids.tolist(),
                mm_items=mm_items,
                im_token_id=self.image_token_id,
            )

        if self.mm_processor_executor is None:
            return self._preprocess_video_and_build_output(
                base_output, processor=self._processor
            )
        return await self.mm_processor_executor.run(
            self._preprocess_video_and_build_output, base_output
        )
