from pathlib import Path

from .. import _core as core
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def token_spans(ids, token):
    starts = (
        i
        for i, value in enumerate(ids)
        if value == token and (i == 0 or ids[i - 1] != token)
    )
    spans = []
    for start in starts:
        end = start + 1
        while end < len(ids) and ids[end] == token:
            end += 1
        spans.append((start, end))
    return spans


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    """Render chat and preprocess raw media with the checkpoint processor."""

    def __init__(self, model_dir_path):
        super().__init__(model_dir_path)
        self.model_dir_path = Path(model_dir_path)
        self.media_processor = None

    def _get_media_processor(self):
        if self.media_processor is None:
            from transformers import AutoProcessor

            self.media_processor = AutoProcessor.from_pretrained(
                self.model_dir_path, local_files_only=True
            )
        return self.media_processor

    def apply_chat_template(self, conversation, **kwargs):
        messages = []
        for message in conversation:
            content = message["content"]
            if isinstance(content, list):
                content = [
                    {"type": "image"} if item["type"] == "image_url" else item
                    for item in content
                ]
            messages.append({**message, "content": content})
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors=None,
        **kwargs,
    ):
        if videos or audios:
            raise ValueError("Gemma4 Unified currently accepts text and images")
        if not images:
            return super().__call__(prompt, return_tensors=return_tensors, **kwargs)

        processor = self._get_media_processor()
        batch = processor(
            text=prompt, images=images, add_special_tokens=False, return_tensors="pt"
        )
        ids = batch["input_ids"][0].tolist()
        spans = token_spans(ids, processor.image_token_id)
        if len(spans) != len(images):
            raise ValueError("Gemma4 Unified image placeholders do not match images")
        media = []
        for (start, end), pixels, xy in zip(
            spans, batch["pixel_values"], batch["image_position_ids"], strict=True
        ):
            valid = (xy != -1).any(dim=-1)
            pixels = pixels[valid].contiguous()
            xy = xy[valid].contiguous()
            if pixels.shape[0] != end - start:
                raise ValueError(
                    "Gemma4 Unified image patch count does not match placeholders"
                )
            media.append(
                (
                    "image",
                    start,
                    end,
                    core.from_numpy(pixels.numpy()),
                    core.from_numpy(xy.numpy()),
                )
            )
        return {"input_ids": batch["input_ids"], "media_inputs": media}

    def get_mm_token_index_list(self, prompt_token_ids, image_ids=None, **kwargs):
        if not image_ids:
            return []
        spans = token_spans(
            prompt_token_ids, self._get_media_processor().image_token_id
        )
        return [
            {"start_index": start, "identifier": identifier}
            for (start, _), identifier in zip(spans, image_ids, strict=True)
        ]

    def build_model_inputs(
        self, scheduler_output, temperature=1.0, top_p=0.8, top_k=1, **kwargs
    ):
        result = super().build_model_inputs(
            scheduler_output, temperature, top_p, top_k, **kwargs
        )
        if (
            not isinstance(scheduler_output, StaticSchedulerOutput)
            or not scheduler_output.is_prefill
        ):
            return result
        request = scheduler_output.scheduled_requests[0]
        media = (request.processed_inputs or {}).get("media_inputs")
        if media:
            if result["input_ids"].shape[1] != len(request.prompt_token_ids):
                raise ValueError("Gemma4 Unified media requires a complete prefill")
            result["media_inputs"] = media
        return result
