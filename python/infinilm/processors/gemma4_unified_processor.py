from pathlib import Path

from .. import _core as core
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def read_waveform(path, sample_rate):
    """Decode a local audio asset as mono float32 PCM at the checkpoint rate."""
    if not isinstance(path, (str, Path)) or not Path(path).is_file():
        raise ValueError("Gemma4 Unified audio requires a local file path")
    try:
        import soundfile
        import soxr
    except ImportError as exc:
        raise RuntimeError(
            "Gemma4 Unified audio requires the gemma4-audio dependencies"
        ) from exc
    samples, source_rate = soundfile.read(path, dtype="float32", always_2d=True)
    if samples.shape[0] == 0:
        raise ValueError("Gemma4 Unified audio file has no samples")
    mono = samples.mean(axis=1)
    return (
        soxr.resample(mono, source_rate, sample_rate)
        if source_rate != sample_rate
        else mono
    )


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

    supports_audio_inputs = True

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
        modalities = {"image_url": "image", "audio_url": "audio"}
        messages = []
        for message in conversation:
            content = message["content"]
            if isinstance(content, list):
                content = [
                    {"type": modalities[item["type"]]}
                    if item["type"] in modalities
                    else item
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
        if videos:
            raise ValueError("Gemma4 Unified currently accepts text, image and audio")
        if not (images or audios):
            return super().__call__(prompt, return_tensors=return_tensors, **kwargs)

        processor = self._get_media_processor()
        audio_kwargs = {}
        if audios:
            rate = processor.feature_extractor.sampling_rate
            audio_kwargs = {
                "audio": [read_waveform(path, rate) for path in audios],
                "sampling_rate": rate,
            }
        batch = processor(
            text=prompt,
            images=images or None,
            add_special_tokens=False,
            return_tensors="pt",
            **audio_kwargs,
        )
        ids = batch["input_ids"][0].tolist()
        media = []
        if images:
            media.extend(self._image_inputs(processor, batch, ids, len(images)))
        if audios:
            media.extend(self._audio_inputs(processor, batch, ids, len(audios)))
        return {
            "input_ids": batch["input_ids"],
            "media_inputs": sorted(media, key=lambda item: item[1]),
        }

    @staticmethod
    def _image_inputs(processor, batch, ids, count):
        spans = token_spans(ids, processor.image_token_id)
        if len(spans) != count:
            raise ValueError("Gemma4 Unified image placeholders do not match images")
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
            yield (
                "image",
                start,
                end,
                core.from_numpy(pixels.numpy()),
                core.from_numpy(xy.numpy()),
            )

    @staticmethod
    def _audio_inputs(processor, batch, ids, count):
        spans = token_spans(ids, processor.audio_token_id)
        if len(spans) != count:
            raise ValueError(
                "Gemma4 Unified audio placeholders do not match audio inputs"
            )
        for (start, end), frames, valid in zip(
            spans, batch["input_features"], batch["input_features_mask"], strict=True
        ):
            frames = frames[valid.bool()].contiguous()
            if frames.shape[0] != end - start:
                raise ValueError(
                    "Gemma4 Unified audio frame count does not match placeholders"
                )
            yield "audio", start, end, core.from_numpy(frames.numpy()), None

    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, audio_ids=None, **kwargs
    ):
        if not (image_ids or audio_ids):
            return []
        processor = self._get_media_processor()
        indexes = []
        for token, identifiers in (
            (processor.image_token_id, image_ids),
            (processor.audio_token_id, audio_ids),
        ):
            if identifiers:
                spans = token_spans(prompt_token_ids, token)
                indexes.extend(
                    {"start_index": start, "identifier": identifier}
                    for (start, _), identifier in zip(spans, identifiers, strict=True)
                )
        return sorted(indexes, key=lambda item: item["start_index"])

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
