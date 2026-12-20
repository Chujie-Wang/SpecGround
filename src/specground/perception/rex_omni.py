from __future__ import annotations

import importlib.util
import os
import uuid

from PIL import Image

from specground.config import RexConfig
from specground.exceptions import RexUnavailableError
from specground.perception.base import PerceptionResult
from specground.perception.output_parser import parse_rex_detection_result


class RexOmniTool:

    def __init__(self, config: RexConfig) -> None:
        self.config = config
        try:
            from rex_omni import RexOmniWrapper
        except Exception as exc:
            raise RexUnavailableError("rex_omni is not importable in this environment") from exc
        backend_kwargs = dict(config.backend_kwargs)
        if config.backend.lower() == "transformers":
            backend_kwargs.setdefault("device_map", config.device_map)
            if importlib.util.find_spec("flash_attn") is None:
                backend_kwargs["attn_implementation"] = "sdpa"
            else:
                backend_kwargs.setdefault("attn_implementation", "flash_attention_2")
        if config.use_awq:
            backend_kwargs.setdefault("quantization", "awq")
        model_path = os.environ.get("REX_OMNI_MODEL_PATH") or str(config.model_path)
        self.model = RexOmniWrapper(
            model_path=model_path,
            backend=config.backend,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            repetition_penalty=config.repetition_penalty,
            **backend_kwargs,
        )

    def detect(
        self,
        image: Image.Image,
        phrases: list[str],
        *,
        call_context: dict[str, object] | None = None,
    ) -> PerceptionResult:
        clean_phrases = list(dict.fromkeys(phrase.strip() for phrase in phrases if phrase.strip()))
        if not clean_phrases:
            raise ValueError("Rex detect requires at least one phrase")
        call_id = f"rex_{uuid.uuid4().hex[:12]}"
        outputs = self.model.inference(images=image, task="detection", categories=clean_phrases)
        if len(outputs) != 1:
            raise RuntimeError(f"Expected one Rex result, got {len(outputs)}")
        raw = outputs[0]
        if isinstance(raw, dict) and not raw.get("success", True):
            raise RuntimeError(str(raw.get("error", "unknown Rex error")))
        return parse_rex_detection_result(
            call_id=call_id,
            phrases=clean_phrases,
            raw_result=raw,
            image_size=image.size,
            call_context=call_context,
        )
