from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from specground.perception.base import PerceptionProposal, PerceptionResult
from specground.schemas.geometry import BoundingBox


class GroundingDINOTransformersTool:

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        *,
        device: str | None = None,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        max_det: int = 100,
    ) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_det = max_det
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def detect(
        self,
        image: Image.Image,
        phrases: list[str],
        *,
        call_context: dict[str, object] | None = None,
    ) -> PerceptionResult:
        clean_phrases = list(dict.fromkeys(phrase.strip() for phrase in phrases if phrase.strip()))
        if not clean_phrases:
            raise ValueError("GroundingDINO detect requires at least one phrase")

        text = ". ".join(clean_phrases) + "."
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        inputs = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]], device=self.device)
        try:
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.get("input_ids"),
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=target_sizes,
            )
        except TypeError:
            try:
                results = self.processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.get("input_ids"),
                    box_threshold=self.box_threshold,
                    text_threshold=self.text_threshold,
                    target_sizes=target_sizes,
                )
            except TypeError:
                results = self.processor.post_process_grounded_object_detection(
                    outputs,
                    target_sizes=target_sizes,
                )
        result = results[0] if results else {}
        boxes = result.get("boxes", [])
        scores = result.get("scores", [])
        labels = result.get("labels", [])

        width, height = image.size
        proposals: list[PerceptionProposal] = []
        for idx, raw_box in enumerate(boxes):
            values = raw_box.detach().cpu().tolist() if hasattr(raw_box, "detach") else list(raw_box)
            try:
                box = BoundingBox.from_xyxy([float(value) for value in values]).clamp(width, height)
            except ValueError:
                continue
            if box.area <= 1.0:
                continue
            raw_label = str(labels[idx]) if idx < len(labels) else clean_phrases[0]
            score = float(scores[idx].detach().cpu()) if idx < len(scores) and hasattr(scores[idx], "detach") else None
            proposals.append(
                PerceptionProposal(
                    phrase=raw_label or clean_phrases[0],
                    bbox=box,
                    raw_label=raw_label,
                    score=score,
                )
            )
            if len(proposals) >= self.max_det:
                break

        return PerceptionResult(
            call_id=f"groundingdino_{uuid.uuid4().hex[:12]}",
            proposals=proposals,
            raw_output={
                "model_id": self.model_id,
                "box_threshold": self.box_threshold,
                "text_threshold": self.text_threshold,
                "max_det": self.max_det,
                "labels": [str(label) for label in labels],
                "scores": [float(score.detach().cpu()) if hasattr(score, "detach") else float(score) for score in scores],
            },
            call_context=call_context,
        )


class GroundingDINOOfficialTool:

    def __init__(
        self,
        model_checkpoint_path: str,
        *,
        model_config_path: str = "third_party/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
        repo_dir: str = "third_party/GroundingDINO",
        device: str | None = None,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        max_det: int = 100,
    ) -> None:
        repo_path = Path(repo_dir).expanduser().resolve()
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))
        local_bert = repo_path.parent.parent / "models" / "hf" / "bert-base-uncased"
        if local_bert.exists():
            os.environ.setdefault("GROUNDINGDINO_BERT_LOCAL_DIR", str(local_bert))
            os.environ.setdefault("GROUNDINGDINO_INIT_BERT_FROM_CONFIG", "1")
        os.environ.setdefault("GROUNDINGDINO_DISABLE_CHECKPOINT", "1")

        from groundingdino.util.inference import Model

        self.repo_dir = str(repo_path)
        self.model_config_path = str(Path(model_config_path).expanduser().resolve())
        self.model_checkpoint_path = str(Path(model_checkpoint_path).expanduser().resolve())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_det = max_det
        self.model = Model(
            model_config_path=self.model_config_path,
            model_checkpoint_path=self.model_checkpoint_path,
            device=self.device,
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
            raise ValueError("GroundingDINO official detect requires at least one phrase")

        caption = ". ".join(clean_phrases) + "."
        image_bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        detections, labels = self.model.predict_with_caption(
            image=image_bgr,
            caption=caption,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
        )

        xyxy = getattr(detections, "xyxy", [])
        confidence = getattr(detections, "confidence", None)
        order = list(range(len(xyxy)))
        if confidence is not None and len(confidence):
            order.sort(key=lambda idx: float(confidence[idx]), reverse=True)

        width, height = image.size
        proposals: list[PerceptionProposal] = []
        raw_scores: list[float] = []
        raw_labels: list[str] = []
        for idx in order[: self.max_det]:
            try:
                box = BoundingBox.from_xyxy([float(value) for value in xyxy[idx]]).clamp(width, height)
            except ValueError:
                continue
            if box.area <= 1.0:
                continue
            score = float(confidence[idx]) if confidence is not None and len(confidence) > idx else None
            raw_label = str(labels[idx]) if idx < len(labels) else clean_phrases[0]
            raw_scores.append(score if score is not None else 0.0)
            raw_labels.append(raw_label)
            proposals.append(
                PerceptionProposal(
                    phrase=raw_label or clean_phrases[0],
                    bbox=box,
                    raw_label=raw_label,
                    score=score,
                )
            )

        return PerceptionResult(
            call_id=f"groundingdino_official_{uuid.uuid4().hex[:12]}",
            proposals=proposals,
            raw_output={
                "official_repo": self.repo_dir,
                "model_config_path": self.model_config_path,
                "model_checkpoint_path": self.model_checkpoint_path,
                "box_threshold": self.box_threshold,
                "text_threshold": self.text_threshold,
                "max_det": self.max_det,
                "labels": raw_labels,
                "scores": raw_scores,
            },
            call_context=call_context,
        )
