from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from specground.perception.base import PerceptionProposal, PerceptionResult
from specground.schemas.geometry import BoundingBox


def _torch_device_name(device: str | None) -> str | None:
    if device is None:
        return None
    if device.isdigit():
        return f"cuda:{device}"
    return device


def _import_official_yoloworld_apis():
    import torch.optim as torch_optim

    torch_adafactor = getattr(torch_optim, "Adafactor", None)
    if torch_adafactor is not None:
        delattr(torch_optim, "Adafactor")
    try:
        from mmengine.config import Config
        from mmengine.dataset import Compose
        from mmdet.apis import init_detector
        from mmdet.utils import get_test_pipeline_cfg
    finally:
        if torch_adafactor is not None:
            setattr(torch_optim, "Adafactor", torch_adafactor)
    return Config, Compose, init_detector, get_test_pipeline_cfg


class YOLOWorldTool:

    def __init__(
        self,
        model_path: str = "yolov8s-worldv2.pt",
        *,
        device: str | None = None,
        confidence: float = 0.05,
        iou_threshold: float = 0.70,
        max_det: int = 100,
    ) -> None:
        from ultralytics import YOLOWorld

        self.model_path = model_path
        self.device = device
        self.torch_device = _torch_device_name(device)
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.max_det = max_det
        self.model = YOLOWorld(model_path)
        if self.torch_device:
            self.model.to(self.torch_device)

    def _sync_cached_clip_device(self) -> None:
        world_model = getattr(self.model, "model", None)
        clip_model = getattr(world_model, "clip_model", None)
        if clip_model is None:
            return
        try:
            clip_model.device = next(clip_model.model.parameters()).device
        except Exception:
            return

    def detect(
        self,
        image: Image.Image,
        phrases: list[str],
        *,
        call_context: dict[str, object] | None = None,
    ) -> PerceptionResult:
        clean_phrases = list(dict.fromkeys(phrase.strip() for phrase in phrases if phrase.strip()))
        if not clean_phrases:
            raise ValueError("YOLO-World detect requires at least one phrase")
        self._sync_cached_clip_device()
        self.model.set_classes(clean_phrases)
        results = self.model.predict(
            image,
            conf=self.confidence,
            iou=self.iou_threshold,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        result = results[0] if results else None
        width, height = image.size
        proposals: list[PerceptionProposal] = []
        raw_scores: list[float] = []
        raw_classes: list[int] = []
        if result is not None and result.boxes is not None:
            boxes = result.boxes.xyxy.detach().cpu().tolist()
            scores = result.boxes.conf.detach().cpu().tolist()
            classes = result.boxes.cls.detach().cpu().tolist()
            for raw_box, score, cls_value in zip(boxes, scores, classes):
                try:
                    box = BoundingBox.from_xyxy([float(value) for value in raw_box]).clamp(width, height)
                except ValueError:
                    continue
                if box.area <= 1.0:
                    continue
                class_index = int(cls_value)
                phrase = clean_phrases[class_index] if 0 <= class_index < len(clean_phrases) else clean_phrases[0]
                raw_scores.append(float(score))
                raw_classes.append(class_index)
                proposals.append(
                    PerceptionProposal(
                        phrase=phrase,
                        bbox=box,
                        raw_label=phrase,
                        score=float(score),
                    )
                )

        return PerceptionResult(
            call_id=f"yoloworld_{uuid.uuid4().hex[:12]}",
            proposals=proposals,
            raw_output={
                "model_path": self.model_path,
                "confidence": self.confidence,
                "iou_threshold": self.iou_threshold,
                "scores": raw_scores,
                "classes": raw_classes,
            },
            call_context=call_context,
        )


class YOLOWorldOfficialTool:

    def __init__(
        self,
        model_checkpoint_path: str,
        *,
        model_config_path: str = (
            "third_party/YOLO-World/configs/pretrain/"
            "yolo_world_v2_s_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py"
        ),
        repo_dir: str = "third_party/YOLO-World",
        device: str | None = None,
        confidence: float = 0.05,
        max_det: int = 100,
    ) -> None:
        repo_path = Path(repo_dir).expanduser().resolve()
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))

        Config, Compose, init_detector, get_test_pipeline_cfg = _import_official_yoloworld_apis()

        self.repo_dir = str(repo_path)
        self.model_config_path = str(Path(model_config_path).expanduser().resolve())
        self.model_checkpoint_path = str(Path(model_checkpoint_path).expanduser().resolve())
        self.device = device or "cuda:0"
        self.confidence = confidence
        self.max_det = max_det

        cfg = Config.fromfile(self.model_config_path)
        cfg.work_dir = str(repo_path / "work_dirs")
        cfg.load_from = self.model_checkpoint_path
        local_clip_path = Path(
            os.environ.get("YOLOWORLD_CLIP_MODEL_PATH", "models/hf/clip-vit-base-patch32")
        ).expanduser().resolve()
        text_model = cfg.model.get("backbone", {}).get("text_model")
        if (
            text_model is not None
            and text_model.get("model_name") == "openai/clip-vit-base-patch32"
            and (local_clip_path / "pytorch_model.bin").exists()
        ):
            text_model["model_name"] = str(local_clip_path)
        self.model = init_detector(
            cfg,
            checkpoint=self.model_checkpoint_path,
            device=self.device,
            palette="random",
        )
        test_pipeline_cfg = get_test_pipeline_cfg(cfg=cfg)
        test_pipeline_cfg[0].type = "mmdet.LoadImageFromNDArray"
        self.test_pipeline = Compose(test_pipeline_cfg)
        self._last_texts: list[list[str]] | None = None

    def detect(
        self,
        image: Image.Image,
        phrases: list[str],
        *,
        call_context: dict[str, object] | None = None,
    ) -> PerceptionResult:
        clean_phrases = list(dict.fromkeys(phrase.strip() for phrase in phrases if phrase.strip()))
        if not clean_phrases:
            raise ValueError("YOLO-World official detect requires at least one phrase")

        import torch

        texts = [[phrase] for phrase in clean_phrases] + [[" "]]
        if texts != self._last_texts:
            self.model.reparameterize(texts)
            self._last_texts = texts

        image_rgb = np.asarray(image.convert("RGB"))
        data_info = {"img": image_rgb, "img_id": 0, "texts": texts}
        data_info = self.test_pipeline(data_info)
        data_batch = {
            "inputs": data_info["inputs"].unsqueeze(0),
            "data_samples": [data_info["data_samples"]],
        }
        with torch.no_grad():
            output = self.model.test_step(data_batch)[0]

        pred_instances = output.pred_instances
        pred_instances = pred_instances[pred_instances.scores.float() > self.confidence]
        if len(pred_instances.scores) > self.max_det:
            indices = pred_instances.scores.float().topk(self.max_det)[1]
            pred_instances = pred_instances[indices]
        pred_instances = pred_instances.cpu().numpy()

        boxes = pred_instances["bboxes"]
        labels = pred_instances["labels"]
        scores = pred_instances["scores"]

        width, height = image.size
        proposals: list[PerceptionProposal] = []
        raw_scores: list[float] = []
        raw_classes: list[int] = []
        for raw_box, label, score in zip(boxes, labels, scores):
            class_index = int(label)
            if class_index < 0 or class_index >= len(clean_phrases):
                continue
            try:
                box = BoundingBox.from_xyxy([float(value) for value in raw_box]).clamp(width, height)
            except ValueError:
                continue
            if box.area <= 1.0:
                continue
            phrase = clean_phrases[class_index]
            raw_scores.append(float(score))
            raw_classes.append(class_index)
            proposals.append(
                PerceptionProposal(
                    phrase=phrase,
                    bbox=box,
                    raw_label=phrase,
                    score=float(score),
                )
            )

        return PerceptionResult(
            call_id=f"yoloworld_official_{uuid.uuid4().hex[:12]}",
            proposals=proposals,
            raw_output={
                "official_repo": self.repo_dir,
                "model_config_path": self.model_config_path,
                "model_checkpoint_path": self.model_checkpoint_path,
                "confidence": self.confidence,
                "max_det": self.max_det,
                "scores": raw_scores,
                "classes": raw_classes,
            },
            call_context=call_context,
        )
