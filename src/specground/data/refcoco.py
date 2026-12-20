from __future__ import annotations

import json
import pickle
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from specground.data.base import GroundingSample
from specground.data.path_resolver import find_coco_image
from specground.exceptions import DatasetLayoutError
from specground.schemas.geometry import BoundingBox


def inspect_refcoco_layout(root: str | Path, *, sample_limit: int = 3) -> dict[str, object]:

    root_path = Path(root)
    annotation_files = sorted(
        [
            *root_path.glob("**/*ref*.json"),
            *root_path.glob("**/*refs*.p"),
            *root_path.glob("**/*instances*.json"),
        ]
    )
    image_files = sorted(root_path.glob("**/*.jpg"))
    samples: list[dict[str, object]] = []
    for image_path in image_files[:sample_limit]:
        image_id = "".join(ch for ch in image_path.stem if ch.isdigit())[-12:]
        samples.append(
            {
                "image_path": str(image_path),
                "image_id": int(image_id) if image_id else image_path.stem,
                "resolved_path": str(find_coco_image(root_path, int(image_id))) if image_id else str(image_path),
            }
        )
    manifest = {
        "root": str(root_path),
        "root_exists": root_path.exists(),
        "annotation_files": [str(path) for path in annotation_files[:100]],
        "annotation_file_count": len(annotation_files),
        "image_count": len(image_files),
        "sample_images": samples,
    }
    return manifest


def write_dataset_manifest(root: str | Path, output_path: str | Path) -> dict[str, object]:
    manifest = inspect_refcoco_layout(root)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


class RefCOCODataset:

    def __init__(
        self,
        root: str | Path,
        *,
        dataset: str = "refcoco",
        split_by: str = "unc",
        split: str = "val",
        coco_images_root: str | Path | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.dataset = dataset
        self.split_by = split_by
        self.split = split
        self.coco_images_root = Path(coco_images_root) if coco_images_root else self.root
        dataset_dir = self.root / dataset
        refs_path = dataset_dir / f"refs({split_by}).p"
        instances_path = dataset_dir / "instances.json"
        if not refs_path.exists():
            raise DatasetLayoutError(f"Missing RefCOCO refs file: {refs_path}")
        if not instances_path.exists():
            raise DatasetLayoutError(f"Missing RefCOCO instances file: {instances_path}")

        refs: list[dict[str, Any]] = pickle.load(open(refs_path, "rb"))
        instances = json.load(open(instances_path, encoding="utf-8"))
        annotations_by_id = {int(ann["id"]): ann for ann in instances.get("annotations", [])}
        images_by_id = {int(image["id"]): image for image in instances.get("images", [])}
        categories_by_id = {int(cat["id"]): cat["name"] for cat in instances.get("categories", [])}

        samples: list[GroundingSample] = []
        for ref in refs:
            if ref.get("split") != split:
                continue
            ann = annotations_by_id.get(int(ref["ann_id"]))
            image = images_by_id.get(int(ref["image_id"]))
            if ann is None or image is None:
                continue
            image_path = self._resolve_image_path(image)
            if image_path is None:
                continue
            category = categories_by_id.get(int(ref.get("category_id", ann.get("category_id", -1))))
            for sentence in ref.get("sentences", []):
                sent_id = sentence.get("sent_id")
                query = str(sentence.get("sent") or sentence.get("raw") or "").strip()
                if not query:
                    continue
                samples.append(
                    GroundingSample(
                        sample_id=f"{dataset}_{split_by}_{split}_ref{ref['ref_id']}_sent{sent_id}",
                        image_id=ref["image_id"],
                        image_path=str(image_path),
                        query=query,
                        gt_bbox=BoundingBox.from_xywh([float(value) for value in ann["bbox"]]),
                        category=category,
                        split=split,
                        dataset=dataset,
                    )
                )
                if max_samples is not None and len(samples) >= max_samples:
                    self.samples = samples
                    return
        self.samples = samples

    def _resolve_image_path(self, image: dict[str, Any]) -> Path | None:
        file_name = str(image.get("file_name", ""))
        direct_candidates = [
            self.coco_images_root / file_name,
            self.coco_images_root / "coco2014" / "train2014" / file_name,
            self.coco_images_root / "coco2014" / "val2014" / file_name,
            self.coco_images_root / "train2014" / file_name,
            self.coco_images_root / "val2014" / file_name,
        ]
        for candidate in direct_candidates:
            if candidate.exists():
                return candidate
        return find_coco_image(self.coco_images_root, image["id"])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> GroundingSample:
        return self.samples[index]

    def iter_samples(self) -> Iterator[GroundingSample]:
        yield from self.samples
