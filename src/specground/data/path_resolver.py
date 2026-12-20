from __future__ import annotations

from pathlib import Path


def find_coco_image(root: str | Path, image_id: int | str) -> Path | None:

    root_path = Path(root)
    image_int = int(image_id)
    candidates = [
        root_path / "coco2014" / "train2014" / f"COCO_train2014_{image_int:012d}.jpg",
        root_path / "coco2014" / "val2014" / f"COCO_val2014_{image_int:012d}.jpg",
        root_path / "train2014" / f"COCO_train2014_{image_int:012d}.jpg",
        root_path / "val2014" / f"COCO_val2014_{image_int:012d}.jpg",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None
