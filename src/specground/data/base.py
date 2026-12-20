from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from pydantic import BaseModel

from specground.schemas.geometry import BoundingBox


class GroundingSample(BaseModel):
    sample_id: str
    image_id: int | str
    image_path: str
    query: str
    gt_bbox: BoundingBox
    category: str | None = None
    split: str
    dataset: str


class GroundingDataset(Protocol):
    def __len__(self) -> int:
        pass

    def __getitem__(self, index: int) -> GroundingSample:
        pass

    def iter_samples(self) -> Iterator[GroundingSample]:
        pass
