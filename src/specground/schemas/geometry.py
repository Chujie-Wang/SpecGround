from __future__ import annotations

from math import hypot

from pydantic import BaseModel, Field, model_validator

EPS = 1e-8


class BoundingBox(BaseModel):

    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def validate_order(self) -> "BoundingBox":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(f"Invalid box: {self.model_dump()}")
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def clamp(self, image_width: int, image_height: int) -> "BoundingBox":
        x1 = min(max(self.x1, 0.0), float(max(image_width - 1, 0)))
        y1 = min(max(self.y1, 0.0), float(max(image_height - 1, 0)))
        x2 = min(max(self.x2, x1 + 1.0), float(max(image_width, 1)))
        y2 = min(max(self.y2, y1 + 1.0), float(max(image_height, 1)))
        return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def normalized(self, image_width: int, image_height: int) -> list[float]:
        return [
            self.x1 / max(float(image_width), EPS),
            self.y1 / max(float(image_height), EPS),
            self.x2 / max(float(image_width), EPS),
            self.y2 / max(float(image_height), EPS),
        ]

    @classmethod
    def from_xywh(cls, xywh: list[float] | tuple[float, float, float, float]) -> "BoundingBox":
        x, y, w, h = xywh
        return cls(x1=x, y1=y, x2=x + w, y2=y + h)

    @classmethod
    def from_xyxy(cls, xyxy: list[float] | tuple[float, float, float, float]) -> "BoundingBox":
        x1, y1, x2, y2 = xyxy
        return cls(x1=x1, y1=y1, x2=x2, y2=y2)

    def to_xyxy(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    def to_xywh(self) -> list[float]:
        return [self.x1, self.y1, self.width, self.height]


class CropRegion(BaseModel):

    bbox: BoundingBox
    origin_x: float
    origin_y: float


def intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    iw = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    ih = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return iw * ih


def iou(a: BoundingBox, b: BoundingBox) -> float:
    inter = intersection_area(a, b)
    union = a.area + b.area - inter
    return inter / max(union, EPS)


def containment_ratio(inner: BoundingBox, outer: BoundingBox) -> float:
    return intersection_area(inner, outer) / max(inner.area, EPS)


def normalized_center_distance(
    a: BoundingBox,
    b: BoundingBox,
    image_size: tuple[int, int],
) -> float:
    width, height = image_size
    ax, ay = a.center
    bx, by = b.center
    return hypot((ax - bx) / max(width, 1), (ay - by) / max(height, 1))


def expand_box(
    box: BoundingBox,
    *,
    image_width: int,
    image_height: int,
    padding_ratio: float,
) -> BoundingBox:
    pad_x = box.width * padding_ratio
    pad_y = box.height * padding_ratio
    return BoundingBox(
        x1=box.x1 - pad_x,
        y1=box.y1 - pad_y,
        x2=box.x2 + pad_x,
        y2=box.y2 + pad_y,
    ).clamp(image_width, image_height)


def union_box(boxes: list[BoundingBox]) -> BoundingBox:
    if not boxes:
        raise ValueError("union_box requires at least one box")
    return BoundingBox(
        x1=min(box.x1 for box in boxes),
        y1=min(box.y1 for box in boxes),
        x2=max(box.x2 for box in boxes),
        y2=max(box.y2 for box in boxes),
    )


def map_crop_box_to_original(crop_box: BoundingBox, region: CropRegion) -> BoundingBox:
    return BoundingBox(
        x1=crop_box.x1 + region.origin_x,
        y1=crop_box.y1 + region.origin_y,
        x2=crop_box.x2 + region.origin_x,
        y2=crop_box.y2 + region.origin_y,
    )


class ImageSize(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
