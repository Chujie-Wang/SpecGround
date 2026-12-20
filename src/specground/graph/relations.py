from __future__ import annotations

from dataclasses import dataclass
from math import exp, hypot, log

from specground.schemas.geometry import BoundingBox, EPS, intersection_area, iou


@dataclass(frozen=True)
class BoxGeometry:
    x1: float
    y1: float
    x2: float
    y2: float
    image_w: float
    image_h: float

    @classmethod
    def from_box(cls, box: BoundingBox, image_size: tuple[int, int]) -> "BoxGeometry":
        return cls(box.x1, box.y1, box.x2, box.y2, float(image_size[0]), float(image_size[1]))

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def cx_norm(self) -> float:
        return (self.x1 + self.x2) / (2.0 * max(self.image_w, EPS))

    @property
    def cy_norm(self) -> float:
        return (self.y1 + self.y2) / (2.0 * max(self.image_h, EPS))

    def to_box(self) -> BoundingBox:
        return BoundingBox(x1=self.x1, y1=self.y1, x2=self.x2, y2=self.y2)


def center_distance(a: BoxGeometry, b: BoxGeometry) -> float:
    return hypot(a.cx_norm - b.cx_norm, a.cy_norm - b.cy_norm)


def edge_distance(a: BoxGeometry, b: BoxGeometry) -> float:
    dx = max(0.0, a.x1 - b.x2, b.x1 - a.x2)
    dy = max(0.0, a.y1 - b.y2, b.y1 - a.y2)
    return hypot(dx, dy) / max(hypot(a.image_w, a.image_h), EPS)


def projection_overlap_x(a: BoxGeometry, b: BoxGeometry) -> float:
    inter = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    return inter / max(min(a.width, b.width), EPS)


def projection_overlap_y(a: BoxGeometry, b: BoxGeometry) -> float:
    inter = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return inter / max(min(a.height, b.height), EPS)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = exp(-x)
        return 1.0 / (1.0 + z)
    z = exp(x)
    return z / (1.0 + z)


def directed_relation_scores(
    src: BoxGeometry,
    dst: BoxGeometry,
    *,
    horizontal_margin: float = 0.02,
    vertical_margin: float = 0.02,
    tau_x: float = 0.08,
    tau_y: float = 0.08,
    tau_near: float = 0.12,
    alignment_floor: float = 0.25,
) -> dict[str, float]:
    oy = projection_overlap_y(src, dst)
    ox = projection_overlap_x(src, dst)
    src_box = src.to_box()
    dst_box = dst.to_box()
    inter = intersection_area(src_box, dst_box)
    left = sigmoid((dst.cx_norm - src.cx_norm - horizontal_margin) / tau_x)
    above = sigmoid((dst.cy_norm - src.cy_norm - vertical_margin) / tau_y)
    return {
        "left_of": left * (alignment_floor + (1.0 - alignment_floor) * oy),
        "right_of": sigmoid((src.cx_norm - dst.cx_norm - horizontal_margin) / tau_x)
        * (alignment_floor + (1.0 - alignment_floor) * oy),
        "above": above * (alignment_floor + (1.0 - alignment_floor) * ox),
        "below": sigmoid((src.cy_norm - dst.cy_norm - vertical_margin) / tau_y)
        * (alignment_floor + (1.0 - alignment_floor) * ox),
        "near": exp(-(edge_distance(src, dst) ** 2) / (2.0 * tau_near**2)),
        "overlap": iou(src_box, dst_box),
        "inside": inter / max(src.area, EPS),
        "contains": inter / max(dst.area, EPS),
        "log_area_ratio": log((src.area + EPS) / (dst.area + EPS)),
    }
