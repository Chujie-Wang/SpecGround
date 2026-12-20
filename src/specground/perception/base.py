from __future__ import annotations

from typing import Protocol

from PIL import Image
from pydantic import BaseModel, Field

from specground.schemas.geometry import BoundingBox


class PerceptionProposal(BaseModel):
    phrase: str
    bbox: BoundingBox
    raw_label: str | None = None
    score: float | None = None


class PerceptionResult(BaseModel):
    call_id: str
    proposals: list[PerceptionProposal] = Field(default_factory=list)
    raw_output: dict[str, object] | None = None
    call_context: dict[str, object] | None = None


class PerceptionTool(Protocol):
    def detect(
        self,
        image: Image.Image,
        phrases: list[str],
        *,
        call_context: dict[str, object] | None = None,
    ) -> PerceptionResult:
        pass
