from __future__ import annotations

from pydantic import BaseModel, Field

from specground.schemas.geometry import BoundingBox


class GroundingResult(BaseModel):
    run_id: str
    image_path: str
    query: str
    bbox: BoundingBox | None = None
    final_node_id: str | None = None
    termination_reason: str
    failure_type: str | None = None
    qwen_calls: int = 0
    rex_calls: int = 0
    steps: int = 0
    trace_path: str | None = None
    warnings: list[str] = Field(default_factory=list)
