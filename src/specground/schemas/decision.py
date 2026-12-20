from __future__ import annotations

from pydantic import BaseModel, Field

from specground.schemas.action import ActionType


class NextActionDecision(BaseModel):
    schema_version: str = "1.0"
    action: ActionType
    arguments: dict[str, object] = Field(default_factory=dict)
    rationale: str = Field(max_length=500)
    expected_effect: str = Field(max_length=300)
    referenced_node_ids: list[str] = Field(default_factory=list)
    should_replan: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
