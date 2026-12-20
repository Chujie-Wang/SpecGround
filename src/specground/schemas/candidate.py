from __future__ import annotations

from pydantic import BaseModel, Field

from specground.schemas.geometry import BoundingBox


class Evidence(BaseModel):

    source: str
    query_phrase: str | None = None
    rex_call_id: str | None = None
    raw_label: str | None = None
    score: float | None = None


class CandidateNode(BaseModel):
    node_id: str
    bbox: BoundingBox
    canonical_label: str
    aliases: set[str] = Field(default_factory=set)
    attributes: dict[str, float] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    active: bool = True
    reasoning_score: float = 0.0
    query_support_count: int = 0
    source_call_ids: set[str] = Field(default_factory=set)

    def label_terms(self) -> set[str]:
        return {self.canonical_label.lower(), *(alias.lower() for alias in self.aliases)}
