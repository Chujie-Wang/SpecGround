from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field, model_validator


class OperationType(str, Enum):
    DETECT = "detect"
    VERIFY_ATTRIBUTE = "verify_attribute"
    FILTER_RELATION = "filter_relation"
    RANK = "rank"
    SELECT = "select"
    SET_INTERSECTION = "set_intersection"
    SET_UNION = "set_union"
    SET_COMPLEMENT = "set_complement"


class RelationConstraint(BaseModel):
    relation: str
    reference_phrase: str
    reference_category: str | None = None
    priority: int = Field(default=1, ge=1, le=5)


class PlannedOperation(BaseModel):
    op_id: str
    operation: OperationType
    inputs: list[str] = Field(default_factory=list)
    arguments: dict[str, object] = Field(default_factory=dict)
    save_as: str | None = None


class QueryPlan(BaseModel):
    schema_version: str = "1.0"
    original_query: str
    target_category: str | None = None
    target_phrase: str
    target_aliases: list[str] = Field(default_factory=list)
    attributes: list[str] = Field(default_factory=list)
    negated_attributes: list[str] = Field(default_factory=list)
    relations: list[RelationConstraint] = Field(default_factory=list)
    rank: str | None = None
    ordinal: int | None = Field(default=None, ge=1)
    required_detection_phrases: list[str] = Field(default_factory=list)
    operations: list[PlannedOperation] = Field(default_factory=list)
    expected_answer_type: str = "single_bbox"
    allow_no_target: bool = True
    ambiguities: list[str] = Field(default_factory=list)
    planner_confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def ensure_detection_phrases(self) -> "QueryPlan":
        phrases: list[str] = []
        if self.target_category:
            phrases.append(self.target_category)
        phrases.append(self.target_phrase)
        for relation in self.relations:
            if relation.reference_category:
                phrases.append(relation.reference_category)
            phrases.append(relation.reference_phrase)
        for phrase in self.required_detection_phrases:
            if phrase and phrase not in phrases:
                phrases.append(phrase)
        self.required_detection_phrases = list(dict.fromkeys(p.strip() for p in phrases if p.strip()))
        return self


def collect_query_aware_phrases(plan: QueryPlan) -> list[str]:

    phrases: list[str] = []
    if plan.target_category:
        phrases.append(plan.target_category)
    phrases.append(plan.target_phrase)
    for relation in plan.relations:
        if relation.reference_category:
            phrases.append(relation.reference_category)
        phrases.append(relation.reference_phrase)
    for operation in plan.operations:
        if operation.operation != OperationType.DETECT:
            continue
        for key in ("phrase", "class_name", "category", "object"):
            value = operation.arguments.get(key)
            if isinstance(value, str):
                phrases.append(value)
    phrases.extend(plan.required_detection_phrases)
    return list(dict.fromkeys(phrase.strip() for phrase in phrases if phrase and phrase.strip()))


QUERY_TOKEN_COMPLETIONS = {
    "gir": "girl",
    "grl": "girl",
    "gurl": "girl",
    "wom": "woman",
    "womn": "woman",
    "psn": "person",
    "persn": "person",
}


def collect_query_recovery_phrases(plan: QueryPlan | None, query: str) -> list[str]:

    phrases: list[str] = []
    clean_query = query.strip()
    if clean_query:
        phrases.append(clean_query)
    tokens = re.findall(r"[a-z0-9]+", clean_query.lower())
    for index, token in enumerate(tokens):
        completion = QUERY_TOKEN_COMPLETIONS.get(token)
        if not completion:
            continue
        replaced = list(tokens)
        replaced[index] = completion
        phrases.append(" ".join(replaced))
        phrases.append(completion)
    if plan:
        phrases.extend(collect_query_aware_phrases(plan))
    return list(dict.fromkeys(phrase.strip() for phrase in phrases if phrase and phrase.strip()))
