from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ActionType(str, Enum):
    DETECT = "detect"
    BOOTSTRAP_PROPOSALS = "bootstrap_proposals"
    DETECT_PHRASES = "detect_phrases"
    BUILD_GRAPH = "build_graph"
    VERIFY_ATTRIBUTE = "verify_attribute"
    FILTER_CATEGORY = "filter_category"
    FILTER_ATTRIBUTE = "filter_attribute"
    FILTER_RELATION = "filter_relation"
    RANK = "rank"
    SELECT_ORDINAL = "select_ordinal"
    SET_INTERSECTION = "set_intersection"
    SET_UNION = "set_union"
    SET_COMPLEMENT = "set_complement"
    SELECT = "select"
    CROP_REDETECT = "crop_redetect"
    EXPAND_QUERY = "expand_query"
    DIRECT_GROUND = "direct_ground"
    VERIFY = "verify"
    BACKTRACK = "backtrack"
    REPLAN = "replan"
    STOP = "stop"
    REJECT = "reject"


class Action(BaseModel):
    type: ActionType
    args: dict[str, object] = Field(default_factory=dict)
    rationale: str
    expected_effect: str = ""
    referenced_node_ids: list[str] = Field(default_factory=list)
    source: str = "qwen"


class ActionValidationRecord(BaseModel):
    valid: bool
    normalized_action: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None
    message: str | None = None
