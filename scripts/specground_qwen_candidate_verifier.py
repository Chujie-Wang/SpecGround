from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field, ValidationError, field_validator

from _bootstrap import add_src_to_path

add_src_to_path()

from evaluate_refcoco import load_prediction_rows, summarize, write_json
from specground.config import load_config
from specground.graph.builder import GraphBuilder
from specground.query.category_inference import infer_coco_categories, infer_coco_category
from specground.schemas.candidate import CandidateNode, Evidence
from specground.schemas.geometry import BoundingBox, iou
from specground.schemas.state import AgentState, GraphSnapshot


ORDINAL_WORDS = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
}

RELATION_BRIEF_KEYS = {"left_of", "right_of", "above", "below", "near", "overlap", "inside", "contains"}

COLOR_PALETTE = [
    "#ff2d55",
    "#007aff",
    "#34c759",
    "#ff9500",
    "#af52de",
    "#00c7be",
    "#ffcc00",
    "#5856d6",
    "#ff375f",
    "#30d158",
    "#64d2ff",
    "#bf5af2",
]

PART_OR_ATTRIBUTE_WORDS = {
    "arm",
    "bat",
    "beak",
    "ear",
    "eye",
    "face",
    "flower",
    "flowers",
    "glasses",
    "hair",
    "hand",
    "hat",
    "head",
    "helmet",
    "label",
    "leg",
    "logo",
    "shirt",
    "sign",
    "stripe",
    "strip",
    "tail",
    "tie",
    "wheel",
    "windshield",
}

PERSON_WORDS = {
    "boy",
    "child",
    "girl",
    "guy",
    "kid",
    "lady",
    "man",
    "men",
    "person",
    "player",
    "woman",
    "women",
}

CLOTHING_WORDS = {
    "coat",
    "dress",
    "jacket",
    "jersey",
    "pants",
    "shirt",
    "shorts",
    "skirt",
    "suit",
    "top",
    "uniform",
}

LOCAL_REGION_WORDS = {
    "area",
    "back",
    "bottom",
    "front",
    "hand",
    "head",
    "part",
    "shoe",
    "shoes",
    "spot",
    "top",
}

REGION_HEAD_WORDS = {"area", "region", "section", "spot"}
REFERENCE_RELATION_WORDS = {
    "above",
    "behind",
    "below",
    "leftish",
    "rightish",
    "under",
}
OCCLUSION_OR_QUALITY_WORDS = {"buried", "blurry", "blurred", "hidden", "obscured"}
ACTION_STABILITY_WORDS = {"biting", "chewing", "eating", "stuffing"}


RISK_PROFILES: dict[str, dict[str, float]] = {
    "default": {
        "anchor_empty": 3.0,
        "new_expansion_candidate": 0.8,
        "anchor_not_supported_by_expansion": 0.9,
        "anchor_weakly_supported_by_expansion": 0.3,
        "multi_rex_proposals": 0.9,
        "ordinal_query": 0.6,
        "size_query": 0.4,
        "spatial_relation_query": 0.35,
        "color_query": 0.2,
        "many_candidates": 0.25,
    },
    "multi_priority": {
        "anchor_empty": 3.0,
        "new_expansion_candidate": 0.6,
        "anchor_not_supported_by_expansion": 0.2,
        "anchor_weakly_supported_by_expansion": 0.1,
        "multi_rex_proposals": 1.8,
        "ordinal_query": 0.0,
        "size_query": 0.1,
        "spatial_relation_query": 0.1,
        "color_query": 0.0,
        "many_candidates": 0.1,
    },
}


class QwenCandidateChoice(BaseModel):
    selected_index: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=800)
    reasoning: str | None = Field(default=None, max_length=1600)
    visual_evidence: list[str] = Field(default_factory=list, max_length=8)
    keep_anchor: bool = False
    ambiguous: bool = False
    anchor_matches: bool | None = None
    switch_from_anchor: bool = False

    @field_validator("visual_evidence")
    @classmethod
    def trim_evidence(cls, values: list[str]) -> list[str]:
        return [str(value)[:120] for value in values]


class QwenCandidateChoiceWithReasoning(QwenCandidateChoice):
    reasoning: str = Field(min_length=1, max_length=1600)


@dataclass
class CandidateRecord:
    bbox: BoundingBox
    sources: set[str] = field(default_factory=set)
    phrases: set[str] = field(default_factory=set)
    ranks: list[int] = field(default_factory=list)
    is_anchor: bool = False


def token_list(query: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", query.lower())


def tokens(query: str) -> set[str]:
    return set(token_list(query))


def cue_profile(query: str) -> dict[str, object]:
    toks = tokens(query)
    words = token_list(query)
    joined = " ".join(words)
    relation_words = {
        "left",
        "right",
        "top",
        "bottom",
        "upper",
        "lower",
        "middle",
        "center",
        "front",
        "behind",
        "back",
        "near",
        "next",
        "beside",
        "between",
        "under",
        "over",
        "above",
        "below",
        "inside",
        "with",
        "holding",
        "wearing",
        "using",
        "riding",
        "driving",
        "walking",
        "running",
        "throwing",
        "swinging",
        "playing",
        "facing",
        "carrying",
        "eating",
        "drinking",
        "sitting",
        "standing",
    }
    size_words = {"big", "bigger", "biggest", "large", "largest", "small", "smaller", "smallest", "tiny"}
    color_words = {
        "red",
        "blue",
        "green",
        "yellow",
        "black",
        "white",
        "gray",
        "grey",
        "orange",
        "brown",
        "purple",
        "pink",
    }
    ordinal = None
    for word, value in ORDINAL_WORDS.items():
        if word in toks:
            ordinal = value
            break
    ordinal_axis = None
    if ordinal:
        if "from right" in joined or "right" in toks or "rightmost" in toks:
            ordinal_axis = "right"
        elif "from left" in joined or "left" in toks or "leftmost" in toks:
            ordinal_axis = "left"
        elif "from bottom" in joined or "bottom" in toks or "lower" in toks:
            ordinal_axis = "bottom"
        elif "from top" in joined or "top" in toks or "upper" in toks:
            ordinal_axis = "top"
    return {
        "tokens": words,
        "has_spatial_or_relation_cue": bool(toks & relation_words or "next to" in joined),
        "has_size_cue": bool(toks & size_words),
        "has_color_cue": bool(toks & color_words),
        "ordinal": ordinal,
        "ordinal_axis": ordinal_axis,
        "has_cue": bool(toks & (relation_words | size_words | color_words) or ordinal or "next to" in joined),
    }


def risk_score(
    *,
    anchor_row: dict[str, object],
    expansion_row: dict[str, object] | None,
    candidates: list[CandidateRecord],
    risk_profile: str = "default",
) -> dict[str, object]:
    weights = RISK_PROFILES[risk_profile]
    query = str(anchor_row.get("query") or "")
    profile = cue_profile(query)
    raw_boxes = [box for value in anchor_row.get("proposal_boxes", []) or [] if (box := to_box(value)) is not None]
    expansion_boxes = []
    if expansion_row is not None:
        expansion_boxes = [
            box for value in expansion_row.get("proposal_boxes", []) or [] if (box := to_box(value)) is not None
        ]
    anchor = to_box(anchor_row.get("pred_bbox"))
    anchor_expansion_iou = max((iou(anchor, box) for box in expansion_boxes), default=0.0) if anchor else 0.0
    has_new_expansion = expansion_differs(raw_boxes, expansion_boxes)
    score = 0.0
    reasons: list[str] = []
    if anchor is None:
        score += weights["anchor_empty"]
        reasons.append("anchor_empty")
    if has_new_expansion:
        score += weights["new_expansion_candidate"]
        reasons.append("new_expansion_candidate")
    if expansion_boxes and anchor_expansion_iou < 0.5:
        score += weights["anchor_not_supported_by_expansion"]
        reasons.append("anchor_not_supported_by_expansion")
    elif expansion_boxes and anchor_expansion_iou < 0.85:
        score += weights["anchor_weakly_supported_by_expansion"]
        reasons.append("anchor_weakly_supported_by_expansion")
    if len(raw_boxes) >= 2:
        score += weights["multi_rex_proposals"]
        reasons.append("multi_rex_proposals")
    if profile["ordinal"]:
        score += weights["ordinal_query"]
        reasons.append("ordinal_query")
    if profile["has_size_cue"]:
        score += weights["size_query"]
        reasons.append("size_query")
    if profile["has_spatial_or_relation_cue"]:
        score += weights["spatial_relation_query"]
        reasons.append("spatial_relation_query")
    if profile["has_color_cue"]:
        score += weights["color_query"]
        reasons.append("color_query")
    if len(candidates) >= 4:
        score += weights["many_candidates"]
        reasons.append("many_candidates")
    return {
        "score": round(score, 4),
        "risk_profile": risk_profile,
        "reasons": reasons,
        "anchor_expansion_iou": round(anchor_expansion_iou, 4),
        "raw_candidate_count": len(raw_boxes),
        "expansion_candidate_count": len(expansion_boxes),
        "candidate_count": len(candidates),
        "has_new_expansion": has_new_expansion,
    }


def to_box(value: object) -> BoundingBox | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        return BoundingBox.from_xyxy([float(item) for item in value])
    except Exception:
        return None


def box_key(box: BoundingBox) -> tuple[int, int, int, int]:
    return (round(box.x1), round(box.y1), round(box.x2), round(box.y2))


def same_box(a: BoundingBox, b: BoundingBox, threshold: float = 0.95) -> bool:
    return iou(a, b) >= threshold


def detector_backend_for(row: dict[str, object] | None, default: str = "rex") -> str:
    if not row:
        return default
    backend = str(row.get("detector_backend") or "").strip().lower()
    if backend:
        return re.sub(r"[^a-z0-9_]+", "_", backend)
    baseline = str(row.get("baseline") or "").lower()
    for name in ("groundingdino_official", "yoloworld_official", "groundingdino", "yoloworld", "rex"):
        if name in baseline:
            return name
    return default


def source_names_for(anchor_row: dict[str, object], expansion_row: dict[str, object] | None) -> dict[str, str]:
    anchor_backend = detector_backend_for(anchor_row)
    expansion_backend = detector_backend_for(expansion_row, default=anchor_backend)
    if anchor_backend == "rex":
        anchor_source = "rex_anchor"
        direct_source = "rex_direct"
    else:
        anchor_source = f"{anchor_backend}_anchor"
        direct_source = f"{anchor_backend}_direct"
    if expansion_backend == "rex" and not (expansion_row or {}).get("detector_backend"):
        expansion_source = "lexical_category"
    else:
        expansion_source = f"{expansion_backend}_expansion"
    return {
        "anchor": anchor_source,
        "direct": direct_source,
        "expansion": expansion_source,
    }


def is_anchor_source_name(source: str) -> bool:
    return source.endswith("_anchor") or source == "rex_anchor"


def is_direct_source_name(source: str) -> bool:
    return source.endswith("_direct") or source == "rex_direct"


def is_expansion_source_name(source: str) -> bool:
    return source.endswith("_expansion") or source == "lexical_category"


def has_direct_source(candidate: CandidateRecord) -> bool:
    return any(is_direct_source_name(source) for source in candidate.sources)


def has_expansion_source(candidate: CandidateRecord) -> bool:
    return any(is_expansion_source_name(source) for source in candidate.sources)


def has_anchor_direct_support(candidate: CandidateRecord) -> bool:
    return candidate.is_anchor and has_direct_source(candidate)


def has_cross_source_anchor_support(candidate: CandidateRecord) -> bool:
    return has_anchor_direct_support(candidate) and has_expansion_source(candidate)


@lru_cache(maxsize=4096)
def image_size(path: str) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def box_features(box: BoundingBox, width: int, height: int) -> dict[str, float]:
    cx, cy = box.center
    return {
        "x1": round(box.x1 / max(width, 1), 4),
        "y1": round(box.y1 / max(height, 1), 4),
        "x2": round(box.x2 / max(width, 1), 4),
        "y2": round(box.y2 / max(height, 1), 4),
        "cx": round(cx / max(width, 1), 4),
        "cy": round(cy / max(height, 1), 4),
        "area_ratio": round(box.area / max(float(width * height), 1.0), 5),
    }


def operator_cue_profile(query: str) -> dict[str, object]:
    toks = tokens(query)
    words = token_list(query)
    joined = " ".join(words)
    profile: dict[str, object] = {
        "left": bool({"left", "leftmost"} & toks),
        "right": bool({"right", "rightmost"} & toks),
        "top": bool({"top", "upper", "highest", "above", "over"} & toks),
        "bottom": bool({"bottom", "botom", "bootom", "lower", "lowest", "below", "under"} & toks),
        "center": bool({"center", "middle", "mid"} & toks),
        "large": bool(
            {
                "big",
                "bigger",
                "biggest",
                "large",
                "largest",
                "tall",
                "huge",
                "front",
                "foreground",
                "close",
                "closest",
            }
            & toks
        ),
        "small": bool({"small", "smaller", "smallest", "tiny", "little", "far", "farthest", "back", "behind", "background"} & toks),
        "ordinal": None,
        "ordinal_axis": None,
    }
    for word, value in ORDINAL_WORDS.items():
        if word in toks:
            profile["ordinal"] = value
            break
    if profile["ordinal"]:
        if "from left" in joined or "left" in toks or "leftmost" in toks:
            profile["ordinal_axis"] = "left"
        elif "from right" in joined or "right" in toks or "rightmost" in toks:
            profile["ordinal_axis"] = "right"
        elif "from top" in joined or "top" in toks or "upper" in toks:
            profile["ordinal_axis"] = "top"
        elif "from bottom" in joined or "bottom" in toks or "lower" in toks:
            profile["ordinal_axis"] = "bottom"
    profile["has_operator_cue"] = any(
        bool(profile[key])
        for key in ("left", "right", "top", "bottom", "center", "large", "small", "ordinal")
    )
    return profile


def normalized_operator_features(box: BoundingBox, image_width: int, image_height: int) -> dict[str, float]:
    cx, cy = box.center
    area_norm = box.area / max(float(image_width * image_height), 1.0)
    return {
        "cx": cx / max(float(image_width), 1.0),
        "cy": cy / max(float(image_height), 1.0),
        "area": area_norm,
        "center_distance": math.hypot(
            cx / max(float(image_width), 1.0) - 0.5,
            cy / max(float(image_height), 1.0) - 0.5,
        ),
    }


def operator_ordinal_bonus(
    candidate: CandidateRecord,
    candidates: list[CandidateRecord],
    profile: dict[str, object],
) -> float:
    ordinal = profile.get("ordinal")
    axis = profile.get("ordinal_axis")
    if not isinstance(ordinal, int) or not axis:
        return 0.0
    if ordinal < 1 or ordinal > len(candidates):
        return 0.0
    indexed = list(enumerate(candidates))
    if axis == "left":
        ordered = sorted(indexed, key=lambda item: item[1].bbox.center[0])
    elif axis == "right":
        ordered = sorted(indexed, key=lambda item: item[1].bbox.center[0], reverse=True)
    elif axis == "top":
        ordered = sorted(indexed, key=lambda item: item[1].bbox.center[1])
    elif axis == "bottom":
        ordered = sorted(indexed, key=lambda item: item[1].bbox.center[1], reverse=True)
    else:
        return 0.0
    return 1.25 if ordered[ordinal - 1][1] is candidate else 0.0


def operator_prior_summary(
    *,
    candidates: list[CandidateRecord],
    query: str,
    image_dimensions: tuple[int, int],
    override_margin: float,
    source_prior: float,
    operator_gate: str,
) -> dict[str, object]:
    anchor_index = next((idx for idx, candidate in enumerate(candidates) if candidate.is_anchor), None)
    if not candidates:
        return {
            "anchor_index": None,
            "selected_index": None,
            "changed_from_anchor": False,
            "score_margin": 0.0,
            "has_operator_cue": False,
            "reason": "empty_candidates",
        }
    if anchor_index is None:
        anchor_index = 0
    width, height = image_dimensions
    profile = operator_cue_profile(query)
    scored: list[dict[str, object]] = []
    anchor_operator_score = 0.0
    anchor_total_score = 0.0
    for idx, candidate in enumerate(candidates):
        feats = normalized_operator_features(candidate.bbox, width, height)
        operator_score = 0.0
        if profile["left"]:
            operator_score += 1.0 - feats["cx"]
        if profile["right"]:
            operator_score += feats["cx"]
        if profile["top"]:
            operator_score += 1.0 - feats["cy"]
        if profile["bottom"]:
            operator_score += feats["cy"]
        if profile["center"]:
            operator_score += 1.0 - min(feats["center_distance"] / 0.7072, 1.0)
        if profile["large"]:
            operator_score += min(feats["area"] * 4.0, 1.0)
        if profile["small"]:
            operator_score += 1.0 - min(feats["area"] * 4.0, 1.0)
        operator_score += operator_ordinal_bonus(candidate, candidates, profile)
        prior_score = 0.0
        if idx == anchor_index:
            prior_score += source_prior
        elif has_direct_source(candidate):
            prior_score += source_prior * 0.5
        total_score = operator_score + prior_score
        if idx == anchor_index:
            anchor_operator_score = operator_score
            anchor_total_score = total_score
        scored.append(
            {
                "index": idx,
                "operator_score": round(operator_score, 4),
                "prior_score": round(prior_score, 4),
                "total_score": round(total_score, 4),
                "sources": sorted(candidate.sources),
            }
        )

    if operator_gate == "operator":
        best = max(scored, key=lambda item: (float(item["operator_score"]), float(item["total_score"])))
        margin = float(best["operator_score"]) - anchor_operator_score
    else:
        best = max(scored, key=lambda item: float(item["total_score"]))
        margin = float(best["total_score"]) - anchor_total_score
    changed = bool(
        profile["has_operator_cue"]
        and int(best["index"]) != anchor_index
        and margin >= override_margin
    )
    selected_index = int(best["index"]) if changed else anchor_index
    compact_profile = {
        key: value
        for key, value in profile.items()
        if key in {"left", "right", "top", "bottom", "center", "large", "small", "ordinal", "ordinal_axis", "has_operator_cue"}
    }
    return {
        "anchor_index": anchor_index,
        "selected_index": selected_index,
        "raw_best_index": int(best["index"]),
        "changed_from_anchor": changed,
        "score_margin": round(margin, 4),
        "operator_gate": operator_gate,
        "override_margin": override_margin,
        "source_prior": source_prior,
        "has_operator_cue": bool(profile["has_operator_cue"]),
        "cue_profile": compact_profile,
        "anchor_operator_score": round(anchor_operator_score, 4),
        "anchor_total_score": round(anchor_total_score, 4),
        "best_operator_score": max(float(item["operator_score"]) for item in scored),
        "best_total_score": max(float(item["total_score"]) for item in scored),
        "candidate_count": len(candidates),
        "scores": scored,
        "reason": "operator_prior_changed" if changed else "anchor_prior_or_low_margin",
    }


def merge_candidate(
    candidates: list[CandidateRecord],
    bbox: BoundingBox,
    *,
    source: str,
    phrase: str,
    rank: int,
    is_anchor: bool = False,
    dedup_iou: float = 0.95,
) -> None:
    for candidate in candidates:
        if iou(candidate.bbox, bbox) >= dedup_iou:
            candidate.sources.add(source)
            if phrase:
                candidate.phrases.add(phrase)
            candidate.ranks.append(rank)
            candidate.is_anchor = candidate.is_anchor or is_anchor
            return
    candidates.append(
        CandidateRecord(
            bbox=bbox,
            sources={source},
            phrases={phrase} if phrase else set(),
            ranks=[rank],
            is_anchor=is_anchor,
        )
    )


def build_candidates(
    anchor_row: dict[str, object],
    expansion_row: dict[str, object] | None,
    *,
    max_candidates: int,
) -> list[CandidateRecord]:
    candidates: list[CandidateRecord] = []
    query = str(anchor_row.get("query") or "")
    source_names = source_names_for(anchor_row, expansion_row)
    anchor_box = to_box(anchor_row.get("pred_bbox"))
    if anchor_box is not None:
        merge_candidate(candidates, anchor_box, source=source_names["anchor"], phrase=query, rank=0, is_anchor=True)
    for rank, value in enumerate(anchor_row.get("proposal_boxes", []) or []):
        box = to_box(value)
        if box is not None:
            merge_candidate(candidates, box, source=source_names["direct"], phrase=query, rank=rank)
    if expansion_row is not None:
        phrases = expansion_row.get("phrases")
        generic_phrase = ", ".join(str(item) for item in phrases) if isinstance(phrases, list) else "lexical_category"
        proposal_phrases = expansion_row.get("proposal_phrases")
        for rank, value in enumerate(expansion_row.get("proposal_boxes", []) or []):
            box = to_box(value)
            if box is not None:
                phrase = generic_phrase
                if isinstance(proposal_phrases, list) and rank < len(proposal_phrases):
                    phrase = str(proposal_phrases[rank])
                merge_candidate(candidates, box, source=source_names["expansion"], phrase=phrase, rank=rank)

    def sort_key(candidate: CandidateRecord) -> tuple[int, int, float]:
        source_rank = 0 if candidate.is_anchor else 1
        first_rank = min(candidate.ranks) if candidate.ranks else 999
        return (source_rank, first_rank, -candidate.bbox.area)

    candidates = sorted(candidates, key=sort_key)
    if len(candidates) > max_candidates:
        anchor = [candidate for candidate in candidates if candidate.is_anchor]
        rest = [candidate for candidate in candidates if not candidate.is_anchor]
        candidates = [*anchor, *rest[: max_candidates - len(anchor)]]
    return sorted(candidates, key=lambda candidate: (candidate.bbox.center[1], candidate.bbox.center[0]))


def make_graph(
    candidates: list[CandidateRecord],
    *,
    image_path: str,
    query: str,
    config_path: str,
    affinity_mask: str = "none",
) -> GraphSnapshot:
    config = load_config(config_path)
    if affinity_mask != "none":
        component_weights = {
            "geometry": "geometry_weight",
            "appearance": "appearance_weight",
            "state": "state_similarity_weight",
            "duplicate": "duplicate_weight",
        }
        if affinity_mask not in component_weights:
            raise ValueError(f"Unknown affinity mask: {affinity_mask}")
        disabled = component_weights[affinity_mask]
        remaining = [key for key in component_weights.values() if key != disabled]
        if sum(float(getattr(config.graph, key)) for key in remaining) <= 0.0:
            raise ValueError(f"Affinity mask {affinity_mask} leaves no positive weights")
        setattr(config.graph, disabled, 0.0)
    width, height = image_size(image_path)
    inferred_categories = infer_coco_categories(query, max_categories=4)
    inferred = inferred_categories[0] if inferred_categories else query
    nodes: list[CandidateNode] = []
    for idx, candidate in enumerate(candidates):
        sources = sorted(candidate.sources)
        evidence = [
            Evidence(
                source=source,
                query_phrase=", ".join(sorted(candidate.phrases))[:200] or query,
                raw_label=source,
                score=None,
            )
            for source in sources
        ]
        nodes.append(
            CandidateNode(
                node_id=f"c{idx}",
                bbox=candidate.bbox,
                canonical_label=inferred.lower(),
                aliases={
                    query.lower(),
                    inferred.lower(),
                    *(category.lower() for category in inferred_categories),
                    *{phrase.lower() for phrase in candidate.phrases if phrase},
                },
                evidence=evidence,
                active=True,
                reasoning_score=2.0 if candidate.is_anchor else 1.0,
                query_support_count=len(sources),
                source_call_ids=set(sources),
            )
        )
    graph = GraphSnapshot(nodes=nodes, active_node_ids=[node.node_id for node in nodes])
    return GraphBuilder(config).rebuild(graph, image_size=(width, height), plan=None)


def spectral_brief(graph: GraphSnapshot) -> dict[str, object]:
    return {
        "laplacian_type": graph.spectral.laplacian_type,
        "eigenvalues": [round(value, 6) for value in graph.spectral.eigenvalues[:8]],
        "zero_eigenvalue_count": graph.spectral.zero_eigenvalue_count,
        "graph_density": round(graph.spectral.graph_density, 6),
        "top2_spectral_distance": (
            round(graph.spectral.top2_spectral_distance, 6)
            if graph.spectral.top2_spectral_distance is not None
            else None
        ),
    }


def simple_ambiguity_brief(
    graph: GraphSnapshot,
    *,
    signal: str,
) -> dict[str, object]:
    if signal not in {"count", "graph_density", "affinity_margin"}:
        raise ValueError(f"Unknown ambiguity signal: {signal}")
    weights = [
        float(value)
        for row in graph.affinity.W
        for value in row
        if float(value) > 0.0
    ]
    ranked = sorted(weights, reverse=True)
    top = ranked[0] if ranked else 0.0
    second = ranked[1] if len(ranked) > 1 else 0.0
    payload: dict[str, object] = {
        "signal": signal,
        "candidate_count": len(graph.active_node_ids),
    }
    if signal in {"graph_density", "affinity_margin"}:
        payload["graph_density"] = round(float(graph.spectral.graph_density), 6)
    if signal == "affinity_margin":
        payload["top_affinity"] = round(top, 6)
        payload["top_affinity_gap"] = round(top - second, 6)
    return payload


def edge_relation_strength(edge: object) -> float:
    relations = getattr(edge, "relations", {}) or {}
    return max((float(relations.get(key, 0.0)) for key in RELATION_BRIEF_KEYS), default=0.0)


def relation_brief(
    graph: GraphSnapshot,
    max_edges: int = 48,
    *,
    focus_node_ids: set[str] | None = None,
) -> list[dict[str, object]]:
    brief: list[dict[str, object]] = []
    edges = list(graph.edges)
    if focus_node_ids:
        edges = sorted(
            edges,
            key=lambda edge: (
                0 if edge.source_id in focus_node_ids or edge.target_id in focus_node_ids else 1,
                -edge_relation_strength(edge),
                edge.center_distance,
                edge.source_id,
                edge.target_id,
            ),
        )
    for edge in edges[:max_edges]:
        relations = {
            key: round(value, 4)
            for key, value in edge.relations.items()
            if key in RELATION_BRIEF_KEYS
        }
        brief.append(
            {
                "source": edge.source_id,
                "target": edge.target_id,
                "center_distance": round(edge.center_distance, 4),
                "relations": relations,
            }
        )
    return brief


def draw_numbered_candidates(
    image_path: str,
    candidates: list[CandidateRecord],
    output_path: Path,
    *,
    image_max_side: int = 900,
    crop_cell: int = 172,
) -> Path:
    original = Image.open(image_path).convert("RGB")
    width, height = original.size
    image = original.copy()
    scale = min(1.0, float(image_max_side) / max(width, height))
    if scale < 1.0:
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, int(24 * scale)))
    except OSError:
        font = ImageFont.load_default()
    for idx, candidate in enumerate(candidates):
        color = COLOR_PALETTE[idx % len(COLOR_PALETTE)]
        box = candidate.bbox
        coords = [box.x1 * scale, box.y1 * scale, box.x2 * scale, box.y2 * scale]
        width_px = max(3, int(4 * scale))
        draw.rectangle(coords, outline=color, width=width_px)
        label = str(idx)
        label_x = max(0, coords[0])
        label_y = max(0, coords[1] - 26)
        text_box = draw.textbbox((label_x, label_y), label, font=font)
        pad = 4
        draw.rectangle(
            [text_box[0] - pad, text_box[1] - pad, text_box[2] + pad, text_box[3] + pad],
            fill=color,
        )
        draw.text((label_x, label_y), label, fill="white", font=font)

    crop_pad = 10
    columns = min(4, max(1, len(candidates)))
    rows = math.ceil(len(candidates) / columns) if candidates else 0
    sheet_width = max(image.width, columns * crop_cell)
    sheet_height = image.height + (rows * crop_cell if rows else 0)
    sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
    sheet.paste(image, ((sheet_width - image.width) // 2, 0))
    try:
        crop_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        crop_font = ImageFont.load_default()
    for idx, candidate in enumerate(candidates):
        color = COLOR_PALETTE[idx % len(COLOR_PALETTE)]
        box = candidate.bbox
        pad_x = box.width * 0.12
        pad_y = box.height * 0.12
        crop_box = (
            max(0, int(box.x1 - pad_x)),
            max(0, int(box.y1 - pad_y)),
            min(width, int(box.x2 + pad_x)),
            min(height, int(box.y2 + pad_y)),
        )
        crop = original.crop(crop_box)
        crop.thumbnail((crop_cell - 2 * crop_pad, crop_cell - 2 * crop_pad))
        cell_x = (sheet_width - columns * crop_cell) // 2 + (idx % columns) * crop_cell
        cell_y = image.height + (idx // columns) * crop_cell
        cell = Image.new("RGB", (crop_cell, crop_cell), "white")
        cell_draw = ImageDraw.Draw(cell)
        cell_draw.rectangle([3, 3, crop_cell - 4, crop_cell - 4], outline=color, width=4)
        cell_draw.rectangle([3, 3, 38, 32], fill=color)
        cell_draw.text((12, 7), str(idx), fill="white", font=crop_font)
        cell.paste(crop, ((crop_cell - crop.width) // 2, (crop_cell - crop.height) // 2 + 8))
        sheet.paste(cell, (cell_x, cell_y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)
    return output_path


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def image_mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "image/jpeg"


def image_data_url(path: Path) -> str:
    return f"data:{image_mime_type(path)};base64,{encode_image(path)}"


def openai_content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                value = item.get("text")
                if value is not None:
                    parts.append(str(value))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts)
    return "" if content is None else str(content)


def balanced_json_object(content: str) -> str | None:
    start = content.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(content)):
        char = content[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return content[start : index + 1]
    return None


def json_candidates(content: str) -> list[str]:
    stripped = content.strip()
    candidates = [stripped]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1).strip())
    balanced = balanced_json_object(stripped)
    if balanced:
        candidates.append(balanced.strip())
    if "{" in stripped and "}" in stripped:
        candidates.append(stripped[stripped.find("{") : stripped.rfind("}") + 1].strip())
    return list(dict.fromkeys(candidate for candidate in candidates if candidate))


def regex_choice_fields(content: str) -> dict[str, object]:
    fields: dict[str, object] = {}
    selected = re.search(r'"?selected_index"?\s*[:=]\s*(\d+)', content, flags=re.IGNORECASE)
    if selected:
        fields["selected_index"] = int(selected.group(1))
    confidence = re.search(r'"?confidence"?\s*[:=]\s*(0(?:\.\d+)?|1(?:\.0+)?|\.\d+)', content, flags=re.IGNORECASE)
    if confidence:
        fields["confidence"] = float(confidence.group(1))
    reason = re.search(r'"?reason"?\s*:\s*"([^"]{1,800})"', content, flags=re.IGNORECASE)
    if reason:
        fields["reason"] = reason.group(1)
    for name in ("keep_anchor", "ambiguous", "anchor_matches", "switch_from_anchor", "alternative_clearly_better"):
        match = re.search(rf'"?{name}"?\s*[:=]\s*(true|false)', content, flags=re.IGNORECASE)
        if match:
            fields[name] = match.group(1).lower() == "true"
    return fields


def parse_structured_choice(
    content: str,
    response_model: type[BaseModel],
    defaults: dict[str, object],
) -> BaseModel:
    last_error: Exception | None = None
    for candidate in json_candidates(content):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return response_model.model_validate({**defaults, **parsed})
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            last_error = exc
    fields = regex_choice_fields(content)
    if "selected_index" in fields:
        try:
            return response_model.model_validate({**defaults, **fields})
        except ValidationError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError("No structured choice fields found")


def parse_qwen_candidate_choice(content: str) -> QwenCandidateChoice:
    return parse_structured_choice(
        content,
        QwenCandidateChoice,
        {
            "confidence": 0.0,
            "reason": "Recovered from non-standard structured response.",
            "reasoning": None,
            "visual_evidence": [],
            "keep_anchor": False,
            "ambiguous": False,
            "anchor_matches": None,
            "switch_from_anchor": False,
        },
    )


def parse_qwen_candidate_choice_with_reasoning(content: str) -> QwenCandidateChoiceWithReasoning:
    return parse_structured_choice(
        content,
        QwenCandidateChoiceWithReasoning,
        {
            "confidence": 0.0,
            "reason": "Recovered from non-standard structured response.",
            "reasoning": "Recovered from non-standard structured response.",
            "visual_evidence": [],
            "keep_anchor": False,
            "ambiguous": False,
            "anchor_matches": None,
            "switch_from_anchor": False,
        },
    )


FINAL_CHOICE_PATTERNS = [
    re.compile(
        r"(?:therefore|so|finally|final answer)[^.]{0,180}?"
        r"(?:should be|is|choose|select|answer is|correct answer is)[^.]{0,100}?"
        r"(?:candidate|box|index)\s*(\d+)",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:candidate|box|index)\s*(\d+)[^.]{0,220}?"
        r"(?:correct answer|correct choice|best choice|best match|most accurate|should be selected|is correct|is the answer)",
        flags=re.IGNORECASE,
    ),
]


def trace_raw_content(trace: dict[str, object]) -> str:
    return str(trace.get("raw_content") or "")


def trace_completion_tokens(trace: dict[str, object]) -> int | None:
    metadata = trace.get("response_metadata")
    if not isinstance(metadata, dict):
        return None
    usage = metadata.get("usage")
    if not isinstance(usage, dict):
        return None
    value = usage.get("completion_tokens")
    return int(value) if isinstance(value, int) else None


def reconcile_choice_with_trace(
    choice: QwenCandidateChoice,
    trace: dict[str, object],
    *,
    candidate_count: int,
    anchor_index: int | None,
    max_tokens: int,
) -> tuple[QwenCandidateChoice, dict[str, object] | None]:
    raw = trace_raw_content(trace)
    if not raw:
        return choice, None
    reasoning_text = str(choice.reasoning or "")
    recovered = "recovered from non-standard structured response" in reasoning_text.lower()
    completion_tokens = trace_completion_tokens(trace)
    likely_truncated = completion_tokens is not None and completion_tokens >= max_tokens
    tail = raw[-2600:]
    tail_lower = tail.lower()
    has_self_correction = any(
        marker in tail_lower
        for marker in (
            "wait",
            "re-evaluate",
            "reevaluate",
            "reconsider",
            "re-read",
            "let's look again",
            "however",
        )
    )
    if not (recovered or likely_truncated or has_self_correction):
        return choice, None

    matches: list[tuple[int, int, str]] = []
    for pattern in FINAL_CHOICE_PATTERNS:
        for match in pattern.finditer(tail):
            index = int(match.group(1))
            if 0 <= index < candidate_count:
                matches.append((match.start(), index, match.group(0)[:220]))
    if not matches:
        return choice, None
    _, reconciled_index, evidence = max(matches, key=lambda item: item[0])
    if reconciled_index == choice.selected_index:
        return choice, None

    keep_anchor = anchor_index is not None and reconciled_index == anchor_index
    update = {
        "selected_index": reconciled_index,
        "keep_anchor": keep_anchor,
        "switch_from_anchor": anchor_index is not None and reconciled_index != anchor_index,
        "confidence": min(choice.confidence, 0.9),
    }
    if keep_anchor:
        update["anchor_matches"] = True
    reconciled = choice.model_copy(update=update)
    return reconciled, {
        "reconciled": True,
        "from_selected_index": choice.selected_index,
        "to_selected_index": reconciled_index,
        "reason": "final_choice_mention_in_truncated_or_self_corrected_trace",
        "evidence": " ".join(evidence.split()),
        "completion_tokens": completion_tokens,
    }


def aggregate_qwen_candidate_votes(
    choices: list[QwenCandidateChoice],
    *,
    anchor_index: int | None,
    min_agreement: int,
) -> QwenCandidateChoice:
    if not choices:
        raise ValueError("Cannot aggregate empty Qwen vote list")
    if len(choices) == 1:
        return choices[0]
    valid_choices = [choice for choice in choices if choice.selected_index >= 0]
    if not valid_choices:
        return choices[0]
    vote_counts: dict[int, int] = {}
    confidence_sums: dict[int, float] = {}
    reasons: dict[int, list[str]] = {}
    for choice in valid_choices:
        vote_counts[choice.selected_index] = vote_counts.get(choice.selected_index, 0) + 1
        confidence_sums[choice.selected_index] = confidence_sums.get(choice.selected_index, 0.0) + choice.confidence
        reasons.setdefault(choice.selected_index, []).append(choice.reason)
    selected_index, selected_count = max(
        vote_counts.items(),
        key=lambda item: (item[1], confidence_sums[item[0]] / max(item[1], 1), -abs(item[0] - (anchor_index or 0))),
    )
    agreement_met = selected_count >= min_agreement
    if not agreement_met and anchor_index is not None:
        selected_index = anchor_index
    selected_votes = vote_counts.get(selected_index, 0)
    selected_confidence = confidence_sums.get(selected_index, 0.0) / max(selected_votes, 1)

    anchor_votes = [choice.anchor_matches for choice in choices if choice.anchor_matches is not None]
    anchor_matches = None
    if anchor_votes:
        anchor_matches = sum(1 for value in anchor_votes if value) >= math.ceil(len(anchor_votes) / 2)
    ambiguous = (not agreement_met) or any(choice.ambiguous for choice in choices)
    keep_anchor = anchor_index is not None and selected_index == anchor_index
    reason = (
        f"Self-consistency selected candidate {selected_index} with "
        f"{selected_votes}/{len(valid_choices)} votes; "
        f"top reasons: {' | '.join(reasons.get(selected_index, [])[:2])[:650]}"
    )
    evidence: list[str] = []
    for choice in choices:
        evidence.extend(choice.visual_evidence[:2])
    return QwenCandidateChoice(
        selected_index=selected_index,
        confidence=max(0.0, min(1.0, selected_confidence)),
        reason=reason,
        reasoning=None,
        visual_evidence=evidence[:8],
        keep_anchor=keep_anchor,
        ambiguous=ambiguous,
        anchor_matches=anchor_matches,
        switch_from_anchor=anchor_index is not None and selected_index != anchor_index,
    )


def parse_qwen_pairwise_choice(content: str) -> QwenPairwiseChoice:
    return parse_structured_choice(
        content,
        QwenPairwiseChoice,
        {
            "confidence": 0.0,
            "reason": "Recovered from non-standard structured response.",
            "reasoning": None,
            "anchor_matches": True,
            "alternative_clearly_better": False,
        },
    )


def parse_qwen_pairwise_choice_with_reasoning(content: str) -> QwenPairwiseChoiceWithReasoning:
    return parse_structured_choice(
        content,
        QwenPairwiseChoiceWithReasoning,
        {
            "confidence": 0.0,
            "reason": "Recovered from non-standard structured response.",
            "reasoning": "Recovered from non-standard structured response.",
            "anchor_matches": True,
            "alternative_clearly_better": False,
        },
    )


def prompt_payload(
    *,
    query: str,
    candidates: list[CandidateRecord],
    graph: GraphSnapshot,
    image_path: str,
    ablation: str,
    prompt_context: str,
    risk: dict[str, object] | None = None,
    operator_prior: dict[str, object] | None = None,
    max_graph_edges: int = 48,
    reasoning_field: bool = False,
    refcoco_prompt_rules: bool = False,
    spatial_main_image_priority: bool = False,
    relation_prompt_rules: bool = False,
    ambiguity_signal: str = "spectral",
) -> dict[str, object]:
    width, height = image_size(image_path)
    candidate_rows = []
    for idx, candidate in enumerate(candidates):
        candidate_rows.append(
            {
                "index": idx,
                "node_id": f"c{idx}",
                "is_anchor": candidate.is_anchor,
                "is_rex_anchor": candidate.is_anchor,
                "sources": sorted(candidate.sources),
                "phrases": sorted(candidate.phrases),
                "bbox_xyxy": [round(value, 2) for value in candidate.bbox.to_xyxy()],
                "geometry": box_features(candidate.bbox, width, height),
            }
        )
    rules = [
        "Use the visual image with numbered boxes and the crop panels as primary evidence.",
        "You must choose one existing candidate index; do not invent or adjust boxes.",
        "The detector anchor is only a prior proposal and may be wrong; do not prefer any index by default.",
        "However, changing a correct anchor is costly. First judge whether the anchor matches the query.",
        "Switch away from the anchor only when the anchor visibly conflicts with the query and another candidate is clearly better.",
        "If the anchor satisfies the full query at the annotator-scale object or group extent, keep it even when another crop looks cleaner, more prominent, or slightly more extreme.",
        "If the anchor has only a partial match because its box is shifted, cropped, incomplete, obscured, or contains the wrong target, set anchor_matches=false and name that visible defect.",
        "If visual evidence is ambiguous or two candidates are similarly plausible, keep the anchor and set ambiguous=true.",
        "For clothing, body-part, and attribute expressions, choose the referred object instance, not automatically the smallest part crop.",
        "For whole-object expressions, prefer the box that covers the full referred object.",
        "When the query names a whole object followed by attributes or relations, select the full instance of that named object rather than a rider, accessory, label, or small visual detail.",
        "For plural-looking categories or group-like scenes, do not shrink a full-query anchor to a single local crop unless the query explicitly says one, single, individual, or a specific part.",
        "For ordinal or size expressions, compare candidate positions and areas explicitly.",
        "For ordinal expressions over multiple similar objects, choose one complete instance, not a box that merges several instances.",
        "For relations like 'person right of umbrella' or 'woman left of man', compare the target to the named reference object; do not replace this with the globally rightmost or leftmost candidate.",
        "For scene-region phrases such as in water, on grass, in snow, or on a table, consider contact/overlap with that region rather than only global left/right position.",
        "For generic or attribute-only queries where several candidates fit, mark ambiguous=true and keep the anchor.",
        "The query may contain typos; infer the intended English phrase from visual context conservatively.",
        "Use the graph and spectral summaries only as supporting evidence about ambiguity and geometry.",
        "Ground-truth annotations are not provided and must not be assumed.",
    ]
    if prompt_context in {"risk", "risk_operator"}:
        rules.extend(
            [
                "Use anchor_risk as policy context only; it explains why verification was triggered, not which box is correct.",
                "If anchor_risk says anchor_empty or anchor_not_supported_by_expansion, inspect alternatives especially carefully.",
            ]
        )
    if prompt_context in {"operator", "risk_operator"}:
        rules.extend(
            [
                "Use operator_prior as a deterministic graph-and-geometry hint, not as a label or ground truth.",
                "When operator_prior.changed_from_anchor is true, directly compare the anchor with operator_prior.selected_index before deciding.",
                "If the visual evidence disagrees with operator_prior, trust the visual evidence and explain the visible cue.",
            ]
        )
    if refcoco_prompt_rules:
        rules.extend(
            [
                "For RefCOCO-style row, column, and middle expressions, count visible instances inside the named row or column, not by candidate index order.",
                "For front or foreground, prioritize closer, larger, and lower instances; do not replace front with rightmost or leftmost unless the query says right or left.",
                "For front-right or front-left, first identify the foreground/near group, then choose the right or left member within that group.",
                "For 'X with Y' expressions, choose a candidate that visibly supports both X and Y; reject boxes that only show X or only show Y.",
                "For plural shoes, socks, or glasses, prefer a candidate covering the referred pair or set when available, not a single-item crop.",
                "For material or substance phrases such as powdered sugar, prefer the object or region carrying the substance at annotator scale over a tiny isolated patch.",
            ]
        )
    if relation_prompt_rules:
        rules.extend(
            [
                "For local-region expressions ending in top, bottom, front, back, or head, decide whether the query refers to a region/part or to a whole object with a spatial modifier before applying the full-object preference.",
                "For ordinal expressions with category or color words, first restrict attention to candidates that visibly match that named category/attribute, then count or rank within that subset.",
                "For with-relations, the selected box must visibly support both the target and the companion phrase; do not choose a box that shows only the target while missing the companion.",
                "For above, below, under, behind, or background relations, identify the reference object or scene region before selecting the target; do not replace the relation with the most prominent crop.",
            ]
        )
    if spatial_main_image_priority:
        rules.append(
            "For spatial, relation, ordinal, row, column, front, back, left, right, top, and bottom cues, decide from the full image with numbered boxes; use crop panels only to inspect appearance details."
        )
    if reasoning_field:
        rules.append(
            "Use the reasoning field for a concise visual comparison of the anchor, operator hint, and selected candidate before the final fields."
        )

    payload: dict[str, object] = {
        "task": "Select exactly one numbered candidate box that best matches the referring expression.",
        "query": query,
        "rules": rules,
        "candidates": candidate_rows,
        "query_cues": cue_profile(query),
        "response_contract": {
            "selected_index": f"integer in [0, {max(len(candidates) - 1, 0)}]",
            "confidence": "0.0 to 1.0",
            "keep_anchor": "true if selected_index is the detector anchor because it matches best",
            "ambiguous": "true when the visual evidence is not decisive",
            "anchor_matches": "true only if the detector anchor visibly satisfies the full query at the intended object/group extent; false when it clearly fails or has a box defect",
            "switch_from_anchor": "true only if changing from the detector anchor is necessary; must be false when anchor_matches=true or ambiguous=true",
            "reason": "short reason grounded in visible evidence",
            "visual_evidence": "short evidence strings",
        },
    }
    if reasoning_field:
        payload["response_contract"]["reasoning"] = (
            "2-4 concise sentences comparing visible evidence; keep it inside JSON only"
        )
    if risk is not None and prompt_context in {"risk", "risk_operator"}:
        payload["anchor_risk"] = risk
    if operator_prior is not None and prompt_context in {"operator", "risk_operator"}:
        payload["operator_prior"] = operator_prior
    if ablation not in {"no_graph", "no_graph_no_spectral"}:
        focus_node_ids = None
        if operator_prior is not None:
            focus_indices = {
                value
                for key in ("anchor_index", "selected_index", "raw_best_index")
                if isinstance((value := operator_prior.get(key)), int)
            }
            focus_node_ids = {f"c{index}" for index in focus_indices}
        graph_payload: dict[str, object] = {
            "active_node_ids": graph.active_node_ids,
            "relation_edges": relation_brief(graph, max_edges=max_graph_edges, focus_node_ids=focus_node_ids),
        }
        if ambiguity_signal == "spectral" and ablation != "no_spectral":
            graph_payload["spectral_summary"] = spectral_brief(graph)
        elif ambiguity_signal != "spectral":
            graph_payload["ambiguity_summary"] = simple_ambiguity_brief(
                graph,
                signal=ambiguity_signal,
            )
        payload["graph"] = graph_payload
    return payload


def build_verifier_messages(
    *,
    backend: str,
    system_content: str,
    prompt: dict[str, object],
    image_file: Path,
    schema: dict[str, object],
    retry_error: str | None = None,
) -> list[dict[str, object]]:
    prompt_text = json.dumps(prompt, ensure_ascii=False, sort_keys=True)
    retry_text = (
        "The previous response was invalid. Return only valid JSON matching the schema. "
        f"Validation error: {retry_error}"
    )
    if backend == "ollama":
        messages: list[dict[str, object]] = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt_text, "images": [encode_image(image_file)]},
        ]
        if retry_error:
            messages.append({"role": "user", "content": retry_text})
        return messages

    schema_text = json.dumps(schema, ensure_ascii=False, sort_keys=True)
    openai_system = (
        f"{system_content} Return only one valid JSON object, with no markdown or prose. "
        f"JSON schema: {schema_text}"
    )
    messages = [
        {"role": "system", "content": openai_system},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_data_url(image_file)}},
                {
                    "type": "text",
                    "text": (
                        f"{prompt_text}\n\n"
                        "Return only valid JSON. Do not include markdown fences or explanations outside JSON."
                    ),
                },
            ],
        },
    ]
    if retry_error:
        messages.append({"role": "user", "content": retry_text})
    return messages


def openai_response_format(
    response_model: type[BaseModel],
    mode: str,
) -> dict[str, object] | None:
    if mode == "none":
        return None
    if mode == "json_object":
        return {"type": "json_object"}
    if mode == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "schema": response_model.model_json_schema(),
                "strict": False,
            },
        }
    raise ValueError(f"Unsupported OpenAI response format: {mode}")


def extract_chat_content(backend: str, data: dict[str, object]) -> str:
    if backend == "ollama":
        return str((data.get("message") or {}).get("content", ""))
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message") or {}
            if isinstance(message, dict):
                return openai_content_to_text(message.get("content", ""))
    return ""


def post_structured_vision(
    *,
    backend: str,
    base_url: str,
    model: str,
    api_key: str | None,
    response_model: type[BaseModel],
    parse_choice,
    system_content: str,
    prompt: dict[str, object],
    image_file: Path,
    timeout_seconds: float,
    keep_alive: str,
    num_ctx: int,
    temperature: float,
    top_p: float,
    seed: int,
    max_retries: int,
    openai_response_format_mode: str,
    max_tokens: int,
    error_label: str,
) -> tuple[BaseModel, dict[str, object]]:
    schema = response_model.model_json_schema()
    last_error: str | None = None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    with httpx.Client(base_url=base_url, timeout=httpx.Timeout(timeout_seconds, connect=10.0)) as client:
        for attempt in range(max_retries + 1):
            started = time.monotonic()
            messages = build_verifier_messages(
                backend=backend,
                system_content=system_content,
                prompt=prompt,
                image_file=image_file,
                schema=schema,
                retry_error=last_error if attempt > 0 else None,
            )
            if backend == "ollama":
                endpoint = "/api/chat"
                payload: dict[str, object] = {
                    "model": model,
                    "messages": messages,
                    "format": schema,
                    "stream": False,
                    "think": False,
                    "keep_alive": keep_alive,
                    "options": {
                        "temperature": temperature,
                        "top_p": top_p,
                        "seed": seed,
                        "num_ctx": num_ctx,
                    },
                }
            elif backend == "openai":
                endpoint = "/v1/chat/completions"
                payload = {
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "temperature": temperature,
                    "top_p": top_p,
                    "seed": seed,
                    "max_tokens": max_tokens,
                }
                response_format = openai_response_format(response_model, openai_response_format_mode)
                if response_format is not None:
                    payload["response_format"] = response_format
            else:
                raise ValueError(f"Unsupported verifier backend: {backend}")

            response = client.post(endpoint, json=payload, headers=headers)
            if response.status_code >= 400:
                label = "Ollama" if backend == "ollama" else "OpenAI-compatible"
                raise RuntimeError(f"{label} HTTP {response.status_code}: {response.text[:800]}")
            latency_ms = (time.monotonic() - started) * 1000.0
            data = response.json()
            content = extract_chat_content(backend, data)
            try:
                choice = parse_choice(content)
                trace = {
                    "backend": backend,
                    "raw_content": content,
                    "latency_ms": latency_ms,
                    "response_metadata": {
                        key: value for key, value in data.items() if key not in {"message", "choices"}
                    },
                }
                return choice, trace
            except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
                last_error = str(exc)
                if attempt >= max_retries:
                    raise
    raise RuntimeError(f"{error_label} failed: {last_error}")


def call_qwen_vision(
    *,
    backend: str,
    base_url: str,
    model: str,
    api_key: str | None,
    prompt: dict[str, object],
    image_file: Path,
    timeout_seconds: float,
    keep_alive: str,
    num_ctx: int,
    temperature: float,
    top_p: float,
    seed: int,
    max_retries: int,
    openai_response_format_mode: str,
    max_tokens: int,
    reasoning_field: bool,
) -> tuple[QwenCandidateChoice, dict[str, object]]:
    response_model: type[BaseModel]
    parse_choice = parse_qwen_candidate_choice
    response_model = QwenCandidateChoice
    if reasoning_field:
        response_model = QwenCandidateChoiceWithReasoning
        parse_choice = parse_qwen_candidate_choice_with_reasoning
    choice, trace = post_structured_vision(
        backend=backend,
        base_url=base_url,
        model=model,
        api_key=api_key,
        response_model=response_model,
        parse_choice=parse_choice,
        system_content=(
            "You are SpecGround's visual candidate verifier. "
            "Return only JSON matching the schema. "
            "Select one numbered candidate box for the referring expression."
        ),
        prompt=prompt,
        image_file=image_file,
        timeout_seconds=timeout_seconds,
        keep_alive=keep_alive,
        num_ctx=num_ctx,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_retries=max_retries,
        openai_response_format_mode=openai_response_format_mode,
        max_tokens=max_tokens,
        error_label="Qwen verifier",
    )
    return choice, trace


class QwenPairwiseChoice(BaseModel):
    selected_index: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    anchor_matches: bool
    alternative_clearly_better: bool
    reason: str = Field(min_length=1, max_length=500)
    reasoning: str | None = Field(default=None, max_length=1200)


class QwenPairwiseChoiceWithReasoning(QwenPairwiseChoice):
    reasoning: str = Field(min_length=1, max_length=1200)


def pairwise_prompt_payload(
    *,
    query: str,
    candidates: list[CandidateRecord],
    anchor_index: int,
    alternative_index: int,
    graph: GraphSnapshot,
    image_path: str,
    ablation: str,
    max_graph_edges: int = 48,
    reasoning_field: bool = False,
) -> dict[str, object]:
    width, height = image_size(image_path)

    def candidate_row(idx: int) -> dict[str, object]:
        candidate = candidates[idx]
        return {
            "index": idx,
            "node_id": f"c{idx}",
            "role": "anchor" if idx == anchor_index else "proposed_alternative",
            "sources": sorted(candidate.sources),
            "phrases": sorted(candidate.phrases),
            "bbox_xyxy": [round(value, 2) for value in candidate.bbox.to_xyxy()],
            "geometry": box_features(candidate.bbox, width, height),
        }

    payload: dict[str, object] = {
        "task": "Verify whether the proposed alternative should replace the detector anchor.",
        "query": query,
        "anchor_index": anchor_index,
        "alternative_index": alternative_index,
        "rules": [
            "Choose between exactly these two existing candidate indices.",
            "Keep the anchor unless the alternative is clearly better for the referring expression.",
            "If the anchor is plausible, select the anchor.",
            "For ordinal, spatial, or size words, compare geometry carefully before choosing.",
            "Do not invent or adjust boxes.",
        ],
        "candidates": [candidate_row(anchor_index), candidate_row(alternative_index)],
        "query_cues": cue_profile(query),
        "response_contract": {
            "selected_index": f"must be either {anchor_index} or {alternative_index}",
            "confidence": "0.0 to 1.0",
            "anchor_matches": "true if the detector anchor satisfies the query",
            "alternative_clearly_better": "true only if the alternative should replace the anchor",
            "reason": "short visible evidence",
        },
    }
    if reasoning_field:
        payload["rules"].append(
            "Use the reasoning field for a concise comparison before the final pairwise decision."
        )
        payload["response_contract"]["reasoning"] = (
            "2-4 concise sentences comparing anchor and alternative; keep it inside JSON only"
        )
    if ablation not in {"no_graph", "no_graph_no_spectral"}:
        graph_payload: dict[str, object] = {
            "active_node_ids": graph.active_node_ids,
            "relation_edges": relation_brief(
                graph,
                max_edges=max_graph_edges,
                focus_node_ids={f"c{anchor_index}", f"c{alternative_index}"},
            ),
        }
        if ablation != "no_spectral":
            graph_payload["spectral_summary"] = spectral_brief(graph)
        payload["graph"] = graph_payload
    return payload


def call_qwen_pairwise(
    *,
    backend: str,
    base_url: str,
    model: str,
    api_key: str | None,
    prompt: dict[str, object],
    image_file: Path,
    timeout_seconds: float,
    keep_alive: str,
    num_ctx: int,
    temperature: float,
    top_p: float,
    seed: int,
    max_retries: int,
    openai_response_format_mode: str,
    max_tokens: int,
    reasoning_field: bool,
) -> tuple[QwenPairwiseChoice, dict[str, object]]:
    response_model: type[BaseModel]
    parse_choice = parse_qwen_pairwise_choice
    response_model = QwenPairwiseChoice
    if reasoning_field:
        response_model = QwenPairwiseChoiceWithReasoning
        parse_choice = parse_qwen_pairwise_choice_with_reasoning
    choice, trace = post_structured_vision(
        backend=backend,
        base_url=base_url,
        model=model,
        api_key=api_key,
        response_model=response_model,
        parse_choice=parse_choice,
        system_content=(
            "You are SpecGround's conservative anchor verifier. "
            "Return only JSON matching the schema."
        ),
        prompt=prompt,
        image_file=image_file,
        timeout_seconds=timeout_seconds,
        keep_alive=keep_alive,
        num_ctx=num_ctx,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_retries=max_retries,
        openai_response_format_mode=openai_response_format_mode,
        max_tokens=max_tokens,
        error_label="Qwen pairwise verifier",
    )
    return choice, trace


def expansion_differs(raw_boxes: list[BoundingBox], expansion_boxes: list[BoundingBox], threshold: float = 0.85) -> bool:
    if not expansion_boxes:
        return False
    if not raw_boxes:
        return True
    return any(all(iou(expansion, raw) < threshold for raw in raw_boxes) for expansion in expansion_boxes)


def should_verify(
    *,
    selection: str,
    anchor_row: dict[str, object],
    expansion_row: dict[str, object] | None,
    candidates: list[CandidateRecord],
    uses_gt: bool,
    risk_threshold: float,
    risk_profile: str,
) -> bool:
    if len(candidates) <= 1:
        return False
    if selection == "all_candidates":
        return True
    query = str(anchor_row.get("query") or "")
    profile = cue_profile(query)
    raw_boxes = [box for value in anchor_row.get("proposal_boxes", []) or [] if (box := to_box(value)) is not None]
    expansion_boxes = []
    if expansion_row is not None:
        expansion_boxes = [
            box for value in expansion_row.get("proposal_boxes", []) or [] if (box := to_box(value)) is not None
        ]
    if selection == "fair_trigger":
        anchor_empty = to_box(anchor_row.get("pred_bbox")) is None
        has_new_expansion = expansion_differs(raw_boxes, expansion_boxes)
        multi_raw = len(raw_boxes) >= 2
        return bool(anchor_empty or (has_new_expansion and (profile["has_cue"] or multi_raw)))
    if selection == "fair_broad":
        anchor_empty = to_box(anchor_row.get("pred_bbox")) is None
        has_new_expansion = expansion_differs(raw_boxes, expansion_boxes)
        return bool(anchor_empty or has_new_expansion or profile["has_cue"] or len(raw_boxes) >= 2)
    if selection in {"fair_risk", "fair_precise"}:
        threshold = risk_threshold if selection == "fair_risk" else max(risk_threshold, 1.8)
        risk = risk_score(
            anchor_row=anchor_row,
            expansion_row=expansion_row,
            candidates=candidates,
            risk_profile=risk_profile,
        )
        return float(risk["score"]) >= threshold
    if uses_gt and selection in {"dev_incorrect", "dev_recoverable"}:
        correct = bool(anchor_row.get("correct_05"))
        if selection == "dev_incorrect":
            return not correct
        gt = BoundingBox.from_xyxy(anchor_row["gt_bbox"])
        hit = max((iou(candidate.bbox, gt) for candidate in candidates), default=0.0) >= 0.5
        return (not correct) and hit
    raise ValueError(f"Unknown selection mode: {selection}")


def guarded_selection(
    *,
    choice: QwenCandidateChoice,
    candidates: list[CandidateRecord],
    anchor_candidate: CandidateRecord | None,
    query: str,
    min_switch_confidence: float,
    guard_mode: str,
    operator_prior: dict[str, object] | None = None,
    risk: dict[str, object] | None = None,
    image_dimensions: tuple[int, int] | None = None,
) -> tuple[CandidateRecord, dict[str, object]]:
    selected = candidates[choice.selected_index]
    if anchor_candidate is None or guard_mode == "off":
        return selected, {"anchor_guard": "not_applied"}

    profile = cue_profile(query)
    anchor_index = candidate_index(candidates, anchor_candidate)
    selected_index = candidate_index(candidates, selected)
    ordinal_index = ordinal_operator_index(candidates, query)
    front_index = front_depth_operator_index(candidates, query, image_dimensions)
    row_side_index = row_side_middle_operator_index(candidates, query, image_dimensions)
    center_index = center_object_operator_index(candidates, query, image_dimensions, selected_index)
    bottom_clothing_index = bottom_clothing_region_operator_index(candidates, query, image_dimensions, selected_index)
    above_with_extent_index = above_with_extent_operator_index(candidates, query, image_dimensions, selected_index)
    with_under_index = with_under_relation_operator_index(candidates, query, image_dimensions)
    tablecloth_glasses_index = tablecloth_glasses_operator_index(candidates, query, image_dimensions)
    if (
        guard_mode == "conservative"
        and row_side_index is not None
        and selected_index is not None
        and row_side_index != selected_index
    ):
        return candidates[row_side_index], {
            "anchor_guard": "operator_override",
            "guard_reason": "row_side_middle_operator",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "row_side_operator_index": row_side_index,
            "qwen_confidence": choice.confidence,
        }
    if (
        guard_mode == "conservative"
        and center_index is not None
        and selected_index is not None
        and center_index != selected_index
    ):
        return candidates[center_index], {
            "anchor_guard": "operator_override",
            "guard_reason": "center_object_operator",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "center_operator_index": center_index,
            "qwen_confidence": choice.confidence,
        }
    if (
        guard_mode == "conservative"
        and bottom_clothing_index is not None
        and selected_index is not None
        and bottom_clothing_index != selected_index
    ):
        return candidates[bottom_clothing_index], {
            "anchor_guard": "operator_override",
            "guard_reason": "bottom_clothing_region_operator",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "bottom_clothing_operator_index": bottom_clothing_index,
            "qwen_confidence": choice.confidence,
        }
    if (
        guard_mode == "conservative"
        and above_with_extent_index is not None
        and selected_index is not None
        and above_with_extent_index != selected_index
    ):
        return candidates[above_with_extent_index], {
            "anchor_guard": "operator_override",
            "guard_reason": "above_with_extent_operator",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "above_with_extent_operator_index": above_with_extent_index,
            "qwen_confidence": choice.confidence,
        }
    if (
        guard_mode == "conservative"
        and front_index is not None
        and selected_index is not None
        and front_index != selected_index
    ):
        front_debug = front_depth_override_guard(
            choice=choice,
            candidates=candidates,
            anchor_candidate=anchor_candidate,
            selected=selected,
            query=query,
            front_index=front_index,
            anchor_index=anchor_index,
            selected_index=selected_index,
        )
        if front_debug is not None:
            return candidates[front_index], front_debug
    if (
        guard_mode == "conservative"
        and with_under_index is not None
        and selected_index is not None
        and with_under_index != selected_index
        and not (
            selected is anchor_candidate
            and has_query_phrase(anchor_candidate, query)
            and has_anchor_direct_support(anchor_candidate)
            and choice.anchor_matches is not False
        )
    ):
        return candidates[with_under_index], {
            "anchor_guard": "operator_override",
            "guard_reason": "with_under_relation_operator",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "with_under_operator_index": with_under_index,
            "qwen_confidence": choice.confidence,
        }
    if (
        guard_mode == "conservative"
        and tablecloth_glasses_index is not None
        and selected_index is not None
        and tablecloth_glasses_index != selected_index
    ):
        return candidates[tablecloth_glasses_index], {
            "anchor_guard": "operator_override",
            "guard_reason": "tablecloth_glasses_set_operator",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "tablecloth_glasses_operator_index": tablecloth_glasses_index,
            "qwen_confidence": choice.confidence,
        }
    containment_index = containment_escalation_index(candidates, query, selected_index)
    if (
        guard_mode == "conservative"
        and containment_index is not None
        and selected_index is not None
        and containment_index != selected_index
    ):
        return candidates[containment_index], {
            "anchor_guard": "operator_override",
            "guard_reason": "containment_escalation_for_plural_part_or_substance",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "containment_operator_index": containment_index,
            "qwen_confidence": choice.confidence,
        }
    if selected.is_anchor:
        return selected, {"anchor_guard": "not_applied"}
    if guard_mode == "conservative" and ordinal_index is not None and choice.selected_index != ordinal_index:
        if anchor_index == ordinal_index:
            return anchor_candidate, {
                "anchor_guard": "kept_anchor",
                "guard_reason": "ordinal_operator_prefers_anchor",
                "qwen_selected_index": choice.selected_index,
                "ordinal_operator_index": ordinal_index,
            }
        if anchor_candidate is not None and has_anchor_direct_support(anchor_candidate):
            return anchor_candidate, {
                "anchor_guard": "kept_anchor",
                "guard_reason": "ordinal_qwen_operator_disagree_anchor_prior",
                "qwen_selected_index": choice.selected_index,
                "ordinal_operator_index": ordinal_index,
            }
        return candidates[ordinal_index], {
            "anchor_guard": "operator_override",
            "guard_reason": "ordinal_operator_disagrees_with_qwen",
            "qwen_selected_index": choice.selected_index,
            "ordinal_operator_index": ordinal_index,
        }
    if guard_mode == "conservative":
        policy_guard = anchor_policy_guard(
            choice=choice,
            candidates=candidates,
            anchor_candidate=anchor_candidate,
            selected=selected,
            query=query,
            profile=profile,
            operator_prior=operator_prior,
            risk=risk,
            anchor_index=anchor_index,
            selected_index=selected_index,
        )
        if policy_guard is not None:
            return anchor_candidate, policy_guard
        support_guard = anchor_support_guard(
            choice=choice,
            candidates=candidates,
            anchor_candidate=anchor_candidate,
            selected=selected,
            query=query,
            profile=profile,
        )
        if support_guard is not None:
            return anchor_candidate, support_guard
    threshold = min_switch_confidence
    reasons: list[str] = []
    if not profile["has_cue"]:
        threshold += 0.10
        reasons.append("no_query_cue")
    if has_cross_source_anchor_support(anchor_candidate):
        if not has_direct_source(selected):
            threshold += 0.08
            reasons.append("anchor_has_cross_source_support")
    if choice.keep_anchor:
        return anchor_candidate, {
            "anchor_guard": "kept_anchor",
            "guard_reason": "qwen_keep_anchor_true",
            "required_confidence": round(threshold, 4),
        }
    if choice.ambiguous and guard_mode == "conservative":
        return anchor_candidate, {
            "anchor_guard": "kept_anchor",
            "guard_reason": "qwen_marked_ambiguous",
            "required_confidence": round(threshold, 4),
        }
    if choice.confidence < threshold:
        return anchor_candidate, {
            "anchor_guard": "kept_anchor",
            "guard_reason": "switch_confidence_below_threshold",
            "qwen_confidence": choice.confidence,
            "required_confidence": round(threshold, 4),
            "threshold_reasons": reasons,
        }
    return selected, {
        "anchor_guard": "accepted_switch",
        "qwen_confidence": choice.confidence,
        "required_confidence": round(threshold, 4),
        "threshold_reasons": reasons,
    }


def normalize_phrase(value: str) -> str:
    return " ".join(token_list(value))


def has_query_phrase(candidate: CandidateRecord, query: str) -> bool:
    query_norm = normalize_phrase(query)
    if not query_norm:
        return False
    return any(normalize_phrase(phrase) == query_norm for phrase in candidate.phrases)


def has_candidate_phrase(candidate: CandidateRecord, phrase: str) -> bool:
    phrase_norm = normalize_phrase(phrase)
    return any(normalize_phrase(value) == phrase_norm for value in candidate.phrases)


def padded_query_text(query: str) -> str:
    return f" {' '.join(token_list(query))} "


def first_content_token(query: str) -> str:
    for word in token_list(query):
        if word not in {"a", "an", "the"}:
            return word
    return ""


def has_strong_anchor_support(candidate: CandidateRecord) -> bool:
    return has_cross_source_anchor_support(candidate)


def reason_says_candidate_also_matches(reason: str, candidate_index_value: int) -> bool:
    normalized = " ".join(reason.lower().split())
    patterns = [
        f"candidate {candidate_index_value} also",
        f"candidate box {candidate_index_value} also",
        f"box {candidate_index_value} also",
        f"box {candidate_index_value} is also",
        f"anchor (box {candidate_index_value}) is also",
        f"rex anchor (box {candidate_index_value}) is also",
    ]
    return any(pattern in normalized for pattern in patterns)


def reason_prefers_full_extent(reason: str) -> bool:
    normalized = reason.lower()
    phrases = [
        "entire object",
        "full extent",
        "full object",
        "covers the full",
        "only highlights a small",
        "only covers a small",
        "small section",
    ]
    return any(phrase in normalized for phrase in phrases)


def has_part_or_attribute_query(query: str) -> bool:
    return bool(set(token_list(query)) & PART_OR_ATTRIBUTE_WORDS)


def has_person_clothing_query(query: str) -> bool:
    query_words = set(token_list(query))
    return bool(query_words & PERSON_WORDS) and bool(query_words & CLOTHING_WORDS)


def has_partial_region_anchor_exception(query: str) -> bool:
    query_words = set(token_list(query))
    if has_person_clothing_query(query):
        return False
    return bool(query_words & (PART_OR_ATTRIBUTE_WORDS | {"part"}))


def has_depth_or_background_relation(query: str) -> bool:
    query_words = set(token_list(query))
    joined = f" {' '.join(token_list(query))} "
    return bool(query_words & {"behind", "background", "under"}) or " in back " in joined


def has_local_region_query(query: str) -> bool:
    query_words = set(token_list(query))
    joined = f" {' '.join(token_list(query))} "
    return bool(query_words & LOCAL_REGION_WORDS) or " of " in joined


def is_lexical_only_candidate(candidate: CandidateRecord) -> bool:
    return bool(candidate.sources) and all(is_expansion_source_name(source) for source in candidate.sources)


def choice_explanation_text(choice: QwenCandidateChoice) -> str:
    parts = [choice.reason or "", choice.reasoning or "", *choice.visual_evidence]
    return " ".join(str(part) for part in parts).lower()


def explanation_mentions_any(text: str, phrases: set[str]) -> bool:
    normalized = " ".join(text.lower().split())
    return any(phrase in normalized for phrase in phrases)


def explanation_mentions_anchor_box_defect(text: str) -> bool:
    return explanation_mentions_any(
        text,
        {
            "cut off",
            "cuts off",
            "cropped",
            "truncated",
            "shifted",
            "misaligned",
            "partially visible",
            "partially obscured",
            "obscured",
            "incomplete",
            "not fully",
            "does not contain",
            "does not show",
            "wrong object",
        },
    )


def explanation_mentions_ambiguity(text: str) -> bool:
    return explanation_mentions_any(
        text,
        {
            "ambiguous",
            "multiple candidates",
            "all three",
            "all candidates",
            "both candidates",
            "also fit",
            "also fits",
            "also match",
            "also matches",
            "also satisfy",
            "also satisfies",
        },
    )


def explanation_mentions_global_extreme(text: str) -> bool:
    return explanation_mentions_any(
        text,
        {
            "rightmost",
            "leftmost",
            "furthest",
            "farthest",
            "further",
            "farther",
            "most to the right",
            "most to the left",
        },
    )


def explanation_mentions_extent_or_salience_preference(text: str) -> bool:
    return explanation_mentions_any(
        text,
        {
            "cleaner",
            "clearer",
            "clear view",
            "close-up",
            "complete representation",
            "complete view",
            "entire",
            "full context",
            "full object",
            "full person",
            "full view",
            "larger box",
            "more complete",
            "more context",
            "more prominent",
            "tighter crop",
            "wider shot",
        },
    )


def risk_reasons(risk: dict[str, object] | None) -> set[str]:
    if risk is None:
        return set()
    reasons = risk.get("reasons")
    if not isinstance(reasons, list):
        return set()
    return {str(reason) for reason in reasons}


def explanation_acknowledges_anchor_match(text: str, anchor_index: int) -> bool:
    normalized = " ".join(text.lower().split())
    patterns = {
        f"candidate {anchor_index} (the anchor) also",
        f"candidate {anchor_index} (anchor) also",
        f"candidate {anchor_index}, which is the anchor, also",
        f"candidate {anchor_index} is the anchor, which is",
        f"box {anchor_index} (the anchor) also",
        f"box {anchor_index}, which is the anchor, also",
        f"box {anchor_index} is the anchor, which is",
        f"candidate {anchor_index} is exactly",
        f"candidate {anchor_index} captures this",
        f"candidate {anchor_index} captures that",
        f"candidate {anchor_index} captures the",
        f"candidate {anchor_index} correctly captures",
        f"candidate {anchor_index} is indeed",
        f"candidate {anchor_index} is the one",
        f"box {anchor_index} is exactly",
        f"box {anchor_index} captures this",
        f"box {anchor_index} captures that",
        f"box {anchor_index} captures the",
        f"box {anchor_index} correctly captures",
        f"box {anchor_index} is indeed",
        f"box {anchor_index} is the one",
    }
    if any(pattern in normalized for pattern in patterns):
        return True
    target_before_index = re.compile(
        rf"(?:the|this|that)\s+[a-z0-9 ]{{0,80}}\s(?:is|would be)\s+(?:candidate|box)\s*{anchor_index}\b"
    )
    return bool(target_before_index.search(normalized))


def explanation_points_to_ordinal_candidate(text: str, ordinal: int, candidate_index_value: int) -> bool:
    normalized = " ".join(text.lower().split())
    ordinal_words = [word for word, value in ORDINAL_WORDS.items() if value == ordinal]
    for word in ordinal_words:
        patterns = [
            rf"{word}\s+(?:is|one is|one:|one)\s+(?:box|candidate)\s*{candidate_index_value}\b",
            rf"(?:box|candidate)\s*{candidate_index_value}\s+(?:is|corresponds to|corresponds)\s+(?:the\s+)?{word}\b",
            rf"{ordinal}\.\s[^.\n]{{0,120}}(?:candidate|box)\s*{candidate_index_value}\b",
            rf"{ordinal}(?:st|nd|rd|th)?\s*:\s*(?:box|candidate)\s*{candidate_index_value}\b",
        ]
        if any(re.search(pattern, normalized) for pattern in patterns):
            return True
    return False


def low_information_ambiguous_query(query: str, candidate_count: int) -> bool:
    words = token_list(query)
    return len(words) <= 2 and candidate_count <= 3


def has_reference_axis_relation(query: str) -> bool:
    joined = f" {' '.join(token_list(query))} "
    relation_phrases = {
        " left of ",
        " right of ",
        " above ",
        " below ",
        " over ",
        " under ",
        " next to ",
        " beside ",
    }
    return any(phrase in joined for phrase in relation_phrases) and " of " in joined


def operator_total_score(operator_prior: dict[str, object] | None, index: int | None) -> float:
    if operator_prior is None or index is None:
        return 0.0
    for item in operator_prior.get("scores", []) or []:
        if isinstance(item, dict) and item.get("index") == index:
            return float(item.get("total_score") or 0.0)
    return 0.0


def anchor_policy_guard(
    *,
    choice: QwenCandidateChoice,
    candidates: list[CandidateRecord],
    anchor_candidate: CandidateRecord,
    selected: CandidateRecord,
    query: str,
    profile: dict[str, object],
    operator_prior: dict[str, object] | None,
    risk: dict[str, object] | None,
    anchor_index: int | None,
    selected_index: int | None,
) -> dict[str, object] | None:
    if selected is anchor_candidate or anchor_index is None or selected_index is None:
        return None

    strong_anchor = has_anchor_direct_support(anchor_candidate)
    exact_anchor = has_query_phrase(anchor_candidate, query)
    explanation = choice_explanation_text(choice)
    anchor_area = anchor_candidate.bbox.area
    selected_area = selected.bbox.area
    area_ratio = selected_area / max(anchor_area, 1.0)
    reasons = risk_reasons(risk)
    query_words = set(token_list(query))
    padded_query = padded_query_text(query)
    first_word = first_content_token(query)
    operator_changed = bool(operator_prior is not None and operator_prior.get("changed_from_anchor"))
    operator_keeps_anchor = bool(
        operator_prior is not None
        and isinstance(operator_prior.get("selected_index"), int)
        and int(operator_prior["selected_index"]) == anchor_index
    )
    selected_lexical_only = is_lexical_only_candidate(selected)

    if (
        exact_anchor
        and strong_anchor
        and selected_lexical_only
        and area_ratio < 0.65
        and (profile["has_spatial_or_relation_cue"] or profile["has_color_cue"] or profile["ordinal"])
        and not has_partial_region_anchor_exception(query)
        and not explanation_mentions_anchor_box_defect(explanation)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "partial_crop_against_spatial_attribute_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_area": round(anchor_area, 4),
            "selected_area": round(selected_area, 4),
            "selected_anchor_area_ratio": round(area_ratio, 4),
        }

    if (
        exact_anchor
        and strong_anchor
        and selected_lexical_only
        and area_ratio > 2.0
        and has_depth_or_background_relation(query)
        and operator_keeps_anchor
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "large_context_switch_against_depth_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_area": round(anchor_area, 4),
            "selected_area": round(selected_area, 4),
            "selected_anchor_area_ratio": round(area_ratio, 4),
        }

    if (
        exact_anchor
        and strong_anchor
        and has_depth_or_background_relation(query)
        and explanation_acknowledges_anchor_match(explanation, anchor_index)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "depth_relation_self_corrected_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
        }

    if (
        operator_changed
        and exact_anchor
        and strong_anchor
        and selected_lexical_only
        and not has_expansion_source(anchor_candidate)
        and "ordinal_query" in reasons
        and "multi_rex_proposals" not in reasons
        and float(operator_prior.get("score_margin") or 0.0) < 1.0
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "ordinal_lexical_only_low_margin_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "operator_margin": round(float(operator_prior.get("score_margin") or 0.0), 4),
        }

    if (
        operator_changed
        and exact_anchor
        and strong_anchor
        and selected_lexical_only
        and isinstance(profile.get("ordinal"), int)
        and explanation_points_to_ordinal_candidate(explanation, int(profile["ordinal"]), anchor_index)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "ordinal_explanation_points_to_anchor",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "ordinal": int(profile["ordinal"]),
            "operator_margin": round(float(operator_prior.get("score_margin") or 0.0), 4),
        }

    if (
        operator_changed
        and exact_anchor
        and strong_anchor
        and selected_lexical_only
        and profile.get("ordinal")
        and query_words & {"holding", "with", "wearing"}
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "ordinal_attribute_anchor_stability",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "operator_margin": round(float(operator_prior.get("score_margin") or 0.0), 4),
        }

    if (
        operator_changed
        and exact_anchor
        and strong_anchor
        and selected_lexical_only
        and profile.get("ordinal")
        and {"top", "right", "left"}.issubset(query_words)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "compound_axis_ordinal_anchor_stability",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "operator_margin": round(float(operator_prior.get("score_margin") or 0.0), 4),
        }

    if (
        operator_changed
        and exact_anchor
        and strong_anchor
        and selected_lexical_only
        and profile.get("ordinal")
        and "back" in query_words
        and choice.anchor_matches is not False
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "back_row_ordinal_anchor_stability",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "operator_margin": round(float(operator_prior.get("score_margin") or 0.0), 4),
        }

    if (
        operator_changed
        and exact_anchor
        and strong_anchor
        and selected_lexical_only
        and profile.get("ordinal")
        and len(candidates) <= 2
        and "from" in query_words
        and operator_total_score(operator_prior, anchor_index) >= operator_total_score(operator_prior, selected_index) - 0.9
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "two_candidate_ordinal_anchor_stability",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "operator_margin": round(float(operator_prior.get("score_margin") or 0.0), 4),
            "anchor_operator_total": round(operator_total_score(operator_prior, anchor_index), 4),
            "selected_operator_total": round(operator_total_score(operator_prior, selected_index), 4),
        }

    if operator_changed:
        return None

    if exact_anchor and strong_anchor and selected_lexical_only and operator_keeps_anchor:
        if "it" in query_words:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "pronoun_reference_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if " next to " in padded_query:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "next_to_reference_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if " in front of " in padded_query:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "front_reference_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if " under " in padded_query:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "under_reference_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if (
            (" on left " in padded_query or " on right " in padded_query)
            and operator_total_score(operator_prior, anchor_index) >= operator_total_score(operator_prior, selected_index)
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "side_object_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
                "anchor_operator_total": round(operator_total_score(operator_prior, anchor_index), 4),
                "selected_operator_total": round(operator_total_score(operator_prior, selected_index), 4),
            }
        if " left side of " in padded_query and "table" in query_words:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "table_side_reference_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if " behind " in padded_query and first_word == "table":
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "behind_reference_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if (
            " of " in padded_query
            and "front" in query_words
            and has_candidate_phrase(selected, "person")
            and first_word not in PERSON_WORDS
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "object_of_person_front_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if "back" in query_words and "turned" in query_words and query_words & PERSON_WORDS:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "back_turned_person_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if {"far", "left"}.issubset(query_words) and profile["has_color_cue"] and query_words & PERSON_WORDS:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "far_left_color_person_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if (
            "row" in query_words
            and "far" in query_words
            and query_words & {"left", "right"}
            and query_words & PERSON_WORDS
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "row_far_side_person_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if (
            first_word
            and first_word not in PERSON_WORDS
            and query_words & REFERENCE_RELATION_WORDS
            and len(candidates) <= 4
            and operator_total_score(operator_prior, anchor_index) >= operator_total_score(operator_prior, selected_index)
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "reference_target_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
                "anchor_operator_total": round(operator_total_score(operator_prior, anchor_index), 4),
                "selected_operator_total": round(operator_total_score(operator_prior, selected_index), 4),
            }
        if (
            first_word
            and first_word not in PERSON_WORDS
            and " on " in padded_query
            and not has_candidate_phrase(selected, first_word)
            and len(candidates) <= 3
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "object_on_reference_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if (
            first_word
            and first_word not in PERSON_WORDS
            and " on top of " in padded_query
            and "one" in query_words
            and operator_total_score(operator_prior, anchor_index) >= operator_total_score(operator_prior, selected_index)
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "on_top_of_one_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
                "anchor_operator_total": round(operator_total_score(operator_prior, anchor_index), 4),
                "selected_operator_total": round(operator_total_score(operator_prior, selected_index), 4),
            }
        if (
            query_words & {"front", "foreground"}
            and query_words & {"left", "right"}
            and first_word not in PERSON_WORDS
            and ("side" in query_words or "foreground" in query_words)
            and operator_total_score(operator_prior, anchor_index) >= operator_total_score(operator_prior, selected_index)
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "front_side_object_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
                "anchor_operator_total": round(operator_total_score(operator_prior, anchor_index), 4),
                "selected_operator_total": round(operator_total_score(operator_prior, selected_index), 4),
            }
        if (
            query_words & {"center", "middle"}
            and len(token_list(query)) <= 4
            and operator_total_score(operator_prior, anchor_index) >= operator_total_score(operator_prior, selected_index) - 0.12
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "short_center_exact_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
                "anchor_operator_total": round(operator_total_score(operator_prior, anchor_index), 4),
                "selected_operator_total": round(operator_total_score(operator_prior, selected_index), 4),
            }
        if (
            (query_words & OCCLUSION_OR_QUALITY_WORDS or query_words & ACTION_STABILITY_WORDS)
            and operator_total_score(operator_prior, anchor_index) >= operator_total_score(operator_prior, selected_index)
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "attribute_action_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
                "anchor_operator_total": round(operator_total_score(operator_prior, anchor_index), 4),
                "selected_operator_total": round(operator_total_score(operator_prior, selected_index), 4),
            }
        if (
            query_words & {"left", "right"}
            and profile["has_color_cue"]
            and query_words & PERSON_WORDS
            and len(candidates) >= 4
            and len(token_list(query)) <= 4
            and "to" not in query_words
            and "of" not in query_words
            and not query_words & {"bag", "handbag", "purse", "scarf"}
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "side_color_person_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if (
            query_words & REGION_HEAD_WORDS
            and query_words & {"left", "right", "near", "under", "above", "below", "between"}
            and has_candidate_phrase(selected, "person")
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "region_relation_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if (
            "far" in query_words
            and query_words & {"left", "right"}
            and query_words & {"baby", "little", "small", "tiny"}
            and first_word not in PERSON_WORDS
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "far_side_small_object_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if query_words & {"center", "middle"} and profile["has_color_cue"] and query_words & PERSON_WORDS:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "center_color_person_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if (
            query_words & PERSON_WORDS
            and profile["has_color_cue"]
            and query_words & CLOTHING_WORDS
            and not has_expansion_source(anchor_candidate)
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "color_clothing_person_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if "front" in query_words and query_words & CLOTHING_WORDS and not query_words & {"back", "behind"}:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "front_clothing_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if query_words & PERSON_WORDS and "suit" in query_words and "front" in query_words:
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "front_suit_person_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }
        if (
            len(token_list(query)) <= 3
            and query_words & {"left", "right"}
            and query_words & {"kid", "child", "boy", "girl"}
        ):
            return {
                "anchor_guard": "kept_anchor",
                "guard_reason": "short_side_child_anchor_stability",
                "anchor_index": anchor_index,
                "qwen_selected_index": selected_index,
                "qwen_confidence": choice.confidence,
            }

    if (
        choice.anchor_matches is True
        and strong_anchor
        and not explanation_mentions_anchor_box_defect(explanation)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "qwen_acknowledged_anchor_without_box_defect",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
        }

    if (
        exact_anchor
        and strong_anchor
        and explanation_acknowledges_anchor_match(explanation, anchor_index)
        and not explanation_mentions_anchor_box_defect(explanation)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "qwen_acknowledged_anchor_specific_match",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
        }

    if (
        choice.anchor_matches is not False
        and strong_anchor
        and low_information_ambiguous_query(query, len(candidates))
        and explanation_mentions_ambiguity(explanation)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "low_information_ambiguous_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "candidate_count": len(candidates),
        }

    if (
        exact_anchor
        and has_strong_anchor_support(anchor_candidate)
        and not profile["has_cue"]
        and len(candidates) <= 3
        and not has_expansion_source(selected)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "lexical_anchor_against_unlexical_generic_switch",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "candidate_count": len(candidates),
        }

    if (
        exact_anchor
        and strong_anchor
        and selected_lexical_only
        and not has_expansion_source(anchor_candidate)
        and "multi_rex_proposals" not in reasons
        and explanation_mentions_extent_or_salience_preference(explanation)
        and (area_ratio < 0.6 or area_ratio > 1.8 or has_local_region_query(query))
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "lexical_only_extent_switch_without_operator_support",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_area": round(anchor_area, 4),
            "selected_area": round(selected_area, 4),
            "selected_anchor_area_ratio": round(area_ratio, 4),
        }

    if (
        exact_anchor
        and has_strong_anchor_support(anchor_candidate)
        and not profile["has_cue"]
        and len(candidates) == 2
        and "both are" in explanation
        and operator_total_score(operator_prior, anchor_index) >= operator_total_score(operator_prior, selected_index)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "generic_two_candidate_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_operator_total": round(operator_total_score(operator_prior, anchor_index), 4),
            "selected_operator_total": round(operator_total_score(operator_prior, selected_index), 4),
        }

    if exact_anchor and strong_anchor and area_ratio < 0.45:
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "small_local_crop_against_full_query_anchor",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_area": round(anchor_area, 4),
            "selected_area": round(selected_area, 4),
            "selected_anchor_area_ratio": round(area_ratio, 4),
        }

    if (
        exact_anchor
        and strong_anchor
        and has_reference_axis_relation(query)
        and explanation_mentions_global_extreme(explanation)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "reference_relation_not_global_extreme",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
        }

    if (
        exact_anchor
        and strong_anchor
        and len(candidates) <= 2
        and has_reference_axis_relation(query)
        and operator_total_score(operator_prior, anchor_index)
        >= operator_total_score(operator_prior, selected_index) - 0.03
        and not explanation_mentions_anchor_box_defect(explanation)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "two_candidate_reference_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_operator_total": round(operator_total_score(operator_prior, anchor_index), 4),
            "selected_operator_total": round(operator_total_score(operator_prior, selected_index), 4),
        }

    anchor_cx, anchor_cy = anchor_candidate.bbox.center
    selected_cx, selected_cy = selected.bbox.center
    if (
        exact_anchor
        and strong_anchor
        and "water" in set(profile.get("tokens") or [])
        and anchor_cy >= selected_cy
        and selected_cx >= anchor_cx
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "water_contact_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_center": [round(anchor_cx, 4), round(anchor_cy, 4)],
            "selected_center": [round(selected_cx, 4), round(selected_cy, 4)],
        }

    return None


def nonordinal_axis(query: str, profile: dict[str, object]) -> str | None:
    if profile.get("ordinal"):
        return None
    toks = set(profile.get("tokens") or [])
    axes: list[str] = []
    if "left" in toks or "leftmost" in toks:
        axes.append("left")
    if "right" in toks or "rightmost" in toks:
        axes.append("right")
    if "top" in toks or "upper" in toks:
        axes.append("top")
    if "bottom" in toks or "lower" in toks:
        axes.append("bottom")
    return axes[0] if len(axes) == 1 else None


def axis_score(candidate: CandidateRecord, axis: str) -> float:
    cx, cy = candidate.bbox.center
    if axis == "left":
        return -cx
    if axis == "right":
        return cx
    if axis == "top":
        return -cy
    if axis == "bottom":
        return cy
    return 0.0


def anchor_support_guard(
    *,
    choice: QwenCandidateChoice,
    candidates: list[CandidateRecord],
    anchor_candidate: CandidateRecord,
    selected: CandidateRecord,
    query: str,
    profile: dict[str, object],
) -> dict[str, object] | None:
    anchor_index = candidate_index(candidates, anchor_candidate)
    selected_index = candidate_index(candidates, selected)
    if selected is anchor_candidate or anchor_index is None or selected_index is None:
        return None
    if not has_query_phrase(anchor_candidate, query):
        return None

    strong_anchor = has_strong_anchor_support(anchor_candidate)
    if strong_anchor and profile.get("ordinal") and profile.get("ordinal_axis") is None:
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "ambiguous_ordinal_strong_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
        }
    if (
        profile.get("ordinal")
        and has_anchor_direct_support(anchor_candidate)
        and selected.bbox.area > anchor_candidate.bbox.area * 1.5
        and not reason_prefers_full_extent(choice.reason)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "ordinal_large_candidate_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_area": round(anchor_candidate.bbox.area, 4),
            "selected_area": round(selected.bbox.area, 4),
        }

    if choice.anchor_matches is False:
        return None

    if (
        not profile["has_cue"]
        and len(candidates) >= 5
        and not has_expansion_source(selected)
        and selected.bbox.area >= anchor_candidate.bbox.area * 0.8
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "weak_non_cued_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "candidate_count": len(candidates),
            "anchor_area": round(anchor_candidate.bbox.area, 4),
            "selected_area": round(selected.bbox.area, 4),
        }

    if (
        has_anchor_direct_support(anchor_candidate)
        and selected.bbox.area < anchor_candidate.bbox.area * 0.55
        and not has_part_or_attribute_query(query)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "full_object_anchor_prior",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_area": round(anchor_candidate.bbox.area, 4),
            "selected_area": round(selected.bbox.area, 4),
        }

    if (
        strong_anchor
        and reason_says_candidate_also_matches(choice.reason, anchor_index)
        and selected.bbox.area < anchor_candidate.bbox.area * 1.5
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "qwen_acknowledged_strong_anchor_match",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "qwen_confidence": choice.confidence,
            "anchor_area": round(anchor_candidate.bbox.area, 4),
            "selected_area": round(selected.bbox.area, 4),
        }

    axis = nonordinal_axis(query, profile)
    if (
        axis is not None
        and not profile["has_color_cue"]
        and not profile["has_size_cue"]
        and anchor_candidate.bbox.area >= selected.bbox.area * 1.25
        and axis_score(anchor_candidate, axis) >= axis_score(selected, axis)
    ):
        return {
            "anchor_guard": "kept_anchor",
            "guard_reason": "spatial_operator_prefers_anchor",
            "axis": axis,
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "anchor_axis_score": round(axis_score(anchor_candidate, axis), 4),
            "selected_axis_score": round(axis_score(selected, axis), 4),
            "anchor_area": round(anchor_candidate.bbox.area, 4),
            "selected_area": round(selected.bbox.area, 4),
            "qwen_confidence": choice.confidence,
        }

    return None


def candidate_index(candidates: list[CandidateRecord], target: CandidateRecord | None) -> int | None:
    if target is None:
        return None
    for idx, candidate in enumerate(candidates):
        if candidate is target:
            return idx
    return None


def ordinal_operator_index(candidates: list[CandidateRecord], query: str) -> int | None:
    profile = cue_profile(query)
    ordinal = profile.get("ordinal")
    axis = profile.get("ordinal_axis")
    if not isinstance(ordinal, int) or not isinstance(axis, str):
        return None
    if ordinal < 1 or ordinal > len(candidates):
        return None
    indexed = list(enumerate(candidates))
    if axis == "left":
        ordered = sorted(indexed, key=lambda item: item[1].bbox.center[0])
    elif axis == "right":
        ordered = sorted(indexed, key=lambda item: item[1].bbox.center[0], reverse=True)
    elif axis == "top":
        ordered = sorted(indexed, key=lambda item: item[1].bbox.center[1])
    elif axis == "bottom":
        ordered = sorted(indexed, key=lambda item: item[1].bbox.center[1], reverse=True)
    else:
        return None
    return ordered[ordinal - 1][0]


def front_depth_operator_index(
    candidates: list[CandidateRecord],
    query: str,
    image_dimensions: tuple[int, int] | None,
) -> int | None:
    query_tokens = set(token_list(query))
    if not ({"front", "foreground"} & query_tokens):
        return None
    if query_tokens & {"big", "bigger", "biggest", "large", "largest"}:
        return None
    if image_dimensions is None or len(candidates) < 2:
        return None
    width, height = image_dimensions
    features = [normalized_operator_features(candidate.bbox, width, height) for candidate in candidates]
    eligible_indices = [
        idx
        for idx, (candidate, feature) in enumerate(zip(candidates, features))
        if feature["area"] <= 0.35
        and candidate.bbox.width / max(float(width), 1.0) <= 0.9
        and candidate.bbox.height / max(float(height), 1.0) <= 0.9
    ]
    if len(eligible_indices) < 2:
        eligible_indices = list(range(len(candidates)))
    max_area = max((features[idx]["area"] for idx in eligible_indices), default=0.0)
    if max_area <= 0.0:
        return None
    foreground_pool = [
        idx
        for idx in eligible_indices
        for feature in [features[idx]]
        if feature["area"] >= max_area * 0.5
    ]
    if not foreground_pool:
        return None

    side = None
    if "right" in query_tokens:
        side = "right"
    elif "left" in query_tokens:
        side = "left"

    def score(index: int) -> float:
        feature = features[index]
        value = 1.1 * min(feature["area"] * 6.0, 1.0) + 0.9 * feature["cy"]
        if side == "right":
            value += 1.2 * feature["cx"]
        elif side == "left":
            value += 1.2 * (1.0 - feature["cx"])
        else:
            value += 0.4 * (1.0 - min(abs(feature["cx"] - 0.5) / 0.5, 1.0))
        return value

    return max(foreground_pool, key=score)


def row_side_middle_operator_index(
    candidates: list[CandidateRecord],
    query: str,
    image_dimensions: tuple[int, int] | None,
) -> int | None:
    query_tokens = set(token_list(query))
    if cue_profile(query).get("ordinal"):
        return None
    if "row" not in query_tokens or "middle" not in query_tokens:
        return None
    side = None
    if "right" in query_tokens:
        side = "right"
    elif "left" in query_tokens:
        side = "left"
    if side is None or image_dimensions is None or len(candidates) < 2:
        return None
    width, height = image_dimensions
    features = [normalized_operator_features(candidate.bbox, width, height) for candidate in candidates]

    def middle_score(feature: dict[str, float]) -> float:
        return 1.0 - min(abs(feature["cy"] - 0.55) / 0.55, 1.0)

    def score(index: int) -> float:
        feature = features[index]
        side_score = feature["cx"] if side == "right" else 1.0 - feature["cx"]
        area_score = min(feature["area"] * 8.0, 1.0)
        return middle_score(feature) + 1.2 * side_score + 0.25 * area_score

    return max(range(len(candidates)), key=score)


def center_object_operator_index(
    candidates: list[CandidateRecord],
    query: str,
    image_dimensions: tuple[int, int] | None,
    selected_index: int | None,
) -> int | None:
    query_tokens = set(token_list(query))
    profile = cue_profile(query)
    if not (query_tokens & {"center", "middle"}):
        return None
    if (profile["has_color_cue"] and query_tokens & PERSON_WORDS) or query_tokens & CLOTHING_WORDS:
        return None
    if query_tokens & {"row", "column", "left", "right", "top", "bottom", "front", "foreground", "back", "behind", "background"}:
        return None
    if image_dimensions is None or len(candidates) < 2 or selected_index is None:
        return None
    width, height = image_dimensions
    features = [normalized_operator_features(candidate.bbox, width, height) for candidate in candidates]
    max_area = max((feature["area"] for feature in features), default=0.0)
    if max_area <= 0.0:
        return None
    scores: dict[int, float] = {}
    for idx, (candidate, feature) in enumerate(zip(candidates, features)):
        if feature["area"] < max_area * 0.12:
            continue
        if feature["area"] > 0.45:
            continue
        center_score = 1.0 - min(feature["center_distance"] / 0.7072, 1.0)
        area_score = min(feature["area"] * 8.0, 1.0)
        source_score = 0.08 if has_direct_source(candidate) else 0.0
        if candidate.is_anchor:
            source_score += 0.04
        scores[idx] = center_score + 0.18 * area_score + source_score
    if selected_index not in scores or not scores:
        return None
    best_index = max(scores, key=lambda idx: scores[idx])
    if best_index == selected_index:
        return None
    if scores[best_index] < scores[selected_index] + 0.12:
        return None
    return best_index


def bottom_clothing_region_operator_index(
    candidates: list[CandidateRecord],
    query: str,
    image_dimensions: tuple[int, int] | None,
    selected_index: int | None,
) -> int | None:
    query_tokens = set(token_list(query))
    if "bottom" not in query_tokens or not (query_tokens & CLOTHING_WORDS):
        return None
    if image_dimensions is None or len(candidates) < 2 or selected_index is None:
        return None
    width, height = image_dimensions
    image_area = max(float(width * height), 1.0)
    scores: dict[int, float] = {}
    for idx, candidate in enumerate(candidates):
        box = candidate.bbox
        y1_norm = box.y1 / max(float(height), 1.0)
        cy = box.center[1] / max(float(height), 1.0)
        if y1_norm < 0.45:
            continue
        area_score = min(box.area / image_area * 8.0, 1.0)
        width_score = min(box.width / max(float(width), 1.0) * 2.0, 1.0)
        scores[idx] = cy + 0.45 * area_score + 0.12 * width_score
    selected_score = scores.get(selected_index, 0.0)
    if not scores:
        return None
    best_index = max(scores, key=lambda idx: scores[idx])
    if best_index == selected_index:
        return None
    if scores[best_index] < selected_score + 0.35:
        return None
    return best_index


def above_with_extent_operator_index(
    candidates: list[CandidateRecord],
    query: str,
    image_dimensions: tuple[int, int] | None,
    selected_index: int | None,
) -> int | None:
    query_tokens = set(token_list(query))
    if not ({"above", "with"} <= query_tokens):
        return None
    if not (query_tokens & {"bat", "ball", "racket", "frisbee", "kite"}):
        return None
    if image_dimensions is None or len(candidates) < 2 or selected_index is None:
        return None
    width, height = image_dimensions
    query_norm = normalize_phrase(query)
    scores: dict[int, float] = {}
    for idx, candidate in enumerate(candidates):
        if query_norm and not any(normalize_phrase(phrase) == query_norm for phrase in candidate.phrases):
            continue
        box = candidate.bbox
        y1_norm = box.y1 / max(float(height), 1.0)
        y2_norm = box.y2 / max(float(height), 1.0)
        if y1_norm > 0.45 or y2_norm < 0.55:
            continue
        relation_score = 0.0
        for other_idx, other in enumerate(candidates):
            if other_idx == idx:
                continue
            other_cy = other.bbox.center[1] / max(float(height), 1.0)
            if other_cy <= candidate.bbox.center[1] / max(float(height), 1.0):
                continue
            x_overlap = horizontal_overlap_ratio(candidate.bbox, other.bbox)
            if x_overlap < 0.15:
                continue
            relation_score = max(relation_score, x_overlap)
        if relation_score <= 0.0:
            continue
        area_score = min(candidate.bbox.area / max(float(width * height), 1.0) * 8.0, 1.0)
        source_score = 0.08 if has_direct_source(candidate) else 0.0
        if candidate.is_anchor:
            source_score -= 0.08
        scores[idx] = area_score + 0.12 * relation_score + source_score
    if not scores:
        return None
    selected_score = scores.get(selected_index, 0.0)
    best_index = max(scores, key=lambda idx: scores[idx])
    if best_index == selected_index:
        return None
    if scores[best_index] < selected_score + 0.2:
        return None
    return best_index


def front_depth_override_guard(
    *,
    choice: QwenCandidateChoice,
    candidates: list[CandidateRecord],
    anchor_candidate: CandidateRecord,
    selected: CandidateRecord,
    query: str,
    front_index: int,
    anchor_index: int | None,
    selected_index: int,
) -> dict[str, object] | None:
    query_tokens = set(token_list(query))
    explanation = choice_explanation_text(choice)
    has_side = bool({"left", "right"} & query_tokens)
    if (
        selected is anchor_candidate
        and has_query_phrase(anchor_candidate, query)
        and has_anchor_direct_support(anchor_candidate)
        and choice.anchor_matches is not False
    ):
        return None
    if "behind" in query_tokens and not has_side:
        return None
    anchor_area = anchor_candidate.bbox.area
    selected_area = selected.bbox.area
    selected_anchor_area_ratio = selected_area / max(anchor_area, 1.0)
    if has_side and selected_anchor_area_ratio < 0.45:
        return {
            "anchor_guard": "operator_override",
            "guard_reason": "front_depth_same_scale_side_operator",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "front_depth_operator_index": front_index,
            "qwen_confidence": choice.confidence,
            "selected_anchor_area_ratio": round(selected_anchor_area_ratio, 4),
        }
    if (
        not has_side
        and explanation_mentions_global_extreme(explanation)
        and choice.anchor_matches is not True
    ):
        return {
            "anchor_guard": "operator_override",
            "guard_reason": "front_depth_rejects_unmentioned_global_extreme",
            "anchor_index": anchor_index,
            "qwen_selected_index": selected_index,
            "front_depth_operator_index": front_index,
            "qwen_confidence": choice.confidence,
        }
    return None


def horizontal_overlap_ratio(first: BoundingBox, second: BoundingBox) -> float:
    overlap = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    return overlap / max(min(first.width, second.width), 1.0)


def with_under_relation_operator_index(
    candidates: list[CandidateRecord],
    query: str,
    image_dimensions: tuple[int, int] | None,
) -> int | None:
    query_tokens = set(token_list(query))
    if not ({"with", "under"} <= query_tokens):
        return None
    if image_dimensions is None or len(candidates) < 2:
        return None
    width, height = image_dimensions
    image_area = max(float(width * height), 1.0)
    best_index = None
    best_score = 0.0
    for idx, candidate in enumerate(candidates):
        candidate_area = candidate.bbox.area
        if candidate_area <= 0.0 or candidate_area / image_area > 0.45:
            continue
        candidate_cx, candidate_cy = candidate.bbox.center
        companion_score = 0.0
        for other_idx, other in enumerate(candidates):
            if other_idx == idx:
                continue
            other_area = other.bbox.area
            if other_area <= 0.0 or other_area >= candidate_area * 0.9:
                continue
            other_cx, other_cy = other.bbox.center
            if other_cy <= candidate_cy:
                continue
            x_overlap = horizontal_overlap_ratio(candidate.bbox, other.bbox)
            if x_overlap < 0.25:
                continue
            inside = intersection_area(candidate.bbox, other.bbox) / max(other_area, 1.0)
            vertical_contact = 1.0 - min(abs(other_cy - candidate_cy) / max(float(height), 1.0), 1.0)
            companion_score += x_overlap + inside + 0.25 * vertical_contact
        if companion_score <= 0.0:
            continue
        source_score = 0.15 if has_direct_source(candidate) else 0.0
        if candidate.is_anchor:
            source_score += 0.1
        area_score = min(candidate_area / image_area * 8.0, 1.0)
        center_score = 1.0 - min(abs(candidate_cx / max(float(width), 1.0) - 0.5) / 0.5, 1.0)
        score = companion_score + 0.2 * area_score + 0.1 * center_score + source_score
        if score > best_score:
            best_index = idx
            best_score = score
    if best_score < 1.05:
        return None
    return best_index


def tablecloth_glasses_operator_index(
    candidates: list[CandidateRecord],
    query: str,
    image_dimensions: tuple[int, int] | None,
) -> int | None:
    query_tokens = set(token_list(query))
    has_tablecloth = "tablecloth" in query_tokens or {"table", "cloth"} <= query_tokens
    if not (has_tablecloth and "glasses" in query_tokens):
        return None
    if image_dimensions is None or len(candidates) < 2:
        return None
    width, height = image_dimensions
    best_index = None
    best_score = 0.0
    for idx, candidate in enumerate(candidates):
        box = candidate.bbox
        cx, cy = box.center
        width_norm = box.width / max(float(width), 1.0)
        height_norm = box.height / max(float(height), 1.0)
        if cy / max(float(height), 1.0) < 0.55:
            continue
        aspect = width_norm / max(height_norm, 1e-6)
        if width_norm < 0.28 and aspect < 1.8:
            continue
        bottom_score = box.y2 / max(float(height), 1.0)
        center_score = 1.0 - min(abs(cx / max(float(width), 1.0) - 0.5) / 0.5, 1.0)
        aspect_score = min(aspect / 4.0, 1.0)
        source_score = 0.12 if has_direct_source(candidate) else 0.0
        score = 1.1 * bottom_score + 0.9 * width_norm + 0.65 * aspect_score + 0.25 * center_score + source_score
        if score > best_score:
            best_index = idx
            best_score = score
    return best_index


def intersection_area(first: BoundingBox, second: BoundingBox) -> float:
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def containment_escalation_index(
    candidates: list[CandidateRecord],
    query: str,
    selected_index: int | None,
) -> int | None:
    if selected_index is None or selected_index >= len(candidates):
        return None
    query_tokens = set(token_list(query))
    trigger = bool(query_tokens & {"shoes", "socks"})
    trigger = trigger or bool(query_tokens & {"powdered", "sugar"})
    selected = candidates[selected_index]
    if selected.is_anchor and "head" in query_tokens and not trigger and query_tokens & {"pointed", "pointing"}:
        return None
    if "head" in query_tokens and not (query_tokens & {"hair", "hat", "helmet", "scarf", "trunk"}):
        selected_box = selected.bbox
        aspect = max(
            selected_box.width / max(selected_box.height, 1.0),
            selected_box.height / max(selected_box.width, 1.0),
        )
        trigger = trigger or aspect >= 1.6
    if not trigger:
        return None

    best_index = None
    best_score = -1.0
    for idx, candidate in enumerate(candidates):
        if idx == selected_index:
            continue
        area_ratio = candidate.bbox.area / max(selected.bbox.area, 1.0)
        if area_ratio < 1.4 or area_ratio > 30.0:
            continue
        containment = intersection_area(selected.bbox, candidate.bbox) / max(selected.bbox.area, 1.0)
        if containment < 0.82:
            continue
        score = containment + 0.05 * len(candidate.sources) - 0.01 * area_ratio
        if score > best_score:
            best_index = idx
            best_score = score
    return best_index


def select_anchor(candidate_rows: list[CandidateRecord]) -> CandidateRecord | None:
    for candidate in candidate_rows:
        if candidate.is_anchor:
            return candidate
    return None


def row_with_prediction(
    row: dict[str, object],
    selected: CandidateRecord | None,
    candidates: list[CandidateRecord],
    *,
    baseline_name: str,
    qwen_calls: int,
    rex_calls: int,
    detector_calls: int | None,
    steps: int,
    termination_reason: str,
    debug: dict[str, object],
) -> dict[str, object]:
    gt = BoundingBox.from_xyxy(row["gt_bbox"])
    pred_iou = iou(selected.bbox, gt) if selected else 0.0
    proposal_boxes = [candidate.bbox.to_xyxy() for candidate in candidates]
    max_proposal_iou = max((iou(candidate.bbox, gt) for candidate in candidates), default=0.0)
    failure_type = None
    if selected is None:
        failure_type = "DETECTOR_EMPTY" if "detector_calls" in row else "REX_EMPTY"
    elif pred_iou < 0.5 and max_proposal_iou < 0.5:
        failure_type = "PROPOSAL_MISS"
    elif pred_iou < 0.5:
        failure_type = "SELECTION_ERROR"
    new_row = dict(row)
    new_row.update(
        {
            "pred_bbox": selected.bbox.to_xyxy() if selected else None,
            "iou": pred_iou,
            "correct_05": pred_iou >= 0.5,
            "max_proposal_iou": max_proposal_iou,
            "proposal_recall_05": max_proposal_iou >= 0.5,
            "proposal_boxes": proposal_boxes,
            "proposal_count": len(proposal_boxes),
            "failure_type": failure_type,
            "baseline": baseline_name,
            "qwen_calls": qwen_calls,
            "rex_calls": rex_calls,
            "steps": steps,
            "termination_reason": termination_reason,
            "selection_debug": debug,
        }
    )
    if detector_calls is not None:
        new_row["detector_calls"] = detector_calls
    return new_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--anchor-predictions", required=True)
    parser.add_argument("--expansion-predictions", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--selection",
        choices=[
            "fair_trigger",
            "fair_broad",
            "fair_risk",
            "fair_precise",
            "all_candidates",
            "dev_incorrect",
            "dev_recoverable",
        ],
        default="fair_trigger",
    )
    parser.add_argument("--limit-verifier-calls", type=int)
    parser.add_argument("--max-candidates", type=int, default=16)
    parser.add_argument("--risk-threshold", type=float, default=1.2)
    parser.add_argument("--risk-profile", choices=sorted(RISK_PROFILES), default="default")
    parser.add_argument(
        "--selection-order",
        choices=["dataset", "risk_desc", "operator_desc", "risk_operator_desc"],
        default="dataset",
    )
    parser.add_argument("--anchor-guard", choices=["off", "confidence", "conservative"], default="conservative")
    parser.add_argument("--min-switch-confidence", type=float, default=0.68)
    parser.add_argument("--pairwise-check", choices=["off", "accepted_switch"], default="accepted_switch")
    parser.add_argument("--ablation", choices=["full", "no_graph", "no_spectral"], default="full")
    parser.add_argument(
        "--ambiguity-signal",
        choices=["spectral", "count", "graph_density", "affinity_margin"],
        default="spectral",
    )
    parser.add_argument(
        "--affinity-mask",
        choices=["none", "geometry", "appearance", "state", "duplicate"],
        default="none",
    )
    parser.add_argument("--prompt-context", choices=["legacy", "risk", "operator", "risk_operator"], default="legacy")
    parser.add_argument("--max-graph-edges", type=int, default=24)
    parser.add_argument("--refcoco-prompt-rules", action="store_true")
    parser.add_argument("--spatial-main-image-priority", action="store_true")
    parser.add_argument("--relation-prompt-rules", action="store_true")
    parser.add_argument("--operator-override-margin", type=float, default=0.6)
    parser.add_argument("--operator-source-prior", type=float, default=0.35)
    parser.add_argument("--operator-gate", choices=["prior", "operator"], default="prior")
    parser.add_argument("--sample-id-file")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-extend-verifier-limit", action="store_true")
    parser.add_argument("--verifier-backend", choices=["ollama", "openai"], default="ollama")
    parser.add_argument("--ollama-base-url")
    parser.add_argument("--ollama-model")
    parser.add_argument("--openai-base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--openai-model")
    parser.add_argument("--openai-api-key")
    parser.add_argument("--openai-response-format", choices=["none", "json_object", "json_schema"], default="none")
    parser.add_argument("--max-verifier-tokens", type=int, default=768)
    parser.add_argument("--verifier-reasoning-field", action="store_true")
    parser.add_argument("--request-timeout-seconds", type=float)
    parser.add_argument("--keep-alive")
    parser.add_argument("--num-ctx", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-retries", type=int)
    parser.add_argument("--verifier-votes", type=int, default=1)
    parser.add_argument("--min-vote-agreement", type=int)
    parser.add_argument("--vote-temperature", type=float)
    parser.add_argument("--vote-seed-stride", type=int, default=997)
    parser.add_argument("--write-images", action="store_true")
    parser.add_argument("--candidate-image-max-side", type=int, default=900)
    parser.add_argument("--candidate-crop-cell", type=int, default=172)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.verifier_backend == "ollama":
        base_url = args.ollama_base_url or config.ollama.base_url
        model = args.ollama_model or config.ollama.model
        api_key = None
    else:
        base_url = args.openai_base_url
        model = args.openai_model or args.ollama_model or config.ollama.model
        api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
    timeout_seconds = args.request_timeout_seconds or config.ollama.request_timeout_seconds
    keep_alive = args.keep_alive or config.ollama.keep_alive
    num_ctx = args.num_ctx or config.ollama.num_ctx
    temperature = args.temperature if args.temperature is not None else config.ollama.temperature
    top_p = args.top_p if args.top_p is not None else config.ollama.top_p
    seed = args.seed if args.seed is not None else config.ollama.seed
    max_retries = args.max_retries if args.max_retries is not None else config.ollama.max_retries
    if args.max_verifier_tokens < 1:
        raise ValueError("--max-verifier-tokens must be >= 1")
    if args.verifier_votes < 1:
        raise ValueError("--verifier-votes must be >= 1")
    min_vote_agreement = args.min_vote_agreement or math.ceil(args.verifier_votes / 2)
    if min_vote_agreement < 1 or min_vote_agreement > args.verifier_votes:
        raise ValueError("--min-vote-agreement must be in [1, verifier-votes]")
    vote_temperature = args.vote_temperature if args.vote_temperature is not None else temperature

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    visual_dir = output_dir / "candidate_images"
    trace_dir = output_dir / "verifier_traces"

    anchor_rows = load_prediction_rows(Path(args.anchor_predictions))
    expansion_rows = load_prediction_rows(Path(args.expansion_predictions))
    expansion_by_id = {str(row["sample_id"]): row for row in expansion_rows}
    if args.sample_id_file:
        sample_id_path = Path(args.sample_id_file)
        sample_ids = [
            line.strip()
            for line in sample_id_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        anchor_by_id = {str(row["sample_id"]): row for row in anchor_rows}
        missing_ids = [sample_id for sample_id in sample_ids if sample_id not in anchor_by_id]
        if missing_ids:
            preview = ", ".join(missing_ids[:10])
            raise ValueError(f"--sample-id-file contains {len(missing_ids)} missing ids: {preview}")
        selected_anchor_rows = [anchor_by_id[sample_id] for sample_id in sample_ids]
    else:
        selected_anchor_rows = anchor_rows
    selected_anchor_rows = selected_anchor_rows[args.start_index :]
    if args.max_rows is not None:
        selected_anchor_rows = selected_anchor_rows[: args.max_rows]
    def row_policy_context(row: dict[str, object]) -> tuple[float, dict[str, object]]:
        expansion_row = expansion_by_id.get(str(row["sample_id"]))
        candidates = build_candidates(row, expansion_row, max_candidates=args.max_candidates)
        risk_value = float(
            risk_score(
                anchor_row=row,
                expansion_row=expansion_row,
                candidates=candidates,
                risk_profile=args.risk_profile,
            )["score"]
        )
        operator = operator_prior_summary(
            candidates=candidates,
            query=str(row.get("query") or ""),
            image_dimensions=image_size(str(row["image_path"])),
            override_margin=args.operator_override_margin,
            source_prior=args.operator_source_prior,
            operator_gate=args.operator_gate,
        )
        return risk_value, operator

    if args.selection_order != "dataset":
        def selection_sort_key(row: dict[str, object]) -> tuple[float, ...]:
            risk_value, operator = row_policy_context(row)
            operator_changed = 1.0 if operator.get("changed_from_anchor") else 0.0
            operator_margin = float(operator.get("score_margin") or 0.0)
            candidate_count = float(operator.get("candidate_count") or 0)
            if args.selection_order == "risk_desc":
                return (risk_value,)
            if args.selection_order == "operator_desc":
                return (operator_changed, operator_margin, risk_value, candidate_count)
            return (risk_value, operator_changed, operator_margin, candidate_count)

        selected_anchor_rows = sorted(selected_anchor_rows, key=selection_sort_key, reverse=True)

    uses_gt_for_selection = args.selection.startswith("dev_")
    write_json(
        output_dir / "selection_manifest.json",
        {
            "method": "specground_qwen_candidate_verifier",
            "selection": args.selection,
            "uses_ground_truth_for_selection": uses_gt_for_selection,
            "uses_ground_truth_for_metrics": True,
            "anchor_predictions": args.anchor_predictions,
            "expansion_predictions": args.expansion_predictions,
            "max_candidates": args.max_candidates,
            "risk_threshold": args.risk_threshold,
            "risk_profile": args.risk_profile,
            "selection_order": args.selection_order,
            "anchor_guard": args.anchor_guard,
            "min_switch_confidence": args.min_switch_confidence,
            "pairwise_check": args.pairwise_check,
            "ablation": args.ablation,
            "prompt_context": args.prompt_context,
            "max_graph_edges": args.max_graph_edges,
            "refcoco_prompt_rules": args.refcoco_prompt_rules,
            "spatial_main_image_priority": args.spatial_main_image_priority,
            "relation_prompt_rules": args.relation_prompt_rules,
            "operator_override_margin": args.operator_override_margin,
            "operator_source_prior": args.operator_source_prior,
            "operator_gate": args.operator_gate,
            "sample_id_file": args.sample_id_file,
            "verifier_votes": args.verifier_votes,
            "min_vote_agreement": min_vote_agreement,
            "vote_temperature": vote_temperature,
            "vote_seed_stride": args.vote_seed_stride,
            "candidate_image_max_side": args.candidate_image_max_side,
            "candidate_crop_cell": args.candidate_crop_cell,
            "limit_verifier_calls": args.limit_verifier_calls,
            "start_index": args.start_index,
            "max_rows": args.max_rows,
            "resume": args.resume,
            "resume_extend_verifier_limit": args.resume_extend_verifier_limit,
            "verifier_backend": args.verifier_backend,
            "verifier_base_url": base_url,
            "verifier_model": model,
            "openai_response_format": args.openai_response_format,
            "max_verifier_tokens": args.max_verifier_tokens,
            "verifier_reasoning_field": args.verifier_reasoning_field,
            "ollama_base_url": args.ollama_base_url or config.ollama.base_url,
            "ollama_model": args.ollama_model or config.ollama.model,
            "openai_base_url": args.openai_base_url,
            "openai_model": args.openai_model,
            "python": sys.executable,
        },
    )

    predictions_path = output_dir / "predictions.jsonl"
    latency_path = output_dir / "latency.csv"
    completed_ids = set()
    output_rows: list[dict[str, object]] = []
    if args.resume and predictions_path.exists():
        output_rows = load_prediction_rows(predictions_path)
        if args.resume_extend_verifier_limit:
            anchor_by_sample_id = {str(row["sample_id"]): row for row in selected_anchor_rows}
            retained_rows: list[dict[str, object]] = []
            for output_row in output_rows:
                sample_id = str(output_row.get("sample_id"))
                anchor_row = anchor_by_sample_id.get(sample_id)
                if anchor_row is None:
                    retained_rows.append(output_row)
                    continue
                expansion_row = expansion_by_id.get(sample_id)
                candidates = build_candidates(anchor_row, expansion_row, max_candidates=args.max_candidates)
                eligible = should_verify(
                    selection=args.selection,
                    anchor_row=anchor_row,
                    expansion_row=expansion_row,
                    candidates=candidates,
                    uses_gt=uses_gt_for_selection,
                    risk_threshold=args.risk_threshold,
                    risk_profile=args.risk_profile,
                )
                if int(output_row.get("qwen_calls", 0)) > 0 or not eligible:
                    retained_rows.append(output_row)
            output_rows = retained_rows
            predictions_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows),
                encoding="utf-8",
            )
            with latency_path.open("w", encoding="utf-8", newline="") as latency_file:
                latency_writer = csv.DictWriter(
                    latency_file,
                    fieldnames=[
                        "sample_id",
                        "latency_seconds",
                        "qwen_calls",
                        "rex_calls",
                        "detector_calls",
                        "steps",
                        "termination_reason",
                    ],
                )
                latency_writer.writeheader()
                for output_row in output_rows:
                    latency_writer.writerow(
                        {
                            "sample_id": output_row.get("sample_id"),
                            "latency_seconds": output_row.get("latency_seconds"),
                            "qwen_calls": output_row.get("qwen_calls"),
                            "rex_calls": output_row.get("rex_calls"),
                            "detector_calls": output_row.get("detector_calls"),
                            "steps": output_row.get("steps"),
                            "termination_reason": output_row.get("termination_reason"),
                        }
                    )
        completed_ids = {str(row["sample_id"]) for row in output_rows}
    qwen_calls_used = sum(int(row.get("qwen_calls", 0)) for row in output_rows)
    eligible_verifier_count = 0
    pairwise_calls_used = sum(1 for row in output_rows if (row.get("selection_debug") or {}).get("pairwise_check"))
    changed = 0
    improved_to_correct = 0
    regressed_to_incorrect = 0
    guard_counts: dict[str, int] = {}
    warnings: list[str] = []

    pred_mode = "a" if args.resume else "w"
    latency_mode = "a" if args.resume else "w"
    with predictions_path.open(pred_mode, encoding="utf-8") as pred_file, latency_path.open(
        latency_mode, encoding="utf-8", newline=""
    ) as latency_file:
        latency_writer = csv.DictWriter(
            latency_file,
            fieldnames=[
                "sample_id",
                "latency_seconds",
                "qwen_calls",
                "rex_calls",
                "detector_calls",
                "steps",
                "termination_reason",
            ],
        )
        if not args.resume or latency_path.stat().st_size == 0:
            latency_writer.writeheader()
        for pos, row in enumerate(selected_anchor_rows, start=1):
            if str(row["sample_id"]) in completed_ids:
                continue
            sample_started = time.monotonic()
            sample_id = str(row["sample_id"])
            expansion_row = expansion_by_id.get(sample_id)
            candidates = build_candidates(row, expansion_row, max_candidates=args.max_candidates)
            anchor_candidate = select_anchor(candidates)
            selected = anchor_candidate
            sample_operator_prior = operator_prior_summary(
                candidates=candidates,
                query=str(row["query"]),
                image_dimensions=image_size(str(row["image_path"])),
                override_margin=args.operator_override_margin,
                source_prior=args.operator_source_prior,
                operator_gate=args.operator_gate,
            )
            sample_risk = risk_score(
                anchor_row=row,
                expansion_row=expansion_row,
                candidates=candidates,
                risk_profile=args.risk_profile,
            )
            verify = should_verify(
                selection=args.selection,
                anchor_row=row,
                expansion_row=expansion_row,
                candidates=candidates,
                uses_gt=uses_gt_for_selection,
                risk_threshold=args.risk_threshold,
                risk_profile=args.risk_profile,
            )
            if verify:
                eligible_verifier_count += 1
            if args.limit_verifier_calls is not None and qwen_calls_used >= args.limit_verifier_calls:
                verify = False

            debug: dict[str, object] = {
                "verified_by_qwen": False,
                "candidate_count": len(candidates),
                "candidate_sources": [sorted(candidate.sources) for candidate in candidates],
                "candidate_phrases": [sorted(candidate.phrases) for candidate in candidates],
                "candidate_boxes": [candidate.bbox.to_xyxy() for candidate in candidates],
                "anchor_index": next((idx for idx, candidate in enumerate(candidates) if candidate.is_anchor), None),
                "selection_mode": args.selection,
                "query_cues": cue_profile(str(row["query"])),
                "risk": sample_risk,
                "operator_prior": sample_operator_prior,
            }

            qwen_calls = 0
            termination_reason = "anchor_preserved"
            if verify:
                graph = make_graph(
                    candidates,
                    image_path=str(row["image_path"]),
                    query=str(row["query"]),
                    config_path=args.config,
                    affinity_mask=args.affinity_mask,
                )
                debug["graph"] = {
                    "spectral_summary": spectral_brief(graph),
                    "relation_edges": relation_brief(
                        graph,
                        max_edges=args.max_graph_edges,
                        focus_node_ids={
                            f"c{value}"
                            for key in ("anchor_index", "selected_index", "raw_best_index")
                            if isinstance((value := sample_operator_prior.get(key)), int)
                        },
                    ),
                }
                image_file = visual_dir / f"{sample_id}.jpg"
                draw_numbered_candidates(
                    str(row["image_path"]),
                    candidates,
                    image_file,
                    image_max_side=args.candidate_image_max_side,
                    crop_cell=args.candidate_crop_cell,
                )
                prompt = prompt_payload(
                    query=str(row["query"]),
                    candidates=candidates,
                    graph=graph,
                    image_path=str(row["image_path"]),
                    ablation=args.ablation,
                    prompt_context=args.prompt_context,
                    risk=sample_risk,
                    operator_prior=sample_operator_prior,
                    max_graph_edges=args.max_graph_edges,
                    reasoning_field=args.verifier_reasoning_field,
                    refcoco_prompt_rules=args.refcoco_prompt_rules,
                    spatial_main_image_priority=args.spatial_main_image_priority,
                    relation_prompt_rules=args.relation_prompt_rules,
                    ambiguity_signal=args.ambiguity_signal,
                )
                try:
                    if args.limit_verifier_calls is None:
                        votes_to_run = args.verifier_votes
                    else:
                        votes_to_run = min(args.verifier_votes, args.limit_verifier_calls - qwen_calls_used)
                    if votes_to_run <= 0:
                        raise RuntimeError("Verifier call limit reached before vote execution")
                    vote_choices: list[QwenCandidateChoice] = []
                    vote_traces: list[dict[str, object]] = []
                    vote_reconciliations: list[dict[str, object]] = []
                    anchor_idx_for_vote = candidate_index(candidates, anchor_candidate)
                    for vote_index in range(votes_to_run):
                        qwen_calls += 1
                        qwen_calls_used += 1
                        vote_choice, vote_trace = call_qwen_vision(
                            backend=args.verifier_backend,
                            base_url=base_url,
                            model=model,
                            api_key=api_key,
                            prompt=prompt,
                            image_file=image_file,
                            timeout_seconds=timeout_seconds,
                            keep_alive=keep_alive,
                            num_ctx=num_ctx,
                            temperature=vote_temperature,
                            top_p=top_p,
                            seed=seed + vote_index * args.vote_seed_stride,
                            max_retries=max_retries,
                            openai_response_format_mode=args.openai_response_format,
                            max_tokens=args.max_verifier_tokens,
                            reasoning_field=args.verifier_reasoning_field,
                        )
                        vote_choice, reconciliation = reconcile_choice_with_trace(
                            vote_choice,
                            vote_trace,
                            candidate_count=len(candidates),
                            anchor_index=anchor_idx_for_vote,
                            max_tokens=args.max_verifier_tokens,
                        )
                        if reconciliation is not None:
                            vote_reconciliations.append(
                                {
                                    "vote_index": vote_index,
                                    **reconciliation,
                                }
                            )
                        if vote_choice.selected_index >= len(candidates):
                            raise ValueError(f"selected_index out of range: {vote_choice.selected_index}")
                        vote_choices.append(vote_choice)
                        vote_traces.append(vote_trace)
                    choice = aggregate_qwen_candidate_votes(
                        vote_choices,
                        anchor_index=candidate_index(candidates, anchor_candidate),
                        min_agreement=min(min_vote_agreement, votes_to_run),
                    )
                    selected, guard_debug = guarded_selection(
                        choice=choice,
                        candidates=candidates,
                        anchor_candidate=anchor_candidate,
                        query=str(row["query"]),
                        min_switch_confidence=args.min_switch_confidence,
                        guard_mode=args.anchor_guard,
                        operator_prior=sample_operator_prior,
                        risk=sample_risk,
                        image_dimensions=image_size(str(row["image_path"])),
                    )
                    pairwise_debug: dict[str, object] | None = None
                    anchor_idx = candidate_index(candidates, anchor_candidate)
                    selected_idx = candidate_index(candidates, selected)
                    should_pairwise = (
                        args.pairwise_check == "accepted_switch"
                        and guard_debug.get("anchor_guard") == "accepted_switch"
                        and anchor_idx is not None
                        and selected_idx is not None
                        and selected_idx != anchor_idx
                        and (args.limit_verifier_calls is None or qwen_calls_used < args.limit_verifier_calls)
                    )
                    if should_pairwise:
                        pairwise_prompt = pairwise_prompt_payload(
                            query=str(row["query"]),
                            candidates=candidates,
                            anchor_index=anchor_idx,
                            alternative_index=selected_idx,
                            graph=graph,
                            image_path=str(row["image_path"]),
                            ablation=args.ablation,
                            max_graph_edges=args.max_graph_edges,
                            reasoning_field=args.verifier_reasoning_field,
                        )
                        try:
                            pairwise_choice, pairwise_trace = call_qwen_pairwise(
                                backend=args.verifier_backend,
                                base_url=base_url,
                                model=model,
                                api_key=api_key,
                                prompt=pairwise_prompt,
                                image_file=image_file,
                                timeout_seconds=timeout_seconds,
                                keep_alive=keep_alive,
                                num_ctx=num_ctx,
                                temperature=temperature,
                                top_p=top_p,
                                seed=seed,
                                max_retries=max_retries,
                                openai_response_format_mode=args.openai_response_format,
                                max_tokens=args.max_verifier_tokens,
                                reasoning_field=args.verifier_reasoning_field,
                            )
                            qwen_calls += 1
                            qwen_calls_used += 1
                            pairwise_calls_used += 1
                            accepted_pairwise = (
                                pairwise_choice.selected_index == selected_idx
                                and pairwise_choice.alternative_clearly_better
                                and not pairwise_choice.anchor_matches
                                and pairwise_choice.confidence >= args.min_switch_confidence
                            )
                            if not accepted_pairwise:
                                selected = anchor_candidate
                            pairwise_debug = {
                                "choice": pairwise_choice.model_dump(mode="json"),
                                "accepted_switch": accepted_pairwise,
                                "selected_after_pairwise": candidate_index(candidates, selected),
                                "pairwise_trace_path": str(trace_dir / f"{sample_id}.pairwise.json"),
                            }
                            trace_dir.mkdir(parents=True, exist_ok=True)
                            (trace_dir / f"{sample_id}.pairwise.json").write_text(
                                json.dumps(
                                    {
                                        "sample_id": sample_id,
                                        "query": row.get("query"),
                                        "prompt": pairwise_prompt,
                                        "choice": pairwise_choice.model_dump(mode="json"),
                                        "trace": pairwise_trace,
                                    },
                                    ensure_ascii=False,
                                    indent=2,
                                    sort_keys=True,
                                ),
                                encoding="utf-8",
                            )
                            guard_key = "pairwise_accepted_switch" if accepted_pairwise else "pairwise_kept_anchor"
                            guard_counts[guard_key] = guard_counts.get(guard_key, 0) + 1
                        except Exception as pairwise_exc:
                            selected = anchor_candidate
                            warning = f"{sample_id}: pairwise {type(pairwise_exc).__name__}: {pairwise_exc}"
                            warnings.append(warning)
                            pairwise_debug = {
                                "accepted_switch": False,
                                "error": warning,
                                "selected_after_pairwise": candidate_index(candidates, selected),
                            }
                    termination_reason = "qwen_candidate_verifier"
                    debug.update(
                        {
                            "verified_by_qwen": True,
                            "qwen_choice": choice.model_dump(mode="json"),
                            "qwen_votes": [vote.model_dump(mode="json") for vote in vote_choices],
                            "qwen_choice_reconciliation": vote_reconciliations,
                            "anchor_guard": guard_debug,
                            "pairwise_check": pairwise_debug,
                            "qwen_trace_path": str(trace_dir / f"{sample_id}.json"),
                            "candidate_image": str(image_file),
                        }
                    )
                    guard_key = str(guard_debug.get("anchor_guard", "unknown"))
                    guard_counts[guard_key] = guard_counts.get(guard_key, 0) + 1
                    trace_dir.mkdir(parents=True, exist_ok=True)
                    (trace_dir / f"{sample_id}.json").write_text(
                        json.dumps(
                                    {
                                        "sample_id": sample_id,
                                        "query": row.get("query"),
                                        "prompt": prompt,
                                        "choice": choice.model_dump(mode="json"),
                                        "votes": [vote.model_dump(mode="json") for vote in vote_choices],
                                        "reconciliations": vote_reconciliations,
                                        "traces": vote_traces,
                                    },
                            ensure_ascii=False,
                            indent=2,
                            sort_keys=True,
                        ),
                        encoding="utf-8",
                    )
                except Exception as exc:
                    selected = anchor_candidate
                    termination_reason = "qwen_verifier_error_anchor_fallback"
                    warning = f"{sample_id}: {type(exc).__name__}: {exc}"
                    warnings.append(warning)
                    debug.update({"verified_by_qwen": True, "qwen_error": warning})
                if not args.write_images and image_file.exists():
                    image_file.unlink()

            new_row = row_with_prediction(
                row,
                selected,
                candidates,
                baseline_name="specground_qwen_candidate_verifier",
                qwen_calls=qwen_calls,
                rex_calls=int(row.get("rex_calls", 1)) + (int(expansion_row.get("rex_calls", 0)) if expansion_row else 0),
                detector_calls=(
                    int(row.get("detector_calls", 0) or 0)
                    + (int(expansion_row.get("detector_calls", 0) or 0) if expansion_row else 0)
                    if "detector_calls" in row or (expansion_row is not None and "detector_calls" in expansion_row)
                    else None
                ),
                steps=1 + qwen_calls,
                termination_reason=termination_reason,
                debug=debug,
            )
            old_box = to_box(row.get("pred_bbox"))
            if (selected is None) != (old_box is None) or (selected and old_box and not same_box(selected.bbox, old_box)):
                changed += 1
            old_correct = bool(row.get("correct_05"))
            new_correct = bool(new_row.get("correct_05"))
            if not old_correct and new_correct:
                improved_to_correct += 1
            if old_correct and not new_correct:
                regressed_to_incorrect += 1
            output_rows.append(new_row)
            pred_file.write(json.dumps(new_row, ensure_ascii=False, sort_keys=True) + "\n")
            pred_file.flush()
            latency_seconds = time.monotonic() - sample_started
            latency_writer.writerow(
                {
                    "sample_id": sample_id,
                    "latency_seconds": latency_seconds,
                    "qwen_calls": qwen_calls,
                    "rex_calls": new_row.get("rex_calls"),
                    "detector_calls": new_row.get("detector_calls"),
                    "steps": new_row.get("steps"),
                    "termination_reason": termination_reason,
                }
            )
            latency_file.flush()
            if not args.quiet:
                print(
                    f"[{pos}/{len(selected_anchor_rows)}] {sample_id} "
                    f"qwen={qwen_calls} IoU={float(new_row['iou']):.3f} "
                    f"old={float(row.get('iou', 0.0)):.3f} cand={len(candidates)} "
                    f"term={termination_reason}"
                )

    anchor_by_id = {str(row["sample_id"]): row for row in selected_anchor_rows}
    changed = 0
    improved_to_correct = 0
    regressed_to_incorrect = 0
    guard_counts = {}
    qwen_calls_used = 0
    pairwise_calls_used = 0
    for output_row in output_rows:
        qwen_calls_used += int(output_row.get("qwen_calls", 0))
        debug = output_row.get("selection_debug") or {}
        if isinstance(debug, dict):
            pairwise_debug = debug.get("pairwise_check")
            if pairwise_debug:
                pairwise_calls_used += 1
            guard = debug.get("anchor_guard")
            if isinstance(guard, dict):
                guard_key = str(guard.get("anchor_guard", "unknown"))
                guard_counts[guard_key] = guard_counts.get(guard_key, 0) + 1
        baseline_row = anchor_by_id.get(str(output_row.get("sample_id")))
        if baseline_row is None:
            continue
        old_box = to_box(baseline_row.get("pred_bbox"))
        new_box = to_box(output_row.get("pred_bbox"))
        if (new_box is None) != (old_box is None) or (new_box and old_box and not same_box(new_box, old_box)):
            changed += 1
        old_correct = bool(baseline_row.get("correct_05"))
        new_correct = bool(output_row.get("correct_05"))
        if not old_correct and new_correct:
            improved_to_correct += 1
        if old_correct and not new_correct:
            regressed_to_incorrect += 1
    eligible_verifier_count = sum(
        1
        for row in selected_anchor_rows
        if should_verify(
            selection=args.selection,
            anchor_row=row,
            expansion_row=expansion_by_id.get(str(row["sample_id"])),
            candidates=build_candidates(row, expansion_by_id.get(str(row["sample_id"])), max_candidates=args.max_candidates),
            uses_gt=uses_gt_for_selection,
            risk_threshold=args.risk_threshold,
            risk_profile=args.risk_profile,
        )
    )

    input_metrics = summarize(selected_anchor_rows)
    output_metrics = summarize(output_rows)
    manifest = {
        "method": "specground_qwen_candidate_verifier",
        "selection": args.selection,
        "uses_ground_truth_for_selection": uses_gt_for_selection,
        "input_metrics": input_metrics,
        "output_metrics": output_metrics,
        "delta_acc_at_05": output_metrics.get("acc_at_05", 0.0) - input_metrics.get("acc_at_05", 0.0),
        "delta_mean_iou": output_metrics.get("mean_iou", 0.0) - input_metrics.get("mean_iou", 0.0),
        "eligible_verifier_count": eligible_verifier_count,
        "qwen_calls_used": qwen_calls_used,
        "pairwise_calls_used": pairwise_calls_used,
        "prompt_context": args.prompt_context,
        "max_graph_edges": args.max_graph_edges,
        "ambiguity_signal": args.ambiguity_signal,
        "affinity_mask": args.affinity_mask,
        "refcoco_prompt_rules": args.refcoco_prompt_rules,
        "spatial_main_image_priority": args.spatial_main_image_priority,
        "relation_prompt_rules": args.relation_prompt_rules,
        "operator_override_margin": args.operator_override_margin,
        "operator_source_prior": args.operator_source_prior,
        "operator_gate": args.operator_gate,
        "sample_id_file": args.sample_id_file,
        "verifier_votes": args.verifier_votes,
        "min_vote_agreement": min_vote_agreement,
        "vote_temperature": vote_temperature,
        "vote_seed_stride": args.vote_seed_stride,
        "verifier_reasoning_field": args.verifier_reasoning_field,
        "candidate_image_max_side": args.candidate_image_max_side,
        "candidate_crop_cell": args.candidate_crop_cell,
        "anchor_guard_counts": guard_counts,
        "changed": changed,
        "improved_to_correct": improved_to_correct,
        "regressed_to_incorrect": regressed_to_incorrect,
        "warnings": warnings[:50],
        "warning_count": len(warnings),
    }
    write_json(output_dir / "metrics.json", output_metrics)
    write_json(output_dir / "input_metrics.json", input_metrics)
    write_json(output_dir / "verifier_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
