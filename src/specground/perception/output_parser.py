from __future__ import annotations

from specground.perception.base import PerceptionProposal, PerceptionResult
from specground.schemas.geometry import BoundingBox


def parse_rex_detection_result(
    *,
    call_id: str,
    phrases: list[str],
    raw_result: dict[str, object],
    image_size: tuple[int, int],
    call_context: dict[str, object] | None = None,
) -> PerceptionResult:

    width, height = image_size
    extracted = raw_result.get("extracted_predictions", raw_result)
    proposals: list[PerceptionProposal] = []
    if not isinstance(extracted, dict):
        return PerceptionResult(call_id=call_id, proposals=[], raw_output=raw_result, call_context=call_context)
    for phrase in phrases:
        entries = extracted.get(phrase, [])
        if not isinstance(entries, list):
            continue
        for item in entries:
            if not isinstance(item, dict):
                continue
            coords = item.get("coords")
            if not isinstance(coords, list | tuple) or len(coords) != 4:
                continue
            try:
                box = BoundingBox.from_xyxy([float(value) for value in coords]).clamp(width, height)
            except ValueError:
                continue
            if box.area <= 1.0:
                continue
            score_value = item.get("score")
            score = float(score_value) if isinstance(score_value, int | float) else None
            proposals.append(
                PerceptionProposal(
                    phrase=phrase,
                    bbox=box,
                    raw_label=str(item.get("label", phrase)),
                    score=score,
                )
            )
    return PerceptionResult(
        call_id=call_id,
        proposals=proposals,
        raw_output=raw_result,
        call_context=call_context,
    )
