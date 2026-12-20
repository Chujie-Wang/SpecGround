from __future__ import annotations


class SpecGroundError(Exception):

    code = "UNKNOWN"


class QwenUnavailableError(SpecGroundError):

    code = "QWEN_UNAVAILABLE"


class QwenTimeoutError(SpecGroundError):

    code = "QWEN_TIMEOUT"


class QwenSchemaError(SpecGroundError):

    code = "QWEN_SCHEMA_ERROR"


class InvalidActionError(SpecGroundError):

    code = "INVALID_ACTION"


class ActionLoopError(InvalidActionError):

    code = "ACTION_LOOP"


class BudgetExceededError(SpecGroundError):

    code = "BUDGET_EXHAUSTED"


class PerceptionError(SpecGroundError):

    code = "PERCEPTION_ERROR"


class RexUnavailableError(PerceptionError):

    code = "REX_UNAVAILABLE"


class UnsupportedActionError(SpecGroundError):

    code = "UNSUPPORTED_ACTION"


class DatasetLayoutError(SpecGroundError):

    code = "DATASET_LAYOUT_ERROR"
