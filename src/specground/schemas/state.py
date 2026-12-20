from __future__ import annotations

from pydantic import BaseModel, Field

from specground.schemas.candidate import CandidateNode
from specground.schemas.decision import NextActionDecision
from specground.schemas.geometry import BoundingBox
from specground.schemas.plan import QueryPlan


class SemanticEvidence(BaseModel):
    category_compatibility: float
    appearance_similarity: float | None = None
    phrase_support: dict[str, float] = Field(default_factory=dict)
    predicate_support: dict[str, float] = Field(default_factory=dict)


class SceneRelationEdge(BaseModel):
    source_id: str
    target_id: str
    center_distance: float
    edge_distance: float
    iou: float
    projection_overlap_x: float
    projection_overlap_y: float
    relations: dict[str, float]
    semantic: SemanticEvidence


class SpectralState(BaseModel):
    laplacian_type: str = "symmetric_normalized"
    eigenvalues: list[float] = Field(default_factory=list)
    node_embeddings: dict[str, list[float]] = Field(default_factory=dict)
    zero_eigenvalue_count: int = 0
    graph_density: float = 0.0
    top2_spectral_distance: float | None = None
    cluster_hint: dict[str, int] = Field(default_factory=dict)


class CandidateAffinitySnapshot(BaseModel):
    node_ids: list[str] = Field(default_factory=list)
    W: list[list[float]] = Field(default_factory=list)
    laplacian_type: str = "symmetric_normalized"
    L: list[list[float]] = Field(default_factory=list)
    eigenvalues: list[float] = Field(default_factory=list)
    embedding: dict[str, list[float]] = Field(default_factory=dict)
    appearance_source: str = "category_fallback"


class GraphSnapshot(BaseModel):
    nodes: list[CandidateNode] = Field(default_factory=list)
    edges: list[SceneRelationEdge] = Field(default_factory=list)
    active_node_ids: list[str] = Field(default_factory=list)
    spectral: SpectralState = Field(default_factory=SpectralState)
    affinity: CandidateAffinitySnapshot = Field(default_factory=CandidateAffinitySnapshot)

    def node_by_id(self) -> dict[str, CandidateNode]:
        return {node.node_id: node for node in self.nodes}


class VerificationResult(BaseModel):
    valid: bool
    needs_more_evidence: bool = False
    recoverable: bool = True
    error_code: str | None = None
    warnings: list[str] = Field(default_factory=list)
    suggested_action: dict[str, object] | None = None
    requires_replan: bool = False
    reason: str | None = None


class TraceStep(BaseModel):
    step: int
    state_summary_hash: str | None = None
    qwen_decision: NextActionDecision | None = None
    action_validation: dict[str, object] | None = None
    action: dict[str, object] | None = None
    observation: dict[str, object] = Field(default_factory=dict)
    graph_update: dict[str, object] = Field(default_factory=dict)
    verification: VerificationResult | None = None
    latency_ms: float | None = None


class AgentState(BaseModel):
    run_id: str
    image_path: str
    image_width: int
    image_height: int
    query: str
    plan: QueryPlan | None = None
    graph: GraphSnapshot = Field(default_factory=GraphSnapshot)
    active_node_ids: list[str] = Field(default_factory=list)
    ordered_node_ids: list[str] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    qwen_calls_used: int = 0
    rex_calls_used: int = 0
    replan_count: int = 0
    step_count: int = 0
    last_decision: NextActionDecision | None = None
    verification: VerificationResult | None = None
    terminated: bool = False
    termination_reason: str | None = None
    final_node_id: str | None = None
    final_bbox: BoundingBox | None = None
    warnings: list[str] = Field(default_factory=list)

    @property
    def graph_needs_refresh(self) -> bool:
        return False
