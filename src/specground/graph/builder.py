from __future__ import annotations

import re
from itertools import count

import numpy as np

from specground.config import AppConfig
from specground.graph.relations import (
    BoxGeometry,
    center_distance,
    directed_relation_scores,
    edge_distance,
    projection_overlap_x,
    projection_overlap_y,
)
from specground.graph.spectral import build_candidate_affinity, spectral_encode
from specground.perception.base import PerceptionProposal, PerceptionResult
from specground.schemas.candidate import CandidateNode, Evidence
from specground.schemas.geometry import iou
from specground.schemas.plan import QueryPlan
from specground.schemas.state import (
    CandidateAffinitySnapshot,
    GraphSnapshot,
    SceneRelationEdge,
    SemanticEvidence,
    SpectralState,
)

COLOR_WORDS = {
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


def canonical_label_from_phrase(phrase: str, plan: QueryPlan | None) -> str:
    tokens = [tok for tok in re.split(r"\s+", phrase.strip().lower()) if tok]
    if plan:
        candidates = [plan.target_category, plan.target_phrase]
        candidates.extend(relation.reference_category for relation in plan.relations)
        candidates.extend(relation.reference_phrase for relation in plan.relations)
        for candidate in candidates:
            if candidate and candidate.lower() == phrase.lower():
                if candidate == plan.target_phrase and plan.target_category:
                    return plan.target_category.lower()
                return candidate.lower()
        for candidate in candidates:
            if candidate and candidate.lower() in phrase.lower().split():
                return candidate.lower()
    content = [tok for tok in tokens if tok not in COLOR_WORDS and tok not in {"the", "a", "an", "in", "on"}]
    return content[-1] if content else phrase.lower()


def extract_phrase_attributes(phrase: str) -> dict[str, float]:
    words = set(re.split(r"\W+", phrase.lower()))
    return {word: 1.0 for word in COLOR_WORDS if word in words}


class GraphBuilder:

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()

    def update_with_perception(
        self,
        snapshot: GraphSnapshot,
        result: PerceptionResult,
        *,
        image_size: tuple[int, int],
        plan: QueryPlan | None,
    ) -> GraphSnapshot:
        nodes = [node.model_copy(deep=True) for node in snapshot.nodes]
        node_counter = count(start=len(nodes) + 1)
        for proposal in result.proposals:
            self._merge_or_add(nodes, proposal, result.call_id, plan, node_counter)
        active_ids = self._active_ids_for_plan(nodes, plan)
        return self.rebuild(GraphSnapshot(nodes=nodes, active_node_ids=active_ids), image_size=image_size, plan=plan)

    def rebuild(
        self,
        snapshot: GraphSnapshot,
        *,
        image_size: tuple[int, int],
        plan: QueryPlan | None,
    ) -> GraphSnapshot:
        nodes = [node.model_copy(deep=True) for node in snapshot.nodes[: self.config.proposal.max_nodes]]
        edges = self._build_scene_edges(nodes, image_size)
        active_ids = [node.node_id for node in nodes if node.active]
        if snapshot.active_node_ids:
            active_ids = [node_id for node_id in snapshot.active_node_ids if node_id in {node.node_id for node in nodes}]
            for node in nodes:
                node.active = node.node_id in active_ids
        spectral, affinity = self._build_affinity(nodes, active_ids, image_size)
        return GraphSnapshot(
            nodes=nodes,
            edges=edges,
            active_node_ids=active_ids,
            spectral=spectral,
            affinity=affinity,
        )

    def with_active_ids(
        self,
        snapshot: GraphSnapshot,
        active_ids: list[str],
        *,
        image_size: tuple[int, int],
        plan: QueryPlan | None,
    ) -> GraphSnapshot:
        active_set = set(active_ids)
        nodes = []
        for node in snapshot.nodes:
            copied = node.model_copy(deep=True)
            copied.active = copied.node_id in active_set
            nodes.append(copied)
        return self.rebuild(GraphSnapshot(nodes=nodes, active_node_ids=active_ids), image_size=image_size, plan=plan)

    def _merge_or_add(
        self,
        nodes: list[CandidateNode],
        proposal: PerceptionProposal,
        call_id: str,
        plan: QueryPlan | None,
        node_counter: count,
    ) -> None:
        label = canonical_label_from_phrase(proposal.phrase, plan)
        attrs = extract_phrase_attributes(proposal.phrase)
        best_idx: int | None = None
        best_iou = 0.0
        for idx, node in enumerate(nodes):
            overlap = iou(node.bbox, proposal.bbox)
            label_compatible = label == node.canonical_label or label in node.aliases or node.canonical_label in proposal.phrase.lower()
            if label_compatible and overlap > best_iou:
                best_idx = idx
                best_iou = overlap
        evidence = Evidence(
            source="rex_detection" if not call_id.startswith("fake") else "fake_perception",
            query_phrase=proposal.phrase,
            rex_call_id=call_id,
            raw_label=proposal.raw_label,
            score=proposal.score,
        )
        if best_idx is not None and best_iou >= self.config.proposal.phrase_match_iou_threshold:
            node = nodes[best_idx]
            node.aliases.add(proposal.phrase.lower())
            node.attributes.update({key: max(value, node.attributes.get(key, 0.0)) for key, value in attrs.items()})
            node.evidence.append(evidence)
            node.query_support_count += 1
            node.source_call_ids.add(call_id)
            node.reasoning_score += 0.2 + (1.0 if attrs else 0.0)
            return
        node_id = f"n{next(node_counter)}"
        nodes.append(
            CandidateNode(
                node_id=node_id,
                bbox=proposal.bbox,
                canonical_label=label,
                aliases={proposal.phrase.lower()},
                attributes=attrs,
                evidence=[evidence],
                active=True,
                reasoning_score=1.0 + (1.0 if attrs else 0.0),
                query_support_count=1,
                source_call_ids={call_id},
            )
        )

    def _active_ids_for_plan(self, nodes: list[CandidateNode], plan: QueryPlan | None) -> list[str]:
        if plan is None or not plan.target_category:
            return [node.node_id for node in nodes]
        target_terms = {plan.target_category.lower(), plan.target_phrase.lower(), *(alias.lower() for alias in plan.target_aliases)}
        active = [node.node_id for node in nodes if node.label_terms() & target_terms]
        return active or [node.node_id for node in nodes]

    def _build_scene_edges(
        self,
        nodes: list[CandidateNode],
        image_size: tuple[int, int],
    ) -> list[SceneRelationEdge]:
        edges: list[SceneRelationEdge] = []
        for source in nodes:
            src = BoxGeometry.from_box(source.bbox, image_size)
            for target in nodes:
                if source.node_id == target.node_id:
                    continue
                dst = BoxGeometry.from_box(target.bbox, image_size)
                category = 1.0 if source.canonical_label == target.canonical_label else 0.0
                edges.append(
                    SceneRelationEdge(
                        source_id=source.node_id,
                        target_id=target.node_id,
                        center_distance=center_distance(src, dst),
                        edge_distance=edge_distance(src, dst),
                        iou=directed_relation_scores(src, dst)["overlap"],
                        projection_overlap_x=projection_overlap_x(src, dst),
                        projection_overlap_y=projection_overlap_y(src, dst),
                        relations=directed_relation_scores(
                            src,
                            dst,
                            horizontal_margin=self.config.relations.horizontal_margin,
                            vertical_margin=self.config.relations.vertical_margin,
                        ),
                        semantic=SemanticEvidence(category_compatibility=category),
                    )
                )
        return edges

    def _build_affinity(
        self,
        nodes: list[CandidateNode],
        active_ids: list[str],
        image_size: tuple[int, int],
    ) -> tuple[SpectralState, CandidateAffinitySnapshot]:
        active_nodes = [node for node in nodes if node.node_id in set(active_ids)]
        node_ids = [node.node_id for node in active_nodes]
        n = len(active_nodes)
        if n == 0:
            return SpectralState(), CandidateAffinitySnapshot(appearance_source=self.config.graph.appearance_source)
        center = np.zeros((n, n), dtype=np.float64)
        appearance = np.ones((n, n), dtype=np.float64)
        iou_matrix = np.zeros((n, n), dtype=np.float64)
        compat = np.zeros((n, n), dtype=np.float64)
        state_vectors = np.zeros((n, 3), dtype=np.float64)
        for i, a in enumerate(active_nodes):
            state_vectors[i] = np.array(
                [
                    1.0,
                    min(float(a.query_support_count) / 3.0, 1.0),
                    min(max(a.reasoning_score, 0.0) / 5.0, 1.0),
                ],
                dtype=np.float64,
            )
            for j, b in enumerate(active_nodes):
                center[i, j] = np.linalg.norm(
                    np.array(a.bbox.center) / np.array(image_size) - np.array(b.bbox.center) / np.array(image_size)
                )
                iou_matrix[i, j] = iou(a.bbox, b.bbox)
                compat[i, j] = 1.0 if a.canonical_label == b.canonical_label else 0.0
                appearance[i, j] = compat[i, j]
        W = build_candidate_affinity(
            center,
            appearance,
            state_vectors,
            iou_matrix,
            compat,
            k_neighbors=self.config.graph.affinity_knn,
            min_weight=self.config.graph.affinity_min_weight,
            alpha_geom=self.config.graph.geometry_weight,
            alpha_app=self.config.graph.appearance_weight,
            alpha_state=self.config.graph.state_similarity_weight,
            alpha_dup=self.config.graph.duplicate_weight,
            local_scale_k=self.config.graph.self_tuning_local_scale_k,
        )
        values, embedding, L = spectral_encode(W, k=self.config.spectral.k_eigenvectors)
        embedding_dict = {node_id: embedding[idx].astype(float).tolist() for idx, node_id in enumerate(node_ids)}
        nonzero_edges = int(np.count_nonzero(np.triu(W, k=1)))
        possible_edges = max(n * (n - 1) // 2, 1)
        top2_dist = None
        if n >= 2 and embedding.shape[1] > 0:
            top2_dist = float(np.linalg.norm(embedding[0] - embedding[1]))
        spectral = SpectralState(
            laplacian_type=self.config.spectral.laplacian_type,
            eigenvalues=values.astype(float).tolist(),
            node_embeddings=embedding_dict,
            zero_eigenvalue_count=int(np.sum(values < self.config.spectral.zero_eigenvalue_epsilon)),
            graph_density=nonzero_edges / possible_edges,
            top2_spectral_distance=top2_dist,
            cluster_hint={node_id: 0 for node_id in node_ids},
        )
        affinity = CandidateAffinitySnapshot(
            node_ids=node_ids,
            W=W.astype(float).tolist(),
            laplacian_type=self.config.spectral.laplacian_type,
            L=L.astype(float).tolist(),
            eigenvalues=values.astype(float).tolist(),
            embedding=embedding_dict,
            appearance_source=self.config.graph.appearance_source,
        )
        return spectral, affinity
