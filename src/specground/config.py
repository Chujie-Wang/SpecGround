from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    seed: int = 42
    output_dir: str = "outputs"


class PathsConfig(BaseModel):
    refcoco_root: str = "./data/refcoco"
    rex_model: str = "IDEA-Research/Rex-Omni"
    coco_images_root: str | None = None


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3.6:35b"
    request_timeout_seconds: float = 180.0
    connect_timeout_seconds: float = 10.0
    keep_alive: str = "30m"
    stream: bool = False
    think: bool = False
    num_ctx: int = 32768
    temperature: float = 0.0
    top_p: float = 0.9
    seed: int = 42
    max_retries: int = 2
    retry_backoff_seconds: float = 2.0
    structured_outputs: bool = True


class QwenBrainConfig(BaseModel):
    required: bool = True
    plan_every_query: bool = True
    decide_every_step: bool = True
    allow_replan: bool = True
    max_replans: int = 2
    max_plan_tokens: int = 1600
    max_action_tokens: int = 700
    fallback_mode: str = "error"
    include_spectral_summary: bool = True
    include_inactive_nodes: bool = False
    max_nodes_in_prompt: int = 40
    max_history_steps: int = 10


class RexConfig(BaseModel):
    model_path: str = "IDEA-Research/Rex-Omni"
    backend: str = "transformers"
    max_tokens: int = 2048
    temperature: float = 0.0
    top_p: float = 0.05
    top_k: int = 1
    repetition_penalty: float = 1.05
    device_map: str = "auto"
    use_awq: bool = False
    backend_kwargs: dict[str, Any] = Field(default_factory=dict)


class ProposalConfig(BaseModel):
    bootstrap_mode: str = "query_aware"
    max_categories_per_call: int = 20
    merge_iou_threshold: float = 0.75
    phrase_match_iou_threshold: float = 0.30
    max_nodes: int = 100


class AgentConfig(BaseModel):
    max_steps: int = 12
    max_qwen_calls: int = 16
    max_rex_calls: int = 5
    allow_crop_redetect: bool = True
    ambiguity_margin: float = 0.12
    empty_candidate_retry: int = 1
    reject_if_empty: bool = True
    repeated_action_limit: int = 2


class RelationsConfig(BaseModel):
    near_normalized_distance: float = 0.30
    overlap_iou_threshold: float = 0.10
    inside_ratio_threshold: float = 0.80
    horizontal_margin: float = 0.02
    vertical_margin: float = 0.02
    relation_threshold: float = 0.5


class GraphConfig(BaseModel):
    relation_graph_enabled: bool = True
    affinity_graph_enabled: bool = True
    affinity_knn: int = 5
    affinity_min_weight: float = 0.05
    geometry_weight: float = 0.30
    appearance_weight: float = 0.25
    state_similarity_weight: float = 0.35
    duplicate_weight: float = 0.10
    self_tuning_local_scale_k: int = 3
    appearance_source: str = "category_fallback"


class SpectralConfig(BaseModel):
    enabled: bool = True
    laplacian_type: str = "symmetric_normalized"
    k_eigenvectors: int = 4
    zero_eigenvalue_epsilon: float = 1.0e-6
    use_for_state_summary: bool = True
    use_for_ambiguity: bool = True
    exclude_reference_nodes: bool = True
    exclude_trivial_eigenvector: bool = True


class RefCOCOConfig(BaseModel):
    dataset: str = "refcoco"
    split_by: str = "unc"
    split: str = "val"
    max_samples: int | None = None


class LoggingConfig(BaseModel):
    level: str = "INFO"
    save_raw_rex_output: bool = True
    save_qwen_structured_output: bool = True
    save_qwen_raw_content_on_error: bool = True
    save_visualization: bool = True


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    qwen_brain: QwenBrainConfig = Field(default_factory=QwenBrainConfig)
    rex: RexConfig = Field(default_factory=RexConfig)
    proposal: ProposalConfig = Field(default_factory=ProposalConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    relations: RelationsConfig = Field(default_factory=RelationsConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    spectral: SpectralConfig = Field(default_factory=SpectralConfig)
    refcoco: RefCOCOConfig = Field(default_factory=RefCOCOConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:

    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> AppConfig:

    if path is None:
        return AppConfig()
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(data)


def save_resolved_config(config: AppConfig, path: str | Path) -> None:

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
