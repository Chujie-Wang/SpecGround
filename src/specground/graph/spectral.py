from __future__ import annotations

import numpy as np


def cosine01(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    denom = max(float(np.linalg.norm(a) * np.linalg.norm(b)), eps)
    return float(np.clip((float(a @ b) / denom + 1.0) / 2.0, 0.0, 1.0))


def self_tuning_scales(dist: np.ndarray, k: int) -> np.ndarray:
    n = dist.shape[0]
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    kth = min(max(k, 1), n - 1)
    sorted_dist = np.sort(dist + np.eye(n) * 1e9, axis=1)
    return np.maximum(sorted_dist[:, kth - 1], 1e-6)


def build_candidate_affinity(
    center_dist: np.ndarray,
    appearance: np.ndarray,
    state_vectors: np.ndarray,
    iou_matrix: np.ndarray,
    category_compat: np.ndarray,
    *,
    k_neighbors: int = 5,
    min_weight: float = 0.05,
    alpha_geom: float = 0.30,
    alpha_app: float = 0.25,
    alpha_state: float = 0.35,
    alpha_dup: float = 0.10,
    state_sigma: float = 0.25,
    local_scale_k: int = 3,
) -> np.ndarray:
    n = center_dist.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float64)
    alphas = np.array([alpha_geom, alpha_app, alpha_state, alpha_dup], dtype=np.float64)
    if np.any(alphas < 0) or alphas.sum() <= 0.0 or alphas.sum() > 1.0 + 1e-6:
        raise ValueError("affinity weights must be non-negative and sum to a positive value <= 1")
    scales = self_tuning_scales(center_dist, k=local_scale_k)
    geom = np.exp(-(center_dist**2) / (scales[:, None] * scales[None, :] + 1e-8))
    app = np.clip(appearance, 0.0, 1.0)
    diff = state_vectors[:, None, :] - state_vectors[None, :, :]
    state_sq = np.sum(diff * diff, axis=-1)
    state_sim = np.exp(-state_sq / (2.0 * state_sigma**2))
    duplicate = np.clip(iou_matrix, 0.0, 1.0) * np.clip(category_compat, 0.0, 1.0)
    raw = alpha_geom * geom + alpha_app * app + alpha_state * state_sim + alpha_dup * duplicate
    np.fill_diagonal(raw, 0.0)
    k = min(max(k_neighbors, 1), n - 1)
    keep = np.zeros_like(raw, dtype=bool)
    for i in range(n):
        idx = np.argpartition(raw[i], -k)[-k:]
        keep[i, idx] = True
    sparse = np.where(keep | keep.T, raw, 0.0)
    W = 0.5 * (sparse + sparse.T)
    W[W < min_weight] = 0.0
    np.fill_diagonal(W, 0.0)
    return W


def symmetric_normalized_laplacian(W: np.ndarray) -> np.ndarray:
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be a square matrix")
    if np.any(W < -1e-8) or not np.allclose(W, W.T, atol=1e-7):
        raise ValueError("spectral affinity W must be symmetric and non-negative")
    degree = W.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    nonzero = degree > 1e-12
    inv_sqrt[nonzero] = 1.0 / np.sqrt(degree[nonzero])
    L = np.eye(W.shape[0]) - (inv_sqrt[:, None] * W * inv_sqrt[None, :])
    for idx, has_degree in enumerate(nonzero):
        if not has_degree:
            L[idx, idx] = 0.0
    return 0.5 * (L + L.T)


def spectral_encode(W: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    L = symmetric_normalized_laplacian(W)
    values, vectors = np.linalg.eigh(L)
    values = np.clip(values, 0.0, 2.0)
    for col in range(vectors.shape[1]):
        pivot = int(np.argmax(np.abs(vectors[:, col])))
        if vectors[pivot, col] < 0:
            vectors[:, col] *= -1.0
    start = 1 if W.shape[0] > 1 else 0
    end = min(start + k, vectors.shape[1])
    return values, vectors[:, start:end], L
