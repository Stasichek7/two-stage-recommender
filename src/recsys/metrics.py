"""Top-k ranking metrics, computed per user so they can be bootstrapped."""

from __future__ import annotations

import numpy as np


def hit_matrix(ranked: np.ndarray, relevant: list[np.ndarray]) -> np.ndarray:
    """Boolean matrix: is the item at [user, position] relevant?"""
    return np.stack([np.isin(row, rel) for row, rel in zip(ranked, relevant, strict=True)])


def recall_at_k(ranked: np.ndarray, relevant: list[np.ndarray], k: int) -> np.ndarray:
    hits = hit_matrix(ranked[:, :k], relevant).sum(axis=1)
    return hits / np.array([len(rel) for rel in relevant])


def ndcg_at_k(ranked: np.ndarray, relevant: list[np.ndarray], k: int) -> np.ndarray:
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    gains = hit_matrix(ranked[:, :k], relevant)
    dcg = gains @ discounts[: gains.shape[1]]
    ideal = np.array([discounts[: min(len(rel), k)].sum() for rel in relevant])
    return dcg / ideal


def coverage_at_k(ranked: np.ndarray, n_items: int, k: int) -> float:
    """Share of the catalogue that appears in at least one top-k list."""
    return len(np.unique(ranked[:, :k])) / n_items


def bootstrap_ci(
    values: np.ndarray, *, n_resamples: int = 1000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap over users for the mean of a per-user metric."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = [values[rng.integers(0, n, n)].mean() for _ in range(n_resamples)]
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)
