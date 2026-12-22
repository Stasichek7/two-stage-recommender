"""Non-neural retrieval baselines."""

from __future__ import annotations

import numpy as np


class Popularity:
    """Scores every item by its number of positive interactions."""

    def __init__(self, histories: list[np.ndarray], n_items: int):
        self.counts = np.bincount(np.concatenate(histories), minlength=n_items).astype(np.float32)

    def score(self, histories: list[np.ndarray]) -> np.ndarray:
        return np.tile(self.counts, (len(histories), 1))


class ItemKNN:
    """Cosine item-item similarity with shrinkage, keeping the top neighbours."""

    def __init__(
        self,
        histories: list[np.ndarray],
        n_items: int,
        *,
        n_neighbours: int = 100,
        shrinkage: float = 20.0,
    ):
        interactions = multi_hot(histories, n_items)
        overlap = interactions.T @ interactions
        norms = np.sqrt(np.diag(overlap))
        # The floor keeps items nobody liked at zero when shrinkage is disabled.
        similarity = overlap / np.maximum(np.outer(norms, norms) + shrinkage, 1e-9)
        np.fill_diagonal(similarity, 0.0)
        if n_neighbours < n_items:
            cutoff = np.partition(similarity, -n_neighbours, axis=0)[-n_neighbours]
            similarity[similarity < cutoff] = 0.0
        self.similarity = similarity

    def score(self, histories: list[np.ndarray]) -> np.ndarray:
        return multi_hot(histories, len(self.similarity)) @ self.similarity


def multi_hot(histories: list[np.ndarray], n_items: int) -> np.ndarray:
    matrix = np.zeros((len(histories), n_items), dtype=np.float32)
    for row, items in enumerate(histories):
        matrix[row, items] = 1.0
    return matrix


def top_k(scores: np.ndarray, exclude: list[np.ndarray], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Best k items per row and their scores, with excluded items masked out."""
    scores = scores.copy()
    for row, items in enumerate(exclude):
        scores[row, items] = -np.inf
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(part_scores, order, axis=1)
