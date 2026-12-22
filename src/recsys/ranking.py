"""Second stage: LambdaMART re-ranking of the retrieved candidates."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from recsys.baselines import multi_hot

FEATURE_NAMES = (
    "tower_score",
    "tower_rank",
    "tower_gap_to_best",
    "knn_score",
    "knn_rank",
    "log_popularity",
    "genre_affinity",
    "recent_genre_affinity",
    "year",
    "year_distance",
    "history_length",
)
RECENT = 10


@dataclass(frozen=True)
class ItemStats:
    """Item-side inputs of the ranker, fixed at training time."""

    genres: np.ndarray
    years: np.ndarray
    popularity: np.ndarray


@dataclass(frozen=True)
class RankerConfig:
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_data_in_leaf: int = 200
    n_rounds: int = 600
    early_stopping: int = 40
    holdout_share: float = 0.2
    seed: int = 42


def build_features(
    candidates: np.ndarray,
    histories: list[np.ndarray],
    tower_scores: np.ndarray,
    knn_scores: np.ndarray,
    stats: ItemStats,
) -> np.ndarray:
    """Feature tensor flattened to [n_users * n_candidates, n_features]."""
    n_users, k = candidates.shape
    n_items = tower_scores.shape[1]
    tower = np.take_along_axis(tower_scores, candidates, axis=1)
    knn = np.take_along_axis(knn_scores, candidates, axis=1)

    unit_genres = stats.genres / np.maximum(np.linalg.norm(stats.genres, axis=1, keepdims=True), 1)
    taste = _genre_profile(histories, stats.genres, n_items)
    recent_taste = _genre_profile([h[-RECENT:] for h in histories], stats.genres, n_items)
    candidate_genres = unit_genres[candidates]

    lengths = np.array([len(h) for h in histories], dtype=np.float32)
    mean_year = np.array(
        [stats.years[h].mean() if len(h) else stats.years.mean() for h in histories]
    )
    years = stats.years[candidates]

    columns = (
        tower,
        _ranks(tower),
        tower.max(axis=1, keepdims=True) - tower,
        knn,
        _ranks(knn),
        np.log1p(stats.popularity)[candidates],
        np.einsum("ukg,ug->uk", candidate_genres, taste),
        np.einsum("ukg,ug->uk", candidate_genres, recent_taste),
        years,
        np.abs(years - mean_year[:, None]),
        np.broadcast_to(lengths[:, None], (n_users, k)),
    )
    return np.stack(columns, axis=-1).reshape(n_users * k, len(FEATURE_NAMES)).astype(np.float32)


def _ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(-values, axis=1, kind="stable"), axis=1, kind="stable")


def _genre_profile(histories: list[np.ndarray], genres: np.ndarray, n_items: int) -> np.ndarray:
    profile = multi_hot(histories, n_items) @ genres
    return profile / np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-6)


def fit(
    features: np.ndarray,
    candidates: np.ndarray,
    relevant: list[np.ndarray],
    config: RankerConfig,
) -> lgb.Booster:
    """Train LambdaMART; whole users are held out for early stopping."""
    n_users, k = candidates.shape
    labels = np.stack(
        [np.isin(row, rel) for row, rel in zip(candidates, relevant, strict=True)]
    ).astype(np.int8)
    by_user = features.reshape(n_users, k, -1)

    # Lists without a single hit carry no pairwise signal.
    usable = np.flatnonzero(labels.any(axis=1))
    usable = np.random.default_rng(config.seed).permutation(usable)
    n_holdout = max(1, int(len(usable) * config.holdout_share))
    holdout, train = usable[:n_holdout], usable[n_holdout:]

    def as_dataset(rows, reference=None):
        return lgb.Dataset(
            by_user[rows].reshape(len(rows) * k, -1),
            label=labels[rows].ravel(),
            group=np.full(len(rows), k),
            feature_name=list(FEATURE_NAMES),
            reference=reference,
        )

    train_set = as_dataset(train)
    return lgb.train(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [10],
            "lambdarank_truncation_level": 20,
            "learning_rate": config.learning_rate,
            "num_leaves": config.num_leaves,
            "min_data_in_leaf": config.min_data_in_leaf,
            "feature_fraction": 0.8,
            "seed": config.seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        },
        train_set,
        num_boost_round=config.n_rounds,
        valid_sets=[as_dataset(holdout, reference=train_set)],
        callbacks=[lgb.early_stopping(config.early_stopping, verbose=False)],
    )


def rerank(booster: lgb.Booster, features: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    scores = booster.predict(features).reshape(candidates.shape)
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(candidates, order, axis=1)
