"""End-to-end training, evaluation and the serving-time recommender."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from recsys import metrics, ranking, retrieval
from recsys.baselines import ItemKNN, Popularity, top_k
from recsys.data import Dataset, positives_by_user, seen_by_user
from recsys.ranking import ItemStats, RankerConfig
from recsys.retrieval import TowerConfig, TwoTower


@dataclass
class Recommender:
    """Everything needed to turn a list of liked item ids into recommendations."""

    tower: TwoTower
    knn: ItemKNN
    booster: lgb.Booster | None
    stats: ItemStats
    titles: list[str]
    movie_ids: np.ndarray
    n_candidates: int

    def retrieve(self, histories, exclude):
        tower_scores = retrieval.score(self.tower, histories)
        knn_scores = self.knn.score(histories)
        candidates, _ = top_k(tower_scores, exclude, self.n_candidates)
        features = ranking.build_features(
            candidates, histories, tower_scores, knn_scores, self.stats
        )
        return candidates, features

    def recommend(self, histories, exclude, k: int) -> np.ndarray:
        candidates, features = self.retrieve(histories, exclude)
        return ranking.rerank(self.booster, features, candidates)[:, :k]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(retrieval.to_checkpoint(self.tower), directory / "tower.pt")
        self.booster.save_model(directory / "ranker.txt")
        np.savez_compressed(
            directory / "items.npz",
            genres=self.stats.genres,
            years=self.stats.years,
            popularity=self.stats.popularity,
            similarity=self.knn.similarity,
            movie_ids=self.movie_ids,
            titles=np.array(self.titles),
            n_candidates=self.n_candidates,
        )

    @classmethod
    def load(cls, directory: Path) -> Recommender:
        checkpoint = torch.load(directory / "tower.pt", weights_only=True)
        with np.load(directory / "items.npz") as items:
            knn = ItemKNN.__new__(ItemKNN)
            knn.similarity = items["similarity"]
            return cls(
                tower=retrieval.from_checkpoint(checkpoint),
                knn=knn,
                booster=lgb.Booster(model_file=str(directory / "ranker.txt")),
                stats=ItemStats(items["genres"], items["years"], items["popularity"]),
                titles=items["titles"].tolist(),
                movie_ids=items["movie_ids"],
                n_candidates=int(items["n_candidates"]),
            )


def train(
    data: Dataset,
    tower_config: TowerConfig,
    ranker_config: RankerConfig,
    *,
    n_candidates: int = 200,
    log=print,
) -> tuple[Recommender, dict]:
    """Fit both stages and evaluate once on the test split.

    Retrieval learns from the train split. The ranker learns to order retrieval
    candidates against the *validation* positives, so its features come from scores
    of items the retrieval model has never been trained on.
    """
    df = data.interactions
    past = df[df["split"] == "train"]
    history = positives_by_user(past, data.n_users)
    seen = seen_by_user(past, data.n_users)
    val_positives = positives_by_user(df[df["split"] == "val"], data.n_users)

    stats = ItemStats(
        genres=data.genre_matrix,
        years=data.items["year"].to_numpy(),
        popularity=Popularity(history, data.n_items).counts,
    )
    started = time.perf_counter()
    tower = retrieval.fit(
        history, retrieval.item_features(stats.genres, stats.years), tower_config, log=log
    )
    log(f"retrieval trained in {time.perf_counter() - started:.0f}s")

    model = Recommender(
        tower=tower,
        knn=ItemKNN(history, data.n_items),
        booster=None,
        stats=stats,
        titles=data.items["title"].tolist(),
        movie_ids=data.items["movie_id"].to_numpy(),
        n_candidates=n_candidates,
    )
    candidates, features = model.retrieve(history, seen)
    model.booster = ranking.fit(features, candidates, val_positives, ranker_config)
    log(f"ranker trained, {model.booster.best_iteration} trees")

    report = evaluate(model, data)
    report["config"] = {
        "tower": asdict(tower_config),
        "ranker": asdict(ranker_config),
        "n_candidates": n_candidates,
    }
    return model, report


def evaluate(model: Recommender, data: Dataset, k: int = 10) -> dict:
    """Score all systems on the test split with train + val as known history."""
    df = data.interactions
    past = df[df["split"] != "test"]
    history = positives_by_user(past, data.n_users)
    seen = seen_by_user(past, data.n_users)
    relevant = positives_by_user(df[df["split"] == "test"], data.n_users)

    candidates, features = model.retrieve(history, seen)
    popularity = np.tile(model.stats.popularity, (data.n_users, 1))
    ranked = {
        "popularity": top_k(popularity, seen, model.n_candidates)[0],
        "item_knn": top_k(model.knn.score(history), seen, model.n_candidates)[0],
        "two_tower": candidates,
        "two_tower+ranker": ranking.rerank(model.booster, features, candidates),
    }

    ndcg = {name: metrics.ndcg_at_k(items, relevant, k) for name, items in ranked.items()}
    systems = {}
    for name, items in ranked.items():
        systems[name] = {
            f"ndcg@{k}": float(ndcg[name].mean()),
            f"ndcg@{k}_ci95": metrics.bootstrap_ci(ndcg[name]),
            f"recall@{k}": float(metrics.recall_at_k(items, relevant, k).mean()),
            f"recall@{model.n_candidates}": float(
                metrics.recall_at_k(items, relevant, model.n_candidates).mean()
            ),
            f"coverage@{k}": metrics.coverage_at_k(items, data.n_items, k),
        }
    uplift = ndcg["two_tower+ranker"] - ndcg["two_tower"]
    gain = model.booster.feature_importance("gain")
    return {
        "n_users": data.n_users,
        "n_items": data.n_items,
        "systems": systems,
        "ranker_uplift": {
            f"ndcg@{k}": float(uplift.mean()),
            "ci95": metrics.bootstrap_ci(uplift),
        },
        "feature_gain": {
            name: float(value / gain.sum())
            for name, value in sorted(
                zip(ranking.FEATURE_NAMES, gain, strict=True), key=lambda pair: -pair[1]
            )
        },
    }


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
