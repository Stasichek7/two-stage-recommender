"""MovieLens 1M loading and the chronological per-user split."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
FILES = ("ratings.dat", "movies.dat")
GENRES = (
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama",
    "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
    "War", "Western",
)  # fmt: skip


@dataclass(frozen=True)
class Dataset:
    """Interactions with contiguous ids plus the item catalogue.

    ``interactions`` has columns user, item, rating, ts, positive, split and is
    ordered chronologically within each user. ``items`` is indexed by item id.
    """

    interactions: pd.DataFrame
    items: pd.DataFrame
    n_users: int

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def genre_matrix(self) -> np.ndarray:
        return self.items[list(GENRES)].to_numpy(dtype=np.float32)


def download(directory: Path) -> None:
    """Fetch MovieLens 1M from GroupLens unless the files are already there."""
    if all((directory / name).exists() for name in FILES):
        return
    directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ML1M_URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in FILES:
        (directory / name).write_bytes(archive.read(f"ml-1m/{name}"))


def _read_dat(path: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep="::", engine="python", names=columns, encoding="latin-1")


def load(
    directory: Path,
    *,
    min_rating: int = 4,
    n_val: int = 5,
    n_test: int = 5,
    min_history: int = 5,
    seed: int = 42,
) -> Dataset:
    ratings = _read_dat(directory / "ratings.dat", ["user_id", "movie_id", "rating", "ts"])
    movies = _read_dat(directory / "movies.dat", ["movie_id", "title", "genres"])
    return build(
        ratings,
        movies,
        min_rating=min_rating,
        n_val=n_val,
        n_test=n_test,
        min_history=min_history,
        seed=seed,
    )


def build(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    *,
    min_rating: int,
    n_val: int,
    n_test: int,
    min_history: int,
    seed: int,
) -> Dataset:
    """Re-index ids, binarise ratings and assign every interaction to a split."""
    # Users rate whole pages of movies within one second. Shuffling before a stable
    # sort breaks those ties at random; file order would leak the movie id.
    df = ratings.sample(frac=1.0, random_state=seed)
    df = df.sort_values(["user_id", "ts"], kind="stable")
    df["positive"] = df["rating"] >= min_rating

    n_positive = df.groupby("user_id")["positive"].transform("sum")
    df = df[n_positive >= n_val + n_test + min_history].reset_index(drop=True)
    if df.empty:
        raise ValueError("No user has enough positive ratings for the requested split")

    df["split"] = _assign_split(df, n_val, n_test)

    movies = movies[movies["movie_id"].isin(df["movie_id"])].sort_values("movie_id")
    item_index = pd.Series(np.arange(len(movies)), index=movies["movie_id"])
    df["item"] = df["movie_id"].map(item_index)
    if df["item"].isna().any():
        raise ValueError("Ratings reference movies that are missing from the catalogue")
    df["item"] = df["item"].astype(np.int64)
    df["user"] = df["user_id"].factorize(sort=True)[0]

    items = movies.reset_index(drop=True)
    genre_sets = items["genres"].str.split("|").apply(set)
    for genre in GENRES:
        items[genre] = genre_sets.apply(lambda names, g=genre: g in names).astype(np.float32)
    items["year"] = items["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    items["year"] = items["year"].fillna(items["year"].median())

    columns = ["user", "item", "rating", "ts", "positive", "split"]
    return Dataset(df[columns], items, n_users=int(df["user"].max()) + 1)


def _assign_split(df: pd.DataFrame, n_val: int, n_test: int) -> np.ndarray:
    """Cut each user's timeline just before their last n_test / n_val positives.

    Negative ratings follow the same cut, so nothing a user did after the cut can
    reach the training features.
    """
    positives_after = df[::-1].groupby("user_id")["positive"].cumsum()[::-1]
    # Number of positives strictly after this row, plus the row itself if positive.
    split = np.full(len(df), "train", dtype=object)
    split[(positives_after <= n_val + n_test).to_numpy()] = "val"
    split[(positives_after <= n_test).to_numpy()] = "test"
    return split


def positives_by_user(df: pd.DataFrame, n_users: int) -> list[np.ndarray]:
    """Positive item ids per user, oldest first."""
    return _group_items(df[df["positive"]], n_users)


def seen_by_user(df: pd.DataFrame, n_users: int) -> list[np.ndarray]:
    """All rated item ids per user, whatever the rating."""
    return _group_items(df, n_users)


def _group_items(df: pd.DataFrame, n_users: int) -> list[np.ndarray]:
    counts = np.bincount(df["user"], minlength=n_users)
    ordered = df.sort_values("user", kind="stable")["item"].to_numpy()
    return np.split(ordered, np.cumsum(counts)[:-1])
