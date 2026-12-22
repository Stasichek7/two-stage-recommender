import numpy as np
import pandas as pd
import pytest

from recsys.data import GENRES, build


def make_ratings(n_users=60, n_items=40, per_user=30, seed=0):
    """Two taste groups: even users like the first half of the catalogue."""
    rng = np.random.default_rng(seed)
    rows = []
    for user in range(n_users):
        items = rng.permutation(n_items)[:per_user]
        for step, item in enumerate(items):
            liked = (item < n_items // 2) == (user % 2 == 0)
            rating = 5 if liked else 2
            rows.append((user + 1, item + 101, rating, 1_000 + step))
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "ts"])


def make_movies(n_items=40):
    half = n_items // 2
    return pd.DataFrame(
        {
            "movie_id": np.arange(n_items) + 101,
            "title": [f"Movie {i} ({1960 + i})" for i in range(n_items)],
            "genres": [
                GENRES[0] if i < half else f"{GENRES[7]}|{GENRES[13]}" for i in range(n_items)
            ],
        }
    )


@pytest.fixture(scope="session")
def dataset():
    return build(
        make_ratings(), make_movies(), min_rating=4, n_val=2, n_test=2, min_history=3, seed=0
    )
