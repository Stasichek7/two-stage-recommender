import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from conftest import make_movies, make_ratings

from recsys.data import build, download, positives_by_user, seen_by_user

SPLIT = dict(min_rating=4, n_val=2, n_test=2, min_history=3, seed=0)


def test_each_user_gets_exact_number_of_held_out_positives(dataset):
    df = dataset.interactions
    counts = df[df["positive"]].groupby(["user", "split"]).size().unstack()
    assert (counts["test"] == 2).all()
    assert (counts["val"] == 2).all()
    assert (counts["train"] >= 3).all()


def test_split_is_chronological_including_negatives(dataset):
    for _, group in dataset.interactions.groupby("user"):
        last = group.groupby("split")["ts"].max()
        first = group.groupby("split")["ts"].min()
        assert last["train"] <= first["val"]
        assert last["val"] <= first["test"]


def test_users_without_enough_positives_are_dropped():
    ratings = make_ratings(n_users=4)
    ratings.loc[ratings["user_id"] == 1, "rating"] = 1
    data = build(ratings, make_movies(), **SPLIT)
    assert data.n_users == 3


def test_no_eligible_users_raises():
    ratings = make_ratings(n_users=2).assign(rating=1)
    with pytest.raises(ValueError, match="enough positive"):
        build(ratings, make_movies(), **SPLIT)


def test_unknown_movie_raises():
    movies = make_movies().iloc[1:]
    with pytest.raises(ValueError, match="missing from the catalogue"):
        build(make_ratings(), movies, **SPLIT)


def test_equal_timestamps_do_not_favour_low_movie_ids():
    ratings = make_ratings(n_users=200, per_user=40).sort_values(["user_id", "movie_id"])
    ratings["ts"] = 1_000
    ratings["rating"] = 5
    data = build(ratings, make_movies(), **SPLIT)
    held_out = data.interactions.query("split == 'test'")["item"]
    assert abs(held_out.mean() - 19.5) < 2


def test_grouping_keeps_order_and_empty_users():
    df = pd.DataFrame({"user": [2, 0, 2], "item": [7, 1, 3], "positive": [True, True, False]})
    assert [list(x) for x in seen_by_user(df, 4)] == [[1], [], [7, 3], []]
    assert [list(x) for x in positives_by_user(df, 4)] == [[1], [], [7], []]


def test_item_features(dataset):
    assert dataset.genre_matrix.shape == (40, 18)
    assert dataset.genre_matrix[0].sum() == 1
    assert dataset.genre_matrix[-1].sum() == 2
    assert np.array_equal(dataset.items["year"], np.arange(1960, 2000))


def test_download_extracts_archive_once(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("ml-1m/ratings.dat", "1::101::5::1\n")
        archive.writestr("ml-1m/movies.dat", "101::A (1990)::Drama\n")
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(buffer.getvalue())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    download(tmp_path)
    download(tmp_path)
    assert (tmp_path / "ratings.dat").read_text() == "1::101::5::1\n"
    assert len(calls) == 1
