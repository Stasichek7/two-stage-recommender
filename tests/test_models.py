import numpy as np
import torch

from recsys import retrieval
from recsys.baselines import ItemKNN, Popularity, top_k
from recsys.ranking import FEATURE_NAMES, ItemStats, build_features
from recsys.retrieval import TowerConfig, TwoTower, pad_histories, training_pairs

HISTORIES = [np.array([0, 1]), np.array([0, 1, 2]), np.array([3])]


def small_tower(history_len=4):
    torch.manual_seed(0)
    return TwoTower(6, torch.eye(6), TowerConfig(dim=8, history_len=history_len)).eval()


def test_popularity_counts():
    assert Popularity(HISTORIES, 5).counts.tolist() == [2, 2, 1, 1, 0]


def test_knn_prefers_co_liked_items_and_never_recommends_itself():
    knn = ItemKNN(HISTORIES, 5, shrinkage=0)
    assert np.diag(knn.similarity).tolist() == [0] * 5
    scores = knn.score([np.array([0])])[0]
    assert scores.argmax() == 1
    assert scores[3] == 0


def test_top_k_is_sorted_and_respects_exclusions():
    items, scores = top_k(np.array([[0.1, 0.9, 0.5, 0.7]]), [np.array([1])], 2)
    assert items.tolist() == [[3, 2]]
    assert scores.tolist() == [[0.7, 0.5]]


def test_padding_keeps_the_most_recent_items_on_the_right():
    padded = pad_histories([np.array([1, 2, 3]), np.array([], dtype=int)], 2, pad=9)
    assert padded.tolist() == [[2, 3], [9, 9]]


def test_training_pairs_only_look_backwards():
    prefix, target = training_pairs([np.array([4, 5, 6])], 2, pad=9)
    assert prefix.tolist() == [[9, 4], [4, 5]]
    assert target.tolist() == [5, 6]


def test_padding_does_not_change_the_user_vector():
    model = small_tower()
    with torch.no_grad():
        model.item_embedding.weight[model.pad] = 100.0
        history = pad_histories([np.array([1, 2])], 4, model.pad)
        before = model.encode_users(history)
        model.item_embedding.weight[model.pad] = -100.0
        assert torch.allclose(before, model.encode_users(history))


def test_vectors_are_unit_length():
    model = small_tower()
    users = model.encode_users(pad_histories(HISTORIES, 4, model.pad))
    assert torch.allclose(users.norm(dim=-1), torch.ones(3))
    assert torch.allclose(model.encode_items().norm(dim=-1), torch.ones(6))


def test_checkpoint_round_trip():
    model = small_tower()
    restored = retrieval.from_checkpoint(retrieval.to_checkpoint(model))
    assert np.allclose(retrieval.score(model, HISTORIES), retrieval.score(restored, HISTORIES))


def test_features_for_a_known_case():
    stats = ItemStats(
        genres=np.eye(3, dtype=np.float32),
        years=np.array([1990.0, 2000.0, 1980.0]),
        popularity=np.array([0.0, 1.0, 3.0]),
    )
    tower = np.array([[0.0, 0.4, 0.9]])
    knn = np.array([[0.0, 5.0, 1.0]])
    rows = build_features(np.array([[2, 1]]), [np.array([0])], tower, knn, stats)
    first = dict(zip(FEATURE_NAMES, rows[0], strict=True))
    assert first["tower_rank"] == 0 and first["knn_rank"] == 1
    assert first["tower_gap_to_best"] == 0
    assert first["genre_affinity"] == 0
    assert first["year_distance"] == 10
    assert np.isclose(first["log_popularity"], np.log(4))
