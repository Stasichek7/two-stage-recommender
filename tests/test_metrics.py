import numpy as np
import pytest

from recsys.metrics import bootstrap_ci, coverage_at_k, ndcg_at_k, recall_at_k

RANKED = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
RELEVANT = [np.array([2, 9]), np.array([5, 6])]


def test_recall():
    assert recall_at_k(RANKED, RELEVANT, 1) == pytest.approx([0.0, 0.5])
    assert recall_at_k(RANKED, RELEVANT, 4) == pytest.approx([0.5, 1.0])


def test_ndcg_by_hand():
    ideal = 1 + 1 / np.log2(3)
    assert ndcg_at_k(RANKED, RELEVANT, 4) == pytest.approx([(1 / np.log2(3)) / ideal, 1.0])


def test_ndcg_ideal_is_capped_at_k():
    assert ndcg_at_k(np.array([[1]]), [np.array([1, 2, 3])], 1) == pytest.approx([1.0])


def test_coverage():
    assert coverage_at_k(np.array([[0, 1], [1, 2]]), n_items=10, k=2) == pytest.approx(0.3)


def test_bootstrap_brackets_the_mean():
    values = np.random.default_rng(1).random(500)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high
    assert high - low < 0.1
