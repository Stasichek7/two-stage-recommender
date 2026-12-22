import numpy as np
import pytest
from fastapi.testclient import TestClient

from recsys.api import create_app
from recsys.pipeline import Recommender, train
from recsys.ranking import RankerConfig
from recsys.retrieval import TowerConfig


@pytest.fixture(scope="module")
def trained(dataset):
    return train(
        dataset,
        TowerConfig(dim=16, history_len=10, epochs=15, batch_size=128, lr=1e-2),
        RankerConfig(min_data_in_leaf=5, n_rounds=20),
        n_candidates=12,
        log=lambda message: None,
    )


@pytest.fixture(scope="module")
def client(trained):
    with TestClient(create_app(trained[0])) as test_client:
        yield test_client


def test_learned_models_beat_popularity(trained):
    systems = trained[1]["systems"]
    assert systems["two_tower"]["ndcg@10"] > systems["popularity"]["ndcg@10"]
    assert systems["two_tower+ranker"]["ndcg@10"] > systems["popularity"]["ndcg@10"]


def test_reranking_only_reorders_candidates(trained):
    history = [np.array([0, 2, 4])]
    candidates, _ = trained[0].retrieve(history, history)
    ranked = trained[0].recommend(history, history, 12)
    assert sorted(ranked[0]) == sorted(candidates[0])


def test_save_and_load_give_identical_recommendations(trained, tmp_path):
    model = trained[0]
    model.save(tmp_path)
    history = [np.array([1, 3, 5]), np.array([25, 30])]
    expected = model.recommend(history, history, 5)
    assert np.array_equal(Recommender.load(tmp_path).recommend(history, history, 5), expected)


def test_api_returns_unseen_movies(client):
    body = {"liked": [101, 103, 105], "exclude": [107], "k": 5}
    response = client.post("/recommend", json=body)
    assert response.status_code == 200
    ids = [item["movie_id"] for item in response.json()["items"]]
    assert len(set(ids)) == 5
    assert not set(ids) & {101, 103, 105, 107}


def test_api_reports_unknown_ids(client):
    response = client.post("/recommend", json={"liked": [101, 999]})
    assert response.json()["ignored"] == [999]
    assert client.post("/recommend", json={"liked": [999]}).status_code == 422


@pytest.mark.parametrize(
    "body", [{"liked": []}, {"liked": [101], "k": 0}, {"liked": [101], "k": 51}]
)
def test_api_validates_input(client, body):
    assert client.post("/recommend", json=body).status_code == 422


def test_api_rejects_excluding_almost_everything(client):
    body = {"liked": [101], "exclude": list(range(102, 140))}
    assert client.post("/recommend", json=body).status_code == 422
