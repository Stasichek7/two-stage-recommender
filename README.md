# Two-stage recommender

[![tests](https://github.com/Stasichek7/two-stage-recommender/actions/workflows/tests.yml/badge.svg)](https://github.com/Stasichek7/two-stage-recommender/actions/workflows/tests.yml)

Tell it five films you like and it finds the next five. What goes together with what, it worked out from a million ratings:

| You liked | It suggests |
|---|---|
| Star Wars IV, V and VI, The Matrix, Terminator 2 | The Terminator, Aliens, Total Recall, Jurassic Park, Braveheart |
| Aladdin, The Lion King, Beauty and the Beast, The Little Mermaid, Toy Story | A Bug's Life, Toy Story 2, Mulan, The Jungle Book, Lady and the Tramp |

Real output of `recsys recommend`, not picked from many tries.

## Why two stages?

A careful model that weighs every film for every visitor is too slow once the catalogue grows. A fast model alone is too crude. Large services solve this with a relay, and this project builds a small one end to end:

1. **Retrieval** skims all 3,696 films and keeps 200 that could fit.
2. **Ranking** looks closely at those 200 and puts them in order.

The whole request takes about 7 ms on 4 CPU cores.

## How it works

```mermaid
flowchart LR
    H[Liked movies, oldest first] --> U[User tower<br/>attention pooling]
    I[Item id + genres + year] --> T[Item tower]
    U --> S[Cosine score, top 200]
    T --> S
    S --> R[LambdaMART<br/>11 features]
    R --> A[FastAPI /recommend]
```

- **Retrieval** (`retrieval.py`): a PyTorch two-tower model. There is no user-id embedding. A user is represented by the movies they liked, so somebody new gets recommendations without retraining.
- **Ranking** (`ranking.py`): LightGBM LambdaMART over the tower score, item-kNN score, popularity, genre affinity and release year.
- **Serving** (`api.py`): FastAPI with validated input. Median latency is about 7 ms per request on 4 CPU cores (p95 12 ms), measured in-process.

## Does it beat the obvious?

Recommenders are easy to build and hard to justify, so each step has to beat a simpler one: showing everybody the same hits, and "people who liked this also liked".

5,656 users, 3,696 movies, one run with seed 42. Each user's last 5 liked movies are the test set, and rated movies are never recommended again.

| System | NDCG@10 (95% CI) | Recall@10 | Recall@200 | Coverage@10 |
|---|---|---|---|---|
| Popularity | 0.041 (0.038–0.044) | 0.049 | 0.384 | 5% |
| Item kNN | 0.073 (0.069–0.076) | 0.087 | 0.568 | 27% |
| Two-tower | 0.162 (0.157–0.167) | 0.187 | **0.713** | **58%** |
| Two-tower + ranker | **0.170** (0.165–0.176) | **0.196** | **0.713** | 51% |

The two-tower model is four times as good as the list of hits and more than twice as good as item kNN. It also shows 58% of the catalogue to somebody, while the list of hits never leaves the same 5%.

The ranker adds 0.008 NDCG@10 over retrieval alone (paired bootstrap CI 0.006–0.011), about 5%. It costs some coverage. Recall@200 cannot change, because the ranker only reorders candidates.

Full numbers, configuration and feature importances are in [`reports/metrics.json`](reports/metrics.json).

## Traps on the way

Most of the work went into not fooling myself. Four decisions changed the numbers or could have:

- **Chronological split per user.** The last 5 liked movies are test, the 5 before them validation. Low ratings follow the same cut in time.
- **The ranker trains on validation positives.** Retrieval has already seen the train split, so its scores there are too optimistic to be useful as ranking features.
- **Ties are broken at random.** MovieLens users rate whole pages within one second. Keeping file order would leak the movie id into the split.
- **Full softmax instead of sampled negatives.** With 3.7k movies it is affordable, and it needs no popularity correction. A catalogue of millions would need sampling and an approximate nearest-neighbour index.

## Run it

```bash
pip install -e ".[dev]"
recsys download          # MovieLens 1M from GroupLens
recsys train             # about 5 minutes on 4 CPU cores
recsys recommend 260 1196 1210 2571 589 -k 5
uvicorn recsys.api:app
```

```bash
curl -X POST localhost:8000/recommend -H "Content-Type: application/json" \
     -d '{"liked": [260, 1196, 1210], "k": 5}'
```

With Docker, mount the trained artifacts:

```bash
docker build -t recsys .
docker run -p 8000:8000 -v "$PWD/artifacts:/artifacts:ro" recsys
```

Tests use a small synthetic dataset and need no download: `pytest`.

## Limitations

- The split is chronological per user, not globally, so the model can learn from ratings other users made later.
- Most MovieLens users rated everything in one sitting, in an order shaped by the site. Part of the two-tower gain comes from picking up that order, so expect less on real viewing logs.
- Offline metrics only show agreement with past behaviour. They say nothing about how people would react to the recommendations.
- The API has no authentication or rate limiting.

## Data

[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) by GroupLens. The data is not redistributed here; see its README for the usage terms.
