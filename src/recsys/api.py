"""HTTP inference service.

Run with ``uvicorn recsys.api:app``; RECSYS_ARTIFACTS selects the model directory.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from recsys.pipeline import Recommender

MAX_K = 50


class RecommendRequest(BaseModel):
    liked: list[int] = Field(
        min_length=1, max_length=1000, description="MovieLens ids the user liked, oldest first"
    )
    exclude: list[int] = Field(
        default_factory=list, max_length=5000, description="Other ids that must not be returned"
    )
    k: int = Field(default=10, ge=1, le=MAX_K)


class Movie(BaseModel):
    movie_id: int
    title: str


class RecommendResponse(BaseModel):
    items: list[Movie]
    ignored: list[int] = Field(description="Requested ids that are not in the catalogue")


def create_app(model: Recommender | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = model or Recommender.load(
            Path(os.getenv("RECSYS_ARTIFACTS", "artifacts"))
        )
        app.state.lookup = {int(m): i for i, m in enumerate(app.state.model.movie_ids)}
        yield

    app = FastAPI(title="Two-stage recommender", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "n_items": len(request.app.state.lookup)}

    @app.post("/recommend")
    def recommend(body: RecommendRequest, request: Request) -> RecommendResponse:
        served, lookup = request.app.state.model, request.app.state.lookup
        liked = [lookup[m] for m in body.liked if m in lookup]
        if not liked:
            raise HTTPException(422, "None of the liked ids is in the catalogue")
        blocked = {*liked, *(lookup[m] for m in body.exclude if m in lookup)}
        if len(lookup) - len(blocked) < served.n_candidates:
            raise HTTPException(422, "Too many excluded ids to fill the candidate list")
        history, exclude = np.array(liked), np.array(sorted(blocked))
        ranked = served.recommend([history], [exclude], body.k)[0]
        return RecommendResponse(
            items=[Movie(movie_id=served.movie_ids[i], title=served.titles[i]) for i in ranked],
            ignored=[m for m in (*body.liked, *body.exclude) if m not in lookup],
        )

    return app


app = create_app()
