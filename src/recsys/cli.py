"""Command line entry point: download, train, recommend."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from recsys import data
from recsys.pipeline import Recommender, train, write_report
from recsys.ranking import RankerConfig
from recsys.retrieval import TowerConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="recsys", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download", help="fetch MovieLens 1M")

    fit = commands.add_parser("train", help="train both stages and evaluate on test")
    fit.add_argument("--epochs", type=int, default=TowerConfig.epochs)
    fit.add_argument("--dim", type=int, default=TowerConfig.dim)
    fit.add_argument("--candidates", type=int, default=200)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--report", type=Path, default=Path("reports/metrics.json"))

    show = commands.add_parser("recommend", help="recommend from liked MovieLens ids")
    show.add_argument("movie_ids", type=int, nargs="+")
    show.add_argument("-k", type=int, default=10)

    args = parser.parse_args(argv)
    if args.command == "download":
        data.download(args.data)
    elif args.command == "train":
        model, report = train(
            data.load(args.data, seed=args.seed),
            TowerConfig(epochs=args.epochs, dim=args.dim, seed=args.seed),
            RankerConfig(seed=args.seed),
            n_candidates=args.candidates,
        )
        model.save(args.artifacts)
        write_report(report, args.report)
        for name, values in report["systems"].items():
            print(f"{name:18s}", *(f"{k}={v:.4f}" for k, v in values.items() if "ci" not in k))
    else:
        model = Recommender.load(args.artifacts)
        lookup = {int(movie): index for index, movie in enumerate(model.movie_ids)}
        unknown = [movie for movie in args.movie_ids if movie not in lookup]
        if unknown:
            parser.error(f"unknown movie ids: {unknown}")
        history = np.array([lookup[movie] for movie in args.movie_ids])
        for item in model.recommend([history], [history], args.k)[0]:
            print(f"{model.movie_ids[item]:>6}  {model.titles[item]}")


if __name__ == "__main__":
    main()
