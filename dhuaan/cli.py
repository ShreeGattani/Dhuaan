"""Command line for every step of the pipeline.

    python -m dhuaan.cli discover-stations      # find OpenAQ PM2.5 stations per city
    python -m dhuaan.cli fetch-history          # download fires, wind, weather, PM2.5 for all seasons
    python -m dhuaan.cli build-dataset          # trajectories + features
    python -m dhuaan.cli train                  # XGBoost + baselines + SHAP + validation
    python -m dhuaan.cli export                 # Time Machine replay files for the website
    python -m dhuaan.cli forecast-local         # run the live pipeline once on your laptop
    python -m dhuaan.cli ask "Is tomorrow safe for a morning run in Delhi?"
"""

from __future__ import annotations

import argparse
import json

from . import config


def main(argv=None):
    p = argparse.ArgumentParser(prog="dhuaan")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover-stations")
    fh = sub.add_parser("fetch-history")
    fh.add_argument("--seasons", type=lambda s: [int(x) for x in s.split(",")], default=None)
    fh.add_argument("--force", action="store_true")
    bd = sub.add_parser("build-dataset")
    bd.add_argument("--seasons", type=lambda s: [int(x) for x in s.split(",")], default=None)
    sub.add_parser("train")
    ex = sub.add_parser("export")
    ex.add_argument("--season", type=int, default=None)
    sub.add_parser("forecast-local")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--city", default=None)
    args = p.parse_args(argv)

    if args.cmd == "discover-stations":
        from .ingest.openaq import discover_stations

        stations = discover_stations(config.load_cities())
        path = config.CONFIG_DIR / "stations.json"
        path.write_text(json.dumps(stations, indent=2), encoding="utf-8")
        print(f"Wrote {path}")
    elif args.cmd == "fetch-history":
        from .training.history import fetch_all

        fetch_all(args.seasons, force=args.force)
    elif args.cmd == "build-dataset":
        from .training.build_dataset import build_all

        build_all(args.seasons)
    elif args.cmd == "train":
        from .training.train import train

        train()
    elif args.cmd == "export":
        from .training.export import export_replay

        export_replay(args.season)
    elif args.cmd == "forecast-local":
        from .live import run_forecast, run_ingest

        run_ingest()
        run_forecast()
    elif args.cmd == "ask":
        from .agent.dhuaan_agent import ask as ask_agent

        print(ask_agent(args.question, city=args.city))


if __name__ == "__main__":
    main()
