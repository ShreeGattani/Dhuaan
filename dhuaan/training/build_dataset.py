"""Build the feature table: one row per (city, target day, horizon) for every season."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from .. import config, storage
from ..engine.features import build_row, daily_city_weather, prepare_fires
from ..engine.trajectory import WindField
from .history import raw_key

DATASET_KEY = "datasets/features"


def load_season(season: int) -> dict:
    parts = {
        "fires": storage.get_table(raw_key("fires", season), parse_dates=["acq_time_utc"]),
        "wind": storage.get_table(raw_key("wind", season), parse_dates=["time"]),
        "cityweather": storage.get_table(raw_key("cityweather", season), parse_dates=["time"]),
        "pm25": storage.get_table(raw_key("pm25", season)),
    }
    missing = [k for k, v in parts.items() if v is None]
    if missing:
        raise FileNotFoundError(f"Season {season} is missing {missing}. Run: python -m dhuaan.cli fetch-history")
    parts["pm25"]["date"] = pd.to_datetime(parts["pm25"]["date"])
    return parts


def season_rows(season: int) -> pd.DataFrame:
    parts = load_season(season)
    wind = WindField(parts["wind"])
    fires = prepare_fires(parts["fires"])
    wx = daily_city_weather(parts["cityweather"])
    pm = parts["pm25"]
    cities = config.load_cities()
    start, end = config.season_dates(season)
    rows = []
    day = start + timedelta(days=3)  # need 72 h of wind before the first target day
    while day <= end:
        for key, c in cities.items():
            for h in config.HORIZONS:
                r = build_row(key, c, day, h, wind, fires, wx, pm)
                if r is not None:
                    r["season"] = season
                    rows.append(r)
        day += timedelta(days=1)
    df = pd.DataFrame(rows)
    print(f"  season {season}: {len(df)} rows ({df['pm25'].notna().sum() if len(df) else 0} with a label)")
    return df


def build_all(seasons=None) -> pd.DataFrame:
    frames = [season_rows(s) for s in seasons or config.HISTORY_SEASONS]
    df = pd.concat(frames, ignore_index=True)
    storage.put_table(DATASET_KEY, df)
    print(f"Saved {len(df)} rows to {DATASET_KEY}")
    return df
