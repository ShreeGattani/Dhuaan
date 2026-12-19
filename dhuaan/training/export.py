"""Export the Time Machine replay: one JSON file per day of REPLAY_SEASON.

Each day holds the fires detected that day, smoke trails from the biggest fire
clusters, and for every city: measured PM2.5, the backward air path with the fires
it touched, and an out-of-sample hindcast with its SHAP explanation (from the
evaluation models, which never saw this season).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from .. import config
from ..engine.features import build_row, daily_city_weather, prepare_fires
from ..engine.forecast import Forecaster, rows_frame
from ..engine.forensics import smoke_trails, trace
from ..engine.trajectory import WindField
from ..publish import publish_site_json
from .build_dataset import load_season


def export_replay(season: int | None = None) -> None:
    season = season or config.REPLAY_SEASON
    parts = load_season(season)
    wind = WindField(parts["wind"])
    fires = prepare_fires(parts["fires"])
    wx = daily_city_weather(parts["cityweather"])
    pm = parts["pm25"]
    cities = config.load_cities()
    try:
        model = Forecaster.load("eval")
    except FileNotFoundError:
        model = None
        print("  no trained models yet: replay will have no hindcasts")

    start, end = config.season_dates(season)
    day = start + timedelta(days=3)
    dates = []
    series = {k: {"dates": [], "pm25": [], "fires_touched": []} for k in cities}
    region_fires = []
    fire_day = pd.to_datetime(fires["hour"] * 3600, unit="s", utc=True).dt.tz_convert(config.LOCAL_TZ).dt.date \
        if len(fires) else pd.Series(dtype=object)
    while day <= end:
        todays = fires[fire_day == day] if len(fires) else fires
        arrival = pd.Timestamp(day).tz_localize("UTC")  # 05:30 IST
        trail_start = pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(hours=9)  # 14:30 IST, peak burning
        doc = {
            "date": day.isoformat(),
            "fires": [[round(float(a), 3), round(float(b), 3), round(float(c), 1)]
                      for a, b, c in zip(todays["lat"], todays["lon"], todays["frp"])],
            "trails": smoke_trails(wind, todays, trail_start),
            "cities": {},
        }
        rows = []
        for key, c in cities.items():
            tr = trace(wind, fires, c["lat"], c["lon"], arrival)
            val = pm[(pm["city"] == key) & (pm["date"] == pd.Timestamp(day))]["pm25"]
            measured = round(float(val.iloc[0]), 1) if len(val) else None
            doc["cities"][key] = {"pm25": measured, "trace": tr}
            series[key]["dates"].append(day.isoformat())
            series[key]["pm25"].append(measured)
            series[key]["fires_touched"].append(tr["fires_touched"])
            if model is not None:
                rows.append(build_row(key, c, day, 1, wind, fires, wx, pm))
        if model is not None:
            frame = rows_frame(rows)
            if not frame.empty:
                for f in model.predict(frame):
                    doc["cities"][f["city"]]["hindcast"] = f
        region_fires.append(len(todays))
        publish_site_json(f"replay/{day.isoformat()}.json", doc)
        dates.append(day.isoformat())
        print(f"  replay {day}: {len(todays)} fires")
        day += timedelta(days=1)

    publish_site_json("series.json", {"season": season, "region_fires": region_fires, "cities": series})
    publish_site_json("meta.json", {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cities": cities,
        "replay": {"season": season, "dates": dates},
        "bbox": config.BBOX,
        "punjab_haryana_box": config.PUNJAB_HARYANA_BOX,
        "aqi_bands": config.AQI_PM25_BANDS,
    })
    print(f"Exported {len(dates)} replay days")
