"""The hourly live pipeline (used by the Lambdas and by `cli forecast-local`)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pandas as pd

from . import config, storage
from .engine.features import build_row, daily_city_weather, prepare_fires
from .engine.forecast import Forecaster, rows_frame
from .engine.forensics import smoke_trails, trace
from .engine.trajectory import WindField
from .ingest import firms, openaq, weather
from .publish import publish_site_json

LIVE = "live/raw"


def run_ingest() -> dict:
    """Fetch the latest fires, weather forecast and PM2.5 readings into storage."""
    cities = config.load_cities()
    stations = config.load_stations()
    fires = firms.fetch_recent(days=5)
    # 4 UTC days, not 3: from 00:00 to 05:30 IST it is still "yesterday" in UTC, and the
    # +48 h target day would otherwise have no weather.
    wind = weather.fetch_wind_grid(past_days=4, forecast_days=4)
    cw = weather.fetch_city_weather(cities, past_days=4, forecast_days=4)
    pm = openaq.recent_hours(stations, hours=72)
    storage.put_table(f"{LIVE}/fires", fires)
    storage.put_table(f"{LIVE}/wind", wind)
    storage.put_table(f"{LIVE}/cityweather", cw)
    storage.put_table(f"{LIVE}/pm25_hourly", pm)
    stats = {"fires": len(fires), "wind_rows": len(wind), "weather_rows": len(cw), "pm25_rows": len(pm)}
    print("ingest:", stats)
    return stats


def _last24_mean(pm_hourly: pd.DataFrame, city: str, now: pd.Timestamp) -> float | None:
    df = pm_hourly[(pm_hourly["city"] == city) & (pm_hourly["time"] > now - pd.Timedelta(hours=24))]
    if df.empty:
        return None
    per_station = df.groupby("location_id")["value"].agg(["mean", "count"])
    per_station = per_station[per_station["count"] >= 8]
    return float(per_station["mean"].median()) if len(per_station) else None


def run_forecast() -> dict:
    """Build features from the latest raw data, forecast +24 h / +48 h, explain, publish."""
    now = pd.Timestamp(datetime.now(timezone.utc))
    today = now.tz_convert(config.LOCAL_TZ).date()
    cities = config.load_cities()
    raw_fires = storage.get_table(f"{LIVE}/fires", parse_dates=["acq_time_utc"])
    wind_df = storage.get_table(f"{LIVE}/wind", parse_dates=["time"])
    cw = storage.get_table(f"{LIVE}/cityweather", parse_dates=["time"])
    pm_hourly = storage.get_table(f"{LIVE}/pm25_hourly", parse_dates=["time"])
    if wind_df is None or cw is None:
        raise RuntimeError("No live raw data yet; run the ingest step first")

    wind = WindField(wind_df)
    fires = prepare_fires(raw_fires)
    wx = daily_city_weather(cw)
    pm_daily = openaq.city_daily(pm_hourly) if pm_hourly is not None and not pm_hourly.empty \
        else pd.DataFrame(columns=["city", "date", "pm25"])
    model = Forecaster.load("model")

    rows, current = [], {}
    for key, c in cities.items():
        lag1 = _last24_mean(pm_hourly, key, now) if pm_hourly is not None else None
        current[key] = None if lag1 is None else round(lag1, 1)
        for h in config.HORIZONS:
            rows.append(build_row(key, c, today + timedelta(days=h), h, wind, fires, wx, pm_daily,
                                  cutoff=now, live_lag1=lag1))
    frame = rows_frame(rows)
    forecasts = model.predict(frame) if not frame.empty else []

    # Forensics: the air arriving now (rounded to the hour) and smoke trails from today's fires.
    arrival = now.floor("h")
    traces = {key: trace(wind, fires, c["lat"], c["lon"], arrival, cutoff=now) for key, c in cities.items()}
    recent = fires[fires["hour"] > (now - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(hours=1) - 24] \
        if len(fires) else fires
    trails = smoke_trails(wind, recent, now.floor("h") - pd.Timedelta(hours=6))

    doc = {
        "issued_at": now.isoformat(timespec="minutes"),
        "issue_date": today.isoformat(),
        "current_pm25_24h": current,
        "forecasts": {key: [f for f in forecasts if f["city"] == key] for key in cities},
        "traces": traces,
        "fires_24h": [[round(float(a), 3), round(float(b), 3), round(float(c), 1)]
                      for a, b, c in zip(recent["lat"], recent["lon"], recent["frp"])],
        "trails": trails,
        "model": {"trained_at": model.meta.get("trained_at"), "metrics": model.meta.get("metrics")},
    }
    publish_site_json("forecast/latest.json", doc)
    _save_dynamo(doc, today)
    print(f"forecast: {len(forecasts)} forecasts for {len(cities)} cities")
    return {"forecasts": len(forecasts)}


def _save_dynamo(doc: dict, today: date) -> None:
    """One item per city per issue date, so we keep a live track record."""
    if not config.TABLE_NAME:
        return
    import json

    import boto3

    table = boto3.resource("dynamodb").Table(config.TABLE_NAME)
    with table.batch_writer(overwrite_by_pkeys=["city", "sk"]) as batch:
        for city, fcs in doc["forecasts"].items():
            item = {
                "city": city,
                "sk": f"FORECAST#{today.isoformat()}",
                "issued_at": doc["issued_at"],
                "current_pm25_24h": doc["current_pm25_24h"].get(city),
                "forecasts": fcs,
                "trace": {k: v for k, v in doc["traces"][city].items() if k != "path"},
            }
            batch.put_item(Item=json.loads(json.dumps(item, default=str), parse_float=Decimal))
            latest = dict(item, sk="LATEST")
            batch.put_item(Item=json.loads(json.dumps(latest, default=str), parse_float=Decimal))
