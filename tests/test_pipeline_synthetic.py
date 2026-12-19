"""End-to-end run of the offline and live pipelines on synthetic data.

No network is used: raw tables are generated and written to a temporary data
folder, then build-dataset -> train -> export -> live forecast run as usual.
If the real xgboost is missing, a small stand-in (tests/fakes) is used.
"""

import importlib
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dhuaan import config, storage

try:
    import xgboost  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent / "fakes"))


def _wind(start, hours):
    times = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    w, s, e, n = config.BBOX
    lats = np.arange(s, n + 1e-9, 1.5)
    lons = np.arange(w, e + 1e-9, 1.5)
    t, la, lo = np.meshgrid(times, lats, lons, indexing="ij")
    # mostly north-westerly flow with a slow daily wobble
    hour_index = np.arange(len(times))[:, None, None] * np.ones_like(la)
    phase = (hour_index % 240) / 240 * 2 * np.pi
    u = 8 + 4 * np.sin(phase)
    v = -8 + 3 * np.cos(phase)
    return pd.DataFrame({"time": t.ravel(), "lat": la.ravel(), "lon": lo.ravel(),
                         "u": np.ravel(u), "v": np.ravel(v)})


def _fires(start: date, days: int, rng):
    rows = []
    for d in range(days):
        n = int(rng.integers(50, 400))
        when = pd.Timestamp(start + timedelta(days=d), tz="UTC") + pd.Timedelta(hours=8)
        rows.append(pd.DataFrame({
            "latitude": rng.normal(30.8, 0.6, n), "longitude": rng.normal(75.6, 0.8, n),
            "acq_time_utc": when + pd.to_timedelta(rng.integers(0, 240, n), unit="min"),
            "frp": rng.gamma(2.0, 5.0, n), "confidence": "n", "source": "synthetic",
        }))
    return pd.concat(rows, ignore_index=True)


def _cityweather(cities, start, hours, rng):
    times = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    frames = []
    for k in cities:
        frames.append(pd.DataFrame({
            "city": k, "time": times,
            "boundary_layer_height": rng.uniform(150, 1200, hours),
            "wind_speed_10m": rng.uniform(2, 15, hours),
            "relative_humidity_2m": rng.uniform(40, 95, hours),
            "temperature_2m": rng.uniform(8, 25, hours),
            "precipitation": 0.0,
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DATA_BUCKET", "")
    monkeypatch.setattr(config, "ROOT", tmp_path)  # publish writes tmp/frontend/data
    monkeypatch.setattr(config, "HISTORY_SEASONS", [2024, 2025])
    monkeypatch.setattr(config, "TEST_SEASON", 2025)
    monkeypatch.setattr(config, "REPLAY_SEASON", 2025)
    monkeypatch.setattr(config, "season_dates", lambda s: (date(s, 11, 1), date(s, 11, 18)))
    return tmp_path


def test_offline_and_live_pipeline(sandbox, monkeypatch):
    from dhuaan.training import build_dataset, export, history, train

    rng = np.random.default_rng(0)
    cities = config.load_cities()
    for season in (2024, 2025):
        start, end = config.season_dates(season)
        days = (end - start).days + 1
        fires = _fires(start, days, rng)
        storage.put_table(history.raw_key("fires", season), fires)
        storage.put_table(history.raw_key("wind", season), _wind(f"{start} 00:00", 24 * days + 24))
        storage.put_table(history.raw_key("cityweather", season),
                          _cityweather(cities, f"{start - timedelta(days=1)} 18:00", 24 * days + 24, rng))
        per_day = fires.groupby(fires["acq_time_utc"].dt.date).size()
        dates = pd.date_range(start, end, freq="D")
        pm = []
        for k in cities:
            base = 120 + 0.4 * per_day.reindex([d.date() for d in dates]).fillna(0).to_numpy()
            pm.append(pd.DataFrame({"city": k, "date": dates, "pm25": base + rng.normal(0, 15, len(dates)),
                                    "n_stations": 3}))
        storage.put_table(history.raw_key("pm25", season), pd.concat(pm, ignore_index=True))

    df = build_dataset.build_all()
    assert len(df) > 100
    assert df["traj_fire_count"].max() > 0, "some air paths should pass the synthetic fires"

    meta = train.train()
    assert set(meta["metrics"]) == {"1", "2"}
    val = json.loads((sandbox / "frontend/data/validation.json").read_text())
    assert "dhuaan" in val["metrics"]["1"] and val["series"]["1"]["delhi"]["dates"]

    export.export_replay()
    meta_site = json.loads((sandbox / "frontend/data/meta.json").read_text())
    first = meta_site["replay"]["dates"][0]
    day = json.loads((sandbox / f"frontend/data/replay/{first}.json").read_text())
    assert day["fires"] and "trace" in day["cities"]["delhi"]
    assert "hindcast" in day["cities"]["delhi"]

    # ---- live pipeline with synthetic "latest" raw data ----
    from dhuaan import live

    now = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
    storage.put_table(f"{live.LIVE}/fires", _fires((now - pd.Timedelta(days=3)).date(), 4, rng))
    storage.put_table(f"{live.LIVE}/wind", _wind(now - pd.Timedelta(days=4), 24 * 8))
    storage.put_table(f"{live.LIVE}/cityweather", _cityweather(cities, now - pd.Timedelta(days=4), 24 * 8, rng))
    hrs = pd.date_range(now - pd.Timedelta(hours=71), now, freq="h", tz="UTC")
    storage.put_table(f"{live.LIVE}/pm25_hourly", pd.concat([
        pd.DataFrame({"city": k, "location_id": i, "time": hrs, "value": rng.uniform(100, 300, len(hrs))})
        for k in cities for i in (1, 2)
    ], ignore_index=True))
    monkeypatch.setattr(config, "TABLE_NAME", "")
    live.run_forecast()
    latest = json.loads((sandbox / "frontend/data/forecast/latest.json").read_text())
    assert len(latest["forecasts"]["delhi"]) == 2
    f = latest["forecasts"]["delhi"][0]
    assert f["low"] <= f["pm25"] <= f["high"]
    assert latest["traces"]["delhi"]["path"]


def test_ask_falls_back_to_forecast(sandbox, monkeypatch):
    pytest.importorskip("strands")
    from dhuaan.agent import dhuaan_agent
    from dhuaan.handlers.api_handler import handler

    def broken(*_a, **_k):
        raise RuntimeError("bedrock unavailable")

    monkeypatch.setattr(dhuaan_agent, "ask", broken)
    fc = {"target_date": "2025-11-19", "pm25": 130.0, "low": 90.0, "high": 170.0, "band": "Very poor",
          "explanation": {"groups": [{"group": "Wind", "contribution": -5.0}]}}
    storage.put_json("site-data/forecast/latest.json", {"forecasts": {"delhi": [fc], "noida": []}})
    ev = {"rawPath": "/ask", "requestContext": {"http": {"method": "POST"}}}
    body = json.loads(handler({**ev, "body": json.dumps({"question": "Run at 6?", "city": "Delhi"})}, None)["body"])
    assert body["fallback"] and "unavailable" in body["answer"] and "130" in body["answer"]
    body = json.loads(handler({**ev, "body": json.dumps({"question": "How is Noida?", "city": "Delhi"})}, None)["body"])
    assert "no forecast" in body["answer"]


def test_api_handler_data_route(sandbox):
    importlib.import_module("dhuaan.handlers.api_handler")
    from dhuaan.handlers.api_handler import handler

    storage.put_json("site-data/meta.json", {"ok": True})
    r = handler({"rawPath": "/data/meta.json", "requestContext": {"http": {"method": "GET"}}}, None)
    assert r["statusCode"] == 200 and json.loads(r["body"]) == {"ok": True}
    bad = handler({"rawPath": "/data/../secrets.json", "requestContext": {"http": {"method": "GET"}}}, None)
    assert bad["statusCode"] == 400
    sub = handler({"rawPath": "/subscribe", "body": json.dumps({"email": "nope", "city": "delhi"}),
                   "requestContext": {"http": {"method": "POST"}}}, None)
    assert sub["statusCode"] == 400
