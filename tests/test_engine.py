"""Engine tests on synthetic data (no network, no xgboost needed).

Run: python -m pytest -q
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from dhuaan import config
from dhuaan.engine import features as F
from dhuaan.engine.explain import explain_row, to_ugm3
from dhuaan.engine.forensics import smoke_trails, trace
from dhuaan.engine.trajectory import WindField, back_trajectory, trajectories
from dhuaan.ingest.openaq import city_daily

DELHI = (28.61, 77.21)


def uniform_wind(u=10.0, v=-10.0, start="2025-11-01", days=8, step=1.5):
    """Wind blowing toward the south-east everywhere (air comes from the north-west)."""
    times = pd.date_range(start, periods=24 * days, freq="h", tz="UTC")
    lats = np.arange(24.0, 34.6, step)
    lons = np.arange(70.0, 84.1, step)
    t, la, lo = np.meshgrid(times, lats, lons, indexing="ij")
    return pd.DataFrame({"time": t.ravel(), "lat": la.ravel(), "lon": lo.ravel(), "u": u, "v": v})


def test_windfield_sample_is_uniform():
    w = WindField(uniform_wind())
    u, v = w.sample(np.array([28.6]), np.array([77.2]), np.array([w.h0 + 30.5]))
    assert u[0] == pytest.approx(10.0)
    assert v[0] == pytest.approx(-10.0)


def test_back_trajectory_goes_upwind():
    w = WindField(uniform_wind())
    arr = pd.Timestamp("2025-11-05 00:00", tz="UTC")
    traj = back_trajectory(w, *DELHI, arr, hours=24)
    assert len(traj) == 25
    # 24 h at 10 km/h north and 10 km/h west of Delhi
    assert traj["lat"].iloc[-1] == pytest.approx(DELHI[0] + 240 / 111.32, abs=0.02)
    assert traj["lon"].iloc[-1] < DELHI[1] - 2.0


def test_trajectory_stops_outside_grid():
    w = WindField(uniform_wind(u=200.0, v=0.0))
    path = trajectories(w, *DELHI, pd.Timestamp("2025-11-05", tz="UTC"), 72, direction=-1)[0]
    assert np.isnan(path[-1, 0])
    first_nan = np.argmax(np.isnan(path[:, 0]))
    assert np.all(np.isnan(path[first_nan:, 0]))


def make_fires(points, when):
    return pd.DataFrame({
        "latitude": [p[0] for p in points],
        "longitude": [p[1] for p in points],
        "acq_time_utc": pd.to_datetime([when] * len(points), utc=True),
        "frp": [10.0] * len(points),
    })


def test_fire_on_path_counts_but_downwind_fire_does_not():
    w = WindField(uniform_wind())
    # upwind (NW of Delhi, where the air came from ~20 h earlier) and downwind (SE)
    upwind = (DELHI[0] + 200 / 111.32, DELHI[1] - 200 / (111.32 * np.cos(np.deg2rad(30))))
    downwind = (DELHI[0] - 2.0, DELHI[1] + 2.0)
    fires = F.prepare_fires(make_fires([upwind, downwind], "2025-11-04 03:00"))
    feats = F.fire_features(w, fires, *DELHI, date(2025, 11, 5),
                            cutoff=pd.Timestamp("2025-11-05 00:00", tz="UTC"))
    assert feats["traj_fire_count"] == 1
    assert feats["traj_frp_log"] == pytest.approx(np.log1p(10.0))


def test_fires_after_cutoff_are_ignored():
    w = WindField(uniform_wind())
    upwind = (DELHI[0] + 1.0, DELHI[1] - 1.0)
    fires = F.prepare_fires(make_fires([upwind], "2025-11-05 23:00"))
    feats = F.fire_features(w, fires, *DELHI, date(2025, 11, 6),
                            cutoff=pd.Timestamp("2025-11-05 18:30", tz="UTC"))
    assert feats["traj_fire_count"] == 0


def synthetic_inputs():
    days = pd.date_range("2025-11-01", "2025-11-08", freq="D")
    hours = pd.date_range("2025-10-31 18:30", "2025-11-08 18:00", freq="h", tz="UTC")
    cw = pd.DataFrame({
        "city": "delhi", "time": hours,
        "boundary_layer_height": 400.0, "wind_speed_10m": 6.0,
        "relative_humidity_2m": 70.0, "temperature_2m": 15.0, "precipitation": 0.0,
    })
    pm = pd.DataFrame({"city": "delhi", "date": days, "pm25": np.linspace(150, 300, len(days))})
    return F.daily_city_weather(cw), pm


def test_daily_weather_and_build_row():
    wx, pm = synthetic_inputs()
    assert set(F.WEATHER_FEATURES) <= set(wx.columns)
    w = WindField(uniform_wind())
    fires = F.prepare_fires(make_fires([(30.5, 75.5)], "2025-11-04 08:00"))
    c = {"lat": DELHI[0], "lon": DELHI[1]}
    row = F.build_row("delhi", c, date(2025, 11, 6), 1, w, fires, wx, pm)
    assert row is not None
    assert row["pm25_lag1"] == pytest.approx(pm.set_index("date").loc["2025-11-05", "pm25"])
    assert row["pm25"] == pytest.approx(pm.set_index("date").loc["2025-11-06", "pm25"])
    assert set(F.ALL_FEATURES) <= set(row)
    # horizon 2 uses the issue day two days earlier
    row2 = F.build_row("delhi", c, date(2025, 11, 6), 2, w, fires, wx, pm)
    assert row2["pm25_lag1"] == pytest.approx(pm.set_index("date").loc["2025-11-04", "pm25"])


def test_city_daily_median_and_min_hours():
    t = pd.date_range("2025-11-01 18:30", periods=24, freq="h", tz="UTC")  # = 2 Nov IST
    hourly = pd.concat([
        pd.DataFrame({"city": "delhi", "location_id": 1, "time": t, "value": 100.0}),
        pd.DataFrame({"city": "delhi", "location_id": 2, "time": t, "value": 300.0}),
        pd.DataFrame({"city": "delhi", "location_id": 3, "time": t[:5], "value": 900.0}),  # too few hours
    ])
    d = city_daily(hourly)
    assert len(d) == 1
    assert d["pm25"].iloc[0] == pytest.approx(200.0)
    assert d["n_stations"].iloc[0] == 2
    assert d["date"].iloc[0] == pd.Timestamp("2025-11-02")


def test_trace_and_smoke_trails():
    w = WindField(uniform_wind())
    upwind = (DELHI[0] + 1.2, DELHI[1] - 1.4)
    fires = F.prepare_fires(make_fires([upwind] * 3, "2025-11-04 06:00"))
    tr = trace(w, fires, *DELHI, pd.Timestamp("2025-11-05", tz="UTC"))
    assert tr["fires_touched"] == 3
    assert tr["transport_hours"] is not None and 5 <= tr["transport_hours"] <= 30
    assert tr["path_km"] > 500
    trails = smoke_trails(w, fires, pd.Timestamp("2025-11-04 09:00", tz="UTC"))
    assert len(trails) == 1
    assert trails[0][-1][0] < trails[0][0][0]  # smoke moves south


def test_explain_row_groups_and_fire_share():
    feats = F.ALL_FEATURES
    contrib = np.zeros(len(feats))
    contrib[feats.index("traj_fire_count")] = 60.0
    contrib[feats.index("blh_min")] = 40.0
    contrib[feats.index("rh_mean")] = -20.0
    vals = pd.Series({f: 1.0 for f in feats})
    e = explain_row(feats, contrib, base=120.0, values=vals, pred=200.0)
    assert e["groups"][0]["group"] == "Smoke from fires upwind"
    assert e["fire_share"] == pytest.approx(0.3)
    assert e["features"][0]["feature"] == "traj_fire_count"


def test_to_ugm3_adds_up():
    logc = np.array([[0.3, -0.1], [0.0, 0.0], [0.2, -0.2]])
    c, base, pred = to_ugm3(logc, np.array([0.05, 0.0, 0.1]), np.array([100.0, 80.0, 60.0]))
    assert np.allclose(base + c.sum(axis=1), pred)
    assert pred[0] == pytest.approx(100 * np.exp(0.25)) and pred[1] == pytest.approx(80.0)
    assert c[0, 0] > 0 > c[0, 1] and np.isfinite(c).all()


def test_storage_roundtrip(tmp_path, monkeypatch):
    from dhuaan import storage

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DATA_BUCKET", "")
    df = pd.DataFrame({"a": [1, 2], "t": pd.to_datetime(["2025-11-01", "2025-11-02"], utc=True)})
    storage.put_table("x/y", df)
    back = storage.get_table("x/y", parse_dates=["t"])
    assert back["a"].tolist() == [1, 2]
    assert str(back["t"].dt.tz) == "UTC"
    storage.put_json("site-data/z.json", {"k": 1})
    assert storage.get_json("site-data/z.json") == {"k": 1}
    assert storage.get_table("missing") is None


def test_season_dates_capped_today():
    s, e = config.season_dates(date.today().year + 1)
    assert e <= date.today() or s > date.today()
