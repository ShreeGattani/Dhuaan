"""Turn raw fires, weather and PM2.5 into one feature row per (city, target day, horizon).

Forecast set-up: at the end of issue day I we predict the daily mean PM2.5 of
target day T = I + h (h = 1 or 2). Features only use what is known at issue time:
* PM2.5 of days I and I-1,
* fires detected up to the end of day I,
* the weather forecast for day T (training uses archived forecasts, so this matches live use).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .. import config
from .trajectory import KM_PER_DEG, WindField, abs_hour, trajectories

WEATHER_FEATURES = ["blh_mean", "blh_min", "wind10_mean", "rh_mean", "t2m_min", "t2m_mean", "precip_sum"]
LAG_FEATURES = ["pm25_lag1", "pm25_lag2"]
CALENDAR_FEATURES = ["doy", "weekday"]
FIRE_FEATURES = ["traj_fire_count", "traj_frp_log", "traj_punjab_frac", "region_fires_48h"]

ALL_FEATURES = LAG_FEATURES + WEATHER_FEATURES + CALENDAR_FEATURES + FIRE_FEATURES
NO_FIRE_FEATURES = LAG_FEATURES + WEATHER_FEATURES + CALENDAR_FEATURES

# Plain-language groups used to explain SHAP values.
FEATURE_GROUPS = {
    "Smoke from fires upwind": FIRE_FEATURES,
    "Trapped air (low mixing height)": ["blh_mean", "blh_min"],
    "Wind": ["wind10_mean"],
    "Humidity": ["rh_mean"],
    "Temperature": ["t2m_min", "t2m_mean"],
    "Rain": ["precip_sum"],
    "Recent pollution": LAG_FEATURES,
    "Time of season": CALENDAR_FEATURES,
}


def local_day_start_utc(d: date) -> pd.Timestamp:
    return pd.Timestamp(d).tz_localize(config.LOCAL_TZ).tz_convert("UTC")


# --- Weather ---------------------------------------------------------------------------

def daily_city_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly city weather -> one row per city per local (IST) day."""
    df = hourly.copy()
    df["date"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(config.LOCAL_TZ).dt.date
    g = df.groupby(["city", "date"])
    out = pd.DataFrame({
        "blh_mean": g["boundary_layer_height"].mean(),
        "blh_min": g["boundary_layer_height"].min(),
        "wind10_mean": g["wind_speed_10m"].mean(),
        "rh_mean": g["relative_humidity_2m"].mean(),
        "t2m_min": g["temperature_2m"].min(),
        "t2m_mean": g["temperature_2m"].mean(),
        "precip_sum": g["precipitation"].sum(min_count=1),
        "n_hours": g["temperature_2m"].count(),
    }).reset_index()
    out = out[out["n_hours"] >= 18].drop(columns="n_hours")
    out["date"] = pd.to_datetime(out["date"])
    return out


# --- Fires -------------------------------------------------------------------------------

def prepare_fires(fires: pd.DataFrame) -> pd.DataFrame:
    """Add absolute hour and keep only the columns the feature code needs."""
    if fires is None or fires.empty:
        return pd.DataFrame(columns=["lat", "lon", "hour", "frp"])
    t = pd.to_datetime(fires["acq_time_utc"], utc=True)
    return pd.DataFrame({
        "lat": fires["latitude"].to_numpy(float),
        "lon": fires["longitude"].to_numpy(float),
        "hour": ((t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(hours=1)).to_numpy(float),
        "frp": fires["frp"].to_numpy(float),
    })


def fires_touching_path(path: np.ndarray, arrival_h: float, fires: pd.DataFrame,
                        cutoff_h: float, radius_km: float = config.FIRE_RADIUS_KM,
                        window_h: float = config.FIRE_WINDOW_H) -> np.ndarray:
    """Boolean mask over `fires`: detected within radius of the air path, within
    `window_h` hours before the air passed that point, and before the cutoff."""
    if fires.empty:
        return np.zeros(0, dtype=bool)
    ok = ~np.isnan(path[:, 0])
    if not ok.any():
        return np.zeros(len(fires), dtype=bool)
    hours_back = np.arange(len(path))[ok]
    plat, plon = path[ok, 0], path[ok, 1]
    pt = arrival_h - hours_back                       # time the parcel was at each point
    f = fires
    pre = (f["hour"].to_numpy() <= cutoff_h) & (f["hour"].to_numpy() >= pt.min() - window_h) \
        & (f["hour"].to_numpy() <= pt.max())
    idx = np.flatnonzero(pre)
    mask = np.zeros(len(f), dtype=bool)
    if idx.size == 0:
        return mask
    flat = f["lat"].to_numpy()[idx]
    flon = f["lon"].to_numpy()[idx]
    fh = f["hour"].to_numpy()[idx]
    # chunk over fires to bound memory
    for s in range(0, idx.size, 20_000):
        sl = slice(s, s + 20_000)
        dy = (flat[sl][None, :] - plat[:, None]) * KM_PER_DEG
        dx = (flon[sl][None, :] - plon[:, None]) * KM_PER_DEG * np.cos(np.deg2rad(plat[:, None]))
        near = (dx * dx + dy * dy) <= radius_km ** 2
        timed = (fh[sl][None, :] <= pt[:, None]) & (fh[sl][None, :] >= pt[:, None] - window_h)
        mask[idx[sl]] = (near & timed).any(axis=0)
    return mask


def in_box(lat, lon, box) -> np.ndarray:
    w, s, e, n = box
    return (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)


def fire_features(wind: WindField, fires: pd.DataFrame, lat: float, lon: float,
                  target: date, cutoff: pd.Timestamp) -> dict:
    """Fire features for air arriving at (lat, lon) on target day."""
    cutoff_h = abs_hour(cutoff)
    # 00 and 12 UTC on the target date = 05:30 and 17:30 IST, the smoggiest hours.
    arrivals = [pd.Timestamp(target).tz_localize("UTC") + pd.Timedelta(hours=h)
                for h in config.TRAJ_ARRIVAL_HOURS_UTC]
    touched = np.zeros(len(fires), dtype=bool)
    in_pb, total = 0, 0
    for arr in arrivals:
        path = trajectories(wind, lat, lon, arr, config.TRAJ_HOURS, direction=-1)[0]
        touched |= fires_touching_path(path, abs_hour(arr), fires, cutoff_h)
        ok = ~np.isnan(path[:, 0])
        in_pb += int(in_box(path[ok, 0], path[ok, 1], config.PUNJAB_HARYANA_BOX).sum())
        total += int(ok.sum())
    region = 0
    if not fires.empty:
        fh = fires["hour"].to_numpy()
        recent = (fh <= cutoff_h) & (fh > cutoff_h - 48)
        region = int((recent & in_box(fires["lat"].to_numpy(), fires["lon"].to_numpy(),
                                      config.PUNJAB_HARYANA_BOX)).sum())
    return {
        "traj_fire_count": int(touched.sum()),
        "traj_frp_log": float(np.log1p(fires["frp"].to_numpy()[touched].sum())) if touched.any() else 0.0,
        "traj_punjab_frac": in_pb / total if total else np.nan,
        "region_fires_48h": region,
    }


# --- Rows ---------------------------------------------------------------------------------

def build_row(city: str, c: dict, target: date, horizon: int, wind: WindField,
              fires: pd.DataFrame, wx_daily: pd.DataFrame, pm_daily: pd.DataFrame,
              cutoff: pd.Timestamp | None = None, live_lag1: float | None = None) -> dict | None:
    """One feature row. Returns None if essential inputs are missing."""
    issue = target - timedelta(days=horizon)
    if cutoff is None:
        cutoff = local_day_start_utc(issue + timedelta(days=1))
    pm = pm_daily[pm_daily["city"] == city].set_index("date")["pm25"]
    lag1 = live_lag1 if live_lag1 is not None else pm.get(pd.Timestamp(issue))
    lag2 = pm.get(pd.Timestamp(issue - timedelta(days=1)))
    if lag1 is None or pd.isna(lag1):
        return None
    wx = wx_daily[(wx_daily["city"] == city) & (wx_daily["date"] == pd.Timestamp(target))]
    if wx.empty:
        return None
    row = {"city": city, "target_date": pd.Timestamp(target), "horizon": horizon,
           "pm25_lag1": float(lag1), "pm25_lag2": float(lag2) if lag2 is not None and not pd.isna(lag2) else np.nan}
    row.update({k: float(wx.iloc[0][k]) for k in WEATHER_FEATURES})
    row["doy"] = pd.Timestamp(target).dayofyear
    row["weekday"] = pd.Timestamp(target).weekday()
    row.update(fire_features(wind, fires, c["lat"], c["lon"], target, cutoff))
    actual = pm.get(pd.Timestamp(target))
    row["pm25"] = float(actual) if actual is not None and not pd.isna(actual) else np.nan
    return row
