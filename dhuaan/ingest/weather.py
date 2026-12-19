"""Open-Meteo weather: a wind grid for trajectories, plus per-city surface weather.

* History: historical-forecast-api.open-meteo.com (archived model runs, same format
  as the live API, available from about 2022).
* Live:    api.open-meteo.com with past_days + forecast_days.
No API key is needed. Data licence: CC BY 4.0, attribution "Weather data by Open-Meteo.com".
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd
import requests

from .. import config

HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
LIVE_URL = "https://api.open-meteo.com/v1/forecast"
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
CITY_VARS = [
    "boundary_layer_height",
    "wind_speed_10m",
    "relative_humidity_2m",
    "temperature_2m",
    "precipitation",
]


def grid_points() -> tuple[np.ndarray, np.ndarray]:
    w, s, e, n = config.BBOX
    lats = np.arange(s, n + 1e-9, config.GRID_STEP)
    lons = np.arange(w, e + 1e-9, config.GRID_STEP)
    return np.round(lats, 3), np.round(lons, 3)


def _request(url: str, params: dict):
    for attempt in range(5):
        resp = requests.get(url, params=params, timeout=120)
        if resp.status_code == 200:
            data = resp.json()
            return data if isinstance(data, list) else [data]
        if resp.status_code == 429:  # rate limited: back off
            time.sleep(10 * (attempt + 1))
            continue
        time.sleep(2 ** attempt)
    resp.raise_for_status()
    raise RuntimeError(f"Open-Meteo request failed: {resp.text[:300]}")


def _time_params(start: date | None, end: date | None, past_days: int, forecast_days: int):
    if start and end:
        return HIST_URL, {"start_date": start.isoformat(), "end_date": end.isoformat()}
    return LIVE_URL, {"past_days": past_days, "forecast_days": forecast_days}


def fetch_wind_grid(start: date | None = None, end: date | None = None,
                    past_days: int = 4, forecast_days: int = 3) -> pd.DataFrame:
    """Hourly u/v wind (km/h) at WIND_LEVEL_HPA on the grid. Columns: time, lat, lon, u, v.

    u is eastward, v northward. Open-Meteo direction is where the wind blows FROM.
    """
    lats, lons = grid_points()
    pts = [(la, lo) for la in lats for lo in lons]
    lvl = config.WIND_LEVEL_HPA
    url, tparams = _time_params(start, end, past_days, forecast_days)
    frames = []
    # Batches of 40 locations keep URLs short and responses small.
    for i in range(0, len(pts), 40):
        batch = pts[i : i + 40]
        params = {
            "latitude": ",".join(str(p[0]) for p in batch),
            "longitude": ",".join(str(p[1]) for p in batch),
            "hourly": f"wind_speed_{lvl}hPa,wind_direction_{lvl}hPa",
            "wind_speed_unit": "kmh",
            "timezone": "GMT",
            **tparams,
        }
        for (la, lo), loc in zip(batch, _request(url, params)):
            h = loc["hourly"]
            spd = np.asarray(h[f"wind_speed_{lvl}hPa"], dtype=float)
            dirn = np.deg2rad(np.asarray(h[f"wind_direction_{lvl}hPa"], dtype=float))
            frames.append(
                pd.DataFrame(
                    {
                        "time": pd.to_datetime(h["time"], utc=True),
                        "lat": la,
                        "lon": lo,
                        "u": -spd * np.sin(dirn),
                        "v": -spd * np.cos(dirn),
                    }
                )
            )
    df = pd.concat(frames, ignore_index=True)
    return df.dropna().reset_index(drop=True)


def fetch_city_weather(cities: dict, start: date | None = None, end: date | None = None,
                       past_days: int = 4, forecast_days: int = 3) -> pd.DataFrame:
    """Hourly surface weather per city (UTC). Columns: city, time, + CITY_VARS."""
    keys = list(cities)
    url, tparams = _time_params(start, end, past_days, forecast_days)
    params = {
        "latitude": ",".join(str(cities[k]["lat"]) for k in keys),
        "longitude": ",".join(str(cities[k]["lon"]) for k in keys),
        "hourly": ",".join(CITY_VARS),
        "wind_speed_unit": "kmh",
        "timezone": "GMT",
        **tparams,
    }
    frames = []
    for key, loc in zip(keys, _request(url, params)):
        h = loc["hourly"]
        df = pd.DataFrame({v: h.get(v) for v in CITY_VARS})
        df.insert(0, "time", pd.to_datetime(h["time"], utc=True))
        df.insert(0, "city", key)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    # The forecast archive has no mixing height before 2024; ERA5 has the same variable.
    if start and end and out["boundary_layer_height"].isna().all():
        era5 = {**params, "hourly": "boundary_layer_height"}
        out["boundary_layer_height"] = np.concatenate(
            [np.asarray(loc["hourly"]["boundary_layer_height"], dtype=float) for loc in _request(ERA5_URL, era5)])
    return out


def fetch_wind_grid_season(start: date, end: date) -> pd.DataFrame:
    """Month-by-month to keep each request modest."""
    frames = []
    for m_start, m_end in _month_chunks(start, end):
        print(f"  wind grid {m_start} .. {m_end}")
        frames.append(fetch_wind_grid(m_start, m_end))
    return pd.concat(frames, ignore_index=True)


def _month_chunks(start: date, end: date):
    cur = start
    while cur <= end:
        nxt = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        yield cur, min(end, date.fromordinal(nxt.toordinal() - 1))
        cur = nxt
