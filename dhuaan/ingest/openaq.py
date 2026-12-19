"""Ground PM2.5 from OpenAQ (CPCB stations in India).

* Station discovery + live readings: OpenAQ v3 API (free key, header X-API-Key).
* History: the public `openaq-data-archive` bucket on the Registry of Open Data on
  AWS, read over plain HTTPS (no AWS account needed). One gzip CSV per station per day:
  records/csv.gz/locationid={id}/year={yyyy}/month={mm}/location-{id}-{yyyymmdd}.csv.gz
  Files appear about 72 hours after the day ends.
"""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from .. import config

API = "https://api.openaq.org/v3"
ARCHIVE = "https://openaq-data-archive.s3.amazonaws.com/records/csv.gz"
PM25_PARAMETER_ID = 2
VALID_RANGE = (1.0, 1500.0)  # µg/m³; outside this is a sensor fault


def _api(path: str, params: dict | None = None) -> dict:
    if not config.OPENAQ_API_KEY:
        raise RuntimeError("OPENAQ_API_KEY is not set (free key at explore.openaq.org)")
    for attempt in range(5):
        resp = requests.get(f"{API}{path}", params=params or {},
                            headers={"X-API-Key": config.OPENAQ_API_KEY}, timeout=60)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        time.sleep(2 ** attempt)
    resp.raise_for_status()
    return {}


# --- Station discovery ------------------------------------------------------------

def _km(lat1, lon1, lat2, lon2) -> float:
    import math

    dy = (lat2 - lat1) * 111.32
    dx = (lon2 - lon1) * 111.32 * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dx, dy)


def discover_stations(cities: dict, radius_m: int = 20_000, min_first_year: int = 2023,
                      max_stations: int = 8, max_stale_days: int = 30) -> dict:
    """For each city, the nearest PM2.5 stations (within radius) with long enough history
    that are still reporting."""
    cutoff = (date.today() - timedelta(days=max_stale_days)).isoformat()
    out = {}
    for key, c in cities.items():
        data = _api(
            "/locations",
            {"coordinates": f"{c['lat']},{c['lon']}", "radius": radius_m,
             "parameters_id": PM25_PARAMETER_ID, "limit": 100},
        )
        stations = []
        for loc in data.get("results", []):
            first = (loc.get("datetimeFirst") or {}).get("utc") or ""
            last = (loc.get("datetimeLast") or {}).get("utc") or ""
            if not first or int(first[:4]) > min_first_year or last[:10] < cutoff:
                continue
            sensor = next(
                (s for s in loc.get("sensors", []) if (s.get("parameter") or {}).get("name") == "pm25"),
                None,
            )
            if sensor is None:
                continue
            coords = loc.get("coordinates") or {}
            dist = _km(c["lat"], c["lon"], coords.get("latitude", c["lat"]), coords.get("longitude", c["lon"]))
            stations.append({"location_id": loc["id"], "sensor_id": sensor["id"],
                             "name": loc.get("name"), "km": round(dist, 1),
                             "first": first[:10], "last": last[:10]})
        stations = sorted(stations, key=lambda s: s["km"])[:max_stations]
        out[key] = stations
        print(f"  {key}: {len(stations)} PM2.5 stations")
    return out


# --- History from the AWS Open Data archive --------------------------------------------

def _archive_day(location_id: int, day: date) -> pd.DataFrame | None:
    url = (f"{ARCHIVE}/locationid={location_id}/year={day.year}/month={day.month:02d}/"
           f"location-{location_id}-{day:%Y%m%d}.csv.gz")
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(1 + attempt)
            continue
        if resp.status_code in (403, 404):  # no file for that day
            return None
        if resp.status_code == 200:
            df = pd.read_csv(io.BytesIO(resp.content), compression="gzip")
            df = df[df["parameter"].astype(str).str.lower() == "pm25"]
            return df[["location_id", "datetime", "value"]] if not df.empty else None
        time.sleep(1 + attempt)
    return None


def history_from_archive(stations: dict, start: date, end: date, workers: int = 16) -> pd.DataFrame:
    """Hourly PM2.5 rows for all stations. Columns: city, location_id, time, value."""
    jobs = []
    days = [start + timedelta(d) for d in range((end - start).days + 1)]
    for city, sts in stations.items():
        for st in sts:
            for d in days:
                jobs.append((city, st["location_id"], d))
    print(f"  downloading {len(jobs)} station-days from openaq-data-archive ...")

    def run(job):
        city, loc, d = job
        df = _archive_day(loc, d)
        if df is not None:
            df = df.assign(city=city)
        return df

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = [f for f in pool.map(run, jobs) if f is not None]
    if not frames:
        return pd.DataFrame(columns=["city", "location_id", "time", "value"])
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["datetime"], utc=True, format="ISO8601")
    return _clean(df[["city", "location_id", "time", "value"]])


# --- Live readings from the API --------------------------------------------------------

def recent_hours(stations: dict, hours: int = 72) -> pd.DataFrame:
    """Hourly PM2.5 for the last `hours` hours from the v3 API."""
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for city, sts in stations.items():
        for st in sts:
            try:
                data = _api(f"/sensors/{st['sensor_id']}/hours",
                            {"datetime_from": since, "limit": 1000})
            except requests.HTTPError:
                continue
            for r in data.get("results", []):
                start = ((r.get("period") or {}).get("datetimeFrom") or {}).get("utc")
                if start is not None and r.get("value") is not None:
                    rows.append({"city": city, "location_id": st["location_id"],
                                 "time": start, "value": r["value"]})
    df = pd.DataFrame(rows, columns=["city", "location_id", "time", "value"])
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return _clean(df)


# --- Aggregation -----------------------------------------------------------------------

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    lo, hi = VALID_RANGE
    return df[(df["value"] >= lo) & (df["value"] <= hi)].reset_index(drop=True)


def city_daily(hourly: pd.DataFrame, min_hours: int = 16) -> pd.DataFrame:
    """City-level daily mean PM2.5 (IST days).

    Each station's daily mean needs at least `min_hours` hourly readings; the city
    value is the median across stations, which resists single-station faults.
    """
    if hourly.empty:
        return pd.DataFrame(columns=["city", "date", "pm25", "n_stations"])
    df = hourly.copy()
    df["date"] = df["time"].dt.tz_convert(config.LOCAL_TZ).dt.date
    st = (df.groupby(["city", "location_id", "date"])["value"]
            .agg(["mean", "count"]).reset_index())
    st = st[st["count"] >= min_hours]
    city = (st.groupby(["city", "date"])["mean"]
              .agg(pm25="median", n_stations="count").reset_index())
    city["date"] = pd.to_datetime(city["date"])
    return city
