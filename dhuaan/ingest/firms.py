"""NASA FIRMS active-fire hotspots (VIIRS) for the North India box.

API: /api/area/csv/{MAP_KEY}/{SOURCE}/{west,south,east,north}/{DAY_RANGE}/{YYYY-MM-DD}
DAY_RANGE is at most 5, so longer periods are fetched in 5-day chunks.
"""

from __future__ import annotations

import io
import time
from datetime import date, timedelta

import pandas as pd
import requests

from .. import config

BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
# Standard-processing (SP) archives are the quality-controlled record for past
# seasons; near-real-time (NRT) covers recent weeks that SP has not reached yet.
SP_SOURCES = ("VIIRS_SNPP_SP", "VIIRS_NOAA20_SP")
NRT_SOURCES = ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT")
COLUMNS = ["latitude", "longitude", "acq_time_utc", "frp", "confidence", "source"]


def _get(source: str, start: date, days: int) -> pd.DataFrame:
    if not config.FIRMS_MAP_KEY:
        raise RuntimeError("FIRMS_MAP_KEY is not set (get one free at firms.modaps.eosdis.nasa.gov/api/map_key)")
    area = ",".join(str(v) for v in config.BBOX)
    url = f"{BASE}/{config.FIRMS_MAP_KEY}/{source}/{area}/{days}/{start.isoformat()}"
    for attempt in range(4):
        resp = requests.get(url, timeout=60)
        if resp.status_code == 200:
            break
        time.sleep(2 ** attempt)
    resp.raise_for_status()
    text = resp.text.strip()
    if not text or text.lower().startswith(("invalid", "error")) or "latitude" not in text.splitlines()[0]:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(io.StringIO(text))
    return _normalise(df, source)


def _normalise(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    hhmm = df["acq_time"].astype(int).astype(str).str.zfill(4)
    ts = pd.to_datetime(df["acq_date"].astype(str) + " " + hhmm, format="%Y-%m-%d %H%M", utc=True)
    out = pd.DataFrame(
        {
            "latitude": df["latitude"].astype(float),
            "longitude": df["longitude"].astype(float),
            "acq_time_utc": ts,
            "frp": pd.to_numeric(df.get("frp", 0), errors="coerce").fillna(0.0),
            "confidence": df.get("confidence", "n").astype(str),
            "source": source,
        }
    )
    # VIIRS confidence is l/n/h; drop low-confidence detections (mostly false positives).
    return out[out["confidence"].str.lower() != "l"].reset_index(drop=True)


def fetch_range(start: date, end: date, sources=SP_SOURCES, fallback=NRT_SOURCES) -> pd.DataFrame:
    """All fire detections between start and end (inclusive).

    For each 5-day chunk the SP sources are tried first; if they return nothing
    (period not yet reprocessed) the NRT sources are used instead.
    """
    frames = []
    day = start
    while day <= end:
        days = min(5, (end - day).days + 1)
        chunk = [_get(src, day, days) for src in sources]
        chunk = [c for c in chunk if not c.empty]
        if not chunk and fallback:
            chunk = [c for c in (_get(src, day, days) for src in fallback) if not c.empty]
        frames.extend(chunk)
        print(f"  fires {day} +{days}d: {sum(len(c) for c in chunk)} detections")
        day += timedelta(days=days)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    return dedupe(df)


def fetch_recent(days: int = 5) -> pd.DataFrame:
    """Latest NRT detections (used by the hourly Lambda)."""
    start = date.today() - timedelta(days=days - 1)
    frames = [_get(src, start, days) for src in NRT_SOURCES]
    frames = [f for f in frames if not f.empty]
    return dedupe(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame(columns=COLUMNS)


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Two satellites can see the same fire minutes apart; keep one per ~375 m cell per hour."""
    key = pd.DataFrame(
        {
            "la": (df["latitude"] / 0.004).round().astype(int),
            "lo": (df["longitude"] / 0.004).round().astype(int),
            "t": df["acq_time_utc"].dt.floor("h"),
        }
    )
    return df.loc[~key.duplicated()].sort_values("acq_time_utc").reset_index(drop=True)
