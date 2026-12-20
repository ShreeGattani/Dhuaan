"""Central configuration. Everything tunable lives here or in environment variables."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

try:  # optional: load a local .env when running on a laptop
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is a dev convenience only
    pass

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"

# --- Secrets / deployment settings (environment variables) -----------------
FIRMS_MAP_KEY = os.getenv("FIRMS_MAP_KEY", "")
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "")
DATA_BUCKET = os.getenv("DATA_BUCKET", "")          # set on AWS; empty = local disk
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
TABLE_NAME = os.getenv("TABLE_NAME", "")
TOPIC_ARN = os.getenv("TOPIC_ARN", "")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "apac.amazon.nova-lite-v1:0")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")    # if set, Ask uses Gemini instead of Bedrock
GEMINI_MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-3.5-flash-lite")
AWS_REGION = os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "ap-south-1"))

# --- Geography ---------------------------------------------------------------
# Bounding box: west, south, east, north. Covers Indian and Pakistani Punjab,
# Haryana, Delhi NCR and western Uttar Pradesh.
BBOX = (70.0, 24.0, 84.0, 34.5)
# Wind grid for trajectories. 1.5 degrees keeps Open-Meteo usage well under the
# free daily limit; 925 hPa winds are smooth enough at this spacing.
GRID_STEP = float(os.getenv("GRID_STEP", "1.5"))
WIND_LEVEL_HPA = int(os.getenv("WIND_LEVEL_HPA", "925"))
# The main stubble-burning region (Punjab + Haryana), used for regional fire features.
PUNJAB_HARYANA_BOX = (73.8, 29.5, 77.6, 32.6)

# --- Season / history ----------------------------------------------------------
SEASON_START = (10, 1)   # 1 October
SEASON_END = (12, 31)    # 31 December
HISTORY_SEASONS = [int(s) for s in os.getenv("HISTORY_SEASONS", "2021,2022,2023,2024,2025,2026").split(",")]
TEST_SEASON = int(os.getenv("TEST_SEASON", "2025"))      # held out for validation
REPLAY_SEASON = int(os.getenv("REPLAY_SEASON", "2026"))  # shown in the Time Machine

# --- Model / trajectories -------------------------------------------------------
TRAJ_HOURS = 72                 # how far back the air is traced
TRAJ_ARRIVAL_HOURS_UTC = (0, 12)  # arrival times used for features (05:30 and 17:30 IST)
FIRE_RADIUS_KM = 50.0           # a fire "touches" the air path within this distance
FIRE_WINDOW_H = 24              # a fire counts if detected within 24 h before the parcel passed
HORIZONS = (1, 2)               # forecast days ahead (24 h and 48 h)
LOCAL_TZ = "Asia/Kolkata"

# PM2.5 thresholds (µg/m³) from India's National AQI breakpoints.
AQI_PM25_BANDS = [
    (0, 30, "Good"),
    (31, 60, "Satisfactory"),
    (61, 90, "Moderate"),
    (91, 120, "Poor"),
    (121, 250, "Very poor"),
    (251, 10_000, "Severe"),
]


def load_cities() -> dict:
    with open(CONFIG_DIR / "cities.json", encoding="utf-8") as f:
        return json.load(f)


def load_stations() -> dict:
    """City -> list of OpenAQ stations, written by `python -m dhuaan.cli discover-stations`."""
    path = CONFIG_DIR / "stations.json"
    if not path.exists():
        raise FileNotFoundError(
            "config/stations.json not found. Run: python -m dhuaan.cli discover-stations"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def season_dates(season: int) -> tuple[date, date]:
    start = date(season, *SEASON_START)
    end = min(date(season, *SEASON_END), date.today())
    return start, end


def aqi_band(pm25: float) -> str:
    for lo, hi, name in AQI_PM25_BANDS:
        if pm25 <= hi:
            return name
    return "Severe"
