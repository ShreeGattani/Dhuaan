"""'Trace your breath': where did the air arriving at a city come from, and which fires did it pass?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .features import fires_touching_path, in_box
from .trajectory import WindField, abs_hour, path_length_km, trajectories


def trace(wind: WindField, fires: pd.DataFrame, lat: float, lon: float,
          arrival: pd.Timestamp, cutoff: pd.Timestamp | None = None, top: int = 25) -> dict:
    """Backward trajectory + the fires it passed, packaged for the UI."""
    arrival = pd.Timestamp(arrival).tz_convert("UTC")
    path = trajectories(wind, lat, lon, arrival, config.TRAJ_HOURS, direction=-1)[0]
    ok = ~np.isnan(path[:, 0])
    pts = path[ok]
    cutoff_h = abs_hour(cutoff if cutoff is not None else arrival)
    mask = fires_touching_path(path, abs_hour(arrival), fires, cutoff_h)
    touched = fires[mask].copy() if len(fires) else fires
    result = {
        "arrival_utc": arrival.isoformat(),
        "path": [[round(float(a), 3), round(float(b), 3)] for a, b in pts],
        "hours_traced": int(ok.sum()) - 1,
        "path_km": round(path_length_km(pd.DataFrame({"lat": pts[:, 0], "lon": pts[:, 1]})), 0),
        "frac_over_punjab_haryana": round(float(in_box(pts[:, 0], pts[:, 1], config.PUNJAB_HARYANA_BOX).mean()), 2)
        if len(pts) else 0.0,
        "fires_touched": int(mask.sum()) if len(fires) else 0,
        "fires": [],
        "transport_hours": None,
    }
    if len(touched):
        # how long ago the air passed nearest to each touched fire = transport time
        p_lat, p_lon = pts[:, 0], pts[:, 1]
        hours_back = np.arange(len(path))[ok]
        best = []
        for _, f in touched.iterrows():
            d2 = (p_lat - f["lat"]) ** 2 + ((p_lon - f["lon"]) * np.cos(np.deg2rad(f["lat"]))) ** 2
            best.append(int(hours_back[int(np.argmin(d2))]))
        touched["hours_back"] = best
        result["transport_hours"] = int(np.median(best))
        top_f = touched.sort_values("frp", ascending=False).head(top)
        result["fires"] = [
            {"lat": round(float(r.lat), 3), "lon": round(float(r.lon), 3), "frp": round(float(r.frp), 1),
             "hours_back": int(r.hours_back)}
            for r in top_f.itertuples()
        ]
    return result


def smoke_trails(wind: WindField, fires_day: pd.DataFrame, start: pd.Timestamp,
                 hours: int = 36, clusters: int = 12, cell_deg: float = 0.5) -> list[list[list[float]]]:
    """Forward trajectories from the day's biggest fire clusters (for the Time Machine)."""
    if fires_day.empty:
        return []
    cells = pd.DataFrame({
        "ci": np.floor(fires_day["lat"] / cell_deg).astype(int),
        "cj": np.floor(fires_day["lon"] / cell_deg).astype(int),
    })
    counts = cells.value_counts().head(clusters)
    lats = np.array([(ci + 0.5) * cell_deg for ci, _ in counts.index])
    lons = np.array([(cj + 0.5) * cell_deg for _, cj in counts.index])
    paths = trajectories(wind, lats, lons, start, hours, direction=+1)
    out = []
    for p in paths:
        p = p[~np.isnan(p[:, 0])]
        if len(p) > 2:
            out.append([[round(float(a), 3), round(float(b), 3)] for a, b in p[::2]])
    return out
