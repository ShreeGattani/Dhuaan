"""Air-parcel trajectories on a gridded wind field.

A parcel is moved hour by hour with the wind at its current position (second-order
Runge-Kutta, bilinear in space, linear in time). Backward trajectories answer
"where was the air arriving at Delhi 72 hours ago?"; forward trajectories draw
where smoke from a fire cluster goes next.

This is a single-level kinematic model (winds at ~925 hPa). It ignores vertical
motion, mixing and deposition, which is why fire features built on it are used as
relative signals and the results are validated against sensors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KM_PER_DEG = 111.32
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def abs_hour(t) -> float:
    """Hours since 1970 (UTC) for a timestamp."""
    return (pd.Timestamp(t).tz_convert("UTC") - EPOCH) / pd.Timedelta(hours=1)


class WindField:
    """Hourly u/v (km/h) on a regular lat/lon grid, built from a long table
    with columns time, lat, lon, u, v."""

    def __init__(self, df: pd.DataFrame):
        df = df.dropna(subset=["u", "v"])
        times = pd.to_datetime(df["time"], utc=True)
        self.lats = np.sort(df["lat"].unique())
        self.lons = np.sort(df["lon"].unique())
        hours = ((times - EPOCH) // pd.Timedelta(hours=1)).to_numpy().astype(int)
        self.h0 = int(hours.min())
        nt = int(hours.max()) - self.h0 + 1
        shape = (nt, len(self.lats), len(self.lons))
        self.u = np.full(shape, np.nan)
        self.v = np.full(shape, np.nan)
        ti = hours - self.h0
        li = np.searchsorted(self.lats, df["lat"].to_numpy())
        oi = np.searchsorted(self.lons, df["lon"].to_numpy())
        self.u[ti, li, oi] = df["u"].to_numpy()
        self.v[ti, li, oi] = df["v"].to_numpy()
        self.dlat = float(self.lats[1] - self.lats[0]) if len(self.lats) > 1 else 1.0
        self.dlon = float(self.lons[1] - self.lons[0]) if len(self.lons) > 1 else 1.0

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.h0 * 3600, unit="s", tz="UTC")

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp((self.h0 + self.u.shape[0] - 1) * 3600, unit="s", tz="UTC")

    def sample(self, lat: np.ndarray, lon: np.ndarray, hour: np.ndarray):
        """Wind at points (lat, lon) and fractional absolute hour. NaN outside the field."""
        fi = (lat - self.lats[0]) / self.dlat
        fj = (lon - self.lons[0]) / self.dlon
        ft = hour - self.h0
        nt, ni, nj = self.u.shape
        ok = (fi >= 0) & (fi <= ni - 1) & (fj >= 0) & (fj <= nj - 1) & (ft >= 0) & (ft <= nt - 1)
        fi = np.where(ok, fi, 0.0)
        fj = np.where(ok, fj, 0.0)
        ft = np.where(ok, ft, 0.0)
        i0 = np.minimum(np.floor(fi).astype(int), max(ni - 2, 0))
        j0 = np.minimum(np.floor(fj).astype(int), max(nj - 2, 0))
        t0 = np.minimum(np.floor(ft).astype(int), max(nt - 2, 0))
        wi, wj, wt = fi - i0, fj - j0, ft - t0
        i1 = np.minimum(i0 + 1, ni - 1)
        j1 = np.minimum(j0 + 1, nj - 1)
        t1 = np.minimum(t0 + 1, nt - 1)

        def interp(f):
            def plane(t):
                return ((1 - wi) * (1 - wj) * f[t, i0, j0] + (1 - wi) * wj * f[t, i0, j1]
                        + wi * (1 - wj) * f[t, i1, j0] + wi * wj * f[t, i1, j1])
            return (1 - wt) * plane(t0) + wt * plane(t1)

        u, v = interp(self.u), interp(self.v)
        u = np.where(ok, u, np.nan)
        v = np.where(ok, v, np.nan)
        return u, v


def _step(lat, lon, u, v, dt_h):
    lat2 = lat + v * dt_h / KM_PER_DEG
    lon2 = lon + u * dt_h / (KM_PER_DEG * np.cos(np.deg2rad(lat)))
    return lat2, lon2


def trajectories(wind: WindField, lat0, lon0, t0: pd.Timestamp, hours: int, direction: int = -1) -> np.ndarray:
    """Trace parcels from (lat0, lon0) at time t0.

    direction=-1 goes back in time, +1 forward. Returns an array of shape
    (n_parcels, hours + 1, 2) with lat/lon per hour; NaN once a parcel leaves the grid
    or the time range.
    """
    lat = np.atleast_1d(np.asarray(lat0, dtype=float)).copy()
    lon = np.atleast_1d(np.asarray(lon0, dtype=float)).copy()
    hour = float(abs_hour(t0))
    out = np.full((lat.size, hours + 1, 2), np.nan)
    out[:, 0, 0], out[:, 0, 1] = lat, lon
    d = float(direction)
    for k in range(1, hours + 1):
        u1, v1 = wind.sample(lat, lon, np.full(lat.size, hour))
        mlat, mlon = _step(lat, lon, u1, v1, 0.5 * d)
        u2, v2 = wind.sample(mlat, mlon, np.full(lat.size, hour + 0.5 * d))
        lat, lon = _step(lat, lon, u2, v2, d)
        hour += d
        out[:, k, 0], out[:, k, 1] = lat, lon
        if np.all(np.isnan(lat)):
            break
    # once NaN, stay NaN
    bad = np.isnan(out[..., 0])
    bad = np.maximum.accumulate(bad, axis=1)
    out[bad] = np.nan
    return out


def back_trajectory(wind: WindField, lat: float, lon: float, arrival: pd.Timestamp, hours: int = 72) -> pd.DataFrame:
    """One backward trajectory as a table: hours_back, time, lat, lon."""
    path = trajectories(wind, lat, lon, arrival, hours, direction=-1)[0]
    arrival = pd.Timestamp(arrival).tz_convert("UTC")
    df = pd.DataFrame({
        "hours_back": np.arange(hours + 1),
        "time": [arrival - pd.Timedelta(hours=h) for h in range(hours + 1)],
        "lat": path[:, 0],
        "lon": path[:, 1],
    })
    return df.dropna().reset_index(drop=True)


def path_length_km(traj: pd.DataFrame) -> float:
    if len(traj) < 2:
        return 0.0
    lat = traj["lat"].to_numpy()
    lon = traj["lon"].to_numpy()
    dy = np.diff(lat) * KM_PER_DEG
    dx = np.diff(lon) * KM_PER_DEG * np.cos(np.deg2rad(lat[:-1]))
    return float(np.hypot(dx, dy).sum())
