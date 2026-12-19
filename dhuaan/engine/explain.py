"""SHAP explanations for the XGBoost forecast.

XGBoost ships an exact TreeSHAP implementation (`pred_contribs=True`), which is the
same algorithm as `shap.TreeExplainer` for tree models. Using it in Lambda avoids
packaging the `shap` library; the training script uses `shap` itself for plots and
checks that both agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURE_GROUPS, FIRE_FEATURES

FEATURE_LABELS = {
    "pm25_lag1": "PM2.5 on the issue day",
    "pm25_lag2": "PM2.5 the day before",
    "blh_mean": "Average mixing height",
    "blh_min": "Lowest mixing height",
    "wind10_mean": "Surface wind speed",
    "rh_mean": "Humidity",
    "t2m_min": "Night-time temperature",
    "t2m_mean": "Average temperature",
    "precip_sum": "Rain",
    "doy": "Day of the season",
    "weekday": "Day of the week",
    "traj_fire_count": "Fires along the air's path",
    "traj_frp_log": "Fire intensity along the path",
    "traj_punjab_frac": "Time the air spent over Punjab/Haryana",
    "region_fires_48h": "Punjab/Haryana fires, last 48 h",
}


def tree_shap(booster, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (contributions n x f, base value n) using XGBoost's built-in TreeSHAP."""
    import xgboost as xgb

    dm = xgb.DMatrix(X, feature_names=list(X.columns))
    contribs = booster.predict(dm, pred_contribs=True)
    return contribs[:, :-1], contribs[:, -1]


def to_ugm3(contribs: np.ndarray, bases: np.ndarray, today: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert log-ratio SHAP values to µg/m³. Returns (contributions, base values, predictions).

    The model predicts log(target / today's PM2.5). Each row's total change is split between
    features in proportion to their log contributions, so base + contributions = prediction.
    """
    total = contribs.sum(axis=1)
    base = today * np.exp(bases)
    pred = base * np.exp(total)
    small = np.abs(total) < 1e-6
    scale = np.where(small, base, (pred - base) / np.where(small, 1.0, total))
    return contribs * scale[:, None], base, pred


def explain_row(features: list[str], contrib: np.ndarray, base: float, values: pd.Series, pred: float) -> dict:
    """Package one prediction's SHAP values for the UI and the agent."""
    per_feature = sorted(
        (
            {"feature": f, "label": FEATURE_LABELS.get(f, f), "value": _num(values[f]),
             "contribution": round(float(c), 1)}
            for f, c in zip(features, contrib)
        ),
        key=lambda d: -abs(d["contribution"]),
    )
    groups = []
    for name, cols in FEATURE_GROUPS.items():
        total = float(sum(c for f, c in zip(features, contrib) if f in cols))
        groups.append({"group": name, "contribution": round(total, 1)})
    groups.sort(key=lambda d: -abs(d["contribution"]))
    fire = float(sum(c for f, c in zip(features, contrib) if f in FIRE_FEATURES))
    return {
        "base_value": round(float(base), 1),
        "prediction": round(float(pred), 1),
        "groups": groups,
        "features": per_feature,
        # How much fire features push PM2.5 above the issue day's level, as a share of the forecast.
        # Smoke already in today's reading is not counted.
        # A model-estimated contribution, not a measured source apportionment.
        "fire_share": round(max(0.0, fire) / pred, 3) if pred > 0 else 0.0,
    }


def _num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 2)
