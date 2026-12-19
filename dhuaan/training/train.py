"""Train, validate and explain the PM2.5 forecast.

1. Evaluation: train on seasons before TEST_SEASON, score on TEST_SEASON against
   two baselines (persistence and a weather-only model without fire features).
2. SHAP: global importance on the test season (shap.TreeExplainer), plus a check
   that it matches XGBoost's built-in TreeSHAP used in Lambda.
3. Deployment: refit on every labelled season and save models + metadata.

The models predict the relative CHANGE from the issue day's PM2.5, log(target / pm25_lag1);
the forecast is pm25_lag1 times exp(that change). Chosen by leave-one-season-out on the
training seasons, not on TEST_SEASON.

Outputs (storage): models/model_h{h}.json, models/eval_h{h}.json, models/meta.json,
site-data/validation.json; local figures in docs/figures/.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .. import config, storage
from ..engine.features import ALL_FEATURES, FEATURE_GROUPS, NO_FIRE_FEATURES
from ..engine.explain import FEATURE_LABELS, to_ugm3
from .build_dataset import DATASET_KEY

PARAMS = dict(
    n_estimators=500,
    learning_rate=0.04,
    max_depth=4,
    min_child_weight=4,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=2.0,
    objective="reg:absoluteerror",
    tree_method="hist",
    random_state=42,
)
SPIKE = 120.0  # µg/m³: start of "Very poor" in India's AQI


def _fit(X: pd.DataFrame, y: pd.Series):
    """Fit the relative change from the issue day's PM2.5, not the level."""
    import xgboost as xgb

    model = xgb.XGBRegressor(**PARAMS)
    model.fit(X.astype(float), np.log(y / X["pm25_lag1"]).astype(float))
    return model


def _predict(model, X: pd.DataFrame) -> np.ndarray:
    return X["pm25_lag1"].to_numpy(float) * np.exp(model.predict(X.astype(float)))


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    actual_spike, pred_spike = y > SPIKE, p > SPIKE
    tp = int((actual_spike & pred_spike).sum())
    return {
        "mae": round(float(np.mean(np.abs(err))), 1),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 1),
        "r2": round(1 - ss_res / ss_tot, 3) if ss_tot > 0 else None,
        "spike_precision": round(tp / pred_spike.sum(), 2) if pred_spike.sum() else None,
        "spike_recall": round(tp / actual_spike.sum(), 2) if actual_spike.sum() else None,
        "n": int(len(y)),
    }


def _save_booster(model, key: str) -> None:
    path = os.path.join(tempfile.gettempdir(), os.path.basename(key))
    model.get_booster().save_model(path)
    with open(path, "rb") as f:
        storage.put_bytes(key, f.read(), "application/json")


def train() -> dict:
    df = storage.get_table(DATASET_KEY)
    if df is None:
        raise FileNotFoundError("No dataset. Run: python -m dhuaan.cli build-dataset")
    df["target_date"] = pd.to_datetime(df["target_date"])
    labelled = df[df["pm25"].notna()].copy()
    test_season = config.TEST_SEASON
    train_mask = labelled["season"] < test_season
    test_mask = labelled["season"] == test_season
    if not train_mask.any() or not test_mask.any():
        raise ValueError(f"Need labelled data before and in TEST_SEASON={test_season}")

    results, series, residual_q, shap_global = {}, {}, {}, {}
    eval_models = {}
    for h in config.HORIZONS:
        tr = labelled[train_mask & (labelled["horizon"] == h)]
        te = labelled[test_mask & (labelled["horizon"] == h)].sort_values(["city", "target_date"])
        y = te["pm25"].to_numpy()

        full = _fit(tr[ALL_FEATURES], tr["pm25"])
        no_fire = _fit(tr[NO_FIRE_FEATURES], tr["pm25"])
        p_persist = te["pm25_lag1"].to_numpy()  # "tomorrow = today"
        p_full = _predict(full, te[ALL_FEATURES])
        p_nofire = _predict(no_fire, te[NO_FIRE_FEATURES])

        m = {
            "dhuaan": _metrics(y, p_full),
            "weather_only": _metrics(y, p_nofire),
            "persistence": _metrics(y, p_persist),
        }
        m["improvement_vs_weather_only_pct"] = round(100 * (1 - m["dhuaan"]["mae"] / m["weather_only"]["mae"]), 1)
        m["improvement_vs_persistence_pct"] = round(100 * (1 - m["dhuaan"]["mae"] / m["persistence"]["mae"]), 1)
        results[str(h)] = m
        resid = y - p_full
        residual_q[str(h)] = {"q10": round(float(np.quantile(resid, 0.1)), 1),
                              "q90": round(float(np.quantile(resid, 0.9)), 1)}
        series[str(h)] = {
            city: {
                "dates": g["target_date"].dt.strftime("%Y-%m-%d").tolist(),
                "actual": g["pm25"].round(1).tolist(),
                "dhuaan": np.round(p_full[te.index.get_indexer(g.index)], 1).tolist(),
                "weather_only": np.round(p_nofire[te.index.get_indexer(g.index)], 1).tolist(),
                "persistence": g["pm25_lag1"].round(1).tolist(),
            }
            for city, g in te.groupby("city")
        }
        shap_global[str(h)] = _shap_summary(full, te[ALL_FEATURES].astype(float), h)
        eval_models[h] = full
        print(f"h={h}: MAE dhuaan {m['dhuaan']['mae']} | weather-only {m['weather_only']['mae']} "
              f"| persistence {m['persistence']['mae']}  ({m['improvement_vs_weather_only_pct']}% better than weather-only)")

    # Deployment models: every labelled season.
    for h in config.HORIZONS:
        allh = labelled[labelled["horizon"] == h]
        _save_booster(_fit(allh[ALL_FEATURES], allh["pm25"]), f"models/model_h{h}.json")
        _save_booster(eval_models[h], f"models/eval_h{h}.json")

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": "log(pm25 / pm25_lag1)",
        "features": ALL_FEATURES,
        "feature_labels": FEATURE_LABELS,
        "feature_groups": FEATURE_GROUPS,
        "train_seasons": sorted(int(s) for s in labelled.loc[train_mask, "season"].unique()),
        "test_season": test_season,
        "deploy_seasons": sorted(int(s) for s in labelled["season"].unique()),
        "residual_quantiles": residual_q,
        "metrics": results,
        "params": PARAMS,
    }
    storage.put_json("models/meta.json", meta)
    validation = {"metrics": results, "series": series, "shap_global": shap_global,
                  "test_season": test_season, "spike_threshold": SPIKE,
                  "generated_at": meta["trained_at"]}
    from ..publish import publish_site_json

    publish_site_json("validation.json", validation)
    print(json.dumps(results, indent=2))
    return meta


def _shap_summary(model, X: pd.DataFrame, h: int) -> list[dict]:
    """Mean |SHAP| per feature on the test season (+ a figure for the README)."""
    import xgboost as xgb

    booster = model.get_booster()
    builtin = booster.predict(xgb.DMatrix(X, feature_names=list(X.columns)), pred_contribs=True)
    builtin, bias = builtin[:, :-1], builtin[:, -1]
    values = builtin
    try:
        import shap

        values = shap.TreeExplainer(model).shap_values(X)
        diff = float(np.max(np.abs(values - builtin)))
        print(f"  shap.TreeExplainer vs XGBoost TreeSHAP max difference: {diff:.4f}")
        _shap_figure(to_ugm3(values, bias, X["pm25_lag1"].to_numpy())[0], X, h)
    except ImportError:
        print("  (shap not installed: using XGBoost's built-in TreeSHAP only)")
    values = to_ugm3(values, bias, X["pm25_lag1"].to_numpy())[0]  # log ratio -> µg/m³
    imp = np.abs(values).mean(axis=0)
    order = np.argsort(-imp)
    return [{"feature": X.columns[i], "label": FEATURE_LABELS.get(X.columns[i], X.columns[i]),
             "mean_abs_shap": round(float(imp[i]), 2)} for i in order]


def _shap_figure(values, X, h):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        out = config.ROOT / "docs" / "figures"
        out.mkdir(parents=True, exist_ok=True)
        shap.summary_plot(values, X.rename(columns=FEATURE_LABELS), show=False, max_display=12)
        plt.xlabel("Effect on the forecast (µg/m³)")
        plt.title(f"Change from today's PM2.5, {24 * h} h ahead")
        plt.tight_layout()
        plt.savefig(out / f"shap_summary_h{h}.png", dpi=160)
        plt.close("all")
    except Exception as exc:  # figures are a nice-to-have
        print(f"  could not draw SHAP figure: {exc}")
