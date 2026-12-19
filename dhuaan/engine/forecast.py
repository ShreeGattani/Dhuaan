"""Load trained models and produce forecasts with ranges and explanations."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from .. import config, storage
from .explain import explain_row, tree_shap

MODEL_PREFIX = "models"


class Forecaster:
    def __init__(self, boosters: dict, meta: dict):
        self.boosters = boosters  # horizon -> xgboost.Booster
        self.meta = meta

    @classmethod
    def load(cls, kind: str = "model") -> "Forecaster":
        """kind="model": deployment models (all seasons). kind="eval": models trained only on
        seasons before the test season, used for honest out-of-sample hindcasts."""
        import xgboost as xgb

        meta = storage.get_json(f"{MODEL_PREFIX}/meta.json")
        if meta is None:
            raise FileNotFoundError("models/meta.json missing. Train first: python -m dhuaan.cli train")
        boosters = {}
        for h in config.HORIZONS:
            raw = storage.get_bytes(f"{MODEL_PREFIX}/{kind}_h{h}.json")
            if raw is None:
                raise FileNotFoundError(f"{MODEL_PREFIX}/{kind}_h{h}.json missing")
            path = os.path.join(tempfile.gettempdir(), f"dhuaan_{kind}_h{h}.json")
            with open(path, "wb") as f:
                f.write(raw)
            b = xgb.Booster()
            b.load_model(path)
            boosters[h] = b
        return cls(boosters, meta)

    @property
    def features(self) -> list[str]:
        return self.meta["features"]

    def predict(self, rows: pd.DataFrame) -> list[dict]:
        """rows: output of features.build_row (one or more horizons). Returns one dict per row."""
        import xgboost as xgb

        out = []
        for h, group in rows.groupby("horizon"):
            b = self.boosters[int(h)]
            X = group[self.features].astype(float)
            # The model predicts the change from the issue day's PM2.5, so add that level back.
            today = X["pm25_lag1"].to_numpy()
            preds = today + b.predict(xgb.DMatrix(X, feature_names=self.features))
            contribs, bases = tree_shap(b, X)
            bases = today + bases
            q = self.meta["residual_quantiles"][str(int(h))]
            for i, (idx, row) in enumerate(group.iterrows()):
                pred = float(max(preds[i], 0.0))
                out.append({
                    "city": row["city"],
                    "target_date": pd.Timestamp(row["target_date"]).date().isoformat(),
                    "horizon": int(h),
                    "pm25": round(pred, 1),
                    "low": round(max(pred + q["q10"], 0.0), 1),
                    "high": round(pred + q["q90"], 1),
                    "band": config.aqi_band(pred),
                    "explanation": explain_row(self.features, contribs[i], bases[i], X.iloc[i], pred),
                    "inputs": {k: (None if pd.isna(row[k]) else round(float(row[k]), 2)) for k in self.features},
                })
        return out


def rows_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([r for r in rows if r is not None])
    if df.empty:
        return df
    return df.replace({None: np.nan})
