"""Tiny stand-in for xgboost, used ONLY by the synthetic pipeline test when the real
package is not installed. It checks the plumbing (shapes, files, JSON), not the model.
Contributions are zeros plus a bias column equal to the prediction, so they still sum
to the prediction like real TreeSHAP values do.
"""

import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


class DMatrix:
    def __init__(self, X, feature_names=None):
        self.X = np.asarray(X, dtype=float)


class Booster:
    def __init__(self, model=None):
        self.model = model

    def predict(self, dm, pred_contribs=False):
        p = self.model.predict(dm.X)
        if not pred_contribs:
            return p
        out = np.zeros((dm.X.shape[0], dm.X.shape[1] + 1))
        out[:, -1] = p
        return out

    def save_model(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load_model(self, path):
        with open(path, "rb") as f:
            self.model = pickle.load(f)


class XGBRegressor:
    def __init__(self, **params):
        self.model = HistGradientBoostingRegressor(max_iter=50, random_state=0)

    def fit(self, X, y):
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=float))

    def get_booster(self):
        return Booster(self.model)
