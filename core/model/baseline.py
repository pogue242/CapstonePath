# random, detour and logistic regression baselines
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class RandomRanker:
    name = "random"
    trains = False

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X, y):
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return np.random.default_rng(self.seed).random(len(X))


class DetourRanker:
    name = "detour_ratio"
    trains = False

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X, y):
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        jitter = np.random.default_rng(self.seed).random(len(X)) * 1e-6
        return X["detour_capped"].to_numpy(dtype=float) + jitter


class LogisticBaseline:
    name = "logistic_regression"
    trains = True

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.pipe = None

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(class_weight="balanced", max_iter=2000,
                                                     random_state=self.seed))
        self.pipe.fit(X.to_numpy(), np.asarray(y))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.decision_function(X.to_numpy())


BASELINES = (RandomRanker, DetourRanker, LogisticBaseline)
