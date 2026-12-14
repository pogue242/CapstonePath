# LightGBM ranker, cross-validation and the shuffled-label check
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from missingpaths.features import guard
from missingpaths.model import metrics


@dataclass
class Pool:
    X: pd.DataFrame
    y: np.ndarray
    fold: np.ndarray
    ends: pd.DataFrame
    strata: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        guard.assert_clean(self.X.columns)
        assert len(self.X) == len(self.y) == len(self.fold) == len(self.ends)


class LGBMRanker:
    name = "lightgbm"
    trains = True

    def __init__(self, params: dict, seed: int = 42):
        self.params = dict(params)
        self.seed = seed
        self.model = None

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        p = dict(self.params)
        spw = p.pop("scale_pos_weight", "auto")
        if spw == "auto":
            pos = max(int(np.sum(y)), 1)
            spw = (len(y) - pos) / pos
        self.model = lgb.LGBMClassifier(
            objective="binary", random_state=self.seed, n_jobs=-1, verbose=-1,
            scale_pos_weight=float(spw), colsample_bytree=p.pop("feature_fraction", 1.0),
            deterministic=True, force_row_wise=True, **p)
        self.model.fit(X, np.asarray(y))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


def cross_validate(method_factory, pool: Pool, radius: float, k: int = 50,
                   ks=(10, 25, 50, 100), y_train: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    ytr_all = pool.y if y_train is None else y_train
    for f in sorted(pd.unique(pool.fold)):
        te = pool.fold == f
        tr = ~te
        m = method_factory()
        m.fit(pool.X[tr], ytr_all[tr])
        s = m.score(pool.X[te])
        rep = metrics.ranking_report(pool.ends[te], s, pool.y[te], radius, ks,
                                     None if pool.strata is None else pool.strata[te])
        rep["fold"] = f
        rep["n_pos_pool"] = int(pool.y[te].sum())
        rep["n_pool"] = int(te.sum())
        rows.append(rep)
    return pd.DataFrame(rows)


def sample_configs(space: dict, n: int, seed: int) -> list[dict]:
    keys = sorted(space)
    grid = list(itertools.product(*[space[k] for k in keys]))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(grid), size=min(n, len(grid)), replace=False)
    return [dict(zip(keys, grid[i])) for i in idx]


def lgbm_search(pool: Pool, space: dict, n_configs: int, seed: int, radius: float,
                k: int = 50, log=None) -> tuple[dict, pd.DataFrame]:
    rows = []
    for i, cfg in enumerate(sample_configs(space, n_configs, seed)):
        cv = cross_validate(lambda: LGBMRanker(cfg, seed), pool, radius)
        r = {"config_id": i, **cfg, f"cv_P@{k}": cv[f"P@{k}"].mean(), "cv_PR_AUC": cv["PR_AUC"].mean(),
             f"cv_P@{k}_sd": cv[f"P@{k}"].std()}
        rows.append(r)
        if log:
            log(r)
    res = pd.DataFrame(rows).sort_values([f"cv_P@{k}", "cv_PR_AUC"], ascending=False, kind="stable")
    best = {kk: res.iloc[0][kk] for kk in space}
    best = {kk: (v.item() if hasattr(v, "item") else v) for kk, v in best.items()}
    return best, res


def shuffled_label_check(pool: Pool, method_factory, radius: float, seed: int,
                         random_p50: float, tolerance: float = 0.05, k: int = 50) -> dict:
    rng = np.random.default_rng(seed)
    y_perm = pool.y.copy()
    for f in pd.unique(pool.fold):
        idx = np.flatnonzero(pool.fold == f)
        y_perm[idx] = pool.y[rng.permutation(idx)]
    cv = cross_validate(method_factory, pool, radius, y_train=y_perm)
    p = float(cv[f"P@{k}"].mean())
    return {"shuffled_cv_P@50": p, "random_cv_P@50": random_p50, "tolerance": tolerance,
            "passed": bool(p <= random_p50 + tolerance), "per_fold": cv[f"P@{k}"].tolist()}


def oof_scores(method_factory, pool: Pool) -> np.ndarray:
    out = np.zeros(len(pool.y))
    for f in pd.unique(pool.fold):
        te = pool.fold == f
        m = method_factory().fit(pool.X[~te], pool.y[~te])
        out[te] = m.score(pool.X[te])
    return out


@dataclass
class FrozenModel:
    ranker: LGBMRanker
    calibrator: IsotonicRegression
    features: list[str]
    params: dict
    model_hash: str

    def score(self, X: pd.DataFrame) -> np.ndarray:
        guard.assert_clean(X.columns)
        return self.ranker.score(X[self.features])

    def probability(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict(self.score(X))


def freeze(pool: Pool, params: dict, seed: int) -> FrozenModel:
    oof = oof_scores(lambda: LGBMRanker(params, seed), pool)
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, pool.y)
    ranker = LGBMRanker(params, seed).fit(pool.X, pool.y)
    feats = list(pool.X.columns)
    h = hashlib.sha256()
    h.update(ranker.model.booster_.model_to_string().encode())
    h.update(json.dumps({"features": feats, "params": params}, sort_keys=True, default=str).encode())
    return FrozenModel(ranker, cal, feats, params, h.hexdigest()[:16])
