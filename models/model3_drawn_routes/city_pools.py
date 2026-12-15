# shared code for the cities runs: Vienna and city pools in one shape
import json
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model2_clean_labels import common as K
from models.model2_clean_labels.common import R
from models.model2_clean_labels import other_cities as CI

OLD = list(R.ALL_COLS)
NEW = list(R.ALL_COLS) + K.OSM_COLS
MAP_NEW = list(CI.REBUILD_COLUMNS) + K.OSM_COLS
TRAIN_CITIES = ["graz", "klagenfurt", "salzburg", "innsbruck"]
RES = K.M2 / "results"
SEED = 42


def t(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def city(name):
    c = CI.city_pool(name, K.OSM_COLS)
    X = c["X"].copy()
    for col in NEW:
        if col not in X:
            X[col] = np.nan
    X["src_P_trace"], X["src_P_conn"] = 0.0, 0.0
    c["X"] = X[NEW]
    sp = pd.read_parquet(K.M2 / "data" / "cities" / f"split_{name}.parquet").set_index("cand_id")
    c["role"] = sp.loc[c["ids"], "role"].to_numpy(dtype=object)
    c["in_buffer"] = sp.loc[c["ids"], "in_buffer"].to_numpy(dtype=bool)
    c["city"] = np.full(len(c["ids"]), name, dtype=object)
    c["src"] = np.full(len(c["ids"]), "map", dtype=object)
    return c


def vienna(prefix):
    v = K.load(prefix)
    v["city"] = np.full(len(v["ids"]), "vienna", dtype=object)
    return v


def rows(c, mask):
    return {"X": c["X"][mask], "y": c["y_clean"][mask], "city": c["city"][mask]}


def stack(parts):
    X = pd.concat([p["X"] for p in parts], ignore_index=True)
    y = np.concatenate([p["y"] for p in parts])
    cty = np.concatenate([p["city"] for p in parts])
    return X, y, cty


def weights(y, cty, variant):
    w = np.ones(len(y))
    if variant == "a":
        return w
    pos = (y == 1) & (cty != "vienna")
    counts = pd.Series(cty[pos]).value_counts()
    share = counts.sum() / len(counts)
    for c, n in counts.items():
        w[pos & (cty == c)] = share / n
    return w


class WLGBM:

    def __init__(self, cfg=None):
        self.r = CI.LGBMRanker(cfg or K.cfg(), SEED)

    def fit(self, X, y, w=None):
        if w is None:
            return self.r.fit(X, y) and self
        import lightgbm as lgb
        p = dict(self.r.params)
        spw = p.pop("scale_pos_weight", "auto")
        if spw == "auto":
            pos = float(np.sum(w[y == 1]))
            spw = float(np.sum(w[y == 0])) / max(pos, 1.0)
        self.r.model = lgb.LGBMClassifier(objective="binary", random_state=SEED, n_jobs=-1, verbose=-1,
                                          scale_pos_weight=float(spw), colsample_bytree=p.pop("feature_fraction", 1.0),
                                          deterministic=True, force_row_wise=True, **p)
        self.r.model.fit(X, np.asarray(y), sample_weight=w)
        return self

    def score(self, X):
        return self.r.score(X)


def pool_like(parts):
    keys = ["ids", "fid", "y_old", "y_clean", "contested", "gap_group", "city", "src"]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out["X"] = pd.concat([p["X"] for p in parts], ignore_index=True)
    out["ends"] = pd.concat([p["ends"] for p in parts], ignore_index=True)
    return out


def sub(c, mask):
    out = {k: (c[k][mask] if isinstance(c[k], np.ndarray) else c[k]) for k in c}
    out["X"] = c["X"][mask].reset_index(drop=True)
    out["ends"] = c["ends"][mask].reset_index(drop=True)
    return out


def ranked_list(pool, s, k_max=1000):
    order = R.metrics.nms_order(pool["ends"].reset_index(drop=True), s, R.RADIUS)
    e = pool["ends"].iloc[order]
    blocks_xy = ((e["x1"] + e["x2"]) / 2).to_numpy(), ((e["y1"] + e["y2"]) / 2).to_numpy()
    return order, pool["y_clean"][order], blocks_xy, pool["fid"][order]


def dump(name, obj):
    (RES / name).write_text(json.dumps(obj, indent=1, default=float, ensure_ascii=False), encoding="utf-8")


def block_labels(city, bx, by, km=1000.0):
    return np.char.add(np.char.add(np.asarray(city, dtype=str), ":"),
                       np.char.add(np.char.add(np.floor(bx / km).astype(int).astype(str), "_"),
                                   np.floor(by / km).astype(int).astype(str)))


def boot_diff(sections_a, sections_b, k, reps=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    allb = np.unique(np.concatenate([b for b, _ in sections_a + sections_b]))

    def hits(sections, mult):
        tot = 0
        for b, y in sections:
            m = mult.reindex(b).fillna(0).astype(int).to_numpy()
            tot += int(np.repeat(y, m)[:k].sum())
        return tot

    d = np.empty(reps)
    for r in range(reps):
        mult = pd.Series(rng.choice(allb, size=len(allb), replace=True)).value_counts()
        d[r] = hits(sections_a, mult) - hits(sections_b, mult)
    lo, hi = np.percentile(d, [2.5, 97.5])
    point = sum(int(y[:k].sum()) for _, y in sections_a) - sum(int(y[:k].sum()) for _, y in sections_b)
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi), "reps": reps}


def section(pool, s, k_reach):
    order = R.metrics.nms_order(pool["ends"].reset_index(drop=True), s, R.RADIUS)
    e = pool["ends"].iloc[order]
    y = pool["y_clean"][order].astype(int)
    b = block_labels(pool["city"][order], ((e["x1"] + e["x2"]) / 2).to_numpy(), ((e["y1"] + e["y2"]) / 2).to_numpy())
    fid = pool["fid"][order]
    rep = {f"hits@{k}": int(y[:k].sum()) for k in (50, 100, 500, 1000)}
    rep[f"reach@{k_reach}"] = int(pd.Series(fid[:k_reach][y[:k_reach] == 1]).nunique())
    rep["PR_AUC"] = R.metrics.average_precision(y)
    rep["gaps_with_candidate"] = int(pd.Series(pool["fid"][pool["y_clean"] == 1]).nunique())
    return rep, (b, y), order
