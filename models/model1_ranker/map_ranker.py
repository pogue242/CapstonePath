# cross-validate the map ranker against the baselines
from pathlib import Path
import json
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from missingpaths import setup_environment
import numpy as np
import pandas as pd

from missingpaths import config
from missingpaths.model import metrics
from missingpaths.model.baseline import DetourRanker, LogisticBaseline, RandomRanker
from missingpaths.model.train import LGBMRanker
from missingpaths.rebuild import common as C
from missingpaths.rebuild.features import REBUILD_COLUMNS, assert_clean

CONFIGS = [
    {"num_leaves": 63, "learning_rate": 0.03, "n_estimators": 400, "min_child_samples": 100,
     "feature_fraction": 0.8, "scale_pos_weight": "auto"},
    {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 400, "min_child_samples": 50,
     "feature_fraction": 0.8, "scale_pos_weight": "auto"},
    {"num_leaves": 15, "learning_rate": 0.05, "n_estimators": 300, "min_child_samples": 100,
     "feature_fraction": 0.8, "scale_pos_weight": 20},
    {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 200, "min_child_samples": 50,
     "feature_fraction": 0.6, "scale_pos_weight": 5},
]
GROUPS = ["footpath", "estate_passage", "historic_passage", "stairs", "other"]
RADIUS = config.locked()["nms_endpoint_distance_m"]


START = time.time()


def t(msg):
    print(f"[{time.time() - START:7.0f}s] {msg}", flush=True)


def load_pool(city, areas_prefix="fold", feature_cols=None):
    X = pd.read_parquet(C.interim(city) / "candidate_features.parquet")
    lab = pd.read_parquet(C.interim(city) / "candidate_labels.parquet").set_index("cand_id")
    sp = pd.read_parquet(C.interim(city) / "candidate_split.parquet").set_index("cand_id")
    cands = pd.read_parquet(C.interim(city) / "candidates.parquet", columns=["cand_id", "x1", "y1", "x2", "y2"]).set_index("cand_id")
    ids = X.index
    area = sp.loc[ids, "area"].astype(str)
    lb = lab.loc[ids, "label"]
    keep = area.str.startswith(areas_prefix).to_numpy() & lb.isin(["positive", "negative"]).to_numpy()
    ids = ids[keep]
    pool = {
        "ids": ids.to_numpy(),
        "X": X.loc[ids, feature_cols or REBUILD_COLUMNS],
        "y": (lab.loc[ids, "label"] == "positive").to_numpy().astype(int),
        "fold": sp.loc[ids, "area"].astype(str).to_numpy(),
        "group": lab.loc[ids, "pos_cls"].fillna("").to_numpy(dtype=object),
        "ends": cands.loc[ids, ["x1", "y1", "x2", "y2"]].reset_index(drop=True),
        "n_ignored": int((area.str.startswith(areas_prefix) & (lb == "ignore")).sum()),
    }
    assert_clean(pool["X"].columns)
    return pool


def evaluate(scores, pool, te):
    ends = pool["ends"][te].reset_index(drop=True)
    y = pool["y"][te]
    rep = metrics.ranking_report(ends, scores, y, RADIUS)
    grp = pool["group"][te]
    for g in GROUPS:
        m = (y == 0) | (grp == g)
        if (grp[m] == g).sum() == 0:
            continue
        r = metrics.ranking_report(ends[m].reset_index(drop=True), scores[m], y[m], RADIUS, ks=(50,))
        rep[f"P@50_{g}"] = r["P@50"]
        rep[f"PR_AUC_{g}"] = r["PR_AUC"]
    return rep


def cv(method_factory, pool, name, y_train=None):
    rows = []
    oof = np.full(len(pool["y"]), np.nan)
    ytr = pool["y"] if y_train is None else y_train
    for f in sorted(set(pool["fold"])):
        te = pool["fold"] == f
        m = method_factory()
        m.fit(pool["X"][~te], ytr[~te])
        s = m.score(pool["X"][te])
        oof[te] = s
        rep = evaluate(s, pool, te)
        rep.update(fold=f, method=name, n_pool=int(te.sum()), n_pos=int(pool["y"][te].sum()))
        rows.append(rep)
    return pd.DataFrame(rows), oof


def run_cv(city="vienna"):
    pool = load_pool(city)
    t(f"pool {len(pool['y']):,} rows, {int(pool['y'].sum()):,} positives, {pool['n_ignored']:,} ignored; "
      f"positives by group {pd.Series(pool['group'][pool['y'] == 1]).value_counts().to_dict()}")
    res = []
    for name, fac in (("random", lambda: RandomRanker(42)), ("detour_ratio", lambda: DetourRanker(42)),
                      ("logistic_regression", lambda: LogisticBaseline(42))):
        r, _ = cv(fac, pool, name)
        res.append(r)
        t(f"{name}: P@50 {r['P@50'].mean():.3f} PR-AUC {r['PR_AUC'].mean():.4f}")
    best, best_key, oof_best = None, None, None
    for i, cfg in enumerate(CONFIGS):
        r, oof = cv(lambda: LGBMRanker(cfg, 42), pool, f"lightgbm_cfg{i}")
        res.append(r)
        key = (r["P@50"].mean(), r["PR_AUC"].mean())
        t(f"lightgbm cfg{i}: P@50 {key[0]:.3f} PR-AUC {key[1]:.4f}")
        if best_key is None or key > best_key:
            best, best_key, oof_best = i, key, oof
    rng = np.random.default_rng(42)
    y_perm = pool["y"].copy()
    for f in set(pool["fold"]):
        idx = np.flatnonzero(pool["fold"] == f)
        y_perm[idx] = pool["y"][rng.permutation(idx)]
    r, _ = cv(lambda: LGBMRanker(CONFIGS[best], 42), pool, "lightgbm_shuffled_labels", y_train=y_perm)
    res.append(r)
    allr = pd.concat(res, ignore_index=True)
    allr.to_csv(C.tables() / f"{city}_ranker_cv_per_fold.csv", index=False)
    summ = allr.groupby("method").mean(numeric_only=True).round(4)
    summ.to_csv(C.tables() / f"{city}_ranker_cv_summary.csv")
    rand_p = float(summ.loc["random", "P@50"])
    shuf_p = float(summ.loc["lightgbm_shuffled_labels", "P@50"])
    chosen = f"lightgbm_cfg{best}"
    strongest_base = summ.loc[["random", "detour_ratio", "logistic_regression"], "P@50"].idxmax()
    verdict = {
        "chosen_config": CONFIGS[best], "chosen": chosen,
        "cv_P@50": float(summ.loc[chosen, "P@50"]), "cv_PR_AUC": float(summ.loc[chosen, "PR_AUC"]),
        "strongest_baseline": strongest_base, "baseline_P@50": float(summ.loc[strongest_base, "P@50"]),
        "baseline_PR_AUC": float(summ.loc[strongest_base, "PR_AUC"]),
        "random_P@50": rand_p, "shuffled_P@50": shuf_p, "shuffled_check_passed": bool(shuf_p <= rand_p + 0.05),
        "first_study_real_gap_P@50": 0.024,
        "pool_rows": int(len(pool["y"])), "pool_positives": int(pool["y"].sum()), "ignored": pool["n_ignored"],
        "per_group": {g: {"model": float(summ.loc[chosen].get(f"P@50_{g}", np.nan)),
                          "logistic": float(summ.loc["logistic_regression"].get(f"P@50_{g}", np.nan)),
                          "random": float(summ.loc["random"].get(f"P@50_{g}", np.nan))} for g in GROUPS},
    }
    C.write_json(C.tables() / f"{city}_ranker_cv_verdict.json", verdict)
    pd.DataFrame({"cand_id": pool["ids"], "fold": pool["fold"], "y": pool["y"], "group": pool["group"],
                  "oof_score": oof_best}).to_parquet(C.interim(city) / "oof_map_scores.parquet")
    for name in summ.index:
        C.log("ranker_cv", "cv_P@50", float(summ.loc[name, "P@50"]), area=city, split="cv_train_folds",
              note=f"{name}; PR-AUC {summ.loc[name, 'PR_AUC']}; real gaps only")
    t(json.dumps(verdict, indent=1, default=str))


if __name__ == "__main__":
    setup_environment()
    step, city = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "vienna")
    {"cv": run_cv}[step](city)
