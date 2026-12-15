# cross-validation: the Model 1 vs clean labels vs clean labels + OSM features
import sys
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model2_clean_labels import common as K
from models.model2_clean_labels.common import R

from missingpaths.model.baseline import LogisticBaseline, RandomRanker
from missingpaths.model.train import LGBMRanker

OLD = R.ALL_COLS
NEW = R.ALL_COLS + K.OSM_COLS


def t(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def main():
    cfg = K.cfg()
    p = K.load("fold")
    t(f"pool {len(p['y_old']):,}; old positives {p['y_old'].sum():,}, clean {p['y_clean'].sum():,}, "
      f"contested {int(p['contested'].sum()):,}")
    rng = np.random.default_rng(42)
    y_shuf = p["y_clean"].copy()
    for f in set(p["fold"]):
        idx = np.flatnonzero((p["fold"] == f) & ~p["contested"])
        y_shuf[idx] = p["y_clean"][rng.permutation(idx)]
    rows, flat = [], []
    for f in sorted(set(p["fold"])):
        te, tr = p["fold"] == f, p["fold"] != f
        trc = tr & ~p["contested"]
        X = p["X"]
        med = X[NEW][trc].median()
        s = {"model1": LGBMRanker(cfg, 42).fit(X[OLD][tr], p["y_old"][tr]).score(X[OLD][te]),
             "clean": LGBMRanker(cfg, 42).fit(X[OLD][trc], p["y_clean"][trc]).score(X[OLD][te]),
             "clean_osm": LGBMRanker(cfg, 42).fit(X[NEW][trc], p["y_clean"][trc]).score(X[NEW][te]),
             "logistic_clean_osm": LogisticBaseline(42).fit(X[NEW][trc].fillna(med), p["y_clean"][trc]).score(X[NEW][te].fillna(med)),
             "random": RandomRanker(42).score(X[NEW][te]),
             "shuffled_clean_osm": LGBMRanker(cfg, 42).fit(X[NEW][trc], y_shuf[trc]).score(X[NEW][te])}
        for name, sc in s.items():
            rep, _ = K.score_list(p, te, sc)
            top = rep.pop("top1000")
            rows.append({"fold": f, "model": name, **rep})
            flat += [{"fold": f, "model": name, "kind": k, "n": v} for k, v in top.items()]
        t(f"{f}: " + ", ".join(f"{r['model']} {r['hits@100']}" for r in rows[-len(s):]))
    df = pd.DataFrame(rows)
    df.to_csv(K.M2 / "results" / "cv_folds.csv", index=False)
    summ = df.groupby("model").mean(numeric_only=True).round(3)
    totals = df.groupby("model")[["hits@50", "hits@100", "hits@1000", "gaps_reached@1000", "gaps_total",
                                  "courtyard_gaps@1000", "stairs_gaps@1000", "hits_joined_both_ends@1000",
                                  "hits_no_route_today@1000"]].sum().add_prefix("sum_")
    summ = summ.join(totals)
    summ.to_csv(K.M2 / "results" / "cv_summary.csv")
    comp = pd.DataFrame(flat).groupby(["model", "kind"])["n"].sum().unstack(fill_value=0)
    comp.to_csv(K.M2 / "results" / "cv_top1000_kinds.csv")
    chosen = max(["clean", "clean_osm"], key=lambda m: (summ.loc[m, "hits@100"], summ.loc[m, "PR_AUC"]))
    beats = bool(summ.loc[chosen, "hits@100"] > max(summ.loc["model1", "hits@100"],
                                                     summ.loc["logistic_clean_osm", "hits@100"]))
    shuffled_ok = bool(summ.loc["shuffled_clean_osm", "hits@100"] <= summ.loc["random", "hits@100"] + 5)
    v = {"chosen": chosen, "beats_model1_and_logistic_on_hits@100": beats, "shuffled_check_passed": shuffled_ok,
         "summary": summ.to_dict(orient="index")}
    (K.M2 / "results" / "cv_verdict.json").write_text(json.dumps(v, indent=1, default=float), encoding="utf-8")
    for m in summ.index:
        K.log(f"cv_{m}", "hits@100_mean", float(summ.loc[m, "hits@100"]), "cv_train_folds",
              f"PR-AUC {summ.loc[m, 'PR_AUC']}; hits@1000 {summ.loc[m, 'hits@1000']}; reach {summ.loc[m, 'gaps_reached@1000']}")
    print(summ.T.to_string())
    print(comp.to_string())
    t(f"chosen {chosen}; beats the Model 1 and logistic: {beats}; shuffled check passed: {shuffled_ok}")


if __name__ == "__main__":
    main()
