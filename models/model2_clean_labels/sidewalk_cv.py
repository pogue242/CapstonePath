# cross-validation with the sidewalk feature added
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model2_clean_labels import common as K
from models.model2_clean_labels.common import R

from missingpaths.model.train import LGBMRanker

COLS = R.ALL_COLS + K.SIDE_COLS


def main():
    cfg = K.cfg()
    p = K.load("fold")
    rng = np.random.default_rng(42)
    y_shuf = p["y_clean"].copy()
    for f in sorted(set(p["fold"])):
        idx = np.flatnonzero((p["fold"] == f) & ~p["contested"])
        y_shuf[idx] = p["y_clean"][rng.permutation(idx)]
    rows, flat = [], []
    for f in sorted(set(p["fold"])):
        te, tr = p["fold"] == f, p["fold"] != f
        trc = tr & ~p["contested"]
        X = p["X"]
        s = {"clean_osm_side": LGBMRanker(cfg, 42).fit(X[COLS][trc], p["y_clean"][trc]).score(X[COLS][te]),
             "shuffled_clean_osm_side": LGBMRanker(cfg, 42).fit(X[COLS][trc], y_shuf[trc]).score(X[COLS][te])}
        for name, sc in s.items():
            rep, _ = K.score_list(p, te, sc)
            top = rep.pop("top1000")
            rows.append({"fold": f, "model": name, **rep})
            flat += [{"fold": f, "model": name, "kind": k, "n": v} for k, v in top.items()]
        print(f, [(r["model"], r["hits@100"]) for r in rows[-2:]], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(K.M2 / "results" / "cv_side_folds.csv", index=False)
    pd.DataFrame(flat).groupby(["model", "kind"])["n"].sum().unstack(fill_value=0).to_csv(K.M2 / "results" / "cv_side_top1000_kinds.csv")
    old = pd.read_csv(K.M2 / "results" / "cv_folds.csv")
    both = pd.concat([old, df]).groupby("model").mean(numeric_only=True).round(3)
    a, b = both.loc["clean_osm_side"], both.loc["clean_osm"]
    side_wins = bool((a["hits@100"], a["PR_AUC"]) > (b["hits@100"], b["PR_AUC"]))
    v = {"final": "clean_osm_side" if side_wins else "clean_osm", "side_wins": side_wins,
         "shuffled_side_ok": bool(both.loc["shuffled_clean_osm_side", "hits@100"] <= both.loc["random", "hits@100"] + 5),
         "summary": both.to_dict(orient="index")}
    (K.M2 / "results" / "cv_side_verdict.json").write_text(json.dumps(v, indent=1, default=float), encoding="utf-8")
    for m in ("clean_osm_side", "shuffled_clean_osm_side"):
        K.log(f"cv_{m}", "hits@100_mean", float(both.loc[m, "hits@100"]), "cv_train_folds",
              f"PR-AUC {both.loc[m, 'PR_AUC']}; hits@1000 {both.loc[m, 'hits@1000']}; reach {both.loc[m, 'gaps_reached@1000']}")
    print(both[["hits@50", "hits@100", "hits@1000", "PR_AUC", "gaps_reached@1000", "hits_joined_both_ends@1000"]].to_string())
    print(json.dumps({k: v[k] for k in ("final", "side_wins", "shuffled_side_ok")}))


if __name__ == "__main__":
    main()
