# score the chosen model once on the four test districts
import sys
from pathlib import Path
import json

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
DONE = K.M2 / "results" / "test.json"


def main():
    if DONE.exists():
        raise SystemExit("test.json exists: the recount is done once only")
    v = json.loads((K.M2 / "results" / "cv_verdict.json").read_text(encoding="utf-8"))
    chosen = v["chosen"]
    cols = NEW if chosen == "clean_osm" else OLD
    cfg = K.cfg()
    tr, te = K.load("fold"), K.load("test")
    trc = ~tr["contested"]
    med = tr["X"][NEW][trc].median()
    saved = pd.read_parquet(K.C.interim("vienna") / f"test_scores_map_plus_photo_{K.RUN}.parquet").drop_duplicates(["cand_id", "src"])
    s_saved = saved.set_index(["cand_id", "src"])["score"].reindex(pd.MultiIndex.from_arrays([te["ids"], te["src"]])).to_numpy()
    s = {f"model2_{chosen}": LGBMRanker(cfg, 42).fit(tr["X"][cols][trc], tr["y_clean"][trc]).score(te["X"][cols]),
         "model1_saved_scores": np.nan_to_num(s_saved.astype(float), nan=-1.0),
         "model1_refit": LGBMRanker(cfg, 42).fit(tr["X"][OLD], tr["y_old"]).score(te["X"][OLD]),
         "logistic_clean_osm": LogisticBaseline(42).fit(tr["X"][NEW][trc].fillna(med), tr["y_clean"][trc]).score(te["X"][NEW].fillna(med)),
         "random": RandomRanker(42).score(te["X"])}
    sel = np.ones(len(te["y_old"]), dtype=bool)
    out = {"note": "spent districts (Favoriten, Innere Stadt, Mariahilf, Simmering): like-for-like recount, not a fresh test",
           "chosen_by_cv": chosen, "pool": int(len(sel)), "confirmed_candidates": int(te["y_clean"].sum()), "models": {}}
    for name, sc in s.items():
        rep, order = K.score_list(te, sel, sc)
        out["models"][name] = rep
        e = te["ends"].iloc[order[:1000]].reset_index(drop=True)
        pd.DataFrame({"rank": np.arange(1, len(e) + 1), "cand_id": te["ids"][order[:1000]], "src": te["src"][order[:1000]],
                      "score": np.round(sc[order[:1000]], 4), "hit": te["y_clean"][order[:1000]],
                      "contested": te["contested"][order[:1000]], "gap_id": te["fid"][order[:1000]],
                      "gap_group": te["gap_group"][order[:1000]], **{c: e[c].to_numpy() for c in ("x1", "y1", "x2", "y2")},
                      **{c: te["X"][c].to_numpy()[order[:1000]].round(3) for c in K.OSM_COLS}}
                     ).to_csv(K.M2 / "results" / f"test_top1000_{name}.csv", index=False)
        K.log(f"test_{name}", "hits@100", rep["hits@100"], "test_posthoc",
              f"hits@1000 {rep['hits@1000']}; reach {rep['gaps_reached@1000']}/{rep['gaps_total']}; PR-AUC {rep['PR_AUC']:.4f}")
    DONE.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
