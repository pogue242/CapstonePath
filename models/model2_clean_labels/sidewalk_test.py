# score the sidewalk-feature model once on the four test districts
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
DONE = K.M2 / "results" / "test_side.json"


def main():
    if DONE.exists():
        raise SystemExit("test_side.json exists: scored once only")
    tr, te = K.load("fold"), K.load("test")
    trc = ~tr["contested"]
    sc = LGBMRanker(K.cfg(), 42).fit(tr["X"][COLS][trc], tr["y_clean"][trc]).score(te["X"][COLS])
    rep, order = K.score_list(te, np.ones(len(sc), bool), sc)
    o = order[:1000]
    e = te["ends"].iloc[o].reset_index(drop=True)
    pd.DataFrame({"rank": np.arange(1, len(o) + 1), "cand_id": te["ids"][o], "src": te["src"][o], "score": np.round(sc[o], 4),
                  "hit": te["y_clean"][o], "contested": te["contested"][o], "gap_id": te["fid"][o], "gap_group": te["gap_group"][o],
                  **{c: e[c].to_numpy() for c in ("x1", "y1", "x2", "y2")},
                  **{c: te["X"][c].to_numpy()[o].round(3) for c in K.SIDE_COLS}}
                 ).to_csv(K.M2 / "results" / "test_top1000_model2_clean_osm_side.csv", index=False)
    DONE.write_text(json.dumps({"model2_clean_osm_side": rep}, indent=1, default=float), encoding="utf-8")
    K.log("test_model2_clean_osm_side", "hits@100", rep["hits@100"], "test_posthoc",
          f"hits@1000 {rep['hits@1000']}; reach {rep['gaps_reached@1000']}/{rep['gaps_total']}; PR-AUC {rep['PR_AUC']:.4f}")
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
