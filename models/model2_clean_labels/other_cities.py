# other Austrian cities, old vs new model
import sys
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model2_clean_labels import common as K
from models.model2_clean_labels.common import R

from missingpaths.model.baseline import LogisticBaseline, RandomRanker
from missingpaths.model.train import LGBMRanker
from missingpaths.rebuild.features import REBUILD_COLUMNS

from models.model1_ranker import map_ranker as RR
from models.model2_clean_labels.osm_features import CityOSM
from missingpaths.labels import confirmed

CITIES = ["linz", "klagenfurt", "graz", "salzburg", "innsbruck"]
DONE = K.M2 / "results" / "cities.json"


def t(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def city_pool(city, osm_cols):
    p = RR.load_pool(city, areas_prefix="city_")
    lab = pd.read_parquet(K.C.interim(city) / "candidate_labels.parquet").set_index("cand_id")
    gaps = confirmed.clean_gaps(city, confirmed.mapped_lines(city)).set_index("gap_id")
    f = K.M2 / "data" / f"osm_features_{city}.parquet"
    if f.exists():
        ex = pd.read_parquet(f)
    else:
        e = p["ends"]
        g = shapely.linestrings(np.stack([e[["x1", "y1"]].to_numpy(), e[["x2", "y2"]].to_numpy()], 1))
        ex = CityOSM(city, gaps.crs).features(g)
        ex.insert(0, "cand_id", p["ids"])
        ex.to_parquet(f, index=False)
    assert (ex["cand_id"].to_numpy() == p["ids"]).all()
    X = p["X"].copy()
    for c in osm_cols:
        X[c] = ex[c].to_numpy()
    X["d_end1"], X["d_end2"] = 0.0, X["far_end_way_m"]
    fid = lab.loc[p["ids"], "feature_id"].to_numpy(dtype=object)
    clean = pd.Series(fid).map(gaps["clean"]).fillna(False).to_numpy(dtype=bool)
    y_old = p["y"].astype(int)
    return {"ids": p["ids"], "X": X, "ends": p["ends"], "fid": fid, "y_old": y_old,
            "y_clean": ((y_old == 1) & clean).astype(int), "contested": (y_old == 1) & ~clean,
            "gap_group": pd.Series(fid).map(gaps["group"]).fillna("").to_numpy(dtype=object),
            "n_clean_gaps": int(gaps["clean"].sum()), "n_gaps": int(len(gaps))}


def main():
    if DONE.exists():
        raise SystemExit("cities.json exists: each city is scored once only")
    final = json.loads((K.M2 / "results" / "cv_side_verdict.json").read_text(encoding="utf-8"))["final"]
    osm_cols = K.SIDE_COLS if final == "clean_osm_side" else K.OSM_COLS
    new_cols = list(REBUILD_COLUMNS) + osm_cols
    v = K.load("fold")
    m = v["src"] == "map"
    mc = m & ~v["contested"]
    X = v["X"]
    med = X[new_cols][mc].median()
    cfg = K.cfg()
    models = {"old_map": (LGBMRanker(cfg, 42).fit(X[REBUILD_COLUMNS][m], v["y_old"][m]), list(REBUILD_COLUMNS)),
              "new_map": (LGBMRanker(cfg, 42).fit(X[new_cols][mc], v["y_clean"][mc]), new_cols)}
    logit = LogisticBaseline(42).fit(X[new_cols][mc].fillna(med), v["y_clean"][mc])
    t(f"trained on Vienna map candidates ({int(m.sum()):,} rows); final OSM columns {osm_cols}")
    out, rows = {"final_vienna_model": final, "osm_cols": osm_cols, "cities": {}}, []
    for city in CITIES:
        c = city_pool(city, osm_cols)
        sel = np.ones(len(c["ids"]), dtype=bool)
        scores = {name: mdl.score(c["X"][cols]) for name, (mdl, cols) in models.items()}
        scores["logistic_new"] = logit.score(c["X"][new_cols].fillna(med))
        scores["random"] = RandomRanker(42).score(c["X"])
        res = {}
        for name, sc in scores.items():
            rep, _ = K.score_list(c, sel, sc)
            res[name] = rep
            rows.append({"city": city, "model": name, **{k: v_ for k, v_ in rep.items() if k != "top1000"}})
            K.log(f"city_{city}_{name}", "hits@100", rep["hits@100"], "city_posthoc",
                  f"hits@1000 {rep['hits@1000']}; reach {rep['gaps_reached@1000']}/{c['n_clean_gaps']} clean gaps; PR-AUC {rep['PR_AUC']:.4f}")
        out["cities"][city] = {"candidates": int(len(c["ids"])), "gaps": c["n_gaps"], "clean_gaps": c["n_clean_gaps"],
                               "clean_gaps_with_candidate": int(pd.Series(c["fid"][c["y_clean"] == 1]).nunique()), "models": res}
        t(f"{city}: " + ", ".join(f"{k} {r['hits@100']}/{r['hits@1000']}" for k, r in res.items()))
    pd.DataFrame(rows).to_csv(K.M2 / "results" / "cities.csv", index=False)
    DONE.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
