# what the final model's first 1,000 in Vienna's test districts are
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import pool as Q
from models.model3_drawn_routes import choose as V
from models.model3_drawn_routes.pool import K, N

RUN = "final"
KS = (50, 100, 500, 1000)
TEST_DISTRICTS = ("Favoriten", "Innere Stadt", "Mariahilf", "Simmering")


def kinds(X, hit, contested):
    pc, ac = X["osm_private_cov"].to_numpy(), X["osm_any_cov"].to_numpy()
    return np.select([hit, contested & (pc >= 0.3), contested, ac >= 0.3, X["road_dist_m"].to_numpy() <= 15,
                      X["parking_frac"].to_numpy() >= 0.3],
                     ["confirmed gap", "official path OSM tags private", "official path OSM draws otherwise",
                      "along an OSM line", "beside a road", "in a parking lot"], "elsewhere")


def summary(fid, y, kind, n_gaps):
    rows = {}
    for k in KS:
        h = int(y[:k].sum())
        found = int(pd.Series(fid[:k][y[:k] == 1]).nunique())
        rows[k] = {"hits": h, "other": k - h, "precision": round(h / k, 4), "paths_found": found,
                   "recall": round(found / n_gaps, 4)}
    return {"by_k": rows, "top1000": pd.Series(kind[:1000]).value_counts().to_dict()}


def final_list():
    top = pd.read_csv(V.M3 / "results" / "test_final_top1000_vienna_test.csv")
    te = Q.vienna(RUN, "test")
    pos = pd.Series(np.arange(len(te["ids"])), index=pd.Index(te["ids"]))
    assert pos.index.is_unique
    idx = pos.loc[top["cand_id"]].to_numpy()
    assert (te["y_clean"][idx] == top["hit"].to_numpy()).all()
    X = te["X"].iloc[idx].reset_index(drop=True)
    y = top["hit"].to_numpy()
    fid = te["fid"][idx]
    return fid, y, kinds(X, y == 1, te["contested"][idx]), top


def model2_list():
    cfg = K.cfg()
    pool_m2 = K.load("fold")
    m = N.WLGBM(cfg).fit(pool_m2["X"][N.NEW][~pool_m2["contested"]], pool_m2["y_clean"][~pool_m2["contested"]])
    t = K.load("test")
    t["city"] = np.full(len(t["ids"]), "vienna", dtype=object)
    rep, _, order = N.section(t, m.score(t["X"][N.NEW]), 1000)
    assert (rep["hits@100"], rep["hits@1000"]) == (55, 217), rep
    top = order[:1000]
    y = t["y_clean"][top].astype(int)
    X = t["X"].iloc[top].reset_index(drop=True)
    return t["fid"][top], y, kinds(X, y == 1, t["contested"][top])


def main():
    g = Q._gaps("vienna")
    key = g[g["clean"] & g["district"].isin(TEST_DISTRICTS)]
    n = len(key)
    V.t(f"{n} confirmed missing paths in the test districts")
    f_fid, f_y, f_kind, _ = final_list()
    m_fid, m_y, m_kind = model2_list()
    out = {"n_missing_paths": n, "final": summary(f_fid, f_y, f_kind, n), "model2": summary(m_fid, m_y, m_kind, n)}
    found_f = set(f_fid[f_y == 1])
    found_m = set(m_fid[m_y == 1])
    gaps = pd.DataFrame({"gap_id": key.index, "group": key["group"].to_numpy(), "district": key["district"].to_numpy(),
                         "len_m": key["len_m"].round(1).to_numpy()})
    gaps["final_found"] = gaps["gap_id"].isin(found_f)
    gaps["model2_found"] = gaps["gap_id"].isin(found_m)
    out["by_type"] = gaps.groupby("group").agg(paths=("gap_id", "size"), final=("final_found", "sum"),
                                               model2=("model2_found", "sum")).astype(int).to_dict("index")
    out["by_district"] = gaps.groupby("district").agg(paths=("gap_id", "size"), final=("final_found", "sum"),
                                                      model2=("model2_found", "sum")).astype(int).to_dict("index")
    gaps.to_csv(V.M3 / "results" / "final_breakdown_gaps.csv", index=False)
    (V.M3 / "results" / "final_breakdown.json").write_text(json.dumps(out, indent=1, default=int), encoding="utf-8")
    print(json.dumps(out, indent=1, default=int))


if __name__ == "__main__":
    main()
