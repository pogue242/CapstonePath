# the test-district table and route details for the slides
from pathlib import Path
import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model2_clean_labels import common as K
from models.model2_clean_labels.common import R

from missingpaths.model.train import LGBMRanker

from missingpaths.labels import confirmed

TEST = ("Favoriten", "Innere Stadt", "Mariahilf", "Simmering")
KS = (100, 500, 1000, 5000)
NEW = R.ALL_COLS + K.OSM_COLS


def gip_key(crs):
    gaps = K.gaps()
    d = gpd.read_file(K.ROOT / "data" / "interim" / "vienna" / "districts.gpkg").to_crs(gaps.crs)
    area = d[d["district"].isin(TEST)].union_all().buffer(200)
    links = gpd.read_file(K.ROOT / "data" / "interim" / "vienna" / "gip.gpkg", layer="link",
                          columns=["object_id", "ped_only"], bbox=area.bounds).to_crs(gaps.crs)
    ped = links[links["ped_only"].astype(bool) & links.intersects(area)]
    g = gaps[gaps["district"].isin(TEST)]
    key = np.concatenate([ped.geometry.explode(index_parts=False).to_numpy(), g.geometry.explode(index_parts=False).to_numpy()])
    return key[shapely.get_type_id(key) == 1], g


def table(te, order, key, n_gaps):
    o = order[:max(KS)]
    e = te["ends"].iloc[o]
    picks = shapely.linestrings(np.stack([e[["x1", "y1"]].to_numpy(), e[["x2", "y2"]].to_numpy()], 1))
    cov = confirmed.coverage(picks, key, confirmed.MATCH_TOL)
    y_old, y_clean = te["y_old"][o], te["y_clean"][o]
    priv = te["X"]["osm_private_cov"].to_numpy()[o] >= 0.3
    status = np.select([y_clean == 1, (y_old == 1) & priv, y_old == 1, cov >= 0.3],
                       ["not in OSM", "OSM private", "OSM other", "in OSM, routable"], "false positive")
    fid = te["fid"][o]
    out = {}
    for k in KS:
        s, f = status[:k], fid[:k]
        tp = int((s != "false positive").sum())
        found = int(pd.Series(f[y_old[:k] == 1]).nunique())
        out[k] = {"tp": tp, "fp": k - tp, "precision": round(tp / k, 3),
                  **{c: int((s == c).sum()) for c in ("not in OSM", "OSM private", "OSM other", "in OSM, routable")},
                  "paths_found": found, "recall": round(found / n_gaps, 3)}
    return out, status


def gap_cover(picks, gaps_by_id, fid):
    out = np.full(len(picks), np.nan)
    for i, (p, g) in enumerate(zip(picks, fid)):
        if isinstance(g, str) and g in gaps_by_id.index:
            geom = gaps_by_id.loc[g]
            out[i] = shapely.length(shapely.intersection(geom, shapely.buffer(p, 8.0))) / max(shapely.length(geom), 1e-9)
    return out


def main():
    tr, te = K.load("fold"), K.load("test")
    trc = ~tr["contested"]
    s_new = LGBMRanker(K.cfg(), 42).fit(tr["X"][NEW][trc], tr["y_clean"][trc]).score(te["X"][NEW])
    sel = np.ones(len(s_new), dtype=bool)
    ends = te["ends"].reset_index(drop=True)
    o_new = R.metrics.nms_order(ends, s_new, R.RADIUS)
    saved = pd.read_csv(K.M2 / "results" / "test_top1000_model2_clean_osm.csv")
    if not (te["ids"][o_new[:1000]] == saved["cand_id"].to_numpy()).all():
        raise SystemExit("refit does not reproduce the saved test list: stopping")
    sc = pd.read_parquet(K.C.interim("vienna") / f"test_scores_map_plus_photo_{K.RUN}.parquet").drop_duplicates(["cand_id", "src"])
    s_old = np.nan_to_num(sc.set_index(["cand_id", "src"])["score"].reindex(
        pd.MultiIndex.from_arrays([te["ids"], te["src"]])).to_numpy().astype(float), nan=-1.0)
    o_old = R.metrics.nms_order(ends, s_old, R.RADIUS)
    key, g = gip_key(None)
    out = {"note": "same model as test.py, recounted in the Model 1 table format; Model 1 row is a check",
           "gaps_in_districts": int(len(g))}
    out["model_11_23"], _ = table(te, o_old, key, len(g))
    out["new_model"], st = table(te, o_new, key, len(g))
    (K.M2 / "results" / "model2_test_table.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))

    gaps_by_id = K.gaps().set_index("gap_id").geometry
    rows = []
    for name, o in (("new", o_new[:1000]), ("old", o_old[:1000])):
        X = te["X"].iloc[o]
        e = te["ends"].iloc[o]
        picks = shapely.linestrings(np.stack([e[["x1", "y1"]].to_numpy(), e[["x2", "y2"]].to_numpy()], 1))
        joined = ((X["free_end"].to_numpy() == 0) & (X["d_end1"].fillna(0).to_numpy() <= 2) & (X["d_end2"].fillna(0).to_numpy() <= 2))
        rows.append(pd.DataFrame({"model": name, "rank": np.arange(1, len(o) + 1), "cand_id": te["ids"][o], "src": te["src"][o],
                                  "hit": te["y_clean"][o], "gap_id": te["fid"][o], "gap_group": te["gap_group"][o],
                                  "joined_both_ends": joined.astype(int), "no_route_today": X["unreachable"].to_numpy(),
                                  "walk_saved_m": (X["netdist_capped"] - X["euclid"]).round(1).to_numpy(),
                                  "len_m": shapely.length(picks).round(1), "gap_cover": np.round(gap_cover(picks, gaps_by_id, te["fid"][o]), 3),
                                  "x1": e["x1"].to_numpy(), "y1": e["y1"].to_numpy(), "x2": e["x2"].to_numpy(), "y2": e["y2"].to_numpy()}))
    pd.concat(rows).to_csv(K.M2 / "results" / "test_top1000_routes.csv", index=False)
    K.log("model2_test_table_recount", "precision@1000_gip_ped", out["new_model"][1000]["precision"], "test_posthoc",
          "same model as test.py, Model 1 table format; not a new evaluation")


if __name__ == "__main__":
    main()
