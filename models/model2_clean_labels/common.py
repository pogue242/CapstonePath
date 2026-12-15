# shared code: the candidate pool with OSM features, labels and scoring
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model1_ranker import rank as R
from missingpaths.rebuild import common as C

M2 = ROOT / "outputs" / "model2"
RUN = "lb2024_z19"
OSM_COLS = ["osm_any_cov", "osm_private_cov", "road_dist_m", "parking_frac"]
SIDE_COLS = OSM_COLS + ["road_parallel_cov"]
KS = (50, 100, 1000)
COURTYARD = {"estate_passage", "historic_passage"}


def cfg():
    v = json.loads((C.tables() / f"vienna_photo_rank_cv_{RUN}_verdict.json").read_text(encoding="utf-8"))
    return v["config"]


def gaps():
    return gpd.read_file(ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg")


def load(prefix):
    pool = R.load_both("vienna", RUN, prefix)
    ex = pd.read_parquet(M2 / "data" / f"osm_features_{prefix}.parquet")
    assert (ex["cand_id"].to_numpy() == pool["ids"]).all() and (ex["src"].to_numpy() == pool["src"]).all()
    for c in SIDE_COLS:
        if c in ex:
            pool["X"][c] = ex[c].to_numpy()
    g = gaps().set_index("gap_id")
    fid = ex["feature_id"].to_numpy(dtype=object)
    clean = pd.Series(fid).map(g["clean"]).fillna(False).to_numpy(dtype=bool)
    pool["fid"] = fid
    pool["y_old"] = pool["y"].astype(int)
    pool["y_clean"] = ((pool["y_old"] == 1) & clean).astype(int)
    pool["contested"] = (pool["y_old"] == 1) & ~clean
    pool["gap_group"] = pd.Series(fid).map(g["group"]).fillna("").to_numpy(dtype=object)
    return pool


def score_list(pool, sel, s, k_max=1000):
    ends = pool["ends"][sel].reset_index(drop=True)
    order = R.metrics.nms_order(ends, s, R.RADIUS)
    y = pool["y_clean"][sel][order]
    X = pool["X"][sel].iloc[order]
    rep = {f"hits@{k}": int(y[:k].sum()) for k in KS}
    rep["PR_AUC"] = R.metrics.average_precision(y)
    fid = pool["fid"][sel][order]
    grp = pool["gap_group"][sel][order]
    top = slice(0, k_max)
    hit = y[top] == 1
    rep["gaps_reached@1000"] = int(pd.Series(fid[top][hit]).nunique())
    rep["gaps_total"] = int(pd.Series(pool["fid"][sel][pool["y_clean"][sel] == 1]).nunique())
    rep["courtyard_gaps@1000"] = int(pd.Series(fid[top][hit & np.isin(grp[top], list(COURTYARD))]).nunique())
    rep["stairs_gaps@1000"] = int(pd.Series(fid[top][hit & (grp[top] == "stairs")]).nunique())
    Xt = X.iloc[:k_max]
    joined = (Xt["free_end"].to_numpy() == 0) & (Xt["d_end1"].fillna(0).to_numpy() <= 2) & (Xt["d_end2"].fillna(0).to_numpy() <= 2)
    unreach = Xt["unreachable"].to_numpy() == 1
    saved = (Xt["netdist_capped"] - Xt["euclid"]).to_numpy()
    rep["hits_joined_both_ends@1000"] = int((hit & joined).sum())
    rep["hits_no_route_today@1000"] = int((hit & unreach).sum())
    rep["hits_median_walk_saved_m@1000"] = float(np.median(saved[hit & ~unreach])) if (hit & ~unreach).any() else float("nan")
    con = pool["contested"][sel][order][top]
    pc, ac = Xt["osm_private_cov"].to_numpy(), Xt["osm_any_cov"].to_numpy()
    kind = np.select([hit, con & (pc >= 0.3), con, ac >= 0.3, Xt["road_dist_m"].to_numpy() <= 15,
                      Xt["parking_frac"].to_numpy() >= 0.3],
                     ["confirmed gap", "official path OSM tags private", "official path OSM draws otherwise",
                      "along an OSM line", "beside a road", "in a parking lot"], "elsewhere")
    rep["top1000"] = pd.Series(kind).value_counts().to_dict()
    return rep, order


def log(run, metric, value, split, note=""):
    f = M2 / "runs.csv"
    new = not f.exists()
    with f.open("a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if new:
            w.writerow(["utc", "run", "metric", "value", "split", "note"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), run, metric, value, split, note])
