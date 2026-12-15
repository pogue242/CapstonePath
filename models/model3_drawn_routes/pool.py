# Vienna and city candidate pools for one photo run
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model2_clean_labels import common as K
from models.model3_drawn_routes import city_pools as N
from models.model2_clean_labels.common import R

PH = list(R.PS.PH_COLS)
COLS = N.NEW


def _gaps(city):
    if city == "vienna":
        return K.gaps().set_index("gap_id")
    return gpd.read_file(K.M2 / "data" / "cities" / f"{city}_gaps.gpkg").set_index("gap_id")


def _lab(fid, y_any, g):
    clean = pd.Series(fid).map(g["clean"]).fillna(False).to_numpy(dtype=bool)
    y_old = np.asarray(y_any).astype(int)
    return {"fid": np.asarray(fid, dtype=object), "y_old": y_old, "y_clean": ((y_old == 1) & clean).astype(int),
            "contested": (y_old == 1) & ~clean,
            "gap_group": pd.Series(fid).map(g["group"]).fillna("").to_numpy(dtype=object)}


def vienna(run, prefix):
    pool = R.load_both("vienna", run, prefix)
    m = pool["src"] == "map"
    old = pd.read_parquet(K.M2 / "data" / f"osm_features_{prefix}.parquet")
    old = old[old["src"] == "map"].set_index("cand_id")
    po = pd.read_parquet(R.run_dir("vienna", run) / "p_osm.parquet").set_index("cand_id")
    for c in K.OSM_COLS:
        v = np.empty(len(m))
        v[m] = old.loc[pool["ids"][m], c].to_numpy()
        v[~m] = po.loc[pool["ids"][~m], c].to_numpy()
        pool["X"][c] = v
    fid = np.empty(len(m), dtype=object)
    fid[m] = old.loc[pool["ids"][m], "feature_id"].to_numpy(dtype=object)
    fid[~m] = po.loc[pool["ids"][~m], "feature_id"].to_numpy(dtype=object)
    pool.update(_lab(fid, pool["y"], _gaps("vienna")))
    pool["X"] = pool["X"][COLS]
    pool["city"] = np.full(len(m), "vienna", dtype=object)
    pool["role"] = np.where(np.isin(pool["fold"], ["fold_3", "fold_4"]), "val",
                            np.where(prefix == "test", "test", "train")).astype(object)
    pool["in_buffer"] = np.zeros(len(m), bool)
    return pool


def city(name, run):
    c = N.city(name)
    phm = pd.read_parquet(K.C.interim(name) / f"candidate_photo_{run}.parquet")
    c["X"].loc[:, PH] = phm.reindex(c["ids"])[PH].to_numpy()
    rd = R.run_dir(name, run)
    Xp = pd.read_parquet(rd / "p_features.parquet")
    lp = pd.read_parquet(rd / "p_labels.parquet").set_index("cand_id")
    sp = pd.read_parquet(rd / "p_split.parquet").set_index("cand_id")
    ep = pd.read_parquet(rd / "p_candidates.parquet", columns=["cand_id", "x1", "y1", "x2", "y2"]).set_index("cand_id")
    po = pd.read_parquet(rd / "p_osm.parquet").set_index("cand_id")
    keep = lp.loc[Xp.index, "label"].isin(["positive", "negative"]).to_numpy()
    ids = Xp.index[keep]
    X = Xp.loc[ids].copy()
    for col in K.OSM_COLS:
        X[col] = po.loc[ids, col].to_numpy()
    lab = _lab(lp.loc[ids, "feature_id"].to_numpy(dtype=object), (lp.loc[ids, "label"] == "positive").to_numpy(),
               _gaps(name))
    p = {"ids": ids.to_numpy(), "X": X[COLS], "ends": ep.loc[ids].reset_index(drop=True), **lab,
         "role": sp.loc[ids, "role"].to_numpy(dtype=object), "in_buffer": sp.loc[ids, "in_buffer"].to_numpy(bool),
         "city": np.full(len(ids), name, dtype=object), "src": np.full(len(ids), "P", dtype=object)}
    keys = ["ids", "fid", "y_old", "y_clean", "contested", "gap_group", "role", "in_buffer", "city", "src"]
    out = {k: np.concatenate([c[k], p[k]]) for k in keys}
    out["X"] = pd.concat([c["X"][COLS], p["X"]], ignore_index=True)
    out["ends"] = pd.concat([c["ends"].reset_index(drop=True), p["ends"]], ignore_index=True)
    return out


def sub(c, mask):
    out = {k: (v[mask] if isinstance(v, np.ndarray) and len(v) == len(mask) else v) for k, v in c.items()}
    out["X"] = c["X"][mask].reset_index(drop=True)
    out["ends"] = c["ends"][mask].reset_index(drop=True)
    return out


def merge(parts):
    keys = ["ids", "fid", "y_old", "y_clean", "contested", "gap_group", "role", "in_buffer", "city", "src"]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out["X"] = pd.concat([p["X"] for p in parts], ignore_index=True)
    out["ends"] = pd.concat([p["ends"] for p in parts], ignore_index=True)
    return out
