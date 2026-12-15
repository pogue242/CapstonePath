# district roles and buffers for the other cities
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[2]

SPLIT = {
    "graz": {"Test": ["Gries", "Liebenau"], "Validation": ["Geidorf"]},
    "klagenfurt": {"Test": ["Innere Stadt", "Völkermarkter Vorstadt"], "Validation": ["St. Ruprecht"]},
    "salzburg": {"Test": ["Altstadt", "Maxglan"], "Validation": ["Parsch"]},
    "innsbruck": {"Test": ["Wilten"], "Validation": ["Pradl"]},
    "linz": "held_out",
}


def fix(name):
    try:
        return name.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


D = ROOT / "outputs" / "model2" / "data" / "cities"
BUF = 200.0
CITIES = ["linz", "graz", "klagenfurt", "salzburg", "innsbruck"]


def roles(city):
    d = gpd.read_file(D / f"{city}_districts.gpkg")
    d["name"] = d["name"].map(fix)
    s = SPLIT[city]
    d["role"] = "held_out" if s == "held_out" else "train"
    if s != "held_out":
        d.loc[d["name"].isin(s["Test"]), "role"] = "test"
        d.loc[d["name"].isin(s["Validation"]), "role"] = "val"
    return d


def assign(city):
    d = roles(city)
    c = pd.read_parquet(ROOT / "data" / "interim" / city / "pipeline" / "candidates.parquet",
                        columns=["cand_id", "x1", "y1", "x2", "y2"])
    mid = gpd.GeoDataFrame(c[["cand_id"]], geometry=shapely.points((c["x1"] + c["x2"]) / 2, (c["y1"] + c["y2"]) / 2),
                           crs=d.crs)
    j = gpd.sjoin(mid, d[["name", "role", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    out = pd.DataFrame({"cand_id": c["cand_id"].to_numpy(), "district": j["name"].to_numpy(dtype=object),
                        "role": j["role"].fillna("outside").to_numpy(dtype=object)})
    out["in_buffer"] = out["role"] == "outside"
    for r in d["role"].unique():
        other = d[d["role"] != r].union_all() if (d["role"] != r).any() else None
        if other is None:
            continue
        idx = np.flatnonzero(out["role"].to_numpy() == r)
        near = shapely.dwithin(mid.geometry.to_numpy()[idx], other, BUF)
        out.loc[idx[near], "in_buffer"] = True
    keep = ~out["in_buffer"]
    te = mid.geometry[keep & (out["role"] == "test")]
    tr = mid.geometry[keep & out["role"].isin(["train", "val"])]
    min_d = np.nan
    if len(te) and len(tr):
        nn = gpd.sjoin_nearest(gpd.GeoDataFrame(geometry=te.reset_index(drop=True), crs=d.crs),
                               gpd.GeoDataFrame(geometry=tr.reset_index(drop=True), crs=d.crs), distance_col="dist")
        min_d = float(nn["dist"].min())
        assert min_d >= BUF, f"{city}: a test candidate is {min_d:.0f} m from a training candidate"
    return out, d, min_d


def main():
    summary = {"rule": "middle point in district; 200 m buffer between roles; Linz held out whole",
               "cities": {}}
    for city in CITIES:
        out, d, min_d = assign(city)
        out.to_parquet(D / f"split_{city}.parquet", index=False)
        gaps = gpd.read_file(D / f"{city}_gaps.gpkg")
        lab = pd.read_parquet(ROOT / "data" / "interim" / city / "pipeline" / "candidate_labels.parquet",
                              columns=["cand_id", "label", "feature_id"])
        clean = set(gaps.loc[gaps["clean"].astype(bool), "gap_id"])
        m = out.merge(lab, on="cand_id")
        m["pos_clean"] = (m["label"] == "positive") & m["feature_id"].isin(clean)
        gm = gpd.GeoDataFrame(geometry=gaps.geometry.interpolate(0.5, normalized=True), crs=gaps.crs)
        gj = gpd.sjoin(gm, d[["name", "role", "geometry"]], how="left", predicate="within")
        gj = gj[~gj.index.duplicated()]
        gaps["gap_district"] = gj["name"].to_numpy(dtype=object)
        gaps["role"] = gj["role"].fillna("outside").to_numpy(dtype=object)
        gaps[["gap_id", "gap_district", "role", "clean"]].to_csv(D / f"gap_roles_{city}.csv", index=False)
        s = {"min_test_to_train_m": None if np.isnan(min_d) else round(min_d, 1), "roles": {}}
        for r in ["train", "val", "test", "held_out"]:
            k = m[(m["role"] == r) & ~m["in_buffer"] & m["label"].isin(["positive", "negative"])]
            g = gaps[(gaps["role"] == r) & gaps["clean"].astype(bool)]
            if not len(k) and not len(g):
                continue
            s["roles"][r] = {"districts": sorted(d.loc[d["role"] == r, "name"]), "candidates": int(len(k)),
                             "clean_positive_candidates": int(k["pos_clean"].sum()),
                             "clean_gaps": int(len(g)),
                             "clean_gaps_with_candidate_kept": int(k.loc[k["pos_clean"], "feature_id"].nunique())}
        s["dropped_buffer_or_outside"] = int(out["in_buffer"].sum())
        summary["cities"][city] = s
        print(city, json.dumps(s, ensure_ascii=False), flush=True)
    (D / "split.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
