# does the answer key mean the same thing in every city
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

M2 = ROOT / "outputs" / "model2"
CITIES = ["vienna", "linz", "graz", "klagenfurt", "salzburg", "innsbruck"]
TYPE = {"footpath": "footpath", "estate_passage": "courtyard/passage", "historic_passage": "courtyard/passage",
        "stairs": "stairs"}


def city_gaps(city):
    if city == "vienna":
        return gpd.read_file(ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg")
    return gpd.read_file(M2 / "data" / "cities" / f"{city}_gaps.gpkg")


def gaps_with_candidate(city):
    d = ROOT / "data" / "interim" / city / "rebuild"
    lab = pd.read_parquet(d / "candidate_labels.parquet", columns=["label", "feature_id"])
    m = set(lab.loc[lab["label"] == "positive", "feature_id"].dropna())
    if city != "vienna":
        return m, m
    p = pd.read_parquet(d / "photo_runs" / "lb2024_z19" / "p_labels.parquet", columns=["label", "feature_id"]) \
        if (d / "photo_runs" / "lb2024_z19").exists() else None
    if p is None:
        from models.model1_ranker import rank as R
        p = pd.read_parquet(R.run_dir("vienna", "lb2024_z19") / "p_labels.parquet", columns=["label", "feature_id"])
    return m, m | set(p.loc[p["label"] == "positive", "feature_id"].dropna())


def main():
    rows, fow = [], []
    for city in CITIES:
        g = city_gaps(city)
        c = g[g["clean"].astype(bool)]
        walk = pyogrio.read_dataframe(ROOT / "data" / "interim" / city / "walk_graph_original.gpkg", layer="edges",
                                      columns=["length"], read_geometry=False)
        km = float(walk["length"].sum()) / 1000.0
        t = c["group"].map(TYPE).fillna("other")
        m_only, m_p = gaps_with_candidate(city)
        r = {"city": city, "osm_walk_km": round(km), "confirmed_gaps": len(c),
             "per_100km": round(100 * len(c) / km, 2)}
        for k in ["footpath", "courtyard/passage", "stairs", "other"]:
            r[f"n_{k}"] = int((t == k).sum())
            r[f"share_{k}"] = round(float((t == k).mean()), 3)
        r["with_map_candidate"] = round(float(c["gap_id"].isin(m_only).mean()), 3)
        r["with_any_candidate"] = round(float(c["gap_id"].isin(m_p).mean()), 3)
        rows.append(r)
        gip = pyogrio.read_dataframe(ROOT / "data" / "interim" / city / "gip.gpkg", layer="link",
                                     columns=["form_of_way", "ped_only", "len_m"], read_geometry=False)
        p = gip[gip["ped_only"].astype(bool)]
        mix = p.groupby("form_of_way")["len_m"].sum() / p["len_m"].sum()
        fow += [{"city": city, "form_of_way": int(k), "share_of_ped_only_length": round(float(v), 3)} for k, v in mix.items()]
        print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(M2 / "results" / "labels_compare.csv", index=False)
    fw = pd.DataFrame(fow).pivot(index="form_of_way", columns="city", values="share_of_ped_only_length").fillna(0)[CITIES]
    fw.to_csv(M2 / "results" / "labels_compare_form_of_way.csv")
    print(df.to_string())
    print(fw.to_string())


if __name__ == "__main__":
    main()
