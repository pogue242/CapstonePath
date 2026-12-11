# how many real gaps OSM draws but tags private
from __future__ import annotations

import sys
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from missingpaths.geom import aligned_coverage
from missingpaths.graph.walknet import ACCESS_NO, FOOT_NO

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "vienna"
OUT = ROOT / "reports" / "rebuild" / "tables" / "vienna_gaps_private_access.json"
TOL, STEP, ANGLE = 8.0, 2.0, 35.0
WASSERWIESE = ["gap_1949", "gap_2430"]


def excluded_ways(lines: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    hw = lines["highway"]
    restricted = lines["access"].isin(ACCESS_NO) | lines["foot"].isin(FOOT_NO)
    keep = hw.notna() & restricted & ~hw.isin(["motorway", "motorway_link", "trunk", "trunk_link"])
    out = lines[keep].copy()
    out["tag"] = np.where(out["foot"].isin(FOOT_NO), "foot=" + out["foot"].astype(str),
                          "access=" + out["access"].astype(str))
    return out


def coverage(lines_src, ref) -> np.ndarray:
    parts = lines_src.explode(index_parts=False)
    cov, _ = aligned_coverage(parts.geometry.values, ref.geometry.values, TOL, STEP, ANGLE)
    w = parts.geometry.length.values
    s = pd.DataFrame({"row": parts.index, "c": cov * w, "w": w}).groupby("row").sum()
    return (s.c / s.w).reindex(lines_src.index).fillna(0).values


def status(c):
    return np.where(c >= 0.8, "in_osm_private", np.where(c >= 0.3, "partly_private", "not_private"))


def land_use(df, areas) -> pd.Series:
    a = areas[areas["type"].ne("boundary")].copy()
    a["kind"] = a.landuse.fillna(a.leisure).fillna(a.amenity)
    a = a[a.kind.notna() & (a.area < 2e6)]
    mid = df[["len_m"]].copy()
    mid["geometry"] = df.geometry.interpolate(0.5, normalized=True)
    mid = gpd.GeoDataFrame(mid, crs=df.crs)
    j = gpd.sjoin(mid, a[["kind", "geometry"]], predicate="within", how="left")
    j["area"] = a.area.reindex(j["index_right"]).values
    kind = j.sort_values("area").groupby(level=0)["kind"].first().fillna("none")
    return (df.len_m.groupby(kind).sum() / 1000).sort_values(ascending=False).round(1)


def log_run(rows):
    path = ROOT / "reports" / "runs.csv"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    phash = hashlib.sha256(f"{TOL},{STEP},{ANGLE}".encode()).hexdigest()[:12]
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for name, value, note in rows:
            rid = f"A_private_access-{ts.replace(':', '').replace('-', '')[:15]}-{hashlib.sha1(name.encode()).hexdigest()[:6]}"
            w.writerow([ts, rid, "A_private_access", "vienna", "all_districts", phash, "", "", name, value, note])


def main():
    gaps = gpd.read_file(INTERIM / "rebuild" / "real_gaps.gpkg")
    lines = gpd.read_file(INTERIM / "osm_lines.gpkg")
    excl = excluded_ways(lines).to_crs(gaps.crs)
    print("OSM ways excluded only for access tags:", len(excl), excl["tag"].value_counts().head(6).to_dict())
    ref = excl[excl["tag"].isin(["access=private", "foot=private"])]

    gaps["cov_private"] = coverage(gaps, ref)
    gaps["private_status"] = status(gaps["cov_private"])
    by = (gaps.assign(km=gaps["len_m"] / 1000)
          .groupby(["group", "private_status"]).agg(n=("gap_id", "size"), km=("km", "sum")).round(1))
    print(by)

    areas = gpd.read_file(INTERIM / "osm_polygons.gpkg", layer="areas").to_crs(gaps.crs)
    allot = areas[areas.landuse.eq("allotments")].geometry.union_all()
    gaps["allot_share"] = gaps.geometry.intersection(allot).length / gaps.geometry.length
    priv_gaps = gaps[gaps.private_status == "in_osm_private"]
    setting = land_use(priv_gaps, areas)
    print("private-tagged gaps by land use (km):", setting.head(8).to_dict())

    ww = gaps[gaps.gap_id.isin(WASSERWIESE)]
    print(ww[["gap_id", "len_m", "cov_private", "private_status"]])

    cand = gpd.read_file(ROOT / "web" / "results_map" / "data" / "vienna" / "candidates_photo.geojson").to_crs(gaps.crs)
    top = cand[cand["rank"] <= 50].copy()
    top["cov_private"] = coverage(top, ref)
    hits = top[top.outcome == "hit"]
    n_priv = int((hits.cov_private >= 0.8).sum())
    n_part = int(((hits.cov_private >= 0.3) & (hits.cov_private < 0.8)).sum())
    n_allot = int((hits.geometry.intersection(allot).length / hits.geometry.length >= 0.5).sum())
    print(f"test top 50: {len(hits)} hits; {n_priv} lie along OSM private ways (>=80%), {n_part} partly")

    summary = {
        "rule": {"tol_m": TOL, "step_m": STEP, "max_angle_deg": ANGLE, "in_osm_private": ">=0.8", "partly_private": "0.3-0.8"},
        "osm_ways_excluded_for_access": int(len(excl)), "osm_ways_tagged_private": int(len(ref)),
        "by_group": {f"{g}|{s}": v for (g, s), v in by.to_dict("index").items()},
        "all_gaps": {s: {"n": int((gaps.private_status == s).sum()),
                         "km": round(float(gaps.loc[gaps.private_status == s, "len_m"].sum() / 1000), 1)}
                     for s in ["in_osm_private", "partly_private", "not_private"]},
        "private_gaps_inside_allotments_km": round(float((priv_gaps.len_m * priv_gaps.allot_share).sum() / 1000), 1),
        "private_gaps_km_by_land_use": setting.to_dict(),
        "wasserwiese": ww[["gap_id", "len_m", "cov_private"]].round(3).to_dict("records"),
        "test_top50_map_plus_photo": {"hits": int(len(hits)), "hits_along_private_osm": n_priv,
                                      "hits_partly_private": n_part, "hits_inside_allotments": n_allot},
    }
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote", OUT)
    a = summary["all_gaps"]
    log_run([
        ("gaps_in_osm_private_n", a["in_osm_private"]["n"], f"of {len(gaps)} real gaps; {a['in_osm_private']['km']} km"),
        ("gaps_partly_private_n", a["partly_private"]["n"], f"{a['partly_private']['km']} km"),
        ("test_top50_hits_along_private", n_priv, f"of {len(hits)} hits in the saved test top 50 (not re-scored)"),
    ])


if __name__ == "__main__":
    main()
