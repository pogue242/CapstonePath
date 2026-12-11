# the confirmed answer key: official paths OSM has no line for at all
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from missingpaths.geom import aligned_coverage

from missingpaths import config

MATCH_TOL, LABEL_TOL, STEP, ANGLE, PARTIAL = 8.0, 10.0, 2.0, 35.0, 0.3


def mapped_lines(city: str) -> np.ndarray:
    ln = gpd.read_file(config.interim_dir(city) / "osm_lines.gpkg", layer="lines",
                       columns=["highway"], engine="pyogrio")
    ln = ln[ln["highway"].notna()].explode(index_parts=False)
    g = ln.geometry.to_numpy()
    return g[~shapely.is_empty(g) & (shapely.get_type_id(g) == 1)]


def coverage(src: np.ndarray, ref: np.ndarray, tol: float, chunk: int = 100_000) -> np.ndarray:
    tree = shapely.STRtree(ref)
    cov = np.zeros(len(src))
    for s in range(0, len(src), chunk):
        cov[s:s + chunk], _ = aligned_coverage(src[s:s + chunk], ref, tol, STEP, ANGLE, ref_tree=tree)
    return cov


def area_share(geoms: np.ndarray, polys: np.ndarray) -> np.ndarray:
    if len(polys) == 0:
        return np.zeros(len(geoms))
    u = shapely.union_all(shapely.make_valid(polys))
    ln = shapely.length(geoms)
    return np.where(ln > 0, shapely.length(shapely.intersection(geoms, u)) / np.maximum(ln, 1e-9), 0.0)


def clean_gaps(city: str, ref: np.ndarray) -> gpd.GeoDataFrame:
    gaps = gpd.read_file(config.interim_dir(city) / "rebuild" / "real_gaps.gpkg", layer="real_gaps")
    parts = gaps.explode(index_parts=False)
    owner = parts.index.to_numpy()
    pg = parts.geometry.to_numpy()
    cov = coverage(pg, ref, MATCH_TOL)
    w = shapely.length(pg)
    num = pd.Series(cov * w).groupby(owner).sum()
    den = pd.Series(w).groupby(owner).sum()
    gaps["cov_any_osm"] = (num / den.clip(lower=1e-9)).reindex(gaps.index).fillna(0).round(3).to_numpy()
    gaps["clean"] = gaps["cov_any_osm"] < PARTIAL
    areas = gpd.read_file(config.interim_dir(city) / "osm_polygons.gpkg", layer="areas",
                          columns=["landuse", "leisure", "amenity"], engine="pyogrio").to_crs(gaps.crs)
    allot = areas[areas["landuse"] == "allotments"].geometry.to_numpy()
    gaps["allot_share"] = area_share(gaps.geometry.to_numpy(), allot).round(3)
    gaps["stratum"] = np.where(gaps["allot_share"] >= 0.5, "allotment", "other")
    return gaps


def relabel(city: str) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    reb = config.interim_dir(city) / "rebuild"
    ref = mapped_lines(city)
    gaps = clean_gaps(city, ref)
    lab = pd.read_parquet(reb / "candidate_labels.parquet",
                          columns=["cand_id", "label", "ignore_reason", "feature_id", "pos_cls"])
    sp = pd.read_parquet(reb / "candidate_split.parquet")
    use = (~sp["in_buffer"]) & sp["area"].notna() & (lab["label"] != "ignore")
    cands = pd.read_parquet(reb / "candidates.parquet", columns=["cand_id", "x1", "y1", "x2", "y2"])
    c = cands[use.to_numpy()]
    geoms = shapely.linestrings(c[["x1", "y1", "x2", "y2"]].to_numpy().reshape(-1, 2, 2))
    cov = np.zeros(len(cands))
    cov[use.to_numpy()] = coverage(geoms, ref, LABEL_TOL)

    clean_ids = set(gaps.loc[gaps["clean"], "gap_id"])
    stratum = gaps.set_index("gap_id")["stratum"]
    out = lab.copy()
    out["cov_any_osm"] = cov.round(3)
    out["usable"] = use.to_numpy()
    pos = out["label"] == "positive"
    gap_dirty = pos & ~out["feature_id"].isin(clean_ids)
    along = (out["label"] != "ignore") & (out["cov_any_osm"] >= PARTIAL)
    out.loc[along, ["label", "ignore_reason"]] = ["ignore", "osm_any_highway_along"]
    out.loc[gap_dirty, ["label", "ignore_reason"]] = ["ignore", "gap_mapped_in_osm"]
    out["stratum"] = out["feature_id"].map(stratum).where(out["label"] == "positive")
    out["area"] = sp["area"].to_numpy()
    return out, gaps


def summary(lab: pd.DataFrame, gaps: gpd.GeoDataFrame) -> dict:
    u = lab[lab["usable"]]
    return {
        "gaps": len(gaps), "gaps_clean": int(gaps["clean"].sum()),
        "gap_km": round(gaps.length.sum() / 1000, 1),
        "gap_km_clean": round(gaps.loc[gaps["clean"]].length.sum() / 1000, 1),
        "gaps_clean_by_group": gaps[gaps["clean"]]["group"].value_counts().to_dict(),
        "gaps_clean_by_stratum": gaps[gaps["clean"]]["stratum"].value_counts().to_dict(),
        "gaps_dirty_by_stratum": gaps[~gaps["clean"]]["stratum"].value_counts().to_dict(),
        "usable_labels": u["label"].value_counts().to_dict(),
        "usable_ignore_reasons": u.loc[u["label"] == "ignore", "ignore_reason"].value_counts().to_dict(),
        "pos_by_group": u.loc[u["label"] == "positive", "pos_cls"].value_counts().to_dict(),
        "pos_by_stratum": u.loc[u["label"] == "positive", "stratum"].value_counts().to_dict(),
    }
