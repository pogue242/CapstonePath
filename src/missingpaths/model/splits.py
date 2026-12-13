# district groups and the 200 m buffer
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import yaml

from missingpaths import config

FOLDS_PATH = config.CONFIG_DIR / "folds.yaml"


def greedy_folds(counts: pd.Series, n_folds: int) -> dict[str, int]:
    order = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    totals = [0] * n_folds
    assign = {}
    for name, n in order:
        k = int(np.argmin(totals))
        assign[name] = k
        totals[k] += int(n)
    return assign


def write_folds(counts: pd.Series, test_districts: list[str], path: Path = FOLDS_PATH) -> dict:
    if path.exists():
        raise FileExistsError(f"{path} already exists; folds are frozen")
    n_folds = int(config.params()["cv"]["n_folds"])
    assign = greedy_folds(counts, n_folds)
    doc = {
        "frozen_note": "Written once by missingpaths.model.splits.write_folds before any training. Never regenerate.",
        "algorithm": config.params()["cv"]["algorithm"],
        "test_districts": list(test_districts),
        "positive_feature_counts": {k: int(v) for k, v in counts.sort_index().items()},
        "folds": {f"fold_{k}": sorted(n for n, f in assign.items() if f == k) for k in range(n_folds)},
    }
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return doc


def read_folds(path: Path = FOLDS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def district_to_area(folds_doc: dict) -> dict[str, str]:
    m = {d: "test" for d in folds_doc["test_districts"]}
    for fold, ds in folds_doc["folds"].items():
        for d in ds:
            m[d] = fold
    return m


def split_boundaries(districts: gpd.GeoDataFrame, area_of: dict[str, str]):
    d = districts.reset_index(drop=True)
    tree = shapely.STRtree(d.geometry.to_numpy())
    i, j = tree.query(d.geometry.to_numpy(), predicate="intersects")
    lines = []
    for a, b in zip(i, j):
        if a >= b:
            continue
        if area_of.get(d["district"].iat[a]) == area_of.get(d["district"].iat[b]):
            continue
        shared = shapely.intersection(d.geometry.iat[a].boundary, d.geometry.iat[b].boundary)
        if not shared.is_empty:
            lines.append(shared)
    return shapely.union_all(lines) if lines else shapely.GeometryCollection()


def within_distance(geoms: np.ndarray, lines, dist: float) -> np.ndarray:
    out = np.zeros(len(geoms), dtype=bool)
    if lines is None or lines.is_empty:
        return out
    parts = shapely.get_parts(shapely.line_merge(lines) if lines.geom_type != "LineString" else lines)
    segs = []
    for p in parts:
        xy = shapely.get_coordinates(p)
        if len(xy) >= 2:
            segs.append(np.stack([xy[:-1], xy[1:]], axis=1))
    if not segs:
        return out
    tree = shapely.STRtree(shapely.linestrings(np.concatenate(segs)))
    gi, _ = tree.query(geoms, predicate="dwithin", distance=dist)
    out[np.unique(gi)] = True
    return out


def assign_areas(cands: gpd.GeoDataFrame, districts: gpd.GeoDataFrame, folds_doc: dict,
                 buffer_m: float, feature_area: pd.Series | None = None) -> pd.DataFrame:
    area_of = district_to_area(folds_doc)
    mid = gpd.GeoDataFrame(geometry=cands.geometry.interpolate(0.5, normalized=True), crs=cands.crs)
    j = gpd.sjoin(mid, districts[["district", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    dist_name = j["district"].reindex(cands.index)
    area = dist_name.map(area_of)
    bnd = split_boundaries(districts, area_of)
    near = within_distance(cands.geometry.to_numpy(), bnd, buffer_m - 1e-9)
    out = pd.DataFrame({"cand_id": cands["cand_id"].to_numpy(), "district": dist_name.to_numpy(),
                        "area": area.to_numpy(), "in_buffer": near}, index=cands.index)
    if feature_area is not None:
        fa = feature_area.reindex(cands.index)
        has = fa.notna()
        out.loc[has & (fa != out["area"]), "in_buffer"] = True
        out.loc[has, "area"] = fa[has]
    out.loc[out["area"].isna(), "in_buffer"] = True
    return out


def check_split_integrity(split: pd.DataFrame, cands: gpd.GeoDataFrame, districts: gpd.GeoDataFrame,
                          folds_doc: dict, buffer_m: float, feature_ids: pd.Series | None = None) -> None:
    area_of = district_to_area(folds_doc)
    test_names = {d for d, a in area_of.items() if a == "test"}
    test_poly = shapely.union_all(districts[districts["district"].isin(test_names)].geometry.to_numpy())
    use = split["area"].astype(str).str.startswith("fold") & ~split["in_buffer"]
    if use.any() and not test_poly.is_empty:
        g = cands.geometry.to_numpy()[use.to_numpy()]
        near = within_distance(g, test_poly.boundary, buffer_m - 1e-9)
        ti, _ = shapely.STRtree(shapely.get_parts(test_poly)).query(g, predicate="intersects")
        if near.any() or len(ti):
            raise AssertionError("training candidate within the buffer of (or inside) a test district")
    if feature_ids is not None:
        f = pd.DataFrame({"fid": feature_ids.to_numpy(), "area": split["area"].to_numpy(),
                          "use": ~split["in_buffer"].to_numpy()})
        f = f[f["fid"].notna() & f["use"]]
        n = f.groupby("fid")["area"].nunique()
        if (n > 1).any():
            raise AssertionError(f"features split across folds: {list(n[n > 1].index[:5])}")
