# extra map features and the full feature list
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from missingpaths.features import guard

NEW_COLUMNS = ["gen_E", "free_end", "far_end_way_m", "wall_depth_m", "wall_start_m",
               "entr_20m_end1", "entr_20m_end2", "passage_tag_30m", "ped_area_frac"]
PHOTO_COLUMNS = ["ph_mean", "ph_frac_hi", "ph_min", "ph_visible_frac", "ph_end1", "ph_end2"]
REBUILD_COLUMNS = guard.FEATURE_COLUMNS + NEW_COLUMNS


def assert_clean(cols, photo: bool = False) -> None:
    cols = list(cols)
    bad = guard.forbidden(cols)
    if bad:
        raise AssertionError(f"GIP columns can't be features: {bad}")
    allowed = set(REBUILD_COLUMNS) | (set(PHOTO_COLUMNS) | {"map_score"} if photo else set())
    extra = [c for c in cols if c not in allowed]
    if extra:
        raise AssertionError(f"Columns not on the feature list: {extra}")


class ExtraLayers:
    def __init__(self, points, ways, ped_areas):
        e = points
        m = pd.Series(False, index=e.index)
        for col in ("entrance", "addr:housenumber", "door"):
            if col in e:
                m |= e[col].notna()
        xy = shapely.get_coordinates(e.loc[m].geometry.to_numpy())
        self.entr = cKDTree(xy) if len(xy) else None
        tun = ways["tunnel"].fillna("") if "tunnel" in ways else pd.Series("", index=ways.index)
        cov = ways["covered"].fillna("") if "covered" in ways else pd.Series("", index=ways.index)
        pt = ways.loc[(tun == "building_passage") | cov.isin(["yes", "arcade"])].geometry.to_numpy()
        self.passage_tree = shapely.STRtree(pt) if len(pt) else None
        pa = shapely.make_valid(ped_areas.geometry.to_numpy()) if len(ped_areas) else np.zeros(0, dtype=object)
        self.pa = pa
        self.pa_tree = shapely.STRtree(pa) if len(pa) else None


def extra_features(c: pd.DataFrame, geoms: np.ndarray, L: ExtraLayers) -> pd.DataFrame:
    out = pd.DataFrame(index=c.index)
    for col in ("gen_E", "free_end"):
        out[col] = c[col].astype(int).to_numpy() if col in c else 0
    for col in ("far_end_way_m", "wall_depth_m", "wall_start_m"):
        out[col] = c[col].astype(float).fillna(0).to_numpy() if col in c else 0.0
    for k, (x, y) in enumerate((("x1", "y1"), ("x2", "y2")), start=1):
        if L.entr is not None:
            out[f"entr_20m_end{k}"] = L.entr.query_ball_point(c[[x, y]].to_numpy(), 20.0, return_length=True)
        else:
            out[f"entr_20m_end{k}"] = 0
    mid = shapely.line_interpolate_point(geoms, 0.5, normalized=True)
    pt = np.zeros(len(c), dtype=int)
    if L.passage_tree is not None:
        qi, _ = L.passage_tree.query(mid, predicate="dwithin", distance=30.0)
        pt = np.bincount(qi, minlength=len(c))
    out["passage_tag_30m"] = pt
    frac = np.zeros(len(c))
    if L.pa_tree is not None:
        si, pj = L.pa_tree.query(geoms, predicate="intersects")
        if len(si):
            ln = shapely.length(shapely.intersection(geoms[si], L.pa[pj]))
            frac = np.minimum(np.bincount(si, weights=ln, minlength=len(c)) / np.maximum(shapely.length(geoms), 1e-9), 1)
    out["ped_area_frac"] = frac
    return out
