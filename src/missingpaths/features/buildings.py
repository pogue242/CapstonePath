# building features for each candidate
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

CLEAR_CAP = 50.0
RAY_LEN = 60.0
N_RAYS = 8


def _pair_lengths(segs: np.ndarray, polys: np.ndarray, tree: shapely.STRtree, n: int):
    si, pj = tree.query(segs, predicate="intersects")
    cnt = np.bincount(si, minlength=n)
    inside = shapely.length(shapely.intersection(segs[si], polys[pj])) if len(si) else np.zeros(0)
    ln = np.bincount(si, weights=inside, minlength=n)
    return cnt, ln


def enclosed(points: np.ndarray, tree: shapely.STRtree, chunk: int = 100_000) -> np.ndarray:
    out = np.zeros(len(points), dtype=bool)
    ang = np.arange(N_RAYS) * 2 * np.pi / N_RAYS
    dx, dy = np.cos(ang) * RAY_LEN, np.sin(ang) * RAY_LEN
    xy = shapely.get_coordinates(points)
    for s in range(0, len(points), chunk):
        p = xy[s:s + chunk]
        k = len(p)
        starts = np.repeat(p, N_RAYS, axis=0)
        ends = starts + np.tile(np.c_[dx, dy], (k, 1))
        rays = shapely.linestrings(np.stack([starts, ends], axis=1))
        ri, _ = tree.query(rays, predicate="intersects")
        hit = np.zeros(k * N_RAYS, dtype=bool)
        hit[np.unique(ri)] = True
        out[s:s + k] = hit.reshape(k, N_RAYS).all(axis=1)
    return out


class BuildingLayer:

    def __init__(self, buildings: np.ndarray):
        b = shapely.make_valid(np.asarray(buildings, dtype=object))
        self.geoms = b[shapely.area(b) > 1.0]
        self.tree = shapely.STRtree(self.geoms)


def building_features(c: pd.DataFrame, geoms: np.ndarray, layer: BuildingLayer,
                      faces: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame(index=c.index)
    n = len(c)
    b, tree = layer.geoms, layer.tree
    cnt, ln = _pair_lengths(geoms, b, tree, n)
    L = np.maximum(shapely.length(geoms), 1e-9)
    ln = np.minimum(ln, L)
    out["bldg_n_crossed"] = cnt
    out["bldg_len_inside"] = ln
    out["bldg_frac_inside"] = ln / L

    fr = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    pts = shapely.line_interpolate_point(np.repeat(geoms, len(fr)), np.tile(fr, n), normalized=True)
    d = np.full(len(pts), CLEAR_CAP)
    qi, qj = tree.query_nearest(pts, max_distance=CLEAR_CAP, return_distance=False, all_matches=False)
    d[qi] = shapely.distance(pts[qi], b[qj])
    d = d.reshape(n, len(fr))
    out["bldg_clear_min"] = d.min(axis=1)
    out["bldg_clear_mean"] = d.mean(axis=1)

    mid = shapely.line_interpolate_point(geoms, 0.5, normalized=True)
    mi, _ = tree.query(mid, predicate="within")
    inside = np.zeros(n, dtype=bool)
    inside[mi] = True
    out["bldg_mid_inside"] = inside.astype(int)
    ends_in = np.zeros(n, dtype=int)
    for f in (0.0, 1.0):
        p = shapely.line_interpolate_point(geoms, f, normalized=True)
        ei, _ = tree.query(p, predicate="within")
        ends_in[np.unique(ei)] += 1
    out["bldg_n_ends_inside"] = ends_in

    cen = shapely.get_coordinates(shapely.centroid(b))
    area = shapely.area(b)
    ktree = cKDTree(cen)
    mxy = shapely.get_coordinates(mid)
    idx = ktree.query_ball_point(mxy, 50.0)
    out["bldg_count_50m"] = np.array([len(i) for i in idx])
    out["bldg_area_mean_50m"] = np.array([area[i].mean() if len(i) else 0.0 for i in idx])

    share = np.full(n, np.nan)
    if len(faces):
        ftree = shapely.STRtree(faces)
        bi, fi = ftree.query(shapely.points(cen), predicate="within")
        built = np.bincount(fi, weights=area[bi], minlength=len(faces))
        fshare = np.minimum(built / np.maximum(shapely.area(faces), 1e-9), 1.0)
        pi, pf = ftree.query(mid, predicate="within")
        share[pi] = fshare[pf]
    out["face_built_share"] = share
    court = enclosed(mid, tree) & ~inside
    out["bldg_in_courtyard"] = court.astype(int)
    return out
