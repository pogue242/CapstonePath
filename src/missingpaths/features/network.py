# network features: detour, dead ends, nearby roads
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from missingpaths.geom import angle_diff, segment_bearing
from missingpaths.graph.candidates import EdgeIndex
from missingpaths.graph.walknet import WalkGraph

PED = {"footway", "path", "pedestrian", "steps", "corridor", "track", "bridleway", "cycleway", "platform"}
MINOR = {"residential", "living_street", "service", "unclassified", "road"}
MAJOR = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link",
         "trunk", "trunk_link"}
AT_NODE_M = 1.0
DETOUR_CAP = 50.0
LOCAL_R = 100.0


def end_node_info(g: WalkGraph, e: np.ndarray, t: np.ndarray):
    ed = g.edges
    L = ed["length"].to_numpy()[e]
    u = ed["u"].to_numpy()[e]
    v = ed["v"].to_numpy()[e]
    deg = g.nodes["degree"].to_numpy()
    at_u = t <= AT_NODE_M
    at_v = (L - t) <= AT_NODE_M
    d = np.full(len(e), 2)
    d[at_u] = deg[u[at_u]]
    d[at_v & ~at_u] = deg[v[at_v & ~at_u]]
    return d, at_u | at_v


class NetworkLayer:

    def __init__(self, g: WalkGraph, eidx: EdgeIndex):
        nxy = shapely.get_coordinates(g.nodes.geometry.to_numpy())
        deg = g.nodes["degree"].to_numpy()
        self.junction_tree = cKDTree(nxy[deg >= 3])
        self.dead_tree = cKDTree(nxy[deg == 1])
        lens = g.edges["length"].to_numpy()
        n = np.maximum(np.floor(lens / 10).astype(int), 1)
        eo = np.repeat(np.arange(len(lens)), n)
        frac = (np.concatenate([np.arange(k) for k in n]) + 0.5) / n[eo]
        pts = shapely.get_coordinates(shapely.line_interpolate_point(eidx.geom[eo], frac * lens[eo]))
        self.sample_w = (lens / n)[eo]
        self.sample_tree = cKDTree(pts)


def network_features(c: pd.DataFrame, g: WalkGraph, eidx: EdgeIndex, faces: np.ndarray,
                     cutoff: float, layer: NetworkLayer | None = None) -> pd.DataFrame:
    layer = layer or NetworkLayer(g, eidx)
    e1, t1 = c["e1"].to_numpy(), c["t1"].to_numpy()
    e2, t2 = c["e2"].to_numpy(), c["t2"].to_numpy()
    out = pd.DataFrame(index=c.index)
    euclid = c["euclid"].to_numpy()
    nd = c["netdist"].to_numpy()
    unreach = ~np.isfinite(nd)
    out["euclid"] = euclid
    out["netdist_capped"] = np.where(unreach, cutoff, nd)
    out["unreachable"] = unreach.astype(int)
    det = np.where(unreach, DETOUR_CAP, np.minimum(c["detour"].to_numpy(), DETOUR_CAP))
    out["detour_capped"] = det
    out["log_detour"] = np.log(det)

    d1, n1 = end_node_info(g, e1, t1)
    d2, n2 = end_node_info(g, e2, t2)
    out["deg_min"] = np.minimum(d1, d2)
    out["deg_max"] = np.maximum(d1, d2)
    out["n_dead_end_ends"] = (n1 & (d1 == 1)).astype(int) + (n2 & (d2 == 1)).astype(int)
    out["n_ends_at_node"] = n1.astype(int) + n2.astype(int)

    sb = segment_bearing(c["x1"], c["y1"], c["x2"], c["y2"])
    b1, b2 = eidx.bearing(e1, t1), eidx.bearing(e2, t2)
    a1, a2 = angle_diff(sb, b1), angle_diff(sb, b2)
    out["angle_end_min"] = np.minimum(a1, a2)
    out["angle_end_max"] = np.maximum(a1, a2)
    out["ends_parallel"] = (angle_diff(b1, b2) <= 30).astype(int)

    hw = g.edges["highway"].fillna("").to_numpy(dtype=object)
    for name, cls in (("ped", PED), ("minor_road", MINOR), ("major_road", MAJOR), ("steps", {"steps"})):
        m = np.isin(hw, list(cls))
        out[f"n_ends_on_{name}"] = m[e1].astype(int) + m[e2].astype(int)
    out["n_ends_on_sidewalk"] = eidx.is_sidewalk[e1].astype(int) + eidx.is_sidewalk[e2].astype(int)

    mx = (c["x1"].to_numpy() + c["x2"].to_numpy()) / 2
    my = (c["y1"].to_numpy() + c["y2"].to_numpy()) / 2
    mid = np.c_[mx, my]
    out["junctions_100m"] = layer.junction_tree.query_ball_point(mid, LOCAL_R, return_length=True)
    out["dead_ends_100m"] = layer.dead_tree.query_ball_point(mid, LOCAL_R, return_length=True)
    cnt = layer.sample_tree.query_ball_point(mid, LOCAL_R, return_length=True)
    out["network_m_100m"] = cnt * float(np.mean(layer.sample_w))

    fa, fc = face_lookup(mid, faces)
    out["face_area"] = fa
    out["face_compactness"] = fc
    out["face_found"] = np.isfinite(fa).astype(int)
    for gname in ("A", "B", "C"):
        out[f"gen_{gname}"] = c[f"gen_{gname}"].astype(int).to_numpy()
    return out


def face_lookup(mid: np.ndarray, faces: np.ndarray):
    area = np.full(len(mid), np.nan)
    comp = np.full(len(mid), np.nan)
    if len(faces) == 0:
        return area, comp
    tree = shapely.STRtree(faces)
    pi, fi = tree.query(shapely.points(mid), predicate="within")
    fa = shapely.area(faces)
    fp = shapely.length(faces)
    area[pi] = fa[fi]
    comp[pi] = 4 * np.pi * fa[fi] / np.maximum(fp[fi] ** 2, 1e-9)
    return area, comp
