# draw routes for a list of candidates in parallel, then label them
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import draw as RD

_W = {}


def _init(city, run_dir):
    import missingpaths
    from missingpaths import pipeline as P
    from missingpaths.io import osm
    _W["field"] = RD.Field(Path(run_dir))
    _W["osm"] = RD.OsmLayers(P.walkable_osm(city), osm.read_polygons(city, "buildings"))


def _work(chunk):
    out = []
    for i, x1, y1, x2, y2, sc in chunk:
        try:
            r = RD.draw(_W["field"], _W["osm"], (x1, y1), (x2, y2), sc)
        except Exception as e:
            r = {"route": None, "error": repr(e)[:200]}
        r["i"] = i
        r["route"] = None if r.get("route") is None else shapely.to_wkb(r["route"])
        out.append(r)
    return out


def draw_many(city, run_dir, ends, crs, workers=3, chunk=200):
    to3857 = Transformer.from_crs(crs, 3857, always_xy=True)
    x1, y1 = to3857.transform(ends[:, 0], ends[:, 1])
    x2, y2 = to3857.transform(ends[:, 2], ends[:, 3])
    lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(np.asarray(x1), np.asarray(y1))[1]
    scale = 1.0 / np.cos(np.radians(lat))
    blk = (np.floor((RD.ORIGIN - np.asarray(y1)) / (RD.TILE_M * RD.B)) * 1e6
           + np.floor((np.asarray(x1) + RD.ORIGIN) / (RD.TILE_M * RD.B)))
    order = np.argsort(blk, kind="stable")
    rows = [(int(i), x1[i], y1[i], x2[i], y2[i], float(scale[i])) for i in order]
    chunks = [rows[s:s + chunk] for s in range(0, len(rows), chunk)]
    res = []
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(city, str(run_dir))) as pool:
        for k, part in enumerate(pool.imap(_work, chunks)):
            res += part
            if (k + 1) % 10 == 0:
                print(f"  routes {min((k + 1) * chunk, len(rows)):,}/{len(rows):,}", flush=True)
    df = pd.DataFrame(res).sort_values("i").set_index("i")
    back = Transformer.from_crs(3857, crs, always_xy=True)
    geoms = [None if w is None else shapely.transform(shapely.from_wkb(w), lambda c: np.c_[back.transform(c[:, 0], c[:, 1])])
             for w in df["route"]]
    df["route"] = [None if g is None else shapely.to_wkb(g) for g in geoms]
    return df


def label_routes(routes_wkb, gaps):
    import missingpaths
    from missingpaths.geom import aligned_coverage, explode_lines
    n = len(routes_wkb)
    out = pd.DataFrame({"r_fid": [None] * n, "r_cov": 0.0, "r_y_any": 0, "r_y_clean": 0, "r_gap_cover": np.nan})
    ok = np.flatnonzero([w is not None for w in routes_wkb])
    if len(ok) == 0:
        return out
    geoms = shapely.from_wkb(np.asarray(routes_wkb, dtype=object)[ok])
    parts, owner = explode_lines(gaps.geometry.to_numpy())
    _, h = aligned_coverage(geoms, parts, 10.0, 2.0, 35.0, ref_tree=shapely.STRtree(parts), ref_owner=owner)
    if len(h):
        n_pts = np.maximum(np.ceil(shapely.length(geoms) / 2.0).astype(int), 2)
        h["cov"] = np.minimum(h["n_points"].to_numpy() / n_pts[h["src"].to_numpy()], 1.0)
        b = h.sort_values("cov", ascending=False).drop_duplicates("src")
        b = b[b["cov"] >= 0.8]
        gid = gaps["gap_id"].to_numpy(dtype=object)
        clean = gaps["clean"].to_numpy(dtype=bool)
        rows = ok[b["src"].to_numpy()]
        out.loc[rows, "r_fid"] = gid[b["ref"].to_numpy()]
        out.loc[rows, "r_cov"] = b["cov"].to_numpy()
        out.loc[rows, "r_y_any"] = 1
        out.loc[rows, "r_y_clean"] = clean[b["ref"].to_numpy()].astype(int)
        g_by = gaps.set_index("gap_id").geometry
        for r, g in zip(rows, gid[b["ref"].to_numpy()]):
            geom = g_by.loc[g]
            route = shapely.from_wkb(routes_wkb[r])
            out.loc[r, "r_gap_cover"] = shapely.length(shapely.intersection(geom, shapely.buffer(route, 8.0))) / max(
                shapely.length(geom), 1e-9)
    return out
