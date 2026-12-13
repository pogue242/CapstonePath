# courtyard search: candidates from building walls
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

from missingpaths.geom import bearing_at
from missingpaths.graph.candidates import EdgeIndex, filter_visible

E_STEP_M = 10.0
E_RAY_M = 60.0
E_MAX_FRONT_M = 15.0
E_MIN_DEPTH_M = 3.0
E_MAX_DEPTH_M = 40.0
E_BEYOND_M = 2.0
MERGE_GAP_M = 0.5


def _ray_blocks(rays: np.ndarray, b_geoms: np.ndarray, b_tree: shapely.STRtree) -> pd.DataFrame:
    ri, bj = b_tree.query(rays, predicate="intersects")
    if len(ri) == 0:
        return pd.DataFrame(columns=["ray", "start", "end"])
    inter = shapely.intersection(rays[ri], b_geoms[bj])
    parts, pidx = shapely.get_parts(inter, return_index=True)
    ok = shapely.get_type_id(parts) == 1
    parts, pidx = parts[ok], pidx[ok]
    ray_of = ri[pidx]
    a = shapely.line_locate_point(rays[ray_of], shapely.get_point(parts, 0))
    b = shapely.line_locate_point(rays[ray_of], shapely.get_point(parts, -1))
    df = pd.DataFrame({"ray": ray_of, "start": np.minimum(a, b), "end": np.maximum(a, b)})
    df = df.sort_values(["ray", "start"]).reset_index(drop=True)
    prev_end = df.groupby("ray")["end"].transform(lambda s: s.cummax().shift(1))
    new_block = prev_end.isna() | (df["start"] > prev_end + MERGE_GAP_M)
    df["block"] = new_block.groupby(df["ray"]).cumsum()
    first = df[df["block"] == 1].groupby("ray").agg(start=("start", "min"), end=("end", "max")).reset_index()
    return first


def generator_e(eidx: EdgeIndex, b_geoms: np.ndarray, b_tree: shapely.STRtree | None = None,
                chunk: int = 200_000) -> pd.DataFrame:
    geom = eidx.geom
    use = ~eidx.off_level
    lens = shapely.length(geom)
    n = np.where(use, np.maximum(np.floor(lens / E_STEP_M).astype(int), 1), 0)
    e_of = np.repeat(np.arange(len(geom)), n)
    frac = (np.concatenate([np.arange(k) for k in n if k > 0]) + 0.5) / n[e_of]
    t = frac * lens[e_of]
    pts = shapely.line_interpolate_point(geom[e_of], t)
    xy = shapely.get_coordinates(pts)
    b = np.radians(bearing_at(geom[e_of], t, h=2.0))
    nx_, ny_ = -np.sin(b), np.cos(b)
    b_tree = b_tree or shapely.STRtree(b_geoms)
    frames = []
    for side in (1.0, -1.0):
        dx, dy = side * nx_, side * ny_
        for s in range(0, len(xy), chunk):
            sl = slice(s, s + chunk)
            p0 = xy[sl]
            rays = shapely.linestrings(np.stack([p0, p0 + np.c_[dx[sl], dy[sl]] * E_RAY_M], axis=1))
            blk = _ray_blocks(rays, b_geoms, b_tree)
            if blk.empty:
                continue
            depth = blk["end"] - blk["start"]
            far = blk["end"] + E_BEYOND_M
            ok = (blk["start"] <= E_MAX_FRONT_M) & (depth >= E_MIN_DEPTH_M) & (depth <= E_MAX_DEPTH_M) & (far < E_RAY_M)
            blk = blk[ok]
            r = blk["ray"].to_numpy() + s
            fx = xy[r, 0] + dx[r] * blk["end"].to_numpy() + dx[r] * E_BEYOND_M
            fy = xy[r, 1] + dy[r] * blk["end"].to_numpy() + dy[r] * E_BEYOND_M
            frames.append(pd.DataFrame({"e1": e_of[r], "t1": t[r], "x1": xy[r, 0], "y1": xy[r, 1],
                                        "x2": fx, "y2": fy, "wall_start_m": blk["start"].to_numpy(),
                                        "wall_depth_m": (blk["end"] - blk["start"]).to_numpy()}))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    far_pts = shapely.points(df[["x2", "y2"]].to_numpy())
    inside, _ = b_tree.query(far_pts, predicate="within")
    df = df[~np.isin(np.arange(len(df)), inside)].reset_index(drop=True)
    df["euclid"] = np.hypot(df["x2"] - df["x1"], df["y2"] - df["y1"])
    df["e2"] = df["e1"]
    df["t2"] = df["t1"]
    df = filter_visible(df, eidx)
    far_pts = shapely.points(df[["x2", "y2"]].to_numpy())
    near = eidx.tree.query_nearest(far_pts, return_distance=True, all_matches=False)
    order = np.argsort(near[0][0])
    e2 = near[0][1][order]
    dist = near[1][order]
    df["e2"] = e2
    df["t2"] = shapely.line_locate_point(geom[e2], far_pts)
    df["far_end_way_m"] = dist
    df["gen"] = "E"
    return df
