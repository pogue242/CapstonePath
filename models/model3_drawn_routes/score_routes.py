# score drawn routes against the answer key
import sys
from pathlib import Path
import numpy as np
import shapely

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


COVER_MIN, ONPATH_MIN, ONPATH_TOL, COVER_TOL, STEP = 0.6, 0.8, 10.0, 8.0, 2.0


class Refs:

    def __init__(self, city):
        import missingpaths
        from missingpaths import pipeline as P
        from missingpaths.io import gip
        w = P.walkable_osm(city)
        g = gip.read_links(city)
        g = g[g["walkable"]].to_crs(w.crs)
        self.lines = np.r_[w.geometry.to_numpy(), g.geometry.to_numpy()]
        self.tree = shapely.STRtree(self.lines)


def onpath_share(line, gap_geom, refs: Refs):
    n = max(int(np.ceil(line.length / STEP)), 2)
    pts = shapely.line_interpolate_point(line, np.linspace(0, 1, n), normalized=True)
    near = shapely.dwithin(pts, gap_geom, ONPATH_TOL)
    idx = refs.tree.query(pts, predicate="dwithin", distance=ONPATH_TOL)
    near[np.unique(idx[0])] = True
    return float(near.mean())


def cover(line, gap_geom):
    return float(shapely.length(shapely.intersection(gap_geom, shapely.buffer(line, COVER_TOL)))
                 / max(shapely.length(gap_geom), 1e-9))


def whole(lines, joined, hit, fid, gaps_by_id, refs: Refs):
    n = len(lines)
    w, cv, op = np.zeros(n, bool), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        if not hit[i] or lines[i] is None or not isinstance(fid[i], str) or fid[i] not in gaps_by_id.index:
            continue
        g = gaps_by_id.loc[fid[i]]
        cv[i] = cover(lines[i], g)
        op[i] = onpath_share(lines[i], g, refs)
        w[i] = bool(joined[i]) and cv[i] >= COVER_MIN and op[i] >= ONPATH_MIN
    return w, cv, op
