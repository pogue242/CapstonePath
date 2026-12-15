# draw each candidate as a whole route between two points of the walking network
from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
import rasterio
import shapely
import shapely.ops
from rasterio.features import rasterize
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

ORIGIN = 20037508.342789244
TILE_PX, Z, B = 256, 19, 16
TILE_M = 2 * ORIGIN / 2 ** Z
PX = TILE_M / TILE_PX
AGG = 3
W_CORR, SNAP, FREE_OSM = 20.0, 2.0, 4.0
HOOK = 6.0
SMOOTH = 1.0
STREET, ROUTE_GAIN = 8.0, 0.6
EXT_R, EXT_MAX = 80.0, 40.0
C_BLD, C_ROAD, C_OSM, P_MIN = 3.0, 1.0, 4.0, 0.03
OFFS = [(0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)]
PED_HW = {"footway", "path", "pedestrian", "steps", "corridor", "track", "bridleway", "living_street", "platform",
          "cycleway"}
CAR_HW = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
          "residential", "service", "road", "trunk", "trunk_link", "motorway", "motorway_link"}


class Field:

    def __init__(self, run_dir: Path, cache=6):
        self.pdir, self.ddir = run_dir / "prob_city", run_dir / "dir_city"
        self.cache, self.n = OrderedDict(), cache

    def _block(self, br, bc):
        k = (br, bc)
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        f, g = self.pdir / f"{br}_{bc}.tif", self.ddir / f"{br}_{bc}.tif"
        if f.exists() and g.exists():
            with rasterio.open(f) as a, rasterio.open(g) as b:
                v = (a.read(1), b.read(1), b.read(2))
        elif f.exists():
            with rasterio.open(f) as a:
                pr = a.read(1)
            z = np.zeros(pr.shape, np.int8)
            v = (pr, z, z)
        else:
            v = None
        self.cache[k] = v
        if len(self.cache) > self.n:
            self.cache.popitem(last=False)
        return v

    def window(self, x0, y0, x1, y1):
        c0 = int(math.floor((x0 + ORIGIN) / (PX * AGG))) * AGG
        c1 = int(math.ceil((x1 + ORIGIN) / (PX * AGG))) * AGG
        r0 = int(math.floor((ORIGIN - y1) / (PX * AGG))) * AGG
        r1 = int(math.ceil((ORIGIN - y0) / (PX * AGG))) * AGG
        H, W = r1 - r0, c1 - c0
        p = np.zeros((H, W), np.float32)
        dc = np.zeros((H, W), np.float32)
        ds = np.zeros((H, W), np.float32)
        bp = TILE_PX * B
        for br in range(r0 // bp, (r1 - 1) // bp + 1):
            for bc in range(c0 // bp, (c1 - 1) // bp + 1):
                v = self._block(br, bc)
                if v is None:
                    continue
                rr0, rr1 = max(r0, br * bp), min(r1, (br + 1) * bp)
                cc0, cc1 = max(c0, bc * bp), min(c1, (bc + 1) * bp)
                sl = (slice(rr0 - br * bp, rr1 - br * bp), slice(cc0 - bc * bp, cc1 - bc * bp))
                tl = (slice(rr0 - r0, rr1 - r0), slice(cc0 - c0, cc1 - c0))
                p[tl] = v[0][sl] / 255.0
                dc[tl] = v[1][sl] / 127.0
                ds[tl] = v[2][sl] / 127.0
        agg = lambda a: a.reshape(H // AGG, AGG, W // AGG, AGG).mean((1, 3))
        return agg(p), agg(dc), agg(ds), (c0 * PX - ORIGIN, ORIGIN - r0 * PX)


class OsmLayers:

    def __init__(self, ways, buildings):
        w = ways.to_crs(3857)
        hw = w["highway"].fillna("")
        passage = (w["tunnel"].fillna("").isin(["building_passage", "yes", "passage", "covered"])
                   | w["covered"].fillna("").isin(["yes", "arcade", "colonnade", "building_passage", "partial"]))
        walk = ~hw.isin(["motorway", "motorway_link", "trunk", "trunk_link"]) & (hw != "")
        self.net = w.geometry.to_numpy()[walk.to_numpy()]
        self.road = w.geometry.to_numpy()[hw.isin(CAR_HW).to_numpy()]
        self.passage = w.geometry.to_numpy()[passage.to_numpy()]
        self.bld = shapely.make_valid(buildings.to_crs(3857).geometry.to_numpy())
        self.t_net, self.t_road = shapely.STRtree(self.net), shapely.STRtree(self.road)
        self.t_pas, self.t_bld = shapely.STRtree(self.passage), shapely.STRtree(self.bld)

    def clip(self, tree, geoms, box):
        return geoms[tree.query(box)]


def _graph(cost, dc, ds, valid, step_m):
    H, W = cost.shape
    idx = np.arange(H * W).reshape(H, W)
    rows, cols, vals = [], [], []
    for dr, dcl in OFFS:
        a = idx[max(0, -dr):H - max(0, dr), max(0, -dcl):W - max(0, dcl)]
        b = idx[max(0, dr):H + min(0, dr), max(0, dcl):W + min(0, dcl)]
        ok = valid.ravel()[a.ravel()] & valid.ravel()[b.ravel()]
        a, b = a.ravel()[ok], b.ravel()[ok]
        L = step_m * math.hypot(dr, dcl)
        phi = math.atan2(dr, dcl)
        c2, s2 = math.cos(2 * phi), math.sin(2 * phi)
        conf_v = np.hypot(dc.ravel()[b], ds.ravel()[b])
        agree = dc.ravel()[b] * c2 + ds.ravel()[b] * s2
        mis = np.clip((conf_v - agree) / 2, 0, 1)
        rows.append(a)
        cols.append(b)
        vals.append(L * (0.05 + 0.5 * (cost.ravel()[a] + cost.ravel()[b])) * (1 + mis))
    n = H * W
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def _path(pred, src, dst):
    out = [dst]
    while out[-1] != src and out[-1] >= 0:
        out.append(pred[out[-1]])
    return out[::-1] if out[-1] == src else None


def draw(field: Field, osm: OsmLayers, e1, e2, scale: float):
    E1, E2 = np.asarray(e1, float), np.asarray(e2, float)
    seg = shapely.LineString([e1, e2])
    reach = EXT_R * scale
    x0, y0 = min(E1[0], E2[0]) - reach, min(E1[1], E2[1]) - reach
    x1, y1 = max(E1[0], E2[0]) + reach, max(E1[1], E2[1]) + reach
    p, dc, ds, (ox, oy) = field.window(x0, y0, x1, y1)
    H, W = p.shape
    g = PX * AGG
    gm = g / scale
    tr = rasterio.transform.from_origin(ox, oy, g, g)
    box = shapely.box(ox, oy - H * g, ox + W * g, oy)

    def rast(geoms, buf=0.0):
        geoms = [x for x in geoms if x is not None and not x.is_empty]
        if buf:
            geoms = [shapely.buffer(x, buf) for x in geoms]
        if not geoms:
            return np.zeros((H, W), bool)
        return rasterize([(x, 1) for x in geoms], out_shape=(H, W), transform=tr, fill=0, dtype=np.uint8).astype(bool)

    def to_rc(pt):
        return min(max(int((oy - pt[1]) / g), 0), H - 1), min(max(int((pt[0] - ox) / g), 0), W - 1)

    def to_xy(i):
        r, c = divmod(int(i), W)
        return ox + (c + 0.5) * g, oy - (r + 0.5) * g

    net_g = osm.clip(osm.t_net, osm.net, box)
    net = rast(net_g, 1.0 * scale)
    road_g = osm.clip(osm.t_road, osm.road, box)
    road = rast(road_g, 3.0 * scale)
    street = rast(road_g, STREET * scale)
    bld = rast(osm.clip(osm.t_bld, osm.bld, box))
    pas = rast(osm.clip(osm.t_pas, osm.passage, box), 1.5 * scale)
    base = -np.log(np.clip(p, P_MIN, 1)) + C_BLD * (bld & ~pas) + C_ROAD * road
    rr, cc = np.mgrid[0:H, 0:W]
    px_x, px_y = ox + (cc + 0.5) * g, oy - (rr + 0.5) * g
    net_union = shapely.union_all(net_g) if len(net_g) else None

    corr = rast([shapely.buffer(seg, W_CORR * scale)])
    near_e = rast([shapely.Point(e1), shapely.Point(e2)], FREE_OSM * scale)
    cost_mid = base + C_OSM * (net & ~near_e) + C_ROAD * (street & ~near_e)
    s1, s2 = to_rc(e1), to_rc(e2)
    Gm = _graph(cost_mid, dc, ds, corr | near_e, gm)
    dist, pred = dijkstra(Gm, indices=s1[0] * W + s1[1], return_predecessors=True)
    mid = _path(pred, s1[0] * W + s1[1], s2[0] * W + s2[1]) if np.isfinite(dist[s2[0] * W + s2[1]]) else None
    out = {"route": None, "anchored_1": False, "anchored_2": False, "ext_1_m": np.nan, "ext_2_m": np.nan}
    if mid is None:
        return out
    n_st = max(int(np.hypot(s2[0] - s1[0], s2[1] - s1[1])) + 1, 2)
    sr = np.round(np.linspace(s1[0], s2[0], n_st)).astype(int)
    sc = np.round(np.linspace(s1[1], s2[1], n_st)).astype(int)
    straight = list(dict.fromkeys((sr * W + sc).tolist()))
    st_cost = float(np.sum(0.05 + cost_mid.ravel()[straight]) * gm)
    out["mid_straight"] = bool(dist[mid[-1]] > ROUTE_GAIN * st_cost)
    if out["mid_straight"]:
        mid = straight

    Ge = _graph(base, dc, ds, np.ones((H, W), bool), gm)
    exts = []
    for k, (E, O) in enumerate(((E1, E2), (E2, E1)), start=1):
        pt = shapely.Point(E)
        if net_union is not None and shapely.distance(pt, net_union) <= SNAP * scale:
            out[f"anchored_{k}"], out[f"ext_{k}_m"] = True, 0.0
            exts.append([])
            continue
        u = E - O
        u = u / max(np.hypot(*u), 1e-9)
        fwd = ((px_x - E[0]) * u[0] + (px_y - E[1]) * u[1]) >= 0.5 * scale
        disc = np.hypot(px_x - E[0], px_y - E[1]) <= reach
        away = np.hypot(px_x - O[0], px_y - O[1]) > FREE_OSM * scale
        tgt = np.flatnonzero(((net | street) & fwd & disc & away).ravel())
        if len(tgt) == 0:
            exts.append([])
            continue
        src = to_rc(E)
        d, pr = dijkstra(Ge, indices=src[0] * W + src[1], return_predecessors=True, limit=EXT_MAX)
        ok = tgt[np.isfinite(d[tgt])]
        if len(ok) == 0:
            exts.append([])
            continue
        best = ok[np.argmin(d[ok])]
        path = _path(pr, src[0] * W + src[1], best)
        if path is None:
            exts.append([])
            continue
        out[f"anchored_{k}"] = True
        out[f"ext_{k}_m"] = float(np.hypot(np.diff(np.array(path) // W), np.diff(np.array(path) % W)).sum() * gm)
        exts.append(path)
    path = exts[0][::-1][:-1] + mid + exts[1][1:]
    pv = p.ravel()[path]
    step = np.r_[0, np.hypot(np.diff(np.array(path) // W), np.diff(np.array(path) % W))] * gm
    low = pv < 0.3
    run = best_run = 0.0
    for s_, l_ in zip(step, low):
        run = run + s_ if l_ else 0.0
        best_run = max(best_run, run)
    pix = lambda ids: [to_xy(i) for i in ids]
    if out["mid_straight"]:
        mid_xy = [tuple(E1), tuple(E2)]
    else:
        inner = [q for q in pix(mid[1:-1]) if math.dist(q, E1) > HOOK * scale and math.dist(q, E2) > HOOK * scale]
        ends = [tuple(E1), tuple(E2)]
        if inner and net_union is not None:
            for k, q in ((0, inner[0]), (1, inner[-1])):
                if exts[k] == [] and out[f"anchored_{k + 1}"]:
                    nq = shapely.ops.nearest_points(net_union, shapely.Point(q))[0]
                    if nq.distance(shapely.Point(q)) <= (HOOK + 2) * scale:
                        ends[k] = (nq.x, nq.y)
        mid_xy = [ends[0]] + inner + [ends[1]]
    xy = pix(exts[0][::-1][:-1]) + mid_xy + pix(exts[1][1:])
    if len(xy) < 2:
        return out
    line = shapely.simplify(shapely.LineString(xy), SMOOTH * scale)
    L = float(step.sum())
    eu = math.dist(xy[0], xy[-1]) / scale
    conf = np.hypot(dc.ravel()[path], ds.ravel()[path])
    out.update(route=line, r_len_m=L, r_len_ratio=L / max(eu, 1.0), r_p_mean=float(pv.mean()), r_p_min=float(pv.min()),
               r_p10=float(np.percentile(pv, 10)), r_low_run_m=float(best_run),
               r_bld_share=float(bld.ravel()[path].mean()), r_road_share=float(road.ravel()[path].mean()),
               r_osm_share=float((net & ~near_e).ravel()[path].mean()), r_dir_conf=float(conf.mean()),
               r_mid_cost_per_m=float(dist[mid[-1]] / max(len(mid) * gm, 1.0)))
    return out
