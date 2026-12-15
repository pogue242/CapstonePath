# trace the whole city with the tracing fixes
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
import shapely.ops
from pyproj import Transformer
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csgraph

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import photo_drawing as P
from pipeline.photo import photo_common as PC

CRS = "EPSG:31256"
_E = {}


def init(run):
    os.environ["PHOTO_RUN"] = run
    PC.RUN = run
    edges = gpd.read_file(PC.ROOT / "data" / "interim" / "vienna" / "walk_graph_original.gpkg", layer="edges")
    _E["edges"] = edges.geometry.to_numpy()
    _E["etree"] = shapely.STRtree(_E["edges"])
    _E["e3857"] = edges.to_crs(3857).geometry.to_numpy()
    _E["etree3857"] = shapely.STRtree(_E["e3857"])
    _E["to_m"] = Transformer.from_crs("EPSG:3857", CRS, always_xy=True)


def trace_block(f):
    with rasterio.open(f) as src:
        prob = src.read(1).astype(np.float32) / 255
        tr = src.transform
        box = shapely.box(*src.bounds)
    px = tr.a
    px_g = px / P.SCALE
    walk, sk, _ = P.draw(prob, px, "c1")
    if not sk.any():
        return []
    dist = distance_transform_edt(walk) * px_g
    loc = _E["e3857"][_E["etree3857"].query(shapely.buffer(box, 20))]
    if len(loc):
        near = rasterize([(g, 1) for g in shapely.buffer(loc, 3.0 * P.SCALE)], out_shape=sk.shape, transform=tr,
                         fill=0, dtype=np.uint8)
        sk &= near == 0
    G, rr, cc = P.graph(sk, px_g)
    if len(rr) == 0:
        return []
    deg = P.degrees(G)
    _, piece = csgraph.connected_components(G, directed=False)
    plen = np.bincount(piece, minlength=piece.max() + 1) * px_g
    keep = deg < 3
    Gb = G[keep][:, keep]
    nb, lab = csgraph.connected_components(Gb, directed=False)
    kidx = np.flatnonzero(keep)
    degb = P.degrees(Gb)
    out = []
    to_m = _E["to_m"]
    for b in range(nb):
        members = np.flatnonzero(lab == b)
        node = kidx[members]
        if plen[piece[node[0]]] < 8.0 or len(members) < 2:
            continue
        ends = members[degb[members] <= 1]
        if len(ends) >= 2:
            a, z = kidx[ends[0]], kidx[ends[-1]]
        else:
            pts = np.c_[rr[node], cc[node]]
            d = ((pts[:, None] - pts[None]) ** 2).sum(-1) if len(node) < 3000 else None
            if d is None:
                continue
            i, j = np.unravel_index(np.argmax(d), d.shape)
            a, z = node[i], node[j]
        x, y = rasterio.transform.xy(tr, [rr[a], rr[z]], [cc[a], cc[z]])
        mx, my = to_m.transform(np.asarray(x), np.asarray(y))
        A, Z = np.array([mx[0], my[0]]), np.array([mx[1], my[1]])
        length = len(node) * px_g
        chord = float(np.hypot(*(Z - A)))
        base = {"block": Path(f).stem, "straightness": round(chord / max(length, 1e-6), 3),
                "width_m": round(float(np.median(dist[rr[node], cc[node]]) * 2), 2), "piece_len_m": round(length, 1)}
        if chord >= 6.0:
            out.append({**base, "gen": "P_trace", "geometry": shapely.LineString([A, Z])})
        for e_px, E in ((a, A), (z, Z)):
            if deg[e_px] != 1:
                continue
            pt = shapely.Point(E)
            j = _E["etree"].query_nearest(pt, max_distance=30.0, all_matches=False)
            if len(j):
                q = shapely.ops.nearest_points(pt, _E["edges"][int(j[0])])[1]
                if 2.0 <= pt.distance(q) <= 30.0:
                    out.append({**base, "gen": "P_conn", "geometry": shapely.LineString([pt, q])})
    return out


def main(run, workers=4):
    os.environ["PHOTO_RUN"] = run
    PC.RUN = run
    rdir = PC.run_dir("vienna")
    files = sorted(str(f) for f in (rdir / "prob_city").glob("*.tif"))
    rows = []
    with Pool(int(workers), initializer=init, initargs=(run,)) as pool:
        for i, r in enumerate(pool.imap(trace_block, files, chunksize=4)):
            rows += r
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(files)} blocks, {len(rows):,} candidates", flush=True)
    pc = gpd.GeoDataFrame(rows, crs=CRS)
    pc.to_file(rdir / "photo_candidates_city.gpkg", layer="photo_candidates", driver="GPKG")
    print("DONE", pc["gen"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
