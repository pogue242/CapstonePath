# trace candidate lines across the whole city
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from skimage.measure import label as cc_label
from skimage.morphology import remove_small_objects, skeletonize

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from pipeline.photo import photo_common as PC

CRS = "EPSG:31256"
SCALE = 1.0 / np.cos(np.radians(48.2))


def trace_block(path, edges_merc, to_m):
    with rasterio.open(path) as src:
        p = src.read(1).astype(np.float32) / 255
        tr = src.transform
    px = tr.a
    walk = remove_small_objects(p >= 0.5, min_size=int(8 * SCALE ** 2 / px ** 2 * 10))
    if not walk.any():
        return []
    dist = distance_transform_edt(walk) * px / SCALE
    sk = skeletonize(walk)
    if len(edges_merc):
        near = rasterize([(g, 1) for g in shapely.buffer(edges_merc, 3.0 * SCALE)], out_shape=sk.shape,
                         transform=tr, fill=0, dtype=np.uint8)
        sk &= near == 0
    lab = cc_label(sk, connectivity=2)
    out = []
    from skimage.measure import regionprops
    for reg in regionprops(lab):
        rr, cc = reg.coords[:, 0], reg.coords[:, 1]
        sk_len = len(rr) * px / SCALE
        if sk_len < 8.0:
            continue
        x, y = rasterio.transform.xy(tr, rr, cc)
        mx, my = to_m.transform(np.asarray(x), np.asarray(y))
        xy = np.c_[mx, my]
        c = xy - xy.mean(axis=0)
        ax = np.linalg.svd(c, full_matrices=False)[2][0]
        t = c @ ax
        lo, hi = t.min(), t.max()
        a_end, z_end = xy[np.argmin(t)], xy[np.argmax(t)]
        straight = float(np.hypot(*(z_end - a_end)) / max(sk_len, 1e-6))
        width = float(np.median(dist[rr, cc]) * 2)
        nb = max(1, int(np.ceil((hi - lo) / 30.0)))
        edges = np.linspace(lo, hi, nb + 1)
        for b in range(nb):
            m = (t >= edges[b]) & (t <= edges[b + 1])
            if m.sum() < 2:
                continue
            a, z = xy[m][np.argmin(t[m])], xy[m][np.argmax(t[m])]
            if np.hypot(*(z - a)) >= 6.0:
                out.append(("P_trace", a, z, straight, width, sk_len))
        out.append(("P_end", a_end, None, straight, width, sk_len))
        out.append(("P_end", z_end, None, straight, width, sk_len))
    return out


def main(city="vienna"):
    rdir = PC.run_dir(city)
    files = sorted((rdir / "prob_city").glob("*.tif"))
    edges = gpd.read_file(PC.ROOT / "data" / "interim" / city / "walk_graph_original.gpkg", layer="edges")
    etree = shapely.STRtree(edges.geometry.to_numpy())
    edges_merc = edges.to_crs(3857).geometry.to_numpy()
    etree3857 = shapely.STRtree(edges_merc)
    to_m = Transformer.from_crs("EPSG:3857", CRS, always_xy=True)
    rows = []
    for i, f in enumerate(files):
        with rasterio.open(f) as src:
            box = shapely.box(*src.bounds)
        loc = edges_merc[etree3857.query(shapely.buffer(box, 20))]
        for kind, a, z, straight, width, sk_len in trace_block(f, loc, to_m):
            base = {"block": f.stem, "straightness": round(straight, 3), "width_m": round(width, 2),
                    "piece_len_m": round(sk_len, 1)}
            if kind == "P_trace":
                rows.append({**base, "gen": "P_trace", "geometry": shapely.LineString([a, z])})
            else:
                pt = shapely.Point(a)
                j = etree.query_nearest(pt, max_distance=30.0, all_matches=False)
                if len(j):
                    q = shapely.ops.nearest_points(pt, edges.geometry.iat[int(j[0])])[1]
                    if 2.0 <= pt.distance(q) <= 30.0:
                        rows.append({**base, "gen": "P_conn", "geometry": shapely.LineString([pt, q])})
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(files)} blocks, {len(rows):,} candidates", flush=True)
    pc = gpd.GeoDataFrame(rows, crs=CRS)
    pc.to_file(rdir / "photo_candidates_city.gpkg", layer="photo_candidates", driver="GPKG")
    print("DONE", pc["gen"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    import shapely.ops
    main(*sys.argv[1:])
