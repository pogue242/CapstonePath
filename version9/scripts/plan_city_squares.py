# photo squares and masks in the other cities
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import missingpaths
import geopandas as gpd
import numpy as np
import shapely

from missingpaths import pipeline as P
from missingpaths.imagery.tiles import tiles_for_bbox
from missingpaths.io import gip, osm
from missingpaths.rebuild import common as C
from missingpaths.rebuild import osm_extra

ROOT = Path(__file__).resolve().parents[2]
CITIES = ROOT / "version8" / "data" / "cities"
SQ, ZOOM = 160.0, 19
N_TRAIN_GAP, N_TRAIN_PATH, N_VAL = 38, 37, 40
PED_HW = {"footway", "path", "pedestrian", "steps", "corridor", "track", "bridleway", "living_street", "platform"}
CAR_HW = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
          "residential", "service", "road", "trunk", "trunk_link"}
ROLE = {"train": "seg_train", "val": "eval", "test": "test"}


def main(city):
    rng = np.random.default_rng(42)
    split = json.loads((CITIES / "split.json").read_text(encoding="utf-8"))["cities"][city]["roles"]
    set_of = {d: ROLE[r] for r, v in split.items() for d in v["districts"]}
    dist = gpd.read_file(CITIES / f"{city}_districts.gpkg")
    dist["set"] = dist["name"].map(set_of)
    dist = dist[dist["set"].notna()]
    sets = dist.dissolve("set").reset_index()
    bnd = [shapely.intersection(sets.geometry.iat[i].boundary, sets.geometry.iat[j].boundary)
           for i in range(len(sets)) for j in range(i + 1, len(sets))]
    bzone = shapely.buffer(shapely.union_all([b for b in bnd if not b.is_empty]), 200 + SQ / 2 * np.sqrt(2))
    inner = {r.set: shapely.buffer(r.geometry, -SQ / 2 * np.sqrt(2)) for r in sets.itertuples()}

    gaps = gpd.read_file(CITIES / f"{city}_gaps.gpkg")
    gaps = gaps[gaps["clean"]]
    mids = shapely.line_interpolate_point(gaps.geometry.to_numpy(), 0.5, normalized=True)
    links = gip.read_links(city)
    links = links[links["walkable"] & links["ped_only"]].to_crs(gaps.crs).reset_index(drop=True)
    lmid = shapely.line_interpolate_point(links.geometry.to_numpy(), 0.5, normalized=True)

    def ok(points, role):
        return np.asarray([shapely.contains(inner[role], p) and not shapely.intersects(bzone, p) for p in points])

    rows = []

    def add(points, role, gap_ids=None, n=None):
        idx = np.flatnonzero(ok(points, role))
        if n is not None and len(idx) > n:
            idx = rng.choice(idx, size=n, replace=False)
        for k in idx:
            p = points[k]
            rows.append({"role": role, "centre_gap": None if gap_ids is None else gap_ids[k],
                         "geometry": shapely.box(p.x - SQ / 2, p.y - SQ / 2, p.x + SQ / 2, p.y + SQ / 2)})

    gid = gaps["gap_id"].to_numpy()
    if "seg_train" in inner:
        add(mids, "seg_train", gid, N_TRAIN_GAP)
        add(lmid, "seg_train", None, N_TRAIN_PATH)
    if "eval" in inner:
        add(mids, "eval", gid, N_VAL)
    sq = gpd.GeoDataFrame(rows, crs=gaps.crs)
    sq.insert(0, "sq_id", [f"{city[:3]}_{i:04d}" for i in range(len(sq))])
    pdir = C.interim(city) / "photo"
    pdir.mkdir(parents=True, exist_ok=True)
    sq.to_file(pdir / "squares.gpkg", layer="squares", driver="GPKG")
    sq_m = sq.to_crs(3857)
    tiles = {r.sq_id: tiles_for_bbox(*r.geometry.bounds, ZOOM) for r in sq_m.itertuples()}
    (pdir / "tiles_squares_z19.json").write_text(json.dumps({"zoom": ZOOM, "layer": "basemap", "tiles": tiles}),
                                                 encoding="utf-8")

    allsq = shapely.union_all(sq.geometry.buffer(5).to_numpy())
    ways = P.walkable_osm(city).to_crs(gaps.crs)
    hw = ways["highway"].fillna("")
    ped = ways[hw.isin(PED_HW) & ways.intersects(allsq)]
    car = ways[hw.isin(CAR_HW) & ways.intersects(allsq)]
    gl = gip.read_links(city).to_crs(gaps.crs)
    gl = gl[gl["walkable"] & gl.intersects(allsq)]
    gped, gcar = gl[gl["ped_only"]], gl[gl["car"]]
    pa = osm_extra.walkable_areas(osm_extra.read_ped_areas(city)).to_crs(gaps.crs)
    pa = pa[pa.intersects(allsq)]
    bld = osm.read_polygons(city, "buildings").to_crs(gaps.crs)
    bld = bld[bld.intersects(allsq)]
    lines = np.r_[ped.geometry.to_numpy(), gped.geometry.to_numpy()]
    pos = shapely.union_all(np.r_[shapely.buffer(lines, 1.25), shapely.make_valid(pa.geometry.to_numpy())])
    ring = shapely.difference(shapely.union_all(shapely.buffer(lines, 2.5)), pos)
    roads = shapely.union_all(shapely.buffer(np.r_[car.geometry.to_numpy(), gcar.geometry.to_numpy()], 4.0))
    roof = shapely.union_all(shapely.make_valid(bld.geometry.to_numpy()))
    pos_open = shapely.difference(pos, roof)
    ignore = shapely.union_all([shapely.difference(roads, pos_open), ring, shapely.intersection(pos, roof)])
    out = gpd.GeoDataFrame({"kind": ["pos", "ignore", "roof"]},
                           geometry=[shapely.intersection(pos_open, allsq), shapely.intersection(ignore, allsq),
                                     shapely.intersection(roof, allsq)], crs=gaps.crs).to_crs(3857)
    out.to_file(pdir / "mask_vectors.gpkg", layer="mask", driver="GPKG")
    summary = {"city": city, "squares": sq["role"].value_counts().to_dict(),
               "tiles": len({t for v in tiles.values() for t in v})}
    print(summary)
    return summary


if __name__ == "__main__":
    main(sys.argv[1])
