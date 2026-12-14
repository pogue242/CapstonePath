# four OSM-only features for every candidate
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "analysis"), str(ROOT / "src")]
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import rebuild_photo_rank as R
from private_access_gaps import excluded_ways
from missingpaths.rebuild import common as C
from missingpaths.labels import confirmed

OUT = ROOT / "version8" / "data"
RUN = "lb2024_z19"
ROAD_CAP = 50.0
SIDE_TOL = 20.0
ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
         "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "service"}


def t(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def feature_ids(ids):
    fmap = pd.concat([pd.read_parquet(C.interim("vienna") / "candidate_labels.parquet", columns=["cand_id", "feature_id"]),
                      pd.read_parquet(R.run_dir("vienna", RUN) / "p_labels.parquet", columns=["cand_id", "feature_id"])]
                     ).drop_duplicates("cand_id").set_index("cand_id")["feature_id"]
    return fmap.reindex(ids).to_numpy()


def share_inside(geoms, polys):
    out = np.zeros(len(geoms))
    if len(polys) == 0:
        return out
    tree = shapely.STRtree(polys)
    li, pi = tree.query(geoms, predicate="intersects")
    if len(li) == 0:
        return out
    inter = shapely.length(shapely.intersection(geoms[li], polys[pi]))
    s = pd.Series(inter).groupby(li).sum()
    ln = np.maximum(shapely.length(geoms[s.index.to_numpy()]), 1e-9)
    out[s.index.to_numpy()] = np.minimum(s.to_numpy() / ln, 1.0)
    return out


class CityOSM:

    def __init__(self, city, crs):
        lines = gpd.read_file(R.config.interim_dir(city) / "osm_lines.gpkg").to_crs(crs)
        self.ref_any = confirmed.mapped_lines(city)
        priv = excluded_ways(lines)
        self.priv = priv[priv["tag"].isin(["access=private", "foot=private"])].explode(index_parts=False).geometry.to_numpy()
        self.roads = lines[lines["highway"].isin(ROADS)].explode(index_parts=False).geometry.to_numpy()
        areas = gpd.read_file(R.config.interim_dir(city) / "osm_polygons.gpkg", layer="areas").to_crs(crs)
        self.parking = shapely.make_valid(areas.loc[areas["amenity"].eq("parking")].geometry.to_numpy())
        self.road_tree = shapely.STRtree(self.roads)

    def features(self, g, cols=("osm_any_cov", "osm_private_cov", "road_dist_m", "parking_frac", "road_parallel_cov")):
        f = {}
        if "osm_any_cov" in cols:
            f["osm_any_cov"] = confirmed.coverage(g, self.ref_any, confirmed.MATCH_TOL)
        if "osm_private_cov" in cols:
            f["osm_private_cov"] = confirmed.coverage(g, self.priv, confirmed.MATCH_TOL) if len(self.priv) else np.zeros(len(g))
        if "road_dist_m" in cols:
            mid = shapely.line_interpolate_point(g, 0.5, normalized=True)
            mi, ri = self.road_tree.query_nearest(mid, max_distance=ROAD_CAP, all_matches=False)
            d = np.full(len(g), ROAD_CAP)
            d[mi] = shapely.distance(mid[mi], self.roads[ri])
            f["road_dist_m"] = d
        if "parking_frac" in cols:
            f["parking_frac"] = share_inside(g, self.parking)
        if "road_parallel_cov" in cols:
            f["road_parallel_cov"] = confirmed.coverage(g, self.roads, SIDE_TOL)
        return pd.DataFrame(f)


def side_only():
    crs = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg", rows=1).crs
    o = CityOSM("vienna", crs)
    for prefix in ("fold", "test"):
        f = pd.read_parquet(OUT / f"osm_features_{prefix}.parquet")
        pool = R.load_both("vienna", RUN, prefix)
        assert (f["cand_id"].to_numpy() == pool["ids"]).all()
        e = pool["ends"]
        g = shapely.linestrings(np.stack([e[["x1", "y1"]].to_numpy(), e[["x2", "y2"]].to_numpy()], 1))
        f["road_parallel_cov"] = o.features(g, ("road_parallel_cov",))["road_parallel_cov"].to_numpy()
        t(f"{prefix}: road_parallel_cov median {f['road_parallel_cov'].median():.3f}, mean {f['road_parallel_cov'].mean():.3f}")
        f.to_parquet(OUT / f"osm_features_{prefix}.parquet", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    crs = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg", rows=1).crs
    lines = gpd.read_file(R.config.interim_dir("vienna") / "osm_lines.gpkg").to_crs(crs)
    ref_any = confirmed.mapped_lines("vienna")
    priv = excluded_ways(lines)
    priv = priv[priv["tag"].isin(["access=private", "foot=private"])].explode(index_parts=False).geometry.to_numpy()
    roads = lines[lines["highway"].isin(ROADS)].explode(index_parts=False).geometry.to_numpy()
    areas = gpd.read_file(R.config.interim_dir("vienna") / "osm_polygons.gpkg", layer="areas").to_crs(crs)
    parking = shapely.make_valid(areas.loc[areas["amenity"].eq("parking")].geometry.to_numpy())
    t(f"OSM: {len(ref_any):,} highway lines, {len(priv):,} private, {len(roads):,} roads, {len(parking):,} parking areas")
    road_tree = shapely.STRtree(roads)
    for prefix in ("fold", "test"):
        pool = R.load_both("vienna", RUN, prefix)
        e = pool["ends"]
        g = shapely.linestrings(np.stack([e[["x1", "y1"]].to_numpy(), e[["x2", "y2"]].to_numpy()], 1))
        t(f"{prefix}: {len(g):,} candidates")
        f = pd.DataFrame({"cand_id": pool["ids"], "src": pool["src"], "feature_id": feature_ids(pool["ids"])})
        f["osm_any_cov"] = confirmed.coverage(g, ref_any, confirmed.MATCH_TOL)
        t("  osm_any_cov done")
        f["osm_private_cov"] = confirmed.coverage(g, priv, confirmed.MATCH_TOL)
        t("  osm_private_cov done")
        mid = shapely.line_interpolate_point(g, 0.5, normalized=True)
        mi, ri = road_tree.query_nearest(mid, max_distance=ROAD_CAP, all_matches=False)
        d = np.full(len(g), ROAD_CAP)
        d[mi] = shapely.distance(mid[mi], roads[ri])
        f["road_dist_m"] = d
        f["parking_frac"] = share_inside(g, parking)
        t(f"  done; medians {f[['osm_any_cov', 'osm_private_cov', 'road_dist_m', 'parking_frac']].median().to_dict()}")
        f.to_parquet(OUT / f"osm_features_{prefix}.parquet", index=False)


if __name__ == "__main__":
    side_only() if sys.argv[1:] == ["side"] else main()
