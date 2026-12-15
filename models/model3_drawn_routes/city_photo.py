# photo candidates and photo features for any city from one photo run
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


import numpy as np

LAT = {"vienna": 48.2, "graz": 47.07, "klagenfurt": 46.62, "salzburg": 47.80, "innsbruck": 47.26, "linz": 48.31}


def _init_trace(city, run):
    import geopandas as gpd
    import shapely
    from pyproj import Transformer
    from models.model3_drawn_routes import photo_drawing as PCm
    from models.model3_drawn_routes import trace_city as T
    from pipeline.photo import photo_common as PC
    from missingpaths import config
    PCm.SCALE = 1.0 / np.cos(np.radians(LAT[city]))
    os.environ["PHOTO_RUN"] = run
    PC.RUN = run
    edges = gpd.read_file(ROOT / "data" / "interim" / city / "walk_graph_original.gpkg", layer="edges")
    crs = config.metric_crs(city)
    edges = edges.to_crs(crs)
    T._E["edges"] = edges.geometry.to_numpy()
    T._E["etree"] = shapely.STRtree(T._E["edges"])
    T._E["e3857"] = edges.to_crs(3857).geometry.to_numpy()
    T._E["etree3857"] = shapely.STRtree(T._E["e3857"])
    T._E["to_m"] = Transformer.from_crs("EPSG:3857", crs, always_xy=True)


def trace(city, run, workers=4):
    from multiprocessing import Pool
    import geopandas as gpd
    from models.model3_drawn_routes import trace_city as T
    from missingpaths import config
    rdir = ROOT / "data" / "interim" / city / "rebuild" / "photo" / "runs" / run
    files = sorted(str(f) for f in (rdir / "prob_city").glob("*.tif"))
    rows = []
    with Pool(int(workers), initializer=_init_trace, initargs=(city, run)) as pool:
        for i, r in enumerate(pool.imap(T.trace_block, files, chunksize=4)):
            rows += r
            if (i + 1) % 100 == 0:
                print(f"{city}: {i + 1}/{len(files)} blocks, {len(rows):,} candidates", flush=True)
    pc = gpd.GeoDataFrame(rows, geometry="geometry", crs=config.metric_crs(city))
    pc.to_file(rdir / "photo_candidates_city.gpkg", layer="photo_candidates", driver="GPKG")
    print(city, "DONE", pc["gen"].value_counts().to_dict(), flush=True)


def city_roles(city, x1, y1, x2, y2):
    import geopandas as gpd
    import pandas as pd
    import shapely
    from models.model3_drawn_routes.city_splits import BUF, roles
    d = roles(city)
    mid = gpd.GeoDataFrame(geometry=shapely.points((x1 + x2) / 2, (y1 + y2) / 2), crs=d.crs)
    j = gpd.sjoin(mid, d[["name", "role", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()].sort_index()
    out = pd.DataFrame({"district": j["name"].to_numpy(dtype=object),
                        "role": j["role"].fillna("outside").to_numpy(dtype=object)})
    out["in_buffer"] = out["role"] == "outside"
    for r in d["role"].unique():
        if not (d["role"] != r).any():
            continue
        other = d[d["role"] != r].union_all()
        idx = np.flatnonzero(out["role"].to_numpy() == r)
        out.loc[idx[shapely.dwithin(mid.geometry.to_numpy()[idx], other, BUF)], "in_buffer"] = True
    return out


def prep_p_city(city, run):
    from multiprocessing import Pool
    import geopandas as gpd
    import pandas as pd
    import shapely
    from models.model1_ranker import rank as R
    from pipeline import candidates as RC
    from pipeline import features as RF
    from missingpaths import config
    from missingpaths import pipeline as P
    from missingpaths.graph import candidates as CG
    from missingpaths.graph import walknet
    from missingpaths.graph.distance import NetworkDistance
    from missingpaths.io import gip
    from missingpaths.labels import candidates_label as CL
    rd = R.run_dir(city, run)
    pc = gpd.read_file(rd / "photo_candidates_city.gpkg")
    g = walknet.load_graph(P.graph_path(city, "original"))
    pc = pc.to_crs(g.edges.crs)
    eidx = CG.EdgeIndex(g)
    xy = shapely.get_coordinates(pc.geometry.to_numpy()).reshape(-1, 2, 2)
    df = pd.DataFrame({"x1": xy[:, 0, 0], "y1": xy[:, 0, 1], "x2": xy[:, 1, 0], "y2": xy[:, 1, 1]})
    df["euclid"] = np.hypot(df["x2"] - df["x1"], df["y2"] - df["y1"])
    p1, p2 = shapely.points(xy[:, 0]), shapely.points(xy[:, 1])
    df["e1"], df["t1"] = eidx.locate(p1)
    df["e2"], df["t2"] = eidx.locate(p2)
    df["d_end1"] = shapely.distance(p1, eidx.geom[df["e1"].to_numpy()])
    df["d_end2"] = shapely.distance(p2, eidx.geom[df["e2"].to_numpy()])
    p = CG.GenParams.from_config(config.params())
    nd = NetworkDistance(g, cutoff=p.search_cutoff).point_dist(df["e1"].to_numpy(), df["t1"].to_numpy(),
                                                              df["e2"].to_numpy(), df["t2"].to_numpy())
    df["netdist"] = nd + df["d_end1"] + df["d_end2"]
    df["detour"] = df["netdist"] / np.maximum(df["euclid"], 1e-6)
    df["gen"] = pc["gen"].to_numpy()
    for k in ("A", "B", "C", "E"):
        df[f"gen_{k}"] = False
    df["src_P_trace"] = (df["gen"] == "P_trace").astype(int)
    df["src_P_conn"] = (df["gen"] == "P_conn").astype(int)
    df["free_end"] = (np.maximum(df["d_end1"], df["d_end2"]) > 2.0).astype(int)
    df["far_end_way_m"] = np.maximum(df["d_end1"], df["d_end2"])
    df["wall_depth_m"] = 0.0
    df["wall_start_m"] = 0.0
    tr = df["src_P_trace"] == 1
    for a, b in (("p_width_m", "width_m"), ("p_straightness", "straightness"), ("p_piece_len_m", "piece_len_m")):
        df[a] = np.where(tr, pc[b].to_numpy(), np.nan)
    kept, _ = CG.endpoint_nms(df, p.dedupe_m, -df["euclid"].to_numpy())
    df = df.iloc[np.sort(kept)].reset_index(drop=True)
    df.insert(0, "cand_id", R.P_ID0 + np.arange(len(df)))
    geom = shapely.linestrings(df[["x1", "y1", "x2", "y2"]].to_numpy().reshape(-1, 2, 2))
    gdf = gpd.GeoDataFrame(df.drop(columns="gen"), geometry=geom, crs=g.edges.crs)
    R.t(f"{city}: P candidates after dedupe {len(gdf):,} ({int(gdf['src_P_trace'].sum()):,} traced)")
    lab = config.locked()["label"]
    gaps = RC.real_gaps(city)
    gl = gip.read_links(city)
    gl = gl[gl["walkable"]].explode(index_parts=False).reset_index(drop=True)
    lb, _ = CL.label_candidates(gdf, gaps, gl, P.walkable_osm(city), lab["position_tol_m"], lab["angle_deg"],
                                config.locked()["match"]["matched_min_coverage"],
                                config.locked()["match"]["partial_min_coverage"])
    sp = city_roles(city, df["x1"].to_numpy(), df["y1"].to_numpy(), df["x2"].to_numpy(), df["y2"].to_numpy())
    sp.insert(0, "cand_id", df["cand_id"].to_numpy())
    sp["area"] = np.where(sp["in_buffer"], None, "city_" + sp["role"].astype(str))
    use = (~sp["in_buffer"]).to_numpy()
    R.t(f"labels {lb['label'].value_counts().to_dict()}; usable {int(use.sum()):,}")
    sub = pd.DataFrame(gdf.drop(columns="geometry"))[use].reset_index(drop=True)
    chunks = [sub.iloc[s:s + 60_000] for s in range(0, len(sub), 60_000)]
    with Pool(3, initializer=RF.init, initargs=(city,)) as pool:
        Xm = pd.concat(list(pool.imap(RF.work, chunks)))
    xy = sub[["x1", "y1", "x2", "y2"]].to_numpy()
    ph = R.photo_for(shapely.linestrings(xy.reshape(-1, 2, 2)), (xy[:, :2] + xy[:, 2:]) / 2, city, run)
    ph.index = sub["cand_id"].to_numpy()
    X = pd.concat([Xm, ph, sub.set_index("cand_id")[R.P_EXTRA]], axis=1)
    X.index.name = "cand_id"
    gdf.to_parquet(rd / "p_candidates.parquet")
    lb.to_parquet(rd / "p_labels.parquet")
    sp.to_parquet(rd / "p_split.parquet")
    X.to_parquet(rd / "p_features.parquet")
    R.t(f"{city}: saved P features {X.shape}")


def p_osm(city, run):
    import pandas as pd
    import shapely
    from models.model1_ranker import rank as R
    from models.model2_clean_labels.osm_features import CityOSM
    from models.model2_clean_labels.common import OSM_COLS
    from missingpaths import config
    rd = R.run_dir(city, run)
    X = pd.read_parquet(rd / "p_features.parquet", columns=["euclid"])
    e = pd.read_parquet(rd / "p_candidates.parquet", columns=["cand_id", "x1", "y1", "x2", "y2"]).set_index("cand_id")
    e = e.loc[X.index]
    lab = pd.read_parquet(rd / "p_labels.parquet").set_index("cand_id")
    g = shapely.linestrings(np.stack([e[["x1", "y1"]].to_numpy(), e[["x2", "y2"]].to_numpy()], 1))
    f = CityOSM(city, config.metric_crs(city)).features(g, tuple(OSM_COLS))
    f.insert(0, "feature_id", lab.loc[X.index, "feature_id"].to_numpy(dtype=object))
    f.insert(0, "cand_id", X.index.to_numpy())
    f.to_parquet(rd / "p_osm.parquet", index=False)
    R.t(f"{city}: P OSM features {len(f):,}")


def feats(city, run):
    from models.model1_ranker import rank as R
    R.photo_map(city, run)
    if city == "vienna":
        R.prep_p(city, run)
    else:
        prep_p_city(city, run)
    p_osm(city, run)


if __name__ == "__main__":
    {"trace": trace, "feats": feats, "osm": p_osm}[sys.argv[1]](*sys.argv[2:])
