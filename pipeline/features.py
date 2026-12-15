# split districts into groups and compute candidate features
from pathlib import Path
import sys
import time
from multiprocessing import Pool


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from missingpaths import setup_environment
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import yaml

from missingpaths import config
from missingpaths import pipeline as P
from missingpaths.model import splits as MS
from missingpaths.rebuild import common as C

W = {}


START = time.time()


def t(msg):
    print(f"[{time.time() - START:7.0f}s] {msg}", flush=True)


def lock():
    return yaml.safe_load((config.CONFIG_DIR / "rebuild_locked.yaml").read_text(encoding="utf-8"))


def split(city):
    lk = lock()
    v = lk["vienna"]
    folds_doc = {"test_districts": v["test_districts"], "folds": v["folds"]}
    cands = gpd.read_parquet(C.interim(city) / "candidates.parquet")
    labels = pd.read_parquet(C.interim(city) / "candidate_labels.parquet")
    d = gpd.read_file(config.interim_dir(city) / "districts.gpkg")
    gaps = gpd.read_file(C.interim(city) / "real_gaps.gpkg", layer="real_gaps")
    area_of = MS.district_to_area(folds_doc)
    gap_area = gaps.set_index("gap_id")["district"].map(area_of)
    fa = pd.Series(labels["feature_id"].map(gap_area).to_numpy(), index=cands.index)
    sp = MS.assign_areas(cands, d, folds_doc, lk["split_buffer_m"], feature_area=fa)
    MS.check_split_integrity(sp, cands, d, folds_doc, lk["split_buffer_m"],
                             feature_ids=pd.Series(labels["feature_id"].to_numpy(), index=cands.index))
    sp.to_parquet(C.interim(city) / "candidate_split.parquet")
    tab = pd.crosstab(sp["area"].fillna("none"), sp["in_buffer"])
    tab.to_csv(C.tables() / f"{city}_candidate_split_counts.csv")
    C.log("split", "usable_candidates", int((~sp["in_buffer"]).sum()), area=city, note=tab.to_json())
    t(f"split:\n{tab}")


def city_split(city):
    cands = gpd.read_parquet(C.interim(city) / "candidates.parquet")
    sp = pd.DataFrame({"cand_id": cands["cand_id"].to_numpy(), "district": city,
                       "area": f"city_{city}", "in_buffer": False})
    sp.to_parquet(C.interim(city) / "candidate_split.parquet")
    C.log("split", "usable_candidates", len(sp), area=city)
    t(f"city split: {len(sp):,}")


def init(city):
    import missingpaths
    from missingpaths.features.buildings import BuildingLayer
    from missingpaths.features.context import ContextLayers
    from missingpaths.features.network import NetworkLayer
    from missingpaths.graph.candidates import EdgeIndex, GenParams, block_faces
    from missingpaths.graph import walknet
    from missingpaths.io import osm
    from missingpaths.rebuild import osm_extra
    from missingpaths.rebuild.features import ExtraLayers
    g = walknet.load_graph(P.graph_path(city, "original"))
    p = GenParams.from_config(config.params())
    eidx = EdgeIndex(g)
    W.update(g=g, p=p, eidx=eidx, faces=block_faces(eidx, p), net=NetworkLayer(g, eidx),
             bld=BuildingLayer(osm.read_polygons(city, "buildings").geometry.to_numpy()),
             ctx=ContextLayers(osm.read_lines(city), osm.read_polygons(city, "areas")),
             ex=ExtraLayers(osm_extra.read_points(city), P.walkable_osm(city),
                            osm_extra.walkable_areas(osm_extra.read_ped_areas(city))))


def work(c: pd.DataFrame) -> pd.DataFrame:
    from missingpaths.features.buildings import building_features
    from missingpaths.features.context import context_features
    from missingpaths.features.network import network_features
    from missingpaths.rebuild.features import REBUILD_COLUMNS, extra_features
    c = c.reset_index(drop=True)
    geoms = shapely.linestrings(c[["x1", "y1", "x2", "y2"]].to_numpy().reshape(-1, 2, 2))
    f = pd.concat([
        network_features(c, W["g"], W["eidx"], W["faces"], W["p"].search_cutoff, W["net"]),
        building_features(c, geoms, W["bld"], W["faces"]),
        context_features(geoms, W["ctx"]),
        extra_features(c, geoms, W["ex"]),
    ], axis=1)[REBUILD_COLUMNS].astype(np.float32)
    f.index = c["cand_id"].to_numpy()
    return f


def features(city, workers=3, chunk=60_000):
    from missingpaths.rebuild.features import assert_clean
    cands = pd.read_parquet(C.interim(city) / "candidates.parquet", columns=None)
    cands = pd.DataFrame(cands.drop(columns="geometry"))
    sp = pd.read_parquet(C.interim(city) / "candidate_split.parquet")
    use = (~sp["in_buffer"]).to_numpy() & sp["area"].notna().to_numpy()
    cands = cands[use].reset_index(drop=True)
    for col in ("gen_A", "gen_B", "gen_C", "gen_E"):
        cands[col] = cands[col].fillna(False).astype(bool)
    chunks = [cands.iloc[s:s + chunk] for s in range(0, len(cands), chunk)]
    t(f"features for {len(cands):,} candidates in {len(chunks)} chunks, {workers} workers")
    parts = []
    with Pool(workers, initializer=init, initargs=(city,)) as pool:
        for i, f in enumerate(pool.imap(work, chunks)):
            parts.append(f)
            if (i + 1) % 5 == 0 or i + 1 == len(chunks):
                t(f"  {i + 1}/{len(chunks)} chunks")
    X = pd.concat(parts)
    X.index.name = "cand_id"
    assert_clean(X.columns)
    X.to_parquet(C.interim(city) / "candidate_features.parquet")
    C.log("features", "n_rows", len(X), area=city, note=f"{X.shape[1]} OSM-only features")
    t(f"saved {X.shape}")


if __name__ == "__main__":
    setup_environment()
    step, city = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "vienna")
    if step == "features":
        features(city, int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    else:
        globals()[step](city)
