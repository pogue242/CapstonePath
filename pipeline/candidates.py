# make map candidates, label them, and check reach
from pathlib import Path
import sys
import time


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
from missingpaths.graph import candidates as CG
from missingpaths.graph import walknet
from missingpaths.io import gip, osm
from missingpaths.labels import candidates_label as CL
from missingpaths.rebuild import common as C
from missingpaths.rebuild import generators as GEN

P.tables_dir = lambda: C.tables()


START = time.time()


def t(msg):
    print(f"[{time.time() - START:7.0f}s] {msg}", flush=True)


def cand_path(city):
    return C.interim(city) / "candidates.parquet"


def buildings_array(city):
    b = osm.read_polygons(city, "buildings").geometry.to_numpy()
    b = shapely.make_valid(b)
    b = shapely.get_parts(b)
    b = b[np.isin(shapely.get_type_id(b), [3]) & (shapely.area(b) > 1.0)]
    return b


def generate(city):
    g = walknet.load_graph(P.graph_path(city, "original"))
    p = CG.GenParams.from_config(config.params())
    abc = CG.generate(g, p)
    stats = pd.DataFrame(abc.attrs.get("generator_stats", []))
    abc.attrs = {}
    t(f"A/B/C: {len(abc):,}")
    eidx = CG.EdgeIndex(g)
    e = GEN.generator_e(eidx, buildings_array(city))
    n_raw = len(e)
    e["detour"] = np.inf
    e["netdist"] = np.inf
    kept, _ = CG.endpoint_nms(e, p.dedupe_m, -e["euclid"].to_numpy())
    e = e.iloc[kept].reset_index(drop=True)
    t(f"E: raw {n_raw:,}, after dedupe {len(e):,}")
    stats = pd.concat([stats, pd.DataFrame([{"generator": "E", "raw": n_raw, "detour_ok": len(e)}])])
    stats.to_csv(C.tables() / f"{city}_rebuild_generator_stats.csv", index=False)
    a = pd.DataFrame(abc.drop(columns="geometry"))
    a["gen_E"] = False
    a["free_end"] = 0
    a["far_end_way_m"] = 0.0
    a["wall_depth_m"] = 0.0
    a["wall_start_m"] = 0.0
    e2 = e.drop(columns=["gen"]).assign(gen_A=False, gen_B=False, gen_C=False, gen_E=True, free_end=1)
    allc = pd.concat([a.drop(columns=["cand_id"]), e2], ignore_index=True)
    allc.insert(0, "cand_id", np.arange(len(allc)))
    geom = shapely.linestrings(allc[["x1", "y1", "x2", "y2"]].to_numpy().reshape(-1, 2, 2))
    gdf = gpd.GeoDataFrame(allc, geometry=geom, crs=g.edges.crs)
    gdf.to_parquet(cand_path(city))
    C.log("candidates", "n_candidates", len(gdf), area=city,
          note=f"A/B/C {len(abc)}; E {len(e)}")
    t(f"saved {len(gdf):,} candidates")


def real_gaps(city):
    gp = gpd.read_file(C.interim(city) / "real_gaps.gpkg", layer="real_gaps")
    gp["feature_id"] = gp["gap_id"]
    gp["target"] = True
    gp["cls"] = gp["group"]
    gp["stratum"] = gp["group"]
    gp["origin"] = "natural"
    return gp


def label(city):
    lk = config.locked()
    lab = lk["label"]
    cands = gpd.read_parquet(cand_path(city))
    gaps = real_gaps(city)
    gl = gip.read_links(city)
    gl = gl[gl["walkable"]].explode(index_parts=False).reset_index(drop=True)
    ways = P.walkable_osm(city)
    t(f"labelling {len(cands):,} candidates against {len(gaps):,} real gaps")
    out = []
    chunk = 400_000
    for s in range(0, len(cands), chunk):
        c = cands.iloc[s:s + chunk].reset_index(drop=True)
        lb, _ = CL.label_candidates(c, gaps, gl, ways, lab["position_tol_m"], lab["angle_deg"],
                                    lk["match"]["matched_min_coverage"], lk["match"]["partial_min_coverage"])
        out.append(lb)
        t(f"  labelled {s + len(c):,}")
    labels = pd.concat(out, ignore_index=True)
    labels.to_parquet(C.interim(city) / "candidate_labels.parquet")
    vc = labels["label"].value_counts().to_dict()
    C.log("labels", "positives", vc.get("positive", 0), area=city, note=str(vc))
    t(f"labels: {vc}")


def reach(city):
    lab = config.locked()["label"]
    pos_min = config.locked()["match"]["matched_min_coverage"]
    lock = yaml.safe_load((config.CONFIG_DIR / "rebuild_locked.yaml").read_text(encoding="utf-8"))
    test = set(lock["vienna"]["test_districts"])
    gaps = real_gaps(city)
    tg = gaps[~gaps["district"].isin(test) & gaps["district"].notna()].reset_index(drop=True)
    cands = gpd.read_parquet(cand_path(city))
    near = np.unique(cands.sindex.query(tg.geometry.buffer(lab["position_tol_m"]), predicate="intersects")[1])
    sub = cands.iloc[near].reset_index(drop=True)
    hits = CL.feature_hits(sub, tg, lab["position_tol_m"], lab["angle_deg"])
    maxe = config.params()["candidates"]["max_euclid_m"]
    rows = []
    sources = {"A": "gen_A", "B": "gen_B", "C": "gen_C", "E": "gen_E"}
    for name, cols in [("all_map_sources", list(sources.values())), ("A+B+C (first study)", ["gen_A", "gen_B", "gen_C"])] + \
            [(k, [v]) for k, v in sources.items()]:
        ids = np.flatnonzero(sub[cols].any(axis=1).to_numpy())
        r = CL.recall_table(tg, hits[hits["cand"].isin(ids)], pos_min, maxe, ("group",))
        tot = CL.recall_table(tg.assign(_all="all"), hits[hits["cand"].isin(ids)], pos_min, maxe, ("_all",))
        tot = tot.rename(columns={"_all": "group"})
        rows.append(pd.concat([r, tot]).assign(source=name))
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(C.tables() / f"{city}_reach_by_group_source_train.csv", index=False)
    targets = lock["vienna"]["reach_targets"]
    allm = tab[tab["source"] == "all_map_sources"].set_index("group")["recall"].to_dict()
    verdict = {g: {"reach": allm.get(g), "target": tv, "met": (allm.get(g) or 0) >= tv} for g, tv in targets.items()}
    C.write_json(C.tables() / f"{city}_reach_verdict_train.json", verdict)
    for g, v in verdict.items():
        C.log("reach", f"reach_{g}", v["reach"], area=city, split="train", note=f"target {v['target']}; met {v['met']}")
    t(f"reach: {verdict}")


if __name__ == "__main__":
    setup_environment()
    step, city = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "vienna")
    globals()[step](city)
