# rerun what OSM is missing on a newer OSM file and compare
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from missingpaths import setup_environment
from missingpaths import config

ROOT = config.ROOT
CITY = "vienna"


def patch(tag: str):
    base_interim = config.interim_dir
    base_reports = config.reports_dir

    def interim_dir(city_key):
        p = ROOT / config.params()["paths"]["cache_dir"] / f"{city_key}@{tag}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    snap = ROOT / "reports" / "rebuild" / f"snapshot_{tag}"

    def reports_dir(*sub):
        if sub and sub[0] in ("inventory", "figures"):
            p = snap.joinpath(*sub)
            p.mkdir(parents=True, exist_ok=True)
            return p
        if sub[:1] == ("rebuild",):
            p = snap.joinpath(*sub[1:]) if len(sub) > 1 else snap
            p.mkdir(parents=True, exist_ok=True)
            return p
        return base_reports(*sub)

    config.interim_dir = interim_dir
    config.reports_dir = reports_dir
    fresh = ROOT / "data" / "raw" / "osm_fresh" / f"austria-{tag}.osm.pbf"
    config.osm_pbf_for = lambda city_key: fresh
    from missingpaths.rebuild import common as C
    C.figures = lambda: reports_dir("figures")
    src = base_interim(CITY)
    dst = interim_dir(CITY)
    for f in ("gip.gpkg", "boundary.geojson"):
        if not (dst / f).exists():
            shutil.copy2(src / f, dst / f)
    return snap, src, dst


def run(tag):
    snap, _, _ = patch(tag)
    sys.path.insert(0, str(ROOT / "scripts"))
    import rebuild_stage1_3 as S
    from missingpaths import pipeline as P
    from missingpaths.io import boundary
    from missingpaths.rebuild import common as C
    from missingpaths.rebuild import osm_extra
    P.tables_dir = lambda: C.tables()
    P.m1_clip(CITY)
    b = boundary.city_boundary(CITY)
    osm_extra.clip_ped_areas(CITY, b)
    osm_extra.clip_entrances(CITY, b)
    P.m2_labels(CITY)
    P.m3_match(CITY, write_review=False)
    S.graph(CITY)
    S.unjoined(CITY)
    S.inventory(CITY)
    S.unjoined_report(CITY)
    C.log("snapshot", "done", 1, area=f"{CITY}@{tag}")
    print("DONE", snap)


def compare(tag):
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    from missingpaths.rebuild import common as C
    from missingpaths.rebuild import inventory as INV
    old_i = ROOT / "data" / "interim" / CITY / "rebuild"
    new_i = ROOT / "data" / "interim" / f"{CITY}@{tag}" / "rebuild"
    out = ROOT / "reports" / "rebuild" / f"snapshot_{tag}"
    a = pd.read_parquet(old_i / "inventory_links.parquet")
    b = pd.read_parquet(new_i / "inventory_links.parquet")
    assert len(a) == len(b) and (a["object_id"].to_numpy() == b["object_id"].to_numpy()).all(), "GIP links differ"
    trans = pd.crosstab(a["inv_class"], b["inv_class"])
    trans.to_csv(out / "link_class_transitions.csv")
    g0 = gpd.read_file(old_i / "real_gaps.gpkg", layer="real_gaps")
    g1 = gpd.read_file(new_i / "real_gaps.gpkg", layer="real_gaps")
    sys.path.insert(0, str(ROOT / "scripts"))
    import missingpaths.pipeline as P
    patch(tag)
    ways_new = P.walkable_osm(CITY)
    cov = INV.coverage(g0.geometry.to_numpy(), ways_new.geometry.to_numpy(), 8, 35, 2)
    g0["cov_fresh"] = cov.round(3)
    g0["status_fresh"] = INV.status_of(cov)
    filled = g0[g0["status_fresh"] == "in_osm"].copy()
    near = gpd.sjoin(g1, g0[["gap_id", "geometry"]].rename(columns={"gap_id": "old_id"}), predicate="intersects", how="left")
    new_gaps = g1[~g1["gap_id"].isin(near.dropna(subset=["old_id"])["gap_id"])]
    filled.to_file(out / "filled_since_baseline.gpkg", layer="filled", driver="GPKG")
    filled.to_file(new_i / "filled_since_baseline.gpkg", layer="filled", driver="GPKG")
    new_gaps.to_file(out / "new_gaps.gpkg", layer="new_gaps", driver="GPKG")
    u0 = gpd.read_file(old_i / "unjoined.gpkg", layer="unjoined")
    u1 = gpd.read_file(new_i / "unjoined.gpkg", layer="unjoined")
    from scipy.spatial import cKDTree
    d, _ = cKDTree(u1[["x1", "y1"]].to_numpy()).query(u0[["x1", "y1"]].to_numpy())
    u0["still_there"] = d <= 2.0
    d2, _ = cKDTree(u0[["x1", "y1"]].to_numpy()).query(u1[["x1", "y1"]].to_numpy())
    res = {
        "baseline_osm": "2026-09-22", "fresh_osm": f"20{tag[:2]}-{tag[2:4]}-{tag[4:]}",
        "real_gaps_baseline": g0["group"].value_counts().to_dict(),
        "real_gaps_fresh": g1["group"].value_counts().to_dict(),
        "filled_since_baseline": filled["group"].value_counts().to_dict(),
        "filled_total": int(len(filled)), "filled_km": round(float(filled["len_m"].sum()) / 1000, 2),
        "partly_filled": int((g0["status_fresh"] == "partly").sum()),
        "new_gaps_not_in_baseline": new_gaps["group"].value_counts().to_dict(),
        "unjoined_baseline": int(len(u0)), "unjoined_fresh": int(len(u1)),
        "unjoined_fixed_or_changed": int((~u0["still_there"]).sum()),
        "unjoined_new": int((d2 > 2.0).sum()),
        "link_class_changes": int((a["inv_class"].to_numpy() != b["inv_class"].to_numpy()).sum()),
    }
    C.write_json(out / "comparison.json", res)
    C.log("snapshot_compare", "filled_since_baseline", res["filled_total"], area=f"vienna@{tag}",
          note=str(res["filled_since_baseline"]))
    print(res)
    print(trans)


if __name__ == "__main__":
    setup_environment()
    {"run": run, "compare": compare}[sys.argv[1]](sys.argv[2])
