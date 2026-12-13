from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from missingpaths import config, runlog
from missingpaths.io import boundary, gip, osm
from missingpaths.labels import build as labels_build
from missingpaths.labels import match as match_mod
from missingpaths.labels import stations

EXPECTED_VIENNA = {
    "links_total": 161395, "walkable_links": 151670, "ped_only_links": 107097,
    "passage_features": 1974, "stairs_features": 1426, "indoor_vertical_features": 734,
    "osm_ped_ways": 91415, "osm_building_passage": 2606, "osm_steps": 6841,
}


def tables_dir():
    return config.reports_dir("tables")


def m1_clip(city: str, osm_layers=("lines", "polygons")) -> dict:
    b = boundary.city_boundary(city)
    gip.clip_gip(city, b)
    if "lines" in osm_layers:
        osm.clip_osm_lines(city, b)
    if "polygons" in osm_layers:
        osm.clip_osm_polygons(city, b)
    return {"boundary_km2": round(float(b.to_crs(config.metric_crs(city)).area.iloc[0]) / 1e6, 2)}


def reproduction_check(city: str = "vienna") -> dict:
    from missingpaths.labels import micro
    links = gip.read_links(city)
    g = gip.summary_counts(links)
    f = micro.aggregate_features(micro.micro_links(links))
    fc = f["cls"].value_counts()
    o = osm.summary_counts(osm.read_lines(city))
    actual = {
        "links_total": g["links_total"], "walkable_links": g["walkable_links"],
        "ped_only_links": g["ped_only_links"],
        "passage_features": int(fc.get("passage", 0)), "stairs_features": int(fc.get("stairs", 0)),
        "indoor_vertical_features": int(fc.get("indoor_vertical", 0)),
        "osm_ped_ways": o["ped_ways"], "osm_building_passage": o["tunnel=building_passage"],
        "osm_steps": o["steps"],
    }
    ok = all(actual[k] == v for k, v in EXPECTED_VIENNA.items())
    res = {"actual": actual, "expected": EXPECTED_VIENNA, "all_match": ok,
           "extra": {**g, **o}}
    (tables_dir() / "reproduction_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    runlog.log_run("M0_reproduction", "all_match", int(ok), area=city,
                   note=";".join(f"{k}={v}" for k, v in actual.items()))
    return res


def district_regional_code_check(city: str, districts: gpd.GeoDataFrame) -> pd.DataFrame:
    links = gip.read_links(city)
    links = links[links["walkable"]]
    links["district"] = labels_build.assign_district(links, districts)
    t = (links.dropna(subset=["district"]).groupby(["regional_code", "district"]).size()
         .rename("links").reset_index())
    tot = t.groupby("regional_code")["links"].transform("sum")
    t["share"] = (t["links"] / tot).round(4)
    top = t.sort_values("links", ascending=False).drop_duplicates("regional_code")
    return top.sort_values("regional_code").reset_index(drop=True)


def test_district_check(feats: pd.DataFrame) -> dict:
    lk = config.locked()
    tgt = labels_build.target_features(feats)
    test = list(lk["vienna_test_districts"])
    backups = list(lk["test_district_backup_order"])
    need = int(lk["min_test_features_per_stratum"])
    history = []
    while True:
        sub = tgt[tgt["district"].isin(test)]
        counts = {s: int((sub["stratum"] == s).sum()) for s in ("passage_historic", "passage_estate", "stairs")}
        passed = all(v >= need for v in counts.values())
        history.append({"districts": list(test), "counts": counts, "passed": passed})
        if passed or not backups:
            break
        test.append(backups.pop(0))
    return {"final_test_districts": test, "passed": passed, "history": history,
            "changed_from_locked": test != list(lk["vienna_test_districts"])}


def m2_labels(city: str) -> dict:
    has_districts = bool(config.city(city).get("districts"))
    d = boundary.districts(city) if has_districts else None
    feats = labels_build.build_micro_features(city, districts=d)
    summ = labels_build.summary_table(feats)
    summ.to_csv(tables_dir() / f"{city}_micro_summary.csv", index=False)
    agree = stations.agreement_report(feats[feats["cls"].isin(["passage", "stairs"])])
    agree.to_csv(tables_dir() / f"{city}_station_filter_agreement.csv", index=False)
    tgt = labels_build.target_features(feats)
    out = {"features": feats["cls"].value_counts().to_dict(),
           "usable_targets": tgt["stratum"].value_counts().to_dict(),
           "usable_total": int(len(tgt))}
    if d is not None:
        d.to_file(config.interim_dir(city) / "districts.gpkg", layer="districts", driver="GPKG")
        per = pd.crosstab(tgt["district"], tgt["stratum"], margins=True)
        per.to_csv(tables_dir() / f"{city}_targets_by_district.csv")
        rc = district_regional_code_check(city, d)
        rc.to_csv(tables_dir() / f"{city}_regional_code_vs_district.csv", index=False)
        out["n_districts"] = int(len(d))
        out["regional_code_min_share"] = float(rc["share"].min()) if len(rc) else None
    if city == "vienna":
        chk = test_district_check(feats)
        (tables_dir() / "test_district_check.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
        out["test_district_check"] = chk
    all_row = agree[agree["class"] == "all"].iloc[0]
    out["general_rule_catches_subnet_share"] = all_row["general_catches_share_of_subnet"]
    runlog.log_run("M2_labels", "usable_target_features", out["usable_total"], area=city,
                   note=json.dumps(out["usable_targets"]))
    return out


def walkable_osm(city: str) -> gpd.GeoDataFrame:
    from missingpaths.graph.walknet import walkable_mask
    lines = osm.read_lines(city)
    w = lines[walkable_mask(lines)].explode(index_parts=False).reset_index(drop=True)
    return w[w.geometry.notna() & ~w.geometry.is_empty]


def m3_match(city: str, write_review: bool = True) -> dict:
    lk = config.locked()["match"]
    tol, ang, step = lk["tol_m"], lk["angle_deg"], lk["step_m"]
    mmin, pmin = lk["matched_min_coverage"], lk["partial_min_coverage"]
    feats = labels_build.read_features(city)
    feats = feats[feats["cls"].isin(["passage", "stairs"])].reset_index(drop=True)
    feats["target"] = ~feats["is_station"]
    ways = walkable_osm(city)
    ped_ways = ways[osm.pedestrian_mask(ways)].reset_index(drop=True)

    status, hits = match_mod.match_features(feats, ways, tol, ang, step, mmin, pmin)
    dom = match_mod.dominant_way(hits, len(feats))
    res = feats.drop(columns="geometry").merge(status, on="feature_id")
    for col in ("osm_id", "highway", "tunnel", "covered"):
        vals = ways[col].to_numpy(dtype=object)
        res[f"osm_{col}"] = np.where(dom >= 0, vals[np.maximum(dom, 0)], None)
    res = gpd.GeoDataFrame(res, geometry=feats.geometry.to_numpy(), crs=feats.crs)

    gl = gip.read_links(city)
    gl = gl[gl["walkable"]].explode(index_parts=False).reset_index(drop=True)
    om = ways[(ways["highway"] == "steps") | (ways["tunnel"] == "building_passage")].copy()
    om["kind"] = np.where(om["highway"] == "steps", "steps", "building_passage")
    rev = match_mod.reverse_match(om.reset_index(drop=True), gl, tol, ang, step, mmin, pmin)
    rev = gpd.GeoDataFrame(rev, geometry=om.geometry.to_numpy(), crs=om.crs)

    plan = match_mod.deletion_plan(feats, status, hits, ways, tol)

    out_gpkg = config.interim_dir(city) / "match.gpkg"
    tmp = out_gpkg.with_suffix(".tmp.gpkg")
    res.to_file(tmp, layer="gip_features", driver="GPKG")
    rev.to_file(tmp, layer="osm_micro", driver="GPKG")
    tmp.replace(out_gpkg)
    plan.to_csv(config.interim_dir(city) / "deletion_plan.csv", index=False)
    res.drop(columns="geometry").to_csv(tables_dir() / f"{city}_match_features.csv", index=False)

    tgt = res[res["target"]]
    ct = pd.crosstab(tgt["stratum"], tgt["status"], margins=True)
    ct.to_csv(tables_dir() / f"{city}_match_status_by_stratum.csv")
    st = res[~res["target"]]
    pd.crosstab(st["cls"], st["status"], margins=True).to_csv(tables_dir() / f"{city}_match_status_stations.csv")
    pd.crosstab(rev["kind"], rev["status"], margins=True).to_csv(tables_dir() / f"{city}_osm_micro_vs_gip.csv")

    sens = match_mod.sensitivity_table(feats[feats["target"]].reset_index(drop=True),
                                       {"osm_walkable": ways, "osm_pedestrian_prototype": ped_ways},
                                       [5, 8, 12], [20, 35, 50], step, mmin, pmin)
    sens.to_csv(tables_dir() / f"match_sensitivity_{city}.csv", index=False)

    out = {"status_targets": tgt["status"].value_counts().to_dict(),
           "osm_micro_vs_gip": rev.groupby(["kind", "status"]).size().rename("n").reset_index()
           .to_dict(orient="records"),
           "deletion_ways_drop": int((plan["action"] == "drop").sum()),
           "deletion_ways_cut": int((plan["action"] == "cut").sum())}
    if city == "vienna" and write_review:
        sample = match_mod.stratified_review_sample(res, config.seed(), res.crs)
        rdir = config.reports_dir("review")
        path = rdir / "review_gip_only_sample.csv"
        if path.exists():
            path = rdir / "review_gip_only_sample.regenerated.csv"
        sample.to_csv(path, index=False, encoding="utf-8-sig")
        out["review_rows"] = sample["stratum"].value_counts().to_dict()
        out["review_path"] = str(path.relative_to(config.ROOT))
    runlog.log_run("M3_match", "gip_only_targets", int((tgt["status"] == "gip_only").sum()),
                   area=city, note=json.dumps(out["status_targets"]))
    return out


def graph_path(city: str, variant: str):
    return config.interim_dir(city) / f"walk_graph_{variant}.gpkg"


def m4_graph(city: str) -> dict:
    from missingpaths.graph import walknet
    lk = config.locked()["match"]
    ways = walkable_osm(city)
    out = {}
    g0 = walknet.build_graph(ways)
    walknet.save_graph(g0, graph_path(city, "original"))
    out["original"] = walknet.component_report(g0)
    plan_path = config.interim_dir(city) / "deletion_plan.csv"
    if plan_path.exists():
        plan = pd.read_csv(plan_path)
        feats = labels_build.read_features(city)
        thinned = match_mod.apply_deletion(ways, plan, feats, lk["tol_m"])
        g1 = walknet.build_graph(thinned)
        walknet.save_graph(g1, graph_path(city, "deleted"))
        out["deleted"] = walknet.component_report(g1)
        out["deleted"]["km_removed"] = round(out["original"]["km"] - out["deleted"]["km"], 1)
    (tables_dir() / f"{city}_graph_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    runlog.log_run("M4_graph", "largest_component_node_share",
                   out["original"]["largest_component_node_share"], area=city, note=json.dumps(out))
    return out


def candidates_path(city: str):
    return config.interim_dir(city) / "candidates.gpkg"


def m5_candidates(city: str, variant: str = "deleted", gen_params=None) -> dict:
    from missingpaths.graph import candidates as cand_mod
    from missingpaths.graph import walknet
    g = walknet.load_graph(graph_path(city, variant))
    p = gen_params or cand_mod.GenParams.from_config(config.params())
    cands = cand_mod.generate(g, p)
    stats = pd.DataFrame(cands.attrs.get("generator_stats", []))
    stats.to_csv(tables_dir() / f"{city}_generator_stats.csv", index=False)
    cands.attrs = {}
    tmp = candidates_path(city).with_suffix(".tmp.gpkg")
    cands.to_file(tmp, layer="candidates", driver="GPKG")
    tmp.replace(candidates_path(city))
    return {"candidates": int(len(cands)), "generator_stats": stats.to_dict(orient="records")}


def features_with_status(city: str) -> gpd.GeoDataFrame:
    feats = labels_build.read_features(city)
    m = pd.read_csv(tables_dir() / f"{city}_match_features.csv")[["feature_id", "status", "coverage"]]
    feats = feats.merge(m, on="feature_id", how="left")
    feats["target"] = feats["cls"].isin(labels_build.TARGET_CLASSES) & ~feats["is_station"]
    feats["origin"] = np.where(feats["status"] == "gip_only", "natural", "synthetic")
    return feats


def training_districts(city: str = "vienna") -> list[str]:
    d = gpd.read_file(config.interim_dir(city) / "districts.gpkg")
    chk = json.loads((tables_dir() / "test_district_check.json").read_text(encoding="utf-8"))
    test = set(chk["final_test_districts"])
    return sorted(set(d["district"]) - test)


def m5_recall(city: str, iteration: int, note: str = "") -> dict:
    from missingpaths.labels import candidates_label as CL
    lab = config.locked()["label"]
    pos_min = config.locked()["match"]["matched_min_coverage"]
    cp = config.params()["candidates"]
    cands = gpd.read_file(candidates_path(city), layer="candidates")
    feats = features_with_status(city)
    train = training_districts(city)
    tf = feats[feats["target"] & feats["district"].isin(train)].reset_index(drop=True)
    near = np.unique(cands.sindex.query(tf.geometry.buffer(lab["position_tol_m"]), predicate="intersects")[1])
    sub = cands.iloc[near].reset_index(drop=True)
    hits = CL.feature_hits(sub, tf, lab["position_tol_m"], lab["angle_deg"])
    tabs = {
        "cls": CL.recall_table(tf, hits, pos_min, cp["max_euclid_m"], ("cls",)),
        "stratum": CL.recall_table(tf, hits, pos_min, cp["max_euclid_m"], ("stratum",)),
        "cls_origin": CL.recall_table(tf, hits, pos_min, cp["max_euclid_m"], ("cls", "origin")),
        "district_cls": CL.recall_table(tf, hits, pos_min, cp["max_euclid_m"], ("district", "cls")),
    }
    gen_rows = []
    for gname in ("A", "B", "C"):
        ids = np.flatnonzero(sub[f"gen_{gname}"].to_numpy())
        r = CL.recall_table(tf, hits[hits["cand"].isin(ids)], pos_min, cp["max_euclid_m"], ("cls",))
        gen_rows.append(r.assign(generator=gname))
    tabs["generator_cls"] = pd.concat(gen_rows, ignore_index=True)
    d = gpd.read_file(config.interim_dir(city) / "districts.gpkg")
    dt = d[d["district"].isin(train)]
    mid = gpd.GeoDataFrame(geometry=cands.geometry.interpolate(0.5, normalized=True), crs=cands.crs)
    in_train = gpd.sjoin(mid, dt[["geometry"]], predicate="within").index.unique()
    from missingpaths.graph import walknet
    g = walknet.load_graph(graph_path(city, "deleted"))
    emid = gpd.GeoDataFrame(geometry=g.edges.geometry.interpolate(0.5, normalized=True), crs=cands.crs)
    e_in = gpd.sjoin(emid, dt[["geometry"]], predicate="within").index.unique()
    km_net = float(g.edges.loc[e_in, "length"].sum()) / 1000
    km2 = float(dt.area.sum()) / 1e6
    density = {"candidates_train": int(len(in_train)), "area_km2": round(km2, 1),
               "walk_network_km": round(km_net, 1),
               "cands_per_km2": round(len(in_train) / km2, 1),
               "cands_per_km_network": round(len(in_train) / km_net, 2)}
    suffix = f"iter{iteration}"
    for k, t in tabs.items():
        t.to_csv(tables_dir() / f"{city}_recall_{k}_{suffix}.csv", index=False)
    rc = tabs["cls"].set_index("cls")["recall"].to_dict()
    lo = min(rc.values())
    gate = "STOP" if lo < cp["recall_stop_below"] else ("OK" if lo >= cp["recall_target_per_class"] else "RECALL-CAPPED")
    res = {"iteration": iteration, "recall_by_class": rc, "gate": gate, "density": density,
           "recall_le_150_by_class": tabs["cls"].set_index("cls")["recall_le_max"].to_dict(),
           "share_longer_than_max": tabs["cls"].set_index("cls")["share_longer_than_max"].to_dict()}
    (tables_dir() / f"{city}_recall_summary_{suffix}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for cls, v in rc.items():
        runlog.log_run("M5_recall", f"recall_{cls}", v, area=city, split="train",
                       note=f"iteration {iteration}; gate {gate}; {note}")
    runlog.log_run("M5_recall", "cands_per_km2", density["cands_per_km2"], area=city, split="train",
                   note=f"iteration {iteration}")
    return res
