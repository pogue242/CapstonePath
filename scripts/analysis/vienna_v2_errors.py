# sort the ranked test list into hits, false positives and misses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "analysis")]
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import rebuild_photo_rank as R
from private_access_gaps import coverage as private_coverage, excluded_ways
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from missingpaths.rebuild import common as C
from missingpaths.labels import confirmed

RUN = "lb2024_z19"
TEST = ("Favoriten", "Innere Stadt", "Mariahilf", "Simmering")
KS = (50, 100, 500, 1000, 5000)
TOP = 5000
ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
         "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "service"}


def main():
    pool = R.load_both("vienna", RUN, "test")
    ids, src = pool["ids"], pool["src"]
    fmap = pd.concat([pd.read_parquet(C.interim("vienna") / "candidate_labels.parquet", columns=["cand_id", "feature_id"]),
                      pd.read_parquet(C.interim("vienna") / "photo" / "runs" / RUN / "p_labels.parquet", columns=["cand_id", "feature_id"])]
                     ).drop_duplicates("cand_id").set_index("cand_id")["feature_id"]
    fid = fmap.reindex(ids).to_numpy()
    sc = pd.read_parquet(C.interim("vienna") / f"test_scores_map_plus_photo_{RUN}.parquet").drop_duplicates(["cand_id", "src"])
    s = sc.set_index(["cand_id", "src"])["score"].reindex(pd.MultiIndex.from_arrays([ids, src])).to_numpy()
    s = np.nan_to_num(s.astype(float), nan=-1.0)
    gaps = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg")
    clean = gaps[gaps["clean"] & gaps["district"].isin(TEST)].reset_index(drop=True)
    clean_ids = set(clean["gap_id"])
    y_old = pool["y"].astype(int)
    y = ((y_old == 1) & pd.Series(fid).isin(clean_ids).to_numpy()).astype(int)
    ends = pool["ends"].reset_index(drop=True)
    order = R.metrics.nms_order(ends, s, R.RADIUS)
    print("candidates", len(ids), "after spacing", len(order), "confirmed candidates", int(y.sum()), flush=True)

    top = order[:TOP]
    e = ends.iloc[top].reset_index(drop=True)
    geo = gpd.GeoDataFrame({"pos": top}, geometry=shapely.linestrings(np.stack([e[["x1", "y1"]].to_numpy(), e[["x2", "y2"]].to_numpy()], 1)),
                           crs=gaps.crs)
    lines = gpd.read_file(R.config.interim_dir("vienna") / "osm_lines.gpkg").to_crs(gaps.crs)
    priv = excluded_ways(lines)
    priv = priv[priv["tag"].isin(["access=private", "foot=private"])]
    ref = confirmed.mapped_lines("vienna")
    along = confirmed.coverage(geo.geometry.to_numpy(), ref, confirmed.MATCH_TOL)
    roads = lines[lines["highway"].isin(ROADS)].geometry.to_numpy()
    mid = shapely.line_interpolate_point(geo.geometry.to_numpy(), 0.5, normalized=True)
    near_road = shapely.STRtree(roads).query(mid, predicate="dwithin", distance=15.0)
    is_near = np.zeros(len(geo), bool)
    is_near[np.unique(near_road[0])] = True
    pcov = private_coverage(geo, priv)
    areas = gpd.read_file(R.config.interim_dir("vienna") / "osm_polygons.gpkg", layer="areas").to_crs(gaps.crs)
    allot = areas[areas.landuse.eq("allotments")].geometry.union_all()
    yo, yc = y_old[top], y[top]
    outcome = np.select([yc == 1, (yo == 1) & (pcov >= 0.3), yo == 1, along >= 0.3, is_near],
                        ["confirmed", "osm_private", "osm_other", "along_osm_line", "near_road"], "elsewhere")
    d = gpd.read_file(R.config.interim_dir("vienna") / "districts.gpkg").to_crs(gaps.crs)
    di = shapely.STRtree(d.geometry.to_numpy()).query(mid, predicate="within")
    dist = np.full(len(geo), "", dtype=object)
    dist[di[0]] = d["district"].to_numpy()[di[1]]
    ranked = pd.DataFrame({"rank": np.arange(1, len(top) + 1), "cand_id": ids[top], "src": src[top], "score": s[top].round(4),
                           "outcome": outcome, "feature_id": fid[top], "district": dist,
                           "in_allotment": shapely.within(mid, allot), "private_cov": np.round(pcov, 3), "osm_cov": np.round(along, 3),
                           "x1": e.x1, "y1": e.y1, "x2": e.x2, "y2": e.y2, "len_m": np.round(geo.length.to_numpy(), 1)})
    ranked.to_csv(C.tables() / "vienna_v2_ranked.csv", index=False)

    yr = y[order]
    best = {}
    for r, i in enumerate(order, 1):
        if y[i] and fid[i] not in best:
            best[fid[i]] = r
    in_pool = set(pd.Series(fid)[y == 1])
    clean["best_rank"] = clean["gap_id"].map(best)
    clean["in_pool"] = clean["gap_id"].isin(in_pool)
    clean[["gap_id", "group", "district", "len_m", "allot_share", "in_pool", "best_rank"]].assign(
        x=clean.geometry.centroid.x.round(1), y=clean.geometry.centroid.y.round(1)).to_csv(C.tables() / "vienna_v2_gaps.csv", index=False)

    out = {"pool_candidates": int(len(ids)), "after_spacing": int(len(order)), "confirmed_gaps": int(len(clean)),
           "gaps_with_a_candidate": int(clean["in_pool"].sum()), "confirmed_candidates": int(y.sum()), "by_k": {}}
    for k in KS:
        tp = int(yr[:k].sum())
        found = int((clean["best_rank"] <= k).sum())
        oc = ranked["outcome"].iloc[:k].value_counts().to_dict() if k <= TOP else {}
        out["by_k"][k] = {"picked": k, "true_pos": tp, "false_pos": k - tp, "precision": round(tp / k, 4),
                          "gaps_found": found, "gaps_missed": len(clean) - found,
                          "missed_no_candidate": int((~clean["in_pool"]).sum()),
                          "missed_ranked_low": int(clean["in_pool"].sum()) - found,
                          "recall": round(found / len(clean), 4), "outcomes": oc,
                          "in_allotment": int(ranked["in_allotment"].iloc[:k].sum())}
    flag = s >= 0.5
    kept = np.zeros(len(s), bool)
    kept[order] = True
    out["threshold_0.5"] = {"flagged": int((flag & kept).sum()), "true_pos": int((flag & kept & (y == 1)).sum()),
                            "gaps_found": int(clean["gap_id"].isin(set(pd.Series(fid)[flag & kept & (y == 1)])).sum())}
    out["missed_by_group"] = clean.assign(st=np.where(~clean["in_pool"], "no_candidate",
                                                      np.where(clean["best_rank"] <= 1000, "found_top_1000", "ranked_low"))
                                          ).groupby(["group", "st"]).size().unstack(fill_value=0).to_dict(orient="index")
    out["missed_len_median"] = {"no_candidate": float(clean.loc[~clean["in_pool"], "len_m"].median()),
                                "with_candidate": float(clean.loc[clean["in_pool"], "len_m"].median())}
    (C.tables() / "vienna_v2_errors.json").write_text(json.dumps(out, indent=1, default=int), encoding="utf-8")
    log(out)
    print(json.dumps(out, indent=1, default=int))


def log(out):
    from missingpaths.runlog import log_run
    for k in (50, 1000, 5000):
        b = out["by_k"][k]
        log_run("R_v2_errors", f"recall@{k}_confirmed", b["recall"], area="vienna", split="test_posthoc",
                note=f"v2 lightgbm saved scores; P@{k} {b['precision']}; hits {b['true_pos']}; gaps found {b['gaps_found']}/390; "
                     f"no candidate {b['missed_no_candidate']}")


if __name__ == "__main__":
    main()
