# score the picks against the official map and split them by what OSM has
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from missingpaths.labels import confirmed

T = ROOT / "reports" / "rebuild" / "tables"
TEST = ("Favoriten", "Innere Stadt", "Mariahilf", "Simmering")
KS = (50, 100, 500, 1000, 5000)
COVER = 0.3
GAP_STATUS = {"confirmed": "not in OSM", "osm_private": "in OSM, tagged private", "osm_other": "in OSM, drawn otherwise"}


def main():
    r = pd.read_csv(T / "vienna_v2_ranked.csv").sort_values("rank").reset_index(drop=True)
    gaps = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg")
    d = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "districts.gpkg").to_crs(gaps.crs)
    area = d[d["district"].isin(TEST)].union_all().buffer(200)
    links = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "gip.gpkg", layer="link",
                          columns=["object_id", "ped_only", "form_of_way"], bbox=area.bounds).to_crs(gaps.crs)
    ped = links[links["ped_only"].astype(bool) & links.intersects(area)]
    g = gaps[gaps["district"].isin(TEST)]
    key = np.concatenate([ped.geometry.explode(index_parts=False).to_numpy(),
                          g.geometry.explode(index_parts=False).to_numpy()])
    key = key[shapely.get_type_id(key) == 1]
    picks = shapely.linestrings(np.stack([r[["x1", "y1"]].to_numpy(), r[["x2", "y2"]].to_numpy()], 1))
    gip_cov = confirmed.coverage(picks, key, confirmed.MATCH_TOL)

    on_gip = (gip_cov >= COVER) | r["outcome"].isin(GAP_STATUS).to_numpy()
    status = np.where(r["outcome"].isin(GAP_STATUS), r["outcome"].map(GAP_STATUS),
                      np.where(on_gip, "in OSM, routable", "false positive"))
    r["gip_cov"] = np.round(gip_cov, 3)
    r["gip_status"] = status
    r[["rank", "cand_id", "outcome", "gip_status", "gip_cov", "district", "len_m"]].to_csv(T / "vienna_v2_score_vs_gip_picks.csv", index=False)

    gap_n = {"not in OSM": int(g["clean"].sum()), "in OSM (private or drawn otherwise)": int((~g["clean"]).sum())}
    out = {"answer_key": f"{len(ped)} GIP ped_only links in the test districts (+200 m) and {len(g)} official-map gaps",
           "ped_links_km": round(float(ped.length.sum()) / 1000, 1), "gaps": gap_n, "by_k": {}}
    for k in KS:
        top = r.head(k)
        tp = int((top["gip_status"] != "false positive").sum())
        conf = top[top["outcome"] == "confirmed"]["feature_id"].nunique()
        osm_gap = top[top["outcome"].isin(["osm_private", "osm_other"])]["feature_id"].nunique()
        out["by_k"][k] = {"tp": tp, "fp": k - tp, "precision": round(tp / k, 4),
                          "tp_split": top.loc[top["gip_status"] != "false positive", "gip_status"].value_counts().to_dict(),
                          "fp_by_old_outcome": top.loc[top["gip_status"] == "false positive", "outcome"].value_counts().to_dict(),
                          "gaps_found": {"not in OSM": int(conf), "in OSM (private or drawn otherwise)": int(osm_gap)},
                          "gaps_missed": {"not in OSM": gap_n["not in OSM"] - int(conf),
                                          "in OSM (private or drawn otherwise)": gap_n["in OSM (private or drawn otherwise)"] - int(osm_gap)},
                          "recall_all_gaps": round((conf + osm_gap) / len(g), 4)}
    out["old_outcome_vs_new_top1000"] = pd.crosstab(r.head(1000)["outcome"], r.head(1000)["gip_status"]).to_dict(orient="index")
    out["examples"] = r.set_index("rank").loc[[1, 348, 364, 374, 492, 513, 602, 672], ["outcome", "gip_status", "gip_cov"]].to_dict(orient="index")
    (T / "vienna_v2_score_vs_gip.json").write_text(json.dumps(out, indent=1, default=int), encoding="utf-8")
    print(json.dumps(out, indent=1, default=int))
    from missingpaths.runlog import log_run
    for k in (50, 1000):
        b = out["by_k"][k]
        log_run("R_score_vs_gip", f"precision@{k}_gip_ped", b["precision"], area="vienna", split="test_posthoc",
                note=f"Model 1 saved list vs all GIP pedestrian paths; tp split {b['tp_split']}; recall of 541 gaps {b['recall_all_gaps']}")


if __name__ == "__main__":
    main()
