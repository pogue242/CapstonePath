# score the picks with private paths left out
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "analysis"), str(ROOT / "scripts")]
import geopandas as gpd
import pandas as pd

from private_access_gaps import coverage as private_coverage, excluded_ways

T = ROOT / "reports" / "rebuild" / "tables"
TEST = ("Favoriten", "Innere Stadt", "Mariahilf", "Simmering")
COVER = 0.3


def main():
    r = pd.read_csv(T / "vienna_v2_ranked.csv").sort_values("rank")
    st = pd.read_csv(T / "vienna_v2_score_vs_gip_picks.csv")[["rank", "gip_status"]]
    r = r.merge(st, on="rank")
    gaps = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg")
    g = gaps[gaps["district"].isin(TEST)].reset_index(drop=True)
    lines = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "osm_lines.gpkg").to_crs(g.crs)
    priv = excluded_ways(lines)
    priv = priv[priv["tag"].isin(["access=private", "foot=private"])]
    g["private"] = private_coverage(g, priv) >= COVER
    keep_gaps = g[~g["private"]]
    n = len(keep_gaps)
    kept = r[r["private_cov"] < COVER].reset_index(drop=True)
    tp_mask = kept["gip_status"] != "false positive"
    ok_fid = set(keep_gaps["gap_id"])
    out = {"rule": "drop picks with private_cov >= 0.3; drop gaps with private coverage >= 0.3 from recall",
           "picks_dropped_top5000": int(len(r) - len(kept)), "list_length_after": len(kept),
           "gaps_total": len(g), "gaps_private_dropped": int(g["private"].sum()), "gaps_kept": n,
           "gaps_kept_split": {"not in OSM": int(keep_gaps["clean"].sum()), "in OSM, drawn otherwise": int((~keep_gaps["clean"]).sum())},
           "by_k": {}}
    for k in (100, 500, 1000, 2000, len(kept)):
        top = kept.head(k)
        hit = tp_mask.head(k)
        found_ids = top.loc[hit & top["feature_id"].isin(ok_fid), "feature_id"]
        found = keep_gaps[keep_gaps["gap_id"].isin(found_ids)]
        out["by_k"][k] = {"tp": int(hit.sum()), "fp": int(k - hit.sum()), "precision": round(hit.sum() / k, 4),
                          "tp_split": top.loc[hit, "gip_status"].value_counts().to_dict(),
                          "fp_by_type": top.loc[~hit, "outcome"].value_counts().to_dict(),
                          "paths_found": len(found), "paths_missed": n - len(found), "recall": round(len(found) / n, 4),
                          "found_by_group": found["group"].value_counts().to_dict(),
                          "found_split": {"not in OSM": int(found["clean"].sum()), "in OSM, drawn otherwise": int((~found["clean"]).sum())}}
    out["kept_gaps_by_group"] = keep_gaps["group"].value_counts().to_dict()
    (T / "vienna_v2_score_vs_gip_no_private.json").write_text(json.dumps(out, indent=1, default=int), encoding="utf-8")
    print(json.dumps(out, indent=1, default=int))
    from missingpaths.runlog import log_run
    for k in (500, 1000):
        b = out["by_k"][k]
        log_run("R_score_vs_gip_no_private", f"precision@{k}_gip_no_private", b["precision"], area="vienna",
                split="test_posthoc", note=f"v2 saved list, private picks and private gaps left out; recall {b['recall']} of {n} paths")


if __name__ == "__main__":
    main()
