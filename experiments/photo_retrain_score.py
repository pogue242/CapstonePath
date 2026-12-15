# score one drawing on the eval squares
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PHOTO_LAYER", "lb2024")
os.environ.setdefault("PHOTO_RUN", "lb2024_z19")
os.environ.setdefault("PHOTO_SQUARES_PLAN", "tiles_squares_z19.json")
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import photo_drawing as P
from pipeline.photo import photo_common as PC

M2 = P.ROOT / "outputs" / "model2"


def log(run, metric, value, split, note=""):
    with (M2 / "runs.csv").open("a", newline="", encoding="utf-8") as h:
        csv.writer(h).writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), run, metric, value, split, note])


def gap_pixels(geom, tr):
    n = max(2, int(geom.length / P.SCALE) + 1)
    pts = shapely.line_interpolate_point(geom, np.linspace(0, 1, n), normalized=True)
    xy = shapely.get_coordinates(pts)
    inv = ~tr
    c, r = inv * (xy[:, 0], xy[:, 1])
    return np.c_[r, c]


def main(name, prob_dir, variant):
    prob_dir = Path(prob_dir)
    pdir = PC.photo_dir("vienna")
    sq = gpd.read_file(pdir / "squares.gpkg")
    ev = sq[sq["role"] == "eval"].reset_index(drop=True)
    mask = gpd.read_file(pdir / "mask_vectors.gpkg", layer="mask")
    g = gpd.read_file(P.ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg")
    g = g[g["clean"].astype(bool)]
    g = g.explode(index_parts=False)
    rng = np.random.default_rng(42)
    rows, gap_rows = [], []
    for r in ev.itertuples():
        f = prob_dir / f"{r.sq_id}.tif"
        if not f.exists():
            continue
        with rasterio.open(f) as src:
            prob = src.read(1).astype(np.float32) / 255
            tr, b = src.transform, src.bounds
        px = tr.a
        px_g = px / P.SCALE
        m = PC.rasterize_mask(mask, (b.left, b.bottom, b.right, b.top), prob.shape)
        valid = m != 255
        walk_true = m == 1
        sk_true = P.skeletonize(walk_true)
        walk, sk, nb = P.draw(prob, px, variant)
        pb = prob >= 0.5
        row = {"sq_id": r.sq_id, "inter": int((pb & walk_true & valid).sum()), "union": int(((pb | walk_true) & valid).sum()),
               "bridges": nb}
        row["tp_p"], row["n_p"], row["tp_r"], row["n_r"] = P.centreline_pr(sk, walk, sk_true, walk_true, valid)
        a1 = P.apls_half(sk_true, sk, px_g, valid, rng)
        a2 = P.apls_half(sk, sk_true, px_g, valid, rng)
        row["apls_gt_to_pred"], row["apls_pred_to_gt"] = a1, a2
        row["apls"] = (0.0 if (a1 == 0 or a2 == 0) else 2 / (1 / a1 + 1 / a2)) if (a1 is not None and a2 is not None) else \
            (0.0 if a1 is not None else None)
        box = shapely.box(*gpd.GeoSeries([r.geometry], crs=sq.crs).to_crs(3857).total_bounds)
        sub = g[g.intersects(r.geometry)]
        if len(sub):
            s3857 = sub.to_crs(3857)
            for gid, geom in zip(sub["gap_id"], s3857.geometry):
                if geom.length == 0 or shapely.intersection(geom, box).length < 0.8 * geom.length:
                    continue
                rc = gap_pixels(shapely.intersection(geom, box), tr)
                rc = rc[(rc[:, 0] >= 0) & (rc[:, 0] < prob.shape[0]) & (rc[:, 1] >= 0) & (rc[:, 1] < prob.shape[1])]
                gap_rows.append({"sq_id": r.sq_id, "gap_id": gid, "traced": P.gap_traced(sk, rc, px_g)})
        rows.append(row)
    df = pd.DataFrame(rows)
    gd = pd.DataFrame(gap_rows).drop_duplicates("gap_id") if gap_rows else pd.DataFrame(columns=["gap_id", "traced"])
    out = {"name": name, "variant": variant, "prob_dir": str(prob_dir), "squares": int(len(df)),
           "pixel_iou": float(df["inter"].sum() / max(df["union"].sum(), 1)),
           "centreline_precision": float(df["tp_p"].sum() / max(df["n_p"].sum(), 1)),
           "centreline_recall": float(df["tp_r"].sum() / max(df["n_r"].sum(), 1)),
           "apls_mean": float(df["apls"].dropna().mean()), "apls_squares": int(df["apls"].notna().sum()),
           "gaps_in_squares": int(len(gd)), "gaps_traced_end_to_end": int(gd["traced"].sum()),
           "gaps_traced_share": float(gd["traced"].mean()) if len(gd) else float("nan"),
           "bridges_added": int(df["bridges"].sum())}
    cp, cr = out["centreline_precision"], out["centreline_recall"]
    out["cldice"] = 2 * cp * cr / max(cp + cr, 1e-9)
    df.to_csv(M2 / "results" / f"photo_retrain_{name}_squares.csv", index=False)
    gd.to_csv(M2 / "results" / f"photo_retrain_{name}_gaps.csv", index=False)
    (M2 / "results" / f"photo_retrain_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"photo_retrain_{name}", "apls_mean", round(out["apls_mean"], 4), "photo_eval_squares",
        f"IoU {out['pixel_iou']:.4f}; clDice {out['cldice']:.4f}; gaps traced {out['gaps_traced_end_to_end']}/{out['gaps_in_squares']}; "
        f"bridges {out['bridges_added']}")
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
