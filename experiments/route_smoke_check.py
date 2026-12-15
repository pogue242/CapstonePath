# quick check of the route stage on validation squares
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model2_clean_labels import common as K
from models.model3_drawn_routes import draw_routes as RR


def main(run):
    pool = K.load("fold")
    fold = np.asarray(pool["fold"]).astype(str)
    val = np.isin(fold, ["fold_3", "fold_4", "3", "4"])
    print("folds:", pd.Series(fold).value_counts().to_dict())
    rng = np.random.default_rng(42)
    pos = np.flatnonzero(val & (pool["y_clean"] == 1))
    neg = np.flatnonzero(val & (pool["y_old"] == 0))
    pick = np.r_[rng.choice(pos, min(200, len(pos)), replace=False), rng.choice(neg, 200, replace=False)]
    e = pool["ends"].iloc[pick][["x1", "y1", "x2", "y2"]].to_numpy()
    run_dir = K.C.interim("vienna") / "photo" / "runs" / run
    df = RR.draw_many("vienna", run_dir, e, "EPSG:31256", workers=3).reset_index(drop=True)
    gaps = K.gaps()
    lab = RR.label_routes(df["route"].tolist(), gaps)
    df = pd.concat([df, lab], axis=1)
    df["y_seg"] = pool["y_clean"][pick]
    df["src"] = pool["src"][pick]
    df["seg_fid"] = pool["fid"][pick]
    df[["x1", "y1", "x2", "y2"]] = e
    X = pool["X"].iloc[pick]
    df["seg_joined"] = ((X["free_end"].to_numpy() == 0) & (X["d_end1"].fillna(0).to_numpy() <= 2)
                        & (X["d_end2"].fillna(0).to_numpy() <= 2))
    gb = gaps.set_index("gap_id").geometry
    seg = shapely.linestrings(np.stack([e[:, :2], e[:, 2:]], 1))
    fid = pool["fid"][pick]
    df["seg_gap_cover"] = [shapely.length(shapely.intersection(gb.loc[f], shapely.buffer(s, 8))) / gb.loc[f].length
                           if isinstance(f, str) and f in gb.index else np.nan for s, f in zip(seg, fid)]
    p = df["y_seg"] == 1
    both = df["anchored_1"].fillna(False) & df["anchored_2"].fillna(False)
    print(f"routes drawn: {df['route'].notna().mean():.0%}; errors: {df.get('error', pd.Series(dtype=object)).notna().sum()}")
    print(f"confirmed-gap candidates ({p.sum()}): straight seg joined both ends {df.loc[p, 'seg_joined'].mean():.0%}, "
          f"seg whole (joined & cover>=0.6) {((df['seg_gap_cover'] >= 0.6) & df['seg_joined'])[p].mean():.0%}")
    print(f"   route: anchored both {both[p].mean():.0%}, still a hit {df.loc[p, 'r_y_clean'].mean():.0%}, "
          f"whole (hit & anchored & cover>=0.6) {((df['r_gap_cover'] >= 0.6) & both & (df['r_y_clean'] == 1))[p].mean():.0%}, "
          f"median cover {df.loc[p & (df['r_y_clean'] == 1), 'r_gap_cover'].median():.2f} vs seg {df.loc[p, 'seg_gap_cover'].median():.2f}")
    print(f"other candidates ({(~p).sum()}): become a hit {df.loc[~p, 'r_y_clean'].mean():.1%}")
    for s in ("map", "P"):
        m = p & (df["src"] == s)
        print(f"   {s}: n {m.sum()}, seg whole {((df['seg_gap_cover'] >= 0.6) & df['seg_joined'])[m].mean():.0%}, "
              f"route whole {((df['r_gap_cover'] >= 0.6) & both & (df['r_y_clean'] == 1))[m].mean():.0%}")
    out = ROOT / "outputs" / "model3" / "results"
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["route"]).to_csv(out / f"smoke_routes_{run}.csv", index=False)
    import geopandas as gpd
    gpd.GeoDataFrame(df.drop(columns=["route"]), geometry=shapely.from_wkb(df["route"].to_numpy()),
                     crs="EPSG:31256").to_file(out / f"smoke_routes_{run}.gpkg", driver="GPKG")


if __name__ == "__main__":
    main(sys.argv[1])
