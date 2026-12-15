# the final model's top picks in a test area, each drawn as a route
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import pool as Q
from figures import test_routes as S
from models.model3_drawn_routes import choose as V
from models.model3_drawn_routes.pool import K

RUN = "final"
OUT = V.M3 / "results" / "demo"


def main(n=6, area="vienna_test", start=1):
    n, start = int(n), int(start)
    t0 = time.time()
    city = "vienna" if area == "vienna_test" else area.replace("section_", "")
    crs = V.crs(city)
    top = pd.read_csv(V.M3 / "results" / f"test_final_top1000_{area}.csv").iloc[start - 1:start - 1 + n].reset_index(drop=True)
    to4326 = Transformer.from_crs(crs, 4326, always_xy=True)
    mid = to4326.transform((top["x1"] + top["x2"]) / 2, (top["y1"] + top["y2"]) / 2)
    top["osm"] = [f"https://www.openstreetmap.org/#map=19/{la:.5f}/{lo:.5f}" for lo, la in zip(*mid)]
    print(f"Final model, {area}: picks {start} to {start + n - 1} of {len(pd.read_csv(V.M3 / 'results' / f'test_final_top1000_{area}.csv')):,} "
          f"ranked picks")
    print("Drawing each pick as a route now ...")
    from models.model3_drawn_routes import draw_routes as RR
    df = RR.draw_many(city, K.C.interim(city) / "photo" / "runs" / RUN, top[["x1", "y1", "x2", "y2"]].to_numpy(), crs,
                      workers=2)
    lines = [None if r is None else shapely.from_wkb(r) for r in df["route"]]
    top["joined"] = (df["anchored_1"].fillna(False) & df["anchored_2"].fillna(False)).to_numpy(bool)
    top["route_m"] = [round(ln.length) if ln is not None else None for ln in lines]
    print(f"\n{'rank':>4}  {'score':>6}  {'missing path?':<14}{'route joined':<14}{'length':>7}  OpenStreetMap")
    for r in top.itertuples():
        print(f"{r.rank:>4}  {r.score:6.4f}  {'yes' if r.hit else 'no':<14}{'both ends' if r.joined else 'no':<14}"
              f"{(str(r.route_m) + ' m') if r.route_m else '-':>7}  {r.osm}")
    print(f"\n{int(top['hit'].sum())} of {n} are confirmed missing paths; {int(top['joined'].sum())} routes join the "
          f"network at both ends.")

    OUT.mkdir(parents=True, exist_ok=True)
    g = Q._gaps(city).geometry
    to3857 = Transformer.from_crs(crs, 3857, always_xy=True)
    tr = lambda geom: shapely.transform(geom, lambda a: np.c_[to3857.transform(a[:, 0], a[:, 1])])
    cols = 3
    fig, axs = plt.subplots((n + cols - 1) // cols, cols, figsize=(5 * cols, 5 * ((n + cols - 1) // cols)), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, r, ln in zip(axs.flat, top.itertuples(), lines):
        straight = shapely.LineString([(r.x1, r.y1), (r.x2, r.y2)])
        gap = g.loc[r.gap_id] if r.hit == 1 and r.gap_id in g.index else None
        parts = [tr(straight)] + [tr(x) for x in (ln, gap) if x is not None]
        b = shapely.bounds(shapely.union_all(parts))
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        h = max(b[2] - b[0], b[3] - b[1]) / 2 * 1.35 + 15
        img, ext = S.photo(city, cx - h, cy - h, cx + h, cy + h)
        ax.axis("on")
        ax.imshow(img, extent=ext)
        if gap is not None:
            for p in shapely.get_parts(tr(gap)):
                ax.plot(*p.xy, color="yellow", lw=4, ls="--", alpha=0.9)
        if ln is not None:
            for p in shapely.get_parts(tr(ln)):
                ax.plot(*p.xy, color="red", lw=4)
        ax.plot(*tr(straight).xy, color="deepskyblue", lw=2)
        ax.set_xlim(cx - h, cx + h)
        ax.set_ylim(cy - h, cy + h)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"pick {r.rank}: {'missing path' if r.hit else 'not in the key'}, "
                     f"{'joined both ends' if r.joined else 'not joined'}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"demo_{area}.png", dpi=90)
    plt.close(fig)
    feats = []
    for r, ln in zip(top.itertuples(), lines):
        if ln is None:
            continue
        geo = shapely.transform(ln, lambda a: np.c_[to4326.transform(a[:, 0], a[:, 1])])
        feats.append({"type": "Feature", "geometry": json.loads(shapely.to_geojson(geo)),
                      "properties": {"rank": int(r.rank), "score": float(r.score), "missing_path": bool(r.hit),
                                     "joined_both_ends": bool(r.joined)}})
    (OUT / f"demo_{area}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}),
                                              encoding="utf-8")
    print(f"Saved {OUT / f'demo_{area}.png'} and .geojson ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main(*sys.argv[1:])
