# pictures of the final model's finds, false positives and misses
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import pool as Q
from models.model3_drawn_routes import score_routes as RS
from figures import test_routes as S
from models.model3_drawn_routes import choose as V

RUN = "final"
OUT = S.OUT / "final_panels"
CRS = V.crs("vienna")
TO = Transformer.from_crs(CRS, 3857, always_xy=True)
TO4326 = Transformer.from_crs(CRS, 4326, always_xy=True)


def tr(geom):
    return shapely.transform(geom, lambda a: np.c_[TO.transform(a[:, 0], a[:, 1])])


def url(geom):
    c = shapely.centroid(geom)
    lon, lat = TO4326.transform(c.x, c.y)
    return f"https://www.openstreetmap.org/#map=19/{lat:.5f}/{lon:.5f}"


def picture(name, geoms, refs, layers):
    gm = [tr(g) for g in geoms]
    b = shapely.bounds(shapely.union_all(gm))
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    h = max(max(b[2] - b[0], b[3] - b[1]) / 2 * 1.35 + 15, 45)
    img, ext = S.photo("vienna", cx - h, cy - h, cx + h, cy + h)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img, extent=ext)
    box = shapely.box(cx - h, cy - h, cx + h, cy + h)
    near = refs.lines[refs.tree.query(shapely.buffer(shapely.union_all(list(geoms)), 200))]
    for w in near:
        for p in shapely.get_parts(shapely.intersection(tr(w), box)):
            if p.geom_type == "LineString":
                ax.plot(*p.xy, color="white", lw=1, alpha=0.7)
    for g, color, lw, dashed in layers:
        for p in shapely.get_parts(tr(g)):
            ax.plot(*p.xy, color=color, lw=lw, ls="--" if dashed else "-", alpha=0.95)
    ax.set_xlim(cx - h, cx + h)
    ax.set_ylim(cy - h, cy + h)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_position([0, 0, 1, 1])
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def main(n=8):
    n = int(n)
    OUT.mkdir(parents=True, exist_ok=True)
    top = pd.read_csv(V.M3 / "results" / "test_final_top1000_vienna_test.csv")
    seg = lambda r: shapely.LineString([(r.x1, r.y1), (r.x2, r.y2)])
    g = Q._gaps("vienna")
    refs = RS.Refs("vienna")
    meta = []

    hits = top[(top["hit"] == 1) & (top["rank"] <= 100)].drop_duplicates("gap_id")
    hits = hits[[g.loc[x, "len_m"] >= 25 for x in hits["gap_id"]]].head(n)
    from models.model3_drawn_routes import draw_routes as RR
    e = hits[["x1", "y1", "x2", "y2"]].to_numpy()
    df = RR.draw_many("vienna", Q.K.C.interim("vienna") / "photo" / "runs" / RUN, e, CRS, workers=2)
    for k, (r, wkb) in enumerate(zip(hits.itertuples(), df["route"]), start=1):
        gap = g.loc[r.gap_id].geometry
        route = None if wkb is None else shapely.from_wkb(wkb)
        lay = [(gap, "yellow", 4, True)] + ([(route, "red", 4, False)] if route is not None else []) \
            + [(seg(r), "deepskyblue", 2.5, False)]
        geoms = [gap, seg(r)] + ([route] if route is not None else [])
        f = f"found_{k}.png"
        picture(f, geoms, refs, lay)
        meta.append({"kind": "found", "file": f, "rank": int(r.rank), "gap_id": r.gap_id,
                     "group": g.loc[r.gap_id, "group"], "url": url(gap)})

    false = top[top["hit"] == 0].head(n)
    for k, r in enumerate(false.itertuples(), start=1):
        f = f"false_{k}.png"
        picture(f, [seg(r).buffer(20)], refs, [(seg(r), "red", 4, False)])
        meta.append({"kind": "false", "file": f, "rank": int(r.rank), "src": r.src, "url": url(seg(r))})

    gaps = pd.read_csv(V.M3 / "results" / "final_breakdown_gaps.csv")
    miss = gaps[~gaps["final_found"]]
    picks = []
    for grp, m in (("stairs", 2), ("estate_passage", 3), ("historic_passage", 1), ("footpath", 2)):
        picks += miss[miss["group"] == grp].sort_values("len_m", ascending=False).head(m).to_dict("records")
    for k, r in enumerate(picks, start=1):
        gap = g.loc[r["gap_id"]].geometry
        f = f"missed_{k}.png"
        picture(f, [gap], refs, [(gap, "yellow", 4, True)])
        meta.append({"kind": "missed", "file": f, "gap_id": r["gap_id"], "group": r["group"], "len_m": r["len_m"],
                     "district": r["district"], "url": url(gap)})
    (OUT / "panels.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(OUT, len(meta))


if __name__ == "__main__":
    main(*sys.argv[1:])
