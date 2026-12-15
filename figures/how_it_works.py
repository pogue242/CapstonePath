# one place in Vienna seen at each step of the final model
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import hsv_to_rgb
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import pool as Q
from models.model3_drawn_routes import draw as RD
from models.model3_drawn_routes import score_routes as RS
from figures import test_routes as S
from models.model3_drawn_routes import choose as V

RUN = "final"
OUT = S.OUT / "how_it_works_panels"


def save(img_fn, name):
    fig, ax = plt.subplots(figsize=(4, 4))
    img_fn(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_position([0, 0, 1, 1])
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def main(gap_id="gap_1890", half=110):
    half = float(half)
    OUT.mkdir(parents=True, exist_ok=True)
    crs = V.crs("vienna")
    to = Transformer.from_crs(crs, 3857, always_xy=True)
    tr = lambda geom: shapely.transform(geom, lambda a: np.c_[to.transform(a[:, 0], a[:, 1])])
    g = Q._gaps("vienna").geometry
    gap = g.loc[gap_id]
    c = tr(shapely.centroid(gap))
    lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(c.x, c.y)[1]
    h = half / np.cos(np.radians(lat))
    x0, y0, x1, y1 = c.x - h, c.y - h, c.x + h, c.y + h
    box = shapely.box(x0, y0, x1, y1)
    img, ext = S.photo("vienna", x0, y0, x1, y1)

    field = RD.Field(Q.K.C.interim("vienna") / "photo" / "runs" / RUN)
    p, dc, ds, (wx, wy) = field.window(x0, y0, x1, y1)
    px = RD.PX * RD.AGG
    pext = (wx, wx + p.shape[1] * px, wy - p.shape[0] * px, wy)

    def frame(ax):
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)

    save(lambda ax: (ax.imshow(img, extent=ext), frame(ax)), "photo.png")
    save(lambda ax: (ax.imshow(p, extent=pext, cmap="magma", vmin=0, vmax=1), frame(ax)), "prob.png")
    hue = (np.arctan2(ds, dc) / (2 * np.pi)) % 1.0
    sat = np.clip(np.hypot(dc, ds), 0, 1)
    rgb = hsv_to_rgb(np.dstack([hue, sat, np.clip(p * 1.3, 0, 1)]))
    save(lambda ax: (ax.imshow(rgb, extent=pext), frame(ax)), "dir.png")

    top = pd.read_csv(V.M3 / "results" / "test_final_top1000_vienna_test.csv")
    seg = shapely.linestrings(np.c_[top[["x1", "y1"]].to_numpy(), top[["x2", "y2"]].to_numpy()].reshape(-1, 2, 2))
    segm = np.array([tr(s) for s in seg], dtype=object)
    inside = shapely.intersects(np.array(list(segm)), box)
    here = top[inside].copy()
    here_lines = segm[inside]
    best = here.iloc[0]
    from missingpaths import pipeline as P
    from missingpaths.io import osm
    layers = RD.OsmLayers(P.walkable_osm("vienna"), osm.read_polygons("vienna", "buildings"))
    a = to.transform(best.x1, best.y1)
    b = to.transform(best.x2, best.y2)
    route = RD.draw(field, layers, a, b, 1.0 / np.cos(np.radians(lat))).get("route")
    refs = RS.Refs("vienna")
    ways = refs.lines[refs.tree.query(shapely.buffer(gap, half * 2))]

    def picks(ax):
        ax.imshow(img, extent=ext)
        for w in ways:
            for q in shapely.get_parts(shapely.intersection(tr(w), box)):
                if q.geom_type == "LineString":
                    ax.plot(*q.xy, color="white", lw=1, alpha=0.7)
        for q in shapely.get_parts(tr(gap)):
            ax.plot(*q.xy, color="yellow", lw=4, ls="--", alpha=0.9)
        if route is not None:
            for q in shapely.get_parts(route):
                ax.plot(*q.xy, color="red", lw=4)
        for ln in here_lines:
            ax.plot(*ln.xy, color="deepskyblue", lw=2.5)
        frame(ax)

    save(picks, "picks.png")
    to4326 = Transformer.from_crs(3857, 4326, always_xy=True)
    lon, la = to4326.transform(c.x, c.y)
    meta = {"gap_id": gap_id, "half_width_m": half, "picks_in_window": int(len(here)),
            "top_rank_here": int(best["rank"]), "url": f"https://www.openstreetmap.org/#map=18/{la:.5f}/{lon:.5f}"}
    (OUT / "panels.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(OUT, meta)


if __name__ == "__main__":
    main(*sys.argv[1:])
