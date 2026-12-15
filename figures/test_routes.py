# straight picks vs drawn routes on the test areas
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from PIL import Image
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import pool as Q
from models.model3_drawn_routes import score_routes as RS
from models.model3_drawn_routes import choose as V
from models.model3_drawn_routes.pool import K

ORIGIN = 20037508.342789244
Z, TPX = 19, 256
TM = 2 * ORIGIN / 2 ** Z
OUT = V.M3 / "results" / "figures"


def photo(city, x0, y0, x1, y1):
    layer = "wien_ogd_lb2024" if city == "vienna" else "basemap_ortho"
    c0, c1 = int((x0 + ORIGIN) // TM), int((x1 + ORIGIN) // TM)
    r0, r1 = int((ORIGIN - y1) // TM), int((ORIGIN - y0) // TM)
    img = np.zeros(((r1 - r0 + 1) * TPX, (c1 - c0 + 1) * TPX, 3), np.uint8)
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            f = ROOT / "data" / "raw" / "imagery" / city / layer / str(Z) / str(r) / f"{c}.jpeg"
            if f.exists():
                with Image.open(io.BytesIO(f.read_bytes())) as im:
                    img[(r - r0) * TPX:(r - r0 + 1) * TPX, (c - c0) * TPX:(c - c0 + 1) * TPX] = np.asarray(im.convert("RGB"))
    return img, (-ORIGIN + c0 * TM, -ORIGIN + (c1 + 1) * TM, ORIGIN - (r1 + 1) * TM, ORIGIN - r0 * TM)


def score(area, run):
    city = "vienna" if area == "vienna_test" else area.replace("section_", "")
    top = pd.read_csv(V.M3 / "results" / f"test_final_top1000_{area}.csv")
    h = top[top["hit"] == 1].reset_index(drop=True)
    e = h[["x1", "y1", "x2", "y2"]].to_numpy()
    from models.model3_drawn_routes import draw_routes as RR
    df = RR.draw_many(city, K.C.interim(city) / "photo" / "runs" / run, e, V.crs(city), workers=3)
    drawn = [None if r is None else shapely.from_wkb(r) for r in df["route"]]
    jd = (df["anchored_1"].fillna(False) & df["anchored_2"].fillna(False)).to_numpy(bool)
    straight = list(shapely.linestrings(e.reshape(-1, 2, 2)))
    refs = RS.Refs(city)
    g = Q._gaps(city).geometry
    fid = h["gap_id"].to_numpy(dtype=object)
    ok = np.ones(len(h), bool)
    _, cs, os_ = RS.whole(straight, ok, ok, fid, g, refs)
    wd, cd, od = RS.whole(drawn, jd, ok, fid, g, refs)
    h["straight_cover"], h["straight_onpath"] = cs, os_
    h["drawn_cover"], h["drawn_onpath"], h["drawn_joined"], h["drawn_whole"] = cd, od, jd, wd
    h["straight_whole_ignoring_join"] = (cs >= RS.COVER_MIN) & (os_ >= RS.ONPATH_MIN)
    return city, h, drawn, g, refs


def panel(ax, city, row, line, gap, osm, to):
    tr = lambda geom: shapely.transform(geom, lambda a: np.c_[to.transform(a[:, 0], a[:, 1])])
    gm = tr(gap)
    b = shapely.bounds(shapely.union_all([gm, tr(shapely.LineString([(row.x1, row.y1), (row.x2, row.y2)]))]
                                          + ([tr(line)] if line is not None else [])))
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    h = max(b[2] - b[0], b[3] - b[1]) / 2 * 1.35 + 15
    img, ext = photo(city, cx - h, cy - h, cx + h, cy + h)
    ax.imshow(img, extent=ext)
    box = shapely.box(cx - h, cy - h, cx + h, cy + h)
    for w in osm:
        for p in shapely.get_parts(shapely.intersection(tr(w), box)):
            if p.geom_type == "LineString":
                ax.plot(*p.xy, color="white", lw=1, alpha=0.7)
    for p in shapely.get_parts(gm):
        ax.plot(*p.xy, color="yellow", lw=4, ls="--", alpha=0.9)
    if line is not None:
        for p in shapely.get_parts(tr(line)):
            ax.plot(*p.xy, color="red", lw=4)
    ax.plot(*tr(shapely.LineString([(row.x1, row.y1), (row.x2, row.y2)])).xy, color="deepskyblue", lw=2)
    ax.set_xlim(cx - h, cx + h)
    ax.set_ylim(cy - h, cy + h)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"rank {row['rank']}: straight covers {row.straight_cover:.0%}, drawn {row.drawn_cover:.0%}",
                 fontsize=10)


def sheet(city, rows, drawn, g, refs, title, out, crs):
    to = Transformer.from_crs(crs, 3857, always_xy=True)
    n = len(rows)
    if not n:
        return
    cols = 3
    fig, axs = plt.subplots((n + cols - 1) // cols, cols, figsize=(5 * cols, 5 * ((n + cols - 1) // cols)), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, (i, row) in zip(axs.flat, rows.iterrows()):
        ax.axis("on")
        gap = g.loc[row.gap_id]
        near = refs.tree.query(shapely.buffer(gap, 120))
        panel(ax, city, row, drawn[i], gap, refs.lines[near], to)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color="yellow", lw=4, ls="--"), Line2D([], [], color="deepskyblue", lw=2),
                Line2D([], [], color="red", lw=4), Line2D([], [], color="white", lw=1)],
               ["Missing path (official key)", "Straight pick", "Drawn route", "Paths in the key or OSM today"],
               loc="lower center", ncol=4, fontsize=11, facecolor="0.85")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main(area, run, n=9):
    n = int(n)
    OUT.mkdir(parents=True, exist_ok=True)
    city, h, drawn, g, refs = score(area, run)
    h.to_csv(OUT / f"routes_{area}.csv", index=False)
    better = h[h["drawn_whole"] & ~h["straight_whole_ignoring_join"]].copy()
    better["gain"] = better["drawn_cover"] - better["straight_cover"]
    better = better.sort_values("gain", ascending=False).drop_duplicates("gap_id").head(n)
    misses = h[~h["drawn_whole"]].sort_values("rank").drop_duplicates("gap_id").head(min(n, 6))
    name = {"vienna_test": "Vienna test districts", "linz": "Linz"}.get(area, area.replace("section_", "").title()
                                                                        + " test section")
    print(f"{area}: {len(h)} hits, drawn whole {int(h['drawn_whole'].sum())}, straight whole (ignoring join) "
          f"{int(h['straight_whole_ignoring_join'].sum())}, better {len(h[h['drawn_whole'] & ~h['straight_whole_ignoring_join']])}")
    sheet(city, better, drawn, g, refs, f"{name}: hits where the drawn route follows the missing path and the straight "
          f"line does not", OUT / f"routes_{area}_better.png", V.crs(city))
    sheet(city, misses, drawn, g, refs, f"{name}: hits where the drawn route still isn't whole (highest ranked)",
          OUT / f"routes_{area}_misses.png", V.crs(city))


if __name__ == "__main__":
    main(*sys.argv[1:])
