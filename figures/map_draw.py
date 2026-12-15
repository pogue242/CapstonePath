# photo background and map layers for the figures
import sys
from pathlib import Path

import geopandas as gpd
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

TILES, Z = ROOT / "data/raw/imagery/vienna/wien_ogd_lb2024", 19
T = ROOT / "reports/rebuild/tables"
ORIGIN = 20037508.342789244
SCALE = 1 / np.cos(np.radians(48.2))


def mosaic(x, y, half):
    s = 2 * ORIGIN / 2 ** Z
    c0, c1 = int((x - half + ORIGIN) // s), int((x + half + ORIGIN) // s)
    r0, r1 = int((ORIGIN - y - half) // s), int((ORIGIN - y + half) // s)
    img = np.full(((r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256, 3), 230, np.uint8)
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            p = TILES / str(Z) / str(r) / f"{c}.jpeg"
            if p.exists():
                img[(r - r0) * 256:(r - r0 + 1) * 256, (c - c0) * 256:(c - c0 + 1) * 256] = np.asarray(Image.open(p).convert("RGB"))
    return img, (-ORIGIN + c0 * s, -ORIGIN + (c1 + 1) * s, ORIGIN - (r1 + 1) * s, ORIGIN - r0 * s)


class Layers:
    def __init__(self):
        from analysis.private_access_gaps import excluded_ways
        self.edges = gpd.read_file(ROOT / "data/interim/vienna/walk_graph_original.gpkg", layer="edges")
        crs = self.edges.crs
        self.to_m = Transformer.from_crs(crs, 3857, always_xy=True)
        self.edges = self.edges.to_crs(3857)
        lines = gpd.read_file(ROOT / "data/interim/vienna/osm_lines.gpkg")
        priv = excluded_ways(lines)
        self.priv = priv[priv["tag"].isin(["access=private", "foot=private"])].to_crs(3857)
        self.gaps = gpd.read_file(ROOT / "data/interim/vienna/rebuild/vienna_gaps.gpkg").set_index("gap_id").to_crs(3857)

    def panel(self, ax, cx, cy, half_m, title, cand=None, gap_id=None, fs=11):
        half = half_m * SCALE
        img, ext = mosaic(cx, cy, half)
        ax.imshow(img, extent=ext, alpha=0.8)
        box = shapely.box(cx - half, cy - half, cx + half, cy + half)
        self.priv[self.priv.intersects(box)].plot(ax=ax, color="#ff8c00", lw=1.4)
        self.edges[self.edges.intersects(box)].plot(ax=ax, color="#111111", lw=1.1)
        if gap_id is not None:
            self.gaps.loc[[gap_id]].plot(ax=ax, color="#ffd400", lw=2.4, linestyle="--", zorder=3)
        if cand is not None:
            (x1, x2), (y1, y2) = cand
            ax.plot([x1, x2], [y1, y2], color="#d7191c", lw=3.2, zorder=4, solid_capstyle="round")
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.axis("off")
        ax.text(0.5, 1.02, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=fs)

    def cand_xy(self, row):
        x, y = self.to_m.transform([row.x1, row.x2], [row.y1, row.y2])
        return (x, y), ((x[0] + x[1]) / 2, (y[0] + y[1]) / 2)

    def gap_xy(self, gap_id):
        c = self.gaps.loc[gap_id].geometry.centroid
        return c.x, c.y


def rows_for(kind):
    r = pd.read_csv(T / "vienna_v2_ranked.csv")
    g = pd.read_csv(T / "vienna_v2_gaps.csv")
    if kind == "found":
        c = r[(r.outcome == "confirmed") & (r.len_m >= 10)].drop_duplicates("feature_id").head(12)
        return [("cand", x, f"#{x.rank} {x.feature_id} {x.district[:4]} {x.src} {x.len_m:.0f}m") for x in c.itertuples()]
    if kind == "false":
        out = []
        for o in ("osm_private", "near_road", "elsewhere", "along_osm_line"):
            for x in r[r.outcome == o].head(4).itertuples():
                out.append(("cand", x, f"#{x.rank} {o} {x.src} {x.len_m:.0f}m"))
        return out
    nc = g[~g.in_pool].sort_values("len_m", ascending=False)
    rl = g[g.in_pool & (g.best_rank > 1000)]
    picks = pd.concat([nc[nc.group == "stairs"].head(2), nc[nc.group == "footpath"].head(3),
                       rl[rl.group == "estate_passage"].head(4), rl[rl.group == "footpath"].head(3)])
    return [("gap", x, f"{x.gap_id} {x.group} {x.len_m:.0f}m rank {x.best_rank if x.in_pool else 'none'}") for x in picks.itertuples()]


def draw(L, ax, item, title, half=70, fs=11):
    kind, x = item[0], item[1]
    if kind == "cand":
        cand, (cx, cy) = L.cand_xy(x)
        gid = x.feature_id if isinstance(x.feature_id, str) and x.feature_id.startswith("gap_") else None
        L.panel(ax, cx, cy, half, title, cand=cand, gap_id=gid, fs=fs)
    else:
        cx, cy = L.gap_xy(x.gap_id)
        L.panel(ax, cx, cy, half, title, gap_id=x.gap_id, fs=fs)
