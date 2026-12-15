# drawn routes vs candidate segments on the probability map
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import draw as RD


def main(run, out, n=12):
    n = int(n)
    r = gpd.read_file(ROOT / "outputs" / "model3" / "results" / f"smoke_routes_{run}.gpkg")
    sm = pd.read_csv(ROOT / "outputs" / "model3" / "results" / f"smoke_routes_{run}.csv")
    gaps = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg").set_index("gap_id")
    import os
    pick = os.environ.get("IDX")
    pos = r.loc[[int(x) for x in pick.split(",")]] if pick else r[r["y_seg"] == 1].head(n)
    field = RD.Field(ROOT / "data" / "interim" / "vienna" / "rebuild" / "photo" / "runs" / run)
    to = Transformer.from_crs(31256, 3857, always_xy=True)
    fig, axs = plt.subplots(3, (n + 2) // 3, figsize=(5 * ((n + 2) // 3), 15))
    for ax, (i, row) in zip(axs.flat, pos.iterrows()):
        g = row.geometry
        c = g.centroid if g is not None else None
        if c is None:
            continue
        cx, cy = to.transform(c.x, c.y)
        h = 60 * 1.5
        p, _, _, (ox, oy) = field.window(cx - h, cy - h, cx + h, cy + h)
        gpx = RD.PX * RD.AGG
        ax.imshow(p, cmap="gray", extent=(ox, ox + p.shape[1] * gpx, oy - p.shape[0] * gpx, oy), vmin=0, vmax=1)
        tr = lambda geom: shapely.transform(geom, lambda a: np.c_[to.transform(a[:, 0], a[:, 1])])
        fid = sm.loc[i, "r_fid"] if isinstance(sm.loc[i, "r_fid"], str) else None
        sf = sm.loc[i, "seg_fid"]
        if isinstance(sf, str) and sf in gaps.index:
            for part in shapely.get_parts(tr(gaps.loc[sf].geometry)):
                ax.plot(*part.xy, color="yellow", lw=3, ls="--")
        ax.plot(*tr(shapely.LineString([(sm.loc[i, "x1"], sm.loc[i, "y1"]), (sm.loc[i, "x2"], sm.loc[i, "y2"])])).xy,
                color="deepskyblue", lw=3)
        for part in shapely.get_parts(tr(g)):
            ax.plot(*part.xy, color="red", lw=2)
        ax.set_title(f"{i} hit {sm.loc[i, 'r_y_clean']} cover {sm.loc[i, 'r_gap_cover']:.2f} src {sm.loc[i, 'src']}", fontsize=9)
        ax.set_xlim(cx - h, cx + h)
        ax.set_ylim(cy - h, cy + h)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=60)


if __name__ == "__main__":
    main(*sys.argv[1:])
