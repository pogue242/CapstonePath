# photo panels of where the drawing breaks
import os
import sys
from pathlib import Path

os.environ.setdefault("PHOTO_LAYER", "lb2024")
os.environ.setdefault("PHOTO_RUN", "lb2024_z19")
os.environ.setdefault("PHOTO_SQUARES_PLAN", "tiles_squares_z19.json")
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import photo_drawing as P
from pipeline.photo import photo_common as PC

M2 = P.ROOT / "outputs" / "model2"
HALF_M = 45


def looked_at():
    gd = pd.read_csv(M2 / "results" / "photo_retrain_baseline_gaps.csv")
    return gd[~gd["traced"]].sample(frac=1, random_state=42).drop_duplicates("sq_id").head(30)


def panel(r, gaps, mask, plan, path):
    with rasterio.open(M2 / "data" / "photo_retrain" / "base" / "prob" / f"{r.sq_id}.tif") as src:
        prob = src.read(1).astype(np.float32) / 255
        b, tr = src.bounds, src.transform
    img, _ = PC.mosaic("vienna", plan["zoom"], plan["tiles"][r.sq_id])
    m = PC.rasterize_mask(mask, (b.left, b.bottom, b.right, b.top), prob.shape)
    _, sk, _ = P.draw(prob, tr.a, "old")
    ov = img.astype(float) / 255 * 0.8
    ov[binary_dilation(P.skeletonize(m == 1), iterations=2)] = [0.1, 0.85, 0.1]
    ov[binary_dilation(sk, iterations=2)] = [0.95, 0.1, 0.1]
    g = gaps.loc[[r.gap_id]]
    c = g.geometry.iloc[0].interpolate(0.5, normalized=True)
    h = HALF_M * P.SCALE
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(ov, extent=(b.left, b.right, b.bottom, b.top))
    g.plot(ax=ax, color="yellow", linewidth=3, linestyle="--")
    ax.set_xlim(c.x - h, c.x + h)
    ax.set_ylim(c.y - h, c.y + h)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    lon, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(c.x, c.y)
    return f"https://www.openstreetmap.org/#map=19/{lat:.5f}/{lon:.5f}"


def main():
    mode = sys.argv[1]
    pdir = PC.photo_dir("vienna")
    plan = PC.load_json(pdir / PC.SQUARES_PLAN)
    mask = gpd.read_file(pdir / "mask_vectors.gpkg", layer="mask")
    gaps = gpd.read_file(P.ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg").set_index("gap_id").to_crs(3857)
    rows = looked_at().set_index("gap_id", drop=False)
    if mode == "all":
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        for r in rows.itertuples():
            panel(r, gaps, mask, plan, out / f"{r.gap_id}_{gaps.loc[r.gap_id, 'group']}.png")
            print(r.gap_id, flush=True)
        return
    out = M2 / "figures" / "panels"
    man = out / "panels.csv"
    old = pd.read_csv(man)
    old = old[old["slide"] != "breaks"]
    new = []
    for i, arg in enumerate(sys.argv[2:]):
        gid, title = arg.split(":", 1)
        f = out / f"breaks_{i}.png"
        url = panel(rows.loc[gid], gaps, mask, plan, f)
        new.append({"slide": "breaks", "order": i, "title": title, "file": f.name, "url": url})
    pd.concat([old, pd.DataFrame(new)]).to_csv(man, index=False)
    print(man)


if __name__ == "__main__":
    main()
