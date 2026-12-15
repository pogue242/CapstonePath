# look at eval squares by eye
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
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import photo_drawing as P
from pipeline.photo import photo_common as PC

M2 = P.ROOT / "outputs" / "model2"


def main():
    gd = pd.read_csv(M2 / "results" / "photo_retrain_baseline_gaps.csv")
    miss = gd[~gd["traced"]].sample(frac=1, random_state=42).drop_duplicates("sq_id").head(30)
    pdir = PC.photo_dir("vienna")
    plan = PC.load_json(pdir / PC.SQUARES_PLAN)
    mask = gpd.read_file(pdir / "mask_vectors.gpkg", layer="mask")
    gaps = gpd.read_file(P.ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg").set_index("gap_id").to_crs(3857)
    rows = list(miss.itertuples())
    for s in range(0, len(rows), 10):
        fig, axs = plt.subplots(2, 5, figsize=(25, 10.5))
        for ax, r in zip(axs.flat, rows[s:s + 10]):
            with rasterio.open(M2 / "data" / "photo_retrain" / "base" / "prob" / f"{r.sq_id}.tif") as src:
                prob = src.read(1).astype(np.float32) / 255
                b, tr = src.bounds, src.transform
            img, _ = PC.mosaic("vienna", plan["zoom"], plan["tiles"][r.sq_id])
            m = PC.rasterize_mask(mask, (b.left, b.bottom, b.right, b.top), prob.shape)
            _, sk, _ = P.draw(prob, tr.a, "old")
            skt = P.skeletonize(m == 1)
            ov = img.astype(float) / 255 * 0.75
            ov[binary_dilation(skt, iterations=2)] = [0.1, 0.9, 0.1]
            ov[binary_dilation(sk, iterations=2)] = [1, 0.1, 0.1]
            ax.imshow(ov, extent=(b.left, b.right, b.bottom, b.top))
            gaps.loc[[r.gap_id]].plot(ax=ax, color="yellow", linewidth=2.5, linestyle="--")
            ax.set_xlim(b.left, b.right)
            ax.set_ylim(b.bottom, b.top)
            ax.set_title(f"{r.sq_id}  {r.gap_id} ({gaps.loc[r.gap_id, 'group']})", fontsize=12)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(M2 / "figures" / f"photo_retrain_look_{s // 10 + 1}.png", dpi=70)
        plt.close(fig)
        print("sheet", s // 10 + 1, flush=True)


if __name__ == "__main__":
    main()
