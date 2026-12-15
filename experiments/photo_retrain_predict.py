# predict photo squares with flipped copies
import os
import sys
from pathlib import Path

os.environ.setdefault("PHOTO_LAYER", "lb2024")
os.environ.setdefault("PHOTO_RUN", "lb2024_z19")
os.environ.setdefault("PHOTO_SQUARES_PLAN", "tiles_squares_z19.json")
import geopandas as gpd
import numpy as np
import rasterio
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import photo_drawing
from pipeline.photo import photo_common as PC


def predict_tta(model, img, dev):
    out = PC.predict(model, img, dev)
    out += PC.predict(model, np.ascontiguousarray(img[:, ::-1]), dev)[:, ::-1]
    out += PC.predict(model, np.ascontiguousarray(img[::-1]), dev)[::-1]
    out += PC.predict(model, np.ascontiguousarray(img[::-1, ::-1]), dev)[::-1, ::-1]
    return out / 4


def main(weights, out_dir, roles="eval"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdir = PC.photo_dir("vienna")
    plan = PC.load_json(pdir / PC.SQUARES_PLAN)
    sq = gpd.read_file(pdir / "squares.gpkg")
    dev = torch.device("cuda")
    model = PC.build_model(pretrained=False).to(dev)
    model.load_state_dict(torch.load(weights, map_location=dev))
    n = 0
    for r in sq.itertuples():
        if r.role not in roles.split(","):
            continue
        f = out_dir / f"{r.sq_id}.tif"
        if f.exists():
            continue
        img, bounds = PC.mosaic("vienna", plan["zoom"], plan["tiles"][r.sq_id])
        if img is None:
            continue
        prob = predict_tta(model, img, dev)
        tr = PC.transform_for(bounds, prob.shape)
        with rasterio.open(f, "w", driver="GTiff", height=prob.shape[0], width=prob.shape[1], count=1, dtype="uint8",
                           crs="EPSG:3857", transform=tr, compress="deflate") as dst:
            dst.write(np.round(prob * 255).astype(np.uint8), 1)
        n += 1
    print(f"DONE {n} squares -> {out_dir}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
