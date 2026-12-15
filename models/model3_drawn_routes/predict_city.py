# predict the whole city with a route model
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import route_model as R

import numpy as np
import rasterio
import torch

from pipeline.photo import photo_common as PC
from pipeline.photo.predict_city import B, mosaic_any


def direction_vector(dirs):
    ang = (np.arange(R.NBINS) + 0.5) / R.NBINS * np.pi
    c = np.tensordot(np.cos(2 * ang), dirs.astype(np.float32), 1)
    s = np.tensordot(np.sin(2 * ang), dirs.astype(np.float32), 1)
    return c, s


def main(city, model_name, run):
    PC.LAYER = "lb2024" if city == "vienna" else "basemap"
    os.environ["PHOTO_RUN"] = run
    PC.RUN = run
    plan = PC.load_json(PC.photo_dir(city) / "tiles_citywide_z19.json")
    z = int(plan["zoom"])
    tiles = {tuple(t) for v in plan["tiles"].values() for t in v}
    blocks = sorted({(r // B, c // B) for r, c in tiles})
    pdir, ddir = PC.run_dir(city) / "prob_city", PC.run_dir(city) / "dir_city"
    pdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    if model_name.endswith(".pt"):
        model = PC.build_model(pretrained=False).to(dev)
        model.load_state_dict(torch.load(R.ROOT / model_name, map_location=dev))
    else:
        model = R.build_model(pretrained=False).to(dev)
        model.load_state_dict(torch.load(R.M3 / "data" / "models" / model_name / "final.pt", map_location=dev))
    torch.backends.cudnn.benchmark = True
    one = model_name.endswith(".pt")
    last = pdir if one else ddir
    todo = [b for b in blocks if not (last / f"{b[0]}_{b[1]}.tif").exists()]
    print(f"{city}: {len(todo)} of {len(blocks)} blocks to do", flush=True)
    t0, done = time.time(), 0
    for br, bc in todo:
        blk = [(r, c) for r in range(br * B - 1, br * B + B + 1) for c in range(bc * B - 1, bc * B + B + 1)]
        if not any((r, c) in tiles for r, c in blk):
            continue
        img, _ = mosaic_any(city, z, blk)
        prob, dirs = R.predict(model, img, dev)
        p = PC.TILE_PX
        core = prob[p:-p, p:-p]
        sz = PC.tile_m(z)
        tr = rasterio.transform.from_origin(-PC.ORIGIN + bc * B * sz, PC.ORIGIN - br * B * sz, sz / p, sz / p)
        kw = dict(driver="GTiff", height=core.shape[0], width=core.shape[1], crs="EPSG:3857", transform=tr,
                  compress="deflate", tiled=True)
        with rasterio.open(pdir / f"{br}_{bc}.tif", "w", count=1, dtype="uint8", **kw) as dst:
            dst.write(np.round(core * 255).astype(np.uint8), 1)
        if not one:
            c, s = direction_vector(dirs[:, p:-p, p:-p])
            keep = core >= 0.2
            c, s = np.where(keep, c, 0), np.where(keep, s, 0)
            with rasterio.open(ddir / f"{br}_{bc}.tif", "w", count=2, dtype="int8", **kw) as dst:
                dst.write(np.round(c * 127).astype(np.int8), 1)
                dst.write(np.round(s * 127).astype(np.int8), 2)
        done += 1
        if done % 50 == 0:
            el = time.time() - t0
            print(f"{done}/{len(todo)} blocks, {el / done:.1f} s/block, ~{el / done * (len(todo) - done) / 3600:.1f} h left",
                  flush=True)
    print("DONE", city, len(blocks), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
