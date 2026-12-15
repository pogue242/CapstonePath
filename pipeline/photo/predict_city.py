# run the U-Net over the whole city, block by block
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from pipeline.photo import photo_common as PC

B = 16


def main(city="vienna", plan_file="tiles_citywide_z19.json"):
    plan = PC.load_json(PC.photo_dir(city) / plan_file)
    z = int(plan["zoom"])
    tiles = {tuple(t) for v in plan["tiles"].values() for t in v}
    blocks = sorted({(r // B, c // B) for r, c in tiles})
    odir = PC.run_dir(city) / "prob_city"
    odir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    model = PC.build_model(pretrained=False).to(dev)
    model.load_state_dict(torch.load(PC.model_path(city), map_location=dev))
    torch.backends.cudnn.benchmark = True
    t0, done = time.time(), 0
    for i, (br, bc) in enumerate(blocks):
        out = odir / f"{br}_{bc}.tif"
        if out.exists():
            continue
        rows = range(br * B - 1, br * B + B + 1)
        cols = range(bc * B - 1, bc * B + B + 1)
        blk = [(r, c) for r in rows for c in cols]
        if not any((r, c) in tiles for r, c in blk):
            continue
        img, _ = mosaic_any(city, z, blk)
        prob = PC.predict(model, img, dev)
        p = PC.TILE_PX
        core = prob[p:-p, p:-p]
        s = PC.tile_m(z)
        x0, y1 = -PC.ORIGIN + bc * B * s, PC.ORIGIN - br * B * s
        tr = rasterio.transform.from_origin(x0, y1, s / p, s / p)
        with rasterio.open(out, "w", driver="GTiff", height=core.shape[0], width=core.shape[1], count=1, dtype="uint8",
                           crs="EPSG:3857", transform=tr, compress="deflate", tiled=True) as dst:
            dst.write(np.round(core * 255).astype(np.uint8), 1)
        done += 1
        if done % 20 == 0:
            el = time.time() - t0
            print(f"{i + 1}/{len(blocks)} blocks ({done} new, {el:.0f} s, {el / done:.1f} s/block)", flush=True)
    print("DONE", len(blocks), flush=True)


def mosaic_any(city, z, blk):
    import io
    from PIL import Image
    rows = sorted({r for r, _ in blk})
    cols = sorted({c for _, c in blk})
    p = PC.TILE_PX
    img = np.zeros((len(rows) * p, len(cols) * p, 3), dtype=np.uint8)
    for r, c in blk:
        f = PC.tile_path(city, z, r, c)
        if f.exists():
            with Image.open(io.BytesIO(f.read_bytes())) as im:
                img[(r - rows[0]) * p:(r - rows[0] + 1) * p, (c - cols[0]) * p:(c - cols[0] + 1) * p] = np.asarray(im.convert("RGB"))
    s = PC.tile_m(z)
    return img, (-PC.ORIGIN + cols[0] * s, PC.ORIGIN - (rows[-1] + 1) * s, -PC.ORIGIN + (cols[-1] + 1) * s, PC.ORIGIN - rows[0] * s)


if __name__ == "__main__":
    main(*sys.argv[1:])
