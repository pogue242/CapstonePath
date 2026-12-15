# predict the whole city with the new photo model
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PHOTO_LAYER", "lb2024")
import numpy as np
import rasterio
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import photo_drawing
from pipeline.photo import photo_common as PC
from pipeline.photo.predict_city import B, mosaic_any


def predict(model, img, dev, flips, win=512, overlap=64):
    H, W, _ = img.shape
    out = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    step = win - overlap
    ys = list(range(0, max(H - win, 0) + 1, step)) or [0]
    xs = list(range(0, max(W - win, 0) + 1, step)) or [0]
    if ys[-1] + win < H:
        ys.append(H - win)
    if xs[-1] + win < W:
        xs.append(W - win)
    model.eval()
    with torch.no_grad():
        for y in ys:
            for x in xs:
                tile = img[y:y + win, x:x + win]
                h, w = tile.shape[:2]
                pad = np.zeros((win, win, 3), np.uint8)
                pad[:h, :w] = tile
                t = torch.from_numpy(PC.normalise(pad)[None]).to(dev)
                if flips:
                    t = torch.cat([t, t.flip(3), t.flip(2), t.flip(2).flip(3)])
                    p = torch.sigmoid(model(t))[:, 0]
                    p = (p[0] + p[1].flip(1) + p[2].flip(0) + p[3].flip(0).flip(1)) / 4
                else:
                    p = torch.sigmoid(model(t))[0, 0]
                p = p.float().cpu().numpy()
                out[y:y + h, x:x + w] += p[:h, :w]
                cnt[y:y + h, x:x + w] += 1
    return out / np.maximum(cnt, 1)


def main(weights, run, flips, max_hours=2.0):
    flips, max_hours = bool(int(flips)), float(max_hours)
    os.environ["PHOTO_RUN"] = run
    PC.RUN = run
    plan = PC.load_json(PC.photo_dir("vienna") / "tiles_citywide_z19.json")
    z = int(plan["zoom"])
    tiles = {tuple(t) for v in plan["tiles"].values() for t in v}
    blocks = sorted({(r // B, c // B) for r, c in tiles})
    odir = PC.run_dir("vienna") / "prob_city"
    odir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    model = PC.build_model(pretrained=False).to(dev)
    model.load_state_dict(torch.load(weights, map_location=dev))
    torch.backends.cudnn.benchmark = True
    todo = [b for b in blocks if not (odir / f"{b[0]}_{b[1]}.tif").exists()]
    t0, done = time.time(), 0
    for i, (br, bc) in enumerate(todo):
        blk = [(r, c) for r in range(br * B - 1, br * B + B + 1) for c in range(bc * B - 1, bc * B + B + 1)]
        if not any((r, c) in tiles for r, c in blk):
            continue
        img, _ = mosaic_any("vienna", z, blk)
        prob = predict(model, img, dev, flips)
        p = PC.TILE_PX
        core = prob[p:-p, p:-p]
        s = PC.tile_m(z)
        tr = rasterio.transform.from_origin(-PC.ORIGIN + bc * B * s, PC.ORIGIN - br * B * s, s / p, s / p)
        with rasterio.open(odir / f"{br}_{bc}.tif", "w", driver="GTiff", height=core.shape[0], width=core.shape[1],
                           count=1, dtype="uint8", crs="EPSG:3857", transform=tr, compress="deflate", tiled=True) as dst:
            dst.write(np.round(core * 255).astype(np.uint8), 1)
        done += 1
        if done == 20:
            proj = (time.time() - t0) / 20 * len(todo) / 3600
            print(f"projected {proj:.2f} h for {len(todo)} blocks (flips={flips})", flush=True)
            if proj > max_hours:
                print(f"ABORT: projected {proj:.2f} h > {max_hours} h", flush=True)
                sys.exit(3)
        if done % 50 == 0:
            print(f"{done}/{len(todo)} blocks, {time.time() - t0:.0f} s", flush=True)
    print("DONE", len(blocks), f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
