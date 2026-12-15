# retrain the U-Net, optionally with the clDice loss
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PHOTO_LAYER", "lb2024")
os.environ.setdefault("PHOTO_RUN", "lb2024_z19")
os.environ.setdefault("PHOTO_SQUARES_PLAN", "tiles_squares_z19.json")
import geopandas as gpd
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import photo_drawing as P
from pipeline.photo import photo_common as PC
from pipeline.photo import train as TS


def soft_erode(x):
    return torch.min(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def soft_skel(x, iters=10):
    skel = F.relu(x - soft_dilate(soft_erode(x)))
    for _ in range(iters):
        x = soft_erode(x)
        delta = F.relu(x - soft_dilate(soft_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(logits, target):
    valid = (target != 255).float()
    y = (target == 1).float() * valid
    p = torch.sigmoid(logits) * valid
    sp, sy = soft_skel(p), soft_skel(y)
    tprec = ((sp * y).sum() + 1) / (sp.sum() + 1)
    tsens = ((sy * p).sum() + 1) / (sy.sum() + 1)
    return 1 - 2 * tprec * tsens / (tprec + tsens)


def chips(roles):
    pdir = PC.photo_dir("vienna")
    sq = gpd.read_file(pdir / "squares.gpkg", layer="squares")
    plan = PC.load_json(pdir / PC.SQUARES_PLAN)
    mask = None
    own = P.RETRAIN_DIR / "chips"
    own.mkdir(parents=True, exist_ok=True)
    out = []
    for r in sq.itertuples():
        if r.role not in roles:
            continue
        f = PC.run_dir("vienna") / "chips" / f"{r.sq_id}.npz"
        if r.role != "seg_train":
            f = own / f"{r.sq_id}.npz"
            if not f.exists():
                if mask is None:
                    mask = gpd.read_file(pdir / "mask_vectors.gpkg", layer="mask")
                img, bounds = PC.mosaic("vienna", plan["zoom"], plan["tiles"][r.sq_id])
                if img is None:
                    continue
                np.savez_compressed(f, img=img, mask=PC.rasterize_mask(mask, bounds, img.shape[:2]), bounds=np.array(bounds))
        if f.exists():
            out.append(f)
    return out


def main(out_dir, w_cl, roles="seg_train", iters=4000):
    out_dir, w_cl, iters = Path(out_dir), float(w_cl), int(iters)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    files = chips(roles.split(","))
    squares = sorted(f.stem for f in files)
    rs = np.random.default_rng(42).permutation(len(squares))
    val_sq = {squares[i] for i in rs[:max(3, len(squares) // 10)]}
    load = lambda fs: [dict(np.load(f)) for f in fs]
    tr = load([f for f in files if f.stem not in val_sq])
    va = load([f for f in files if f.stem in val_sq])
    print(f"roles {roles}: train squares {len(tr)}, val squares {len(va)}, clDice weight {w_cl}", flush=True)
    dev = torch.device("cuda")
    model = PC.build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=iters, pct_start=0.05)
    torch.backends.cudnn.benchmark = True
    ck = out_dir / "ckpt.pt"
    start = 0
    if ck.exists():
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        start = s["it"]
        rng = np.random.default_rng(42 + start)
        print(f"resumed at {start}", flush=True)
    logf = out_dir / "train_log.csv"
    new = not logf.exists()
    with open(logf, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["iter", "loss", "val_iou", "seconds"])
        t0, run = time.time(), 0.0
        for it in range(start, iters):
            model.train()
            x, y = TS.sample_batch(tr, rng)
            x, y = x.to(dev), y.to(dev)
            logits = model(x)
            loss = TS.masked_loss(logits, y)
            if w_cl > 0:
                loss = loss + w_cl * cldice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run = 0.98 * run + 0.02 * float(loss) if it > start else float(loss)
            if it + 1 == start + 100:
                print(f"first 100 steps: {time.time() - t0:.0f}s", flush=True)
            if (it + 1) % 250 == 0 or it + 1 == iters:
                vi = TS.iou(model, va, dev) if (it + 1) % 1000 == 0 or it + 1 == iters else ""
                w.writerow([it + 1, round(run, 4), vi, round(time.time() - t0)])
                fh.flush()
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "it": it + 1}, ck)
                print(f"it {it + 1} loss {run:.4f} val_iou {vi} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), out_dir / "seg_final.pt")
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
