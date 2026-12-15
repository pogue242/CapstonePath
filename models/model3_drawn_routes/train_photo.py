# train the route model
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import route_model as R


def iou(model, chips, dev):
    inter = union = 0
    for d in chips:
        p, _ = R.predict(model, d["img"], dev)
        p = p >= 0.5
        m = d["mask"]
        v, t = m != 255, m == 1
        inter += int((p & t & v).sum())
        union += int(((p | t) & v).sum())
    return inter / max(union, 1)


def main(name, vroles, croles, iters=6000, direction=1):
    iters, direction = int(iters), bool(int(direction))
    out = R.M3 / "data" / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    files = R.chip_files(vroles.split(","), croles.split(","))
    squares = sorted({f.stem for f in files})
    rs = np.random.default_rng(42).permutation(len(squares))
    val_sq = {squares[i] for i in rs[:max(3, len(squares) // 10)]}
    load = lambda fs: [dict(np.load(f)) for f in fs]
    tr = load([f for f in files if f.stem not in val_sq])
    va = load([f for f in files if f.stem in val_sq])
    n_city = sum(1 for f in files if f.parent.parent.name == "chips" and f.parent.name in R.CITIES)
    print(f"{name}: {len(tr)} train squares ({n_city} from cities in total), {len(va)} val; direction {direction}",
          flush=True)
    dev = torch.device("cuda")
    model = R.build_model(direction=direction).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=iters, pct_start=0.05)
    torch.backends.cudnn.benchmark = True
    ck = out / "ckpt.pt"
    start = 0
    if ck.exists():
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        start = s["it"]
        rng = np.random.default_rng(42 + start)
        print(f"resumed at {start}", flush=True)
    logf = out / "train_log.csv"
    new = not logf.exists()
    with open(logf, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["iter", "loss", "seg", "cldice", "dir", "val_iou", "seconds"])
        t0 = time.time()
        run = np.zeros(4)
        for it in range(start, iters):
            model.train()
            x, y, d = R.sample_batch(tr, rng)
            x, y, d = x.to(dev), y.to(dev), d.to(dev)
            o = model(x)
            ls = R.seg_loss(o[:, :1], y)
            lc = R.cldice_loss(o[:, :1], y)
            ld = F.cross_entropy(o[:, 1:], d, ignore_index=255) if direction and (d != 255).any() else o.sum() * 0
            loss = ls + 0.5 * lc + 0.5 * ld
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            cur = np.array([float(loss), float(ls), float(lc), float(ld)])
            run = 0.98 * run + 0.02 * cur if it > start else cur
            if it + 1 == start + 100:
                print(f"first 100 steps: {time.time() - t0:.0f}s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB",
                      flush=True)
            if (it + 1) % 250 == 0 or it + 1 == iters:
                vi = round(iou(model, va, dev), 4) if (it + 1) % 1000 == 0 or it + 1 == iters else ""
                w.writerow([it + 1, *np.round(run, 4), vi, round(time.time() - t0)])
                fh.flush()
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "it": it + 1}, ck)
                print(f"it {it + 1} loss {run.round(4)} val_iou {vi} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), out / "final.pt")
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
