# shared code for the route model
import os
import sys
from pathlib import Path

os.environ.setdefault("PHOTO_LAYER", "lb2024")
os.environ.setdefault("PHOTO_RUN", "lb2024_z19")
os.environ.setdefault("PHOTO_SQUARES_PLAN", "tiles_squares_z19.json")
import geopandas as gpd
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from pipeline.photo import photo_common as PC

M3 = ROOT / "outputs" / "model3"
CHIPS = M3 / "data" / "chips"
CITIES = ["graz", "klagenfurt", "salzburg", "innsbruck"]
NBINS = 16
CROP, BATCH = 256, 8


def chip_files(vienna_roles, city_roles):
    out = []
    if "seg_train" in vienna_roles:
        out += sorted((PC.photo_dir("vienna") / "runs" / "lb2024_z19" / "chips").glob("sq_*.npz"))
    if "eval" in vienna_roles:
        out += sorted((ROOT / "outputs" / "model2" / "data" / "photo_retrain" / "chips").glob("sq_*.npz"))
    for c in CITIES:
        sq = gpd.read_file(PC.photo_dir(c) / "squares.gpkg", layer="squares")
        d = CHIPS / c
        out += [d / f"{r.sq_id}.npz" for r in sq.itertuples() if r.role in city_roles and (d / f"{r.sq_id}.npz").exists()]
    return out


def build_city_chips(city):
    d = CHIPS / city
    d.mkdir(parents=True, exist_ok=True)
    pdir = PC.photo_dir(city)
    sq = gpd.read_file(pdir / "squares.gpkg", layer="squares")
    plan = PC.load_json(pdir / "tiles_squares_z19.json")
    mask = gpd.read_file(pdir / "mask_vectors.gpkg", layer="mask")
    old, PC.LAYER = PC.LAYER, "basemap"
    made = skipped = 0
    try:
        for r in sq.itertuples():
            f = d / f"{r.sq_id}.npz"
            if f.exists():
                continue
            tiles = plan["tiles"][r.sq_id]
            if any(not PC.tile_path(city, plan["zoom"], t[0], t[1]).exists() for t in tiles):
                skipped += 1
                continue
            img, bounds = PC.mosaic(city, plan["zoom"], tiles)
            np.savez_compressed(f, img=img, mask=PC.rasterize_mask(mask, bounds, img.shape[:2]), bounds=np.array(bounds))
            made += 1
    finally:
        PC.LAYER = old
    return made, skipped


def direction_labels(m):
    pos = (m == 1).astype(np.float32)
    g = gaussian_filter(pos, 2.0)
    gy, gx = np.gradient(g)
    jxx, jyy, jxy = (gaussian_filter(a, 4.0) for a in (gx * gx, gy * gy, gx * gy))
    normal = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    direction = np.mod(normal + np.pi / 2, np.pi)
    tr, det = jxx + jyy, jxx * jyy - jxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    coh = (2 * disc) / np.maximum(tr, 1e-9)
    lab = np.minimum((direction / np.pi * NBINS).astype(np.int64), NBINS - 1).astype(np.uint8)
    lab[(pos == 0) | (coh < 0.3)] = 255
    return lab


def sample_batch(chips, rng):
    xs, ys, ds = [], [], []
    while len(xs) < BATCH:
        d = chips[rng.integers(len(chips))]
        img, m = d["img"], d["mask"]
        H, W = m.shape
        if H < CROP or W < CROP:
            continue
        y0, x0 = rng.integers(0, H - CROP + 1), rng.integers(0, W - CROP + 1)
        a, b = img[y0:y0 + CROP, x0:x0 + CROP], m[y0:y0 + CROP, x0:x0 + CROP]
        if (b == 1).mean() < 0.002 and rng.random() < 0.7:
            continue
        k = rng.integers(4)
        a, b = np.rot90(a, k), np.rot90(b, k)
        if rng.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        a = np.clip(a.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
        b = np.ascontiguousarray(b)
        xs.append(PC.normalise(np.ascontiguousarray(a)))
        ys.append(b)
        ds.append(direction_labels(b))
    return (torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)[:, None]),
            torch.from_numpy(np.stack(ds).astype(np.int64)))


def build_model(pretrained=True, direction=True):
    import segmentation_models_pytorch as smp
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, classes=1 + (NBINS if direction else 0))


def seg_loss(logits, target):
    valid = (target != 255).float()
    y = (target == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, y, weight=valid, reduction="sum") / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * valid).sum() + 1)
    return bce + dice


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


def predict(model, img, device, win=512, overlap=64, flips=False):
    H, W, _ = img.shape
    nb = None
    out = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    dirs = None
    step = win - overlap
    ys = list(range(0, max(H - win, 0) + 1, step)) or [0]
    xs = list(range(0, max(W - win, 0) + 1, step)) or [0]
    if ys[-1] + win < H:
        ys.append(H - win)
    if xs[-1] + win < W:
        xs.append(W - win)
    model.eval()
    with torch.no_grad():
        for y0 in ys:
            for x0 in xs:
                a = img[y0:y0 + win, x0:x0 + win]
                x = torch.from_numpy(PC.normalise(np.ascontiguousarray(a))[None]).to(device)
                o = model(x)[0].float()
                if flips:
                    o2 = torch.flip(model(torch.flip(x, [3]))[0].float(), [2])
                    if o.shape[0] > 1:
                        o2[1:] = torch.flip(o2[1:], [0])
                    o = (o + o2) / 2
                h, w = a.shape[:2]
                out[y0:y0 + h, x0:x0 + w] += torch.sigmoid(o[0, :h, :w]).cpu().numpy()
                if o.shape[0] > 1:
                    nb = o.shape[0] - 1
                    if dirs is None:
                        dirs = np.zeros((nb, H, W), np.float32)
                    dirs[:, y0:y0 + h, x0:x0 + w] += torch.softmax(o[1:, :h, :w], 0).cpu().numpy()
                cnt[y0:y0 + h, x0:x0 + w] += 1
    out /= np.maximum(cnt, 1)
    if dirs is not None:
        dirs = (dirs / np.maximum(cnt, 1)[None]).astype(np.float16)
    return out, dirs
