# sample the heat map along each candidate
from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.features import rasterize

ORIGIN = math.pi * 6378137.0
BLOCK = 16
PH_COLS = ["ph_mean", "ph_min", "ph_frac_hi", "ph_n_breaks", "ph_visible_frac", "ph_end1", "ph_end2"]


class BlockReader:

    def __init__(self, prob_dir: Path, roofs_3857: np.ndarray, zoom: int = 19, cache: int = 24):
        self.dir = Path(prob_dir)
        self.z = zoom
        self.tile_m = 2 * ORIGIN / 2 ** zoom
        self.roofs = roofs_3857
        self.tree = shapely.STRtree(roofs_3857)
        self.cache = OrderedDict()
        self.size = cache

    def key(self, mx: np.ndarray, my: np.ndarray):
        col = (mx + ORIGIN) / self.tile_m
        row = (ORIGIN - my) / self.tile_m
        return np.floor(row / BLOCK).astype(np.int64), np.floor(col / BLOCK).astype(np.int64)

    def get(self, br: int, bc: int):
        k = (br, bc)
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        f = self.dir / f"{br}_{bc}.tif"
        if not f.exists():
            val = None
        else:
            with rasterio.open(f) as src:
                p = src.read(1)
                tr = src.transform
                box = shapely.box(*src.bounds)
            idx = self.tree.query(box, predicate="intersects")
            roof = rasterize([(g, 1) for g in self.roofs[idx]], out_shape=p.shape, transform=tr, fill=0,
                             dtype=np.uint8) if len(idx) else np.zeros(p.shape, np.uint8)
            val = (p, roof, tr)
        self.cache[k] = val
        if len(self.cache) > self.size:
            self.cache.popitem(last=False)
        return val


def sample_lines(geoms: np.ndarray, crs: str, reader: BlockReader, step: float = 1.0) -> pd.DataFrame:
    geoms = np.asarray(geoms, dtype=object)
    n_lines = len(geoms)
    L = shapely.length(geoms)
    n = np.maximum(np.ceil(L / step).astype(int) + 1, 3)
    owner = np.repeat(np.arange(n_lines), n)
    frac = np.concatenate([np.linspace(0, 1, k) for k in n])
    pts = shapely.get_coordinates(shapely.line_interpolate_point(geoms[owner], frac * L[owner]))
    mx, my = Transformer.from_crs(crs, 3857, always_xy=True).transform(pts[:, 0], pts[:, 1])
    mx, my = np.asarray(mx), np.asarray(my)
    br, bc = reader.key(mx, my)
    prob = np.full(len(mx), np.nan)
    roof = np.zeros(len(mx), dtype=bool)
    order = np.lexsort((bc, br))
    brk = np.flatnonzero(np.r_[True, (br[order][1:] != br[order][:-1]) | (bc[order][1:] != bc[order][:-1]), True])
    for s, e in zip(brk[:-1], brk[1:]):
        ids = order[s:e]
        blk = reader.get(int(br[ids[0]]), int(bc[ids[0]]))
        if blk is None:
            continue
        p, rf, tr = blk
        c = ((mx[ids] - tr.c) / tr.a).astype(int).clip(0, p.shape[1] - 1)
        r = ((my[ids] - tr.f) / tr.e).astype(int).clip(0, p.shape[0] - 1)
        prob[ids] = p[r, c] / 255.0
        roof[ids] = rf[r, c] > 0
    vis = ~roof & np.isfinite(prob)
    df = pd.DataFrame({"o": owner, "p": prob, "vis": vis, "hi": prob >= 0.5})
    first = np.r_[0, np.cumsum(n)[:-1]]
    last = np.cumsum(n) - 1
    out = pd.DataFrame(index=np.arange(n_lines))
    out["ph_visible_frac"] = df.groupby("o")["vis"].mean().reindex(out.index).to_numpy()
    dv = df[df["vis"]]
    g = dv.groupby("o")["p"]
    out["ph_mean"] = g.mean().reindex(out.index)
    out["ph_min"] = g.quantile(0.1).reindex(out.index)
    out["ph_frac_hi"] = dv.groupby("o")["hi"].mean().reindex(out.index)
    hi = dv["hi"].to_numpy()
    o = dv["o"].to_numpy()
    brks = np.r_[False, (hi[1:] == False) & (hi[:-1] == True) & (o[1:] == o[:-1])] if len(hi) else np.zeros(0, bool)
    out["ph_n_breaks"] = pd.Series(brks.astype(int), index=dv.index).groupby(o).sum().reindex(out.index)
    out.loc[out["ph_mean"].isna(), "ph_n_breaks"] = np.nan
    out["ph_end1"] = prob[first]
    out["ph_end2"] = prob[last]
    return out[PH_COLS]
