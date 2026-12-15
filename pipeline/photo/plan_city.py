# plan the photo tiles for all of Vienna
from pathlib import Path
import json
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from missingpaths import setup_environment
import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer

from missingpaths import config
from missingpaths.imagery.tiles import merc_to_tile
from missingpaths.rebuild import common as C


def main(city="vienna", z=19, layer="lb2024"):
    z = int(z)
    crs = config.metric_crs(city)
    to3857 = Transformer.from_crs(crs, 3857, always_xy=True)
    import pandas as pd
    c = pd.read_parquet(C.interim(city) / "candidates.parquet", columns=["x1", "y1", "x2", "y2"])
    pts = np.r_[c[["x1", "y1"]].to_numpy(), c[["x2", "y2"]].to_numpy(),
                ((c[["x1", "y1"]].to_numpy() + c[["x2", "y2"]].to_numpy()) / 2)]
    g = gpd.read_file(C.interim(city) / "real_gaps.gpkg", layer="real_gaps")
    gp = shapely.get_coordinates(shapely.segmentize(g.geometry.to_numpy(), 20.0))
    pts = np.r_[pts, gp]
    mx, my = to3857.transform(pts[:, 0], pts[:, 1])
    col, row = merc_to_tile(np.asarray(mx), np.asarray(my), z)
    rc = np.unique(np.c_[np.floor(row), np.floor(col)].astype(np.int64), axis=0)
    dil = np.unique(np.concatenate([rc + [dr, dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)]), axis=0)
    tiles = [(int(r), int(cc)) for r, cc in dil]
    out = C.interim(city) / "photo" / f"tiles_citywide_z{z}.json"
    out.write_text(json.dumps({"zoom": z, "layer": layer, "tiles": {"all": tiles}}), encoding="utf-8")
    km2 = len(tiles) * (2 * np.pi * 6378137 / 2 ** z * np.cos(np.radians(48.2))) ** 2 / 1e6
    C.log("photo_plan", "citywide_tiles", len(tiles), area=city, note=f"z{z} {layer}; ~{km2:.0f} km2")
    print({"tiles": len(tiles), "approx_km2": round(km2, 1)})


if __name__ == "__main__":
    setup_environment()
    main(*sys.argv[1:])
