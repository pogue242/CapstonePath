# what OSM is missing and joining errors for another city
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from missingpaths import setup_environment
from missingpaths import config

sys.path.insert(0, str(config.ROOT / "scripts"))
import rebuild_stage1_3 as S
from missingpaths import pipeline as P
from missingpaths.io import boundary
from missingpaths.rebuild import common as C
from missingpaths.rebuild import osm_extra


def main(city):
    t0 = time.time()

    def t(m):
        print(f"[{time.time() - t0:7.0f}s] {city}: {m}", flush=True)
    P.m1_clip(city)
    t("m1 clip done")
    b = boundary.city_boundary(city)
    osm_extra.clip_ped_areas(city, b)
    osm_extra.clip_entrances(city, b)
    t("extra OSM layers done")
    m2 = P.m2_labels(city)
    t(f"m2 {m2['usable_targets']}")
    m3 = P.m3_match(city, write_review=False)
    t(f"m3 {m3['status_targets']}")
    S.graph(city)
    S.unjoined(city)
    S.inventory(city)
    S.unjoined_report(city)
    C.log("city", "done", 1, area=city)
    t("all done")


if __name__ == "__main__":
    setup_environment()
    main(sys.argv[1])
