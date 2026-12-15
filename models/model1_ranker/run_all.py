# every step of Model 1, from the raw data to the test: python models/model1_ranker/run_all.py [--gpu-python PATH]
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from pipeline.run_steps import run

CITY = "vienna"
PHOTO_RUN = "lb2024_z19"
PHOTO = {"PHOTO_LAYER": "lb2024", "PHOTO_RUN": PHOTO_RUN}

STEPS = [
    ("cpu", "pipeline/prepare_data.py", ["m0"], {}),
    ("cpu", "pipeline/prepare_data.py", ["m1", CITY], {}),
    ("cpu", "pipeline/prepare_data.py", ["m2", CITY], {}),
    ("cpu", "pipeline/prepare_data.py", ["m3", CITY], {}),
    ("cpu", "pipeline/osm_extra.py", [CITY], {}),
    ("cpu", "pipeline/missing_paths.py", ["graph", CITY], {}),
    ("cpu", "pipeline/missing_paths.py", ["inventory", CITY], {}),
    ("cpu", "pipeline/missing_paths.py", ["unjoined", CITY], {}),
    ("cpu", "pipeline/test_districts.py", [CITY], {}),
    ("cpu", "pipeline/answer_key.py", [CITY], {}),
    ("cpu", "pipeline/candidates.py", ["generate", CITY], {}),
    ("cpu", "pipeline/candidates.py", ["label", CITY], {}),
    ("cpu", "pipeline/candidates.py", ["reach", CITY], {}),
    ("cpu", "pipeline/features.py", ["split", CITY], {}),
    ("cpu", "pipeline/features.py", ["features", CITY], {}),
    ("cpu", "pipeline/photo/plan_squares.py", [CITY], {}),
    ("cpu", "pipeline/photo/download.py", [CITY, "tiles_squares.json", "8", "lb2024"], {}),
    ("gpu", "pipeline/photo/train.py", [CITY], PHOTO),
    ("cpu", "pipeline/photo/plan_city.py", [CITY, "19", "lb2024"], {}),
    ("cpu", "pipeline/photo/download.py", [CITY, "tiles_citywide_z19.json", "8", "lb2024"], {}),
    ("gpu", "pipeline/photo/predict_city.py", [CITY, "tiles_citywide_z19.json"], PHOTO),
    ("gpu", "pipeline/photo/trace_city.py", [CITY], PHOTO),
    ("cpu", "models/model1_ranker/rank.py", ["photo_map", CITY, PHOTO_RUN], {}),
    ("cpu", "models/model1_ranker/rank.py", ["prep_p", CITY, PHOTO_RUN], {}),
    ("cpu", "models/model1_ranker/rank.py", ["cv", CITY, PHOTO_RUN], {}),
    ("cpu", "models/model1_ranker/rank.py", ["test", CITY, PHOTO_RUN], {}),
]

if __name__ == "__main__":
    run(STEPS)
