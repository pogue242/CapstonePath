# every step of Model 2, Model 1's steps first: python models/model2_clean_labels/run_all.py [--gpu-python PATH]
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model1_ranker import run_all as model1
from pipeline.run_steps import run

CITIES = ["linz", "klagenfurt", "graz", "salzburg", "innsbruck"]
M2 = "models/model2_clean_labels"

STEPS = model1.STEPS + [
    ("cpu", f"{M2}/osm_features.py", [], {}),
    ("cpu", f"{M2}/osm_features.py", ["side"], {}),
    ("cpu", f"{M2}/cross_validate.py", [], {}),
    ("cpu", f"{M2}/sidewalk_cv.py", [], {}),
    ("cpu", f"{M2}/test.py", [], {}),
] + [s for c in CITIES for s in (
    ("cpu", "pipeline/other_city.py", [c], {}),
    ("cpu", "models/model1_ranker/other_cities.py", ["prepare", c], {}),
)] + [
    ("cpu", f"{M2}/other_cities.py", [], {}),
]

if __name__ == "__main__":
    run(STEPS)
