# every step of Model 3, Model 2's steps first: python models/model3_drawn_routes/run_all.py [--gpu-python PATH]
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.model2_clean_labels import run_all as model2
from pipeline.run_steps import run

TRAIN_CITIES = ["graz", "klagenfurt", "salzburg", "innsbruck"]
ALL = ["vienna"] + TRAIN_CITIES + ["linz"]
M3 = "models/model3_drawn_routes"
RUN = "final"
OLD = "all5"     # the earlier photo model trained on all five Vienna groups, used for the comparison in the test
OLD_DIR = "outputs/model2/data/photo_retrain/all5"

STEPS = model2.STEPS + [
    ("cpu", f"{M3}/city_splits.py", [], {}),
    ("cpu", "experiments/cities_in_training.py", ["cv"], {}),
    ("cpu", "experiments/cities_in_training.py", ["test"], {}),
] + [s for c in TRAIN_CITIES + ["linz"] for s in (
    ("cpu", "pipeline/photo/plan_city.py", [c, "19", "basemap"], {}),
    ("cpu", "pipeline/photo/download.py", [c, "tiles_citywide_z19.json", "8", "basemap"], {}),
)] + [
    ("cpu", f"{M3}/plan_city_squares.py", [c], {}) for c in TRAIN_CITIES
] + [
    ("gpu", "experiments/photo_retrain.py", [OLD_DIR, "0", "seg_train,eval"], {}),
    ("gpu", "experiments/photo_retrain_predict_city.py", [f"{OLD_DIR}/seg_final.pt", OLD, "0"], {}),
    ("gpu", f"{M3}/trace_city.py", [OLD], {}),
    ("cpu", "models/model1_ranker/rank.py", ["photo_map", "vienna", OLD], {}),
    ("cpu", "models/model1_ranker/rank.py", ["prep_p", "vienna", OLD], {}),
    ("cpu", "experiments/new_photo_ranker.py", ["osm", OLD], {}),
    ("gpu", f"{M3}/train_photo.py", ["p_final", "seg_train,eval", "seg_train,eval"], {}),
] + [s for c in ALL for s in (
    ("gpu", f"{M3}/predict_city.py", [c, "p_final", RUN], {}),
    ("gpu", f"{M3}/city_photo.py", ["trace", c, RUN, "4"], {}),
    ("cpu", f"{M3}/city_photo.py", ["feats", c, RUN], {}),
)] + [
    ("cpu", f"{M3}/test.py", [RUN, "1", RUN], {}),
    ("cpu", "analysis/model3_breakdown.py", [], {}),
]

if __name__ == "__main__":
    run(STEPS)
