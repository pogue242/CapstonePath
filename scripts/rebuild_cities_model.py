# candidates, labels, splits and features for other cities
from pathlib import Path
import json
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from missingpaths import setup_environment
import numpy as np
import pandas as pd

from missingpaths import config
from missingpaths.model import metrics
from missingpaths.model.baseline import LogisticBaseline, RandomRanker
from missingpaths.model.train import LGBMRanker
from missingpaths.rebuild import common as C

sys.path.insert(0, str(config.ROOT / "scripts"))
import rebuild_ranker as RR
import rebuild_test as RT

TRAIN_CITIES = ["graz", "salzburg", "innsbruck"]
HELD_OUT = ["linz", "klagenfurt"]


def run(*args):
    py = sys.executable
    r = subprocess.run([py, "-W", "ignore", *args], cwd=config.ROOT)
    if r.returncode:
        raise RuntimeError(f"{args} failed ({r.returncode})")


def prepare(city):
    run("scripts/rebuild_candidates.py", "generate", city)
    run("scripts/rebuild_candidates.py", "label", city)
    run("scripts/rebuild_features.py", "city_split", city)
    run("scripts/rebuild_features.py", "features", city, "3")


def city_pool(city):
    return RR.load_pool(city, areas_prefix="city_")


def concat(pools):
    out = {k: np.concatenate([p[k] for p in pools]) for k in ("ids", "y", "fold", "group")}
    out["X"] = pd.concat([p["X"] for p in pools], ignore_index=True)
    out["ends"] = pd.concat([p["ends"] for p in pools], ignore_index=True)
    return out


def available(cities):
    return [c for c in cities if (C.interim(c) / "candidate_features.parquet").exists()]


def cv(city="vienna"):
    cfg = json.loads((C.tables() / "vienna_ranker_cv_verdict.json").read_text(encoding="utf-8"))["chosen_config"]
    vp = RR.load_pool("vienna")
    tc = available(TRAIN_CITIES)
    cps = [city_pool(c) for c in tc]
    extra_X = pd.concat([p["X"] for p in cps], ignore_index=True)
    extra_y = np.concatenate([p["y"] for p in cps])
    rows = []
    for f in sorted(set(vp["fold"])):
        te = vp["fold"] == f
        for name, (X, y) in (("vienna_only", (vp["X"][~te], vp["y"][~te])),
                             ("vienna_plus_cities", (pd.concat([vp["X"][~te], extra_X], ignore_index=True),
                                                     np.r_[vp["y"][~te], extra_y]))):
            m = LGBMRanker(cfg, 42).fit(X, y)
            rep = RR.evaluate(m.score(vp["X"][te]), vp, te)
            rows.append({"fold": f, "training": name, "train_pos": int(y.sum()), "P@50": rep["P@50"],
                         "PR_AUC": rep["PR_AUC"]})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.tables() / "vienna_cv_vienna_vs_plus_cities.csv", index=False)
    s = df.groupby("training")[["P@50", "PR_AUC", "train_pos"]].mean().round(4)
    s.to_csv(C.tables() / "vienna_cv_vienna_vs_plus_cities_summary.csv")
    for n, r in s.iterrows():
        C.log("cities_cv", "P@50", float(r["P@50"]), area="vienna", split="cv_train_folds",
              note=f"{n}; PR-AUC {r['PR_AUC']}; training cities {tc}")
    print(s.to_string(), {"training_cities": tc}, flush=True)


def heldout(city="vienna"):
    cfg = json.loads((C.tables() / "vienna_ranker_cv_verdict.json").read_text(encoding="utf-8"))["chosen_config"]
    vfull = RR.load_pool("vienna", areas_prefix="fold")
    tc = available(TRAIN_CITIES)
    allp = concat([vfull] + [city_pool(c) for c in tc])
    models = {"vienna_only": LGBMRanker(cfg, 42).fit(vfull["X"], vfull["y"]),
              "vienna_plus_cities": LGBMRanker(cfg, 42).fit(allp["X"], allp["y"])}
    logit = LogisticBaseline(42).fit(vfull["X"], vfull["y"])
    for hc in available(HELD_OUT):
        hp = city_pool(hc)
        te = np.ones(len(hp["y"]), dtype=bool)
        for name, m in models.items():
            mid = RT.model_id(m, vfull["X"].columns, {"cfg": cfg, "train": name, "cities": tc})
            runs = RT.guard(f"heldout_{hc}", mid)
            res = {"model": RR.evaluate(m.score(hp["X"]), hp, te),
                   "logistic_regression": RR.evaluate(logit.score(hp["X"]), hp, te),
                   "random": RR.evaluate(RandomRanker(42).score(hp["X"]), hp, te)}
            rec = {"area": f"heldout_{hc}", "model_id": mid, "model": f"map_only_lightgbm_{name}",
                   "scored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "training_cities": tc if name != "vienna_only" else [], "results": res,
                   "pool": {"rows": int(len(hp["y"])), "positives": int(hp["y"].sum()),
                            "by_group": pd.Series(hp["group"][hp["y"] == 1]).value_counts().to_dict()}}
            runs.append(rec)
            C.write_json(RT.RUNS, runs)
            C.log("heldout", "P@50", res["model"]["P@50"], area=hc, split="heldout_city",
                  note=f"{name}; PR-AUC {res['model']['PR_AUC']:.4f}; logistic {res['logistic_regression']['P@50']}; "
                       f"random {res['random']['P@50']}")
            print(json.dumps(rec, indent=1, default=str), flush=True)


if __name__ == "__main__":
    setup_environment()
    step, arg = sys.argv[1], sys.argv[2]
    {"prepare": prepare, "cv": cv, "heldout": heldout}[step](arg)
