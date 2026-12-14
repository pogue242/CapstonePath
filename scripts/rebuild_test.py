# score the map ranker once on the test districts
from pathlib import Path
import hashlib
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
from missingpaths.model.baseline import DetourRanker, LogisticBaseline, RandomRanker
from missingpaths.model.train import LGBMRanker
from missingpaths.rebuild import common as C

sys.path.insert(0, str(config.ROOT / "scripts"))
import rebuild_ranker as RR

RUNS = config.reports_dir("rebuild") / "TEST_RUNS.json"


def committed(path) -> bool:
    try:
        r = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=config.ROOT,
                           capture_output=True, text=True)
        d = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], cwd=config.ROOT)
        return r.returncode == 0 and d.returncode == 0
    except FileNotFoundError:
        return False


def guard(area: str, model_id: str):
    lk = config.CONFIG_DIR / "rebuild_locked.yaml"
    if not lk.exists() or not committed(lk):
        raise RuntimeError("config/rebuild_locked.yaml must exist and be committed before any test scoring")
    runs = json.loads(RUNS.read_text(encoding="utf-8")) if RUNS.exists() else []
    if any(r["area"] == area and r["model_id"] == model_id for r in runs):
        raise RuntimeError(f"{area} already scored with model {model_id}; one shot only")
    return runs


def model_id(model, cols, cfg) -> str:
    h = hashlib.sha256(model.model.booster_.model_to_string().encode())
    h.update(json.dumps({"cols": list(cols), "cfg": cfg}, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def score_map(city="vienna"):
    verdict = json.loads((C.tables() / f"{city}_ranker_cv_verdict.json").read_text(encoding="utf-8"))
    cfg = verdict["chosen_config"]
    train = RR.load_pool(city, "fold")
    test = RR.load_pool(city, "test")
    final = LGBMRanker(cfg, 42).fit(train["X"], train["y"])
    mid = model_id(final, train["X"].columns, cfg)
    runs = guard("vienna_test", mid)
    te = np.ones(len(test["y"]), dtype=bool)
    out = {}
    lists = {}
    for name, m in (("random", RandomRanker(42)), ("detour_ratio", DetourRanker(42)),
                    ("logistic_regression", LogisticBaseline(42).fit(train["X"], train["y"])),
                    ("lightgbm", final)):
        s = m.score(test["X"])
        out[name] = RR.evaluate(s, test, te)
        order = metrics.nms_order(test["ends"], s, RR.RADIUS)
        lists[name] = order
        if name == "lightgbm":
            pd.DataFrame({"cand_id": test["ids"], "map_score": s}).to_parquet(
                C.interim(city) / "test_map_scores.parquet")
    base = verdict["strongest_baseline"]
    ends = test["ends"]
    bx = (ends["x1"] + ends["x2"]).to_numpy() / 2
    by = (ends["y1"] + ends["y2"]).to_numpy() / 2
    blocks = metrics.block_ids(bx, by, 1000.0)
    a, b = lists["lightgbm"], lists[base]
    boot = metrics.paired_block_bootstrap(blocks[a], test["y"][a], blocks[b], test["y"][b], 50, 1000, 42)
    succ = metrics.success_criterion(out["lightgbm"]["P@50"], out[base]["P@50"], boot["ci_low"],
                                     config.locked()["success"])
    rec = {"area": "vienna_test", "model_id": mid, "model": "map_only_lightgbm", "config": cfg,
           "scored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "strongest_baseline_by_cv": base, "results": out, "bootstrap_vs_baseline": boot, "success": succ,
           "test_pool": {"rows": int(len(test["y"])), "positives": int(test["y"].sum()),
                         "positives_by_group": pd.Series(test["group"][test["y"] == 1]).value_counts().to_dict()},
           "note": "test areas chosen by the fixed rule in rebuild/splits.py"}
    runs.append(rec)
    C.write_json(RUNS, runs)
    for name, r in out.items():
        C.log("test", "P@50", r["P@50"], area="vienna_test", split="test",
              note=f"{name}; PR-AUC {r['PR_AUC']:.4f}; model {mid}")
    print(json.dumps(rec, indent=1, default=str))


def score_map_history(city="vienna", tag="230101"):
    from missingpaths.rebuild.features import REBUILD_COLUMNS
    verdict = json.loads((C.tables() / f"{city}_ranker_cv_verdict.json").read_text(encoding="utf-8"))
    cfg = verdict["chosen_config"]
    train = RR.load_pool(city, "fold")
    test = RR.load_pool(city, "test")
    base = C.interim(city)
    hx = pd.read_parquet(base / f"history_{tag}_features.parquet")
    hm = pd.read_parquet(base / f"history_{tag}_meta.parquet").set_index("cand_id").loc[hx.index]
    X = pd.concat([train["X"], hx[REBUILD_COLUMNS]], ignore_index=True)
    y = np.r_[train["y"], (hm["label"] == "positive").astype(int).to_numpy()]
    model = LGBMRanker(cfg, 42).fit(X, y)
    mid = model_id(model, X.columns, {"cfg": cfg, "history": tag})
    runs = guard("vienna_test_map_plus_history", mid)
    te = np.ones(len(test["y"]), dtype=bool)
    out = {}
    lists = {}
    for name, m in (("random", RandomRanker(42)), ("logistic_regression", LogisticBaseline(42).fit(X, y)),
                    ("map_only_previous_final", LGBMRanker(cfg, 42).fit(train["X"], train["y"])), ("lightgbm_plus_history", model)):
        s = m.score(test["X"])
        out[name] = RR.evaluate(s, test, te)
        lists[name] = metrics.nms_order(test["ends"], s, RR.RADIUS)
    ends = test["ends"]
    blocks = metrics.block_ids(((ends["x1"] + ends["x2"]) / 2).to_numpy(), ((ends["y1"] + ends["y2"]) / 2).to_numpy(), 1000.0)
    boots = {}
    for b in ("logistic_regression", "map_only_previous_final"):
        a_, b_ = lists["lightgbm_plus_history"], lists[b]
        boots[b] = metrics.paired_block_bootstrap(blocks[a_], test["y"][a_], blocks[b_], test["y"][b_], 50, 1000, 42)
    succ = metrics.success_criterion(out["lightgbm_plus_history"]["P@50"], out["logistic_regression"]["P@50"],
                                     boots["logistic_regression"]["ci_low"], config.locked()["success"])
    rec = {"area": "vienna_test_map_plus_history", "model_id": mid, "model": f"map_only_lightgbm + OSM history {tag}",
           "scored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "results": out,
           "bootstrap": boots, "success_vs_logistic": succ, "history_rows": int(len(hx)), "history_positives": int(y[len(train['y']):].sum())}
    runs.append(rec)
    C.write_json(RUNS, runs)
    for name, r in out.items():
        C.log("test", "P@50", r["P@50"], area="vienna_test", split="test", note=f"{name}; PR-AUC {r['PR_AUC']:.4f}; history model {mid}")
    print(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    setup_environment()
    {"map": score_map, "map_history": score_map_history}[sys.argv[1]](*(sys.argv[2:] or ["vienna"]))
