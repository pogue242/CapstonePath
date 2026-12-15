# choose between versions on the validation areas
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import pool as Q
from models.model3_drawn_routes.pool import K, N


M3 = ROOT / "outputs" / "model3"
CITIES = N.TRAIN_CITIES


def t(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def log(run, metric, value, split, note=""):
    with (M3 / "runs.csv").open("a", newline="", encoding="utf-8") as h:
        csv.writer(h).writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), run, metric, value, split, note])


def crs(city):
    from missingpaths import config
    return config.metric_crs(city)


def joined_straight(X):
    return ((X["free_end"].to_numpy() == 0) & (X["d_end1"].fillna(0).to_numpy() <= 2)
            & (X["d_end2"].fillna(0).to_numpy() <= 2))


def whole_routes(city, pool, order, run, draw, refs_cache={}, k=1000):
    from models.model3_drawn_routes import score_routes as RS
    top = order[:k]
    hit = pool["y_clean"][top] == 1
    idx = top[hit]
    out = {"hits@1000": int(hit.sum())}
    if city not in refs_cache:
        refs_cache[city] = RS.Refs(city)
    refs = refs_cache[city]
    g = Q._gaps(city).geometry
    fid = pool["fid"][idx]
    e = pool["ends"].iloc[idx][["x1", "y1", "x2", "y2"]].to_numpy()
    seg = list(shapely.linestrings(e.reshape(-1, 2, 2)))
    js = joined_straight(pool["X"].iloc[idx])
    w, cv, _ = RS.whole(seg, js, np.ones(len(idx), bool), fid, g, refs)
    out.update({"straight_joined": int(js.sum()), "straight_whole": int(w.sum()),
                "straight_median_cover": float(np.nanmedian(cv)) if len(cv) else float("nan")})
    if draw and len(idx):
        from models.model3_drawn_routes import draw_routes as RR
        df = RR.draw_many(city, K.C.interim(city) / "photo" / "runs" / run, e, crs(city), workers=3)
        lines = [None if r is None else shapely.from_wkb(r) for r in df["route"]]
        jd = (df["anchored_1"].fillna(False) & df["anchored_2"].fillna(False)).to_numpy(bool)
        w2, cv2, _ = RS.whole(lines, jd, np.ones(len(idx), bool), fid, g, refs)
        out.update({"drawn_joined": int(jd.sum()), "drawn_whole": int(w2.sum()),
                    "drawn_median_cover": float(np.nanmedian(cv2)) if len(cv2) else float("nan")})
    return out


def shuffled(y, groups):
    rng = np.random.default_rng(N.SEED)
    ys = y.copy()
    for gv in sorted(set(groups)):
        i = np.flatnonzero(groups == gv)
        ys[i] = y[rng.permutation(i)]
    return ys


def main(variant, run, draw="0", baselines="0"):
    draw, baselines = bool(int(draw)), bool(int(baselines))
    done = M3 / "results" / f"val_{variant}.json"
    if done.exists():
        raise SystemExit(f"{done.name} exists")
    v = Q.vienna(run, "fold")
    cs = {c: Q.city(c, run) for c in CITIES}
    t(f"pools loaded: Vienna {len(v['ids']):,} (P {int((v['src'] == 'P').sum()):,}); "
      + ", ".join(f"{c} {len(d['ids']):,} (P {int((d['src'] == 'P').sum()):,})" for c, d in cs.items()))
    tr_parts = [Q.sub(v, (v["role"] == "train") & ~v["contested"])]
    tr_parts += [Q.sub(d, (d["role"] == "train") & ~d["in_buffer"] & ~d["contested"]) for d in cs.values()]
    tr = Q.merge(tr_parts)
    areas = {"vienna_val": Q.sub(v, v["role"] == "val")}
    for c, d in cs.items():
        areas[f"{c}_val"] = Q.sub(d, (d["role"] == "val") & ~d["in_buffer"])
    model = N.WLGBM(K.cfg()).fit(tr["X"], tr["y_clean"])
    t(f"ranker trained on {len(tr['ids']):,} rows, {int(tr['y_clean'].sum())} positives")
    methods = {"model": model}
    if baselines:
        from missingpaths.model.baseline import LogisticBaseline, RandomRanker
        med = tr["X"].median()
        methods["logistic"] = LogisticBaseline(N.SEED).fit(tr["X"].fillna(med), tr["y_clean"])
        methods["random"] = RandomRanker(N.SEED)
        grp = np.char.add(tr["city"].astype(str), tr["role"].astype(str))
        methods["shuffled"] = N.WLGBM(K.cfg()).fit(tr["X"], shuffled(tr["y_clean"], grp))
    res = {"variant": variant, "run": run, "draw": draw, "areas": {}}
    for a, p in areas.items():
        city = a.rsplit("_", 1)[0]
        res["areas"][a] = {}
        for mname, m in methods.items():
            X = p["X"].fillna(tr["X"].median()) if mname == "logistic" else p["X"]
            s = m.score(X)
            rep, _, order = N.section(p, s, 1000)
            rep["photo_hits@100"] = int(((p["src"][order[:100]] == "P") & (p["y_clean"][order[:100]] == 1)).sum())
            if mname == "model":
                rep.update(whole_routes(city, p, order, run, draw))
            res["areas"][a][mname] = rep
        r = res["areas"][a]["model"]
        t(f"{a}: hits@100 {r['hits@100']}, @1000 {r['hits@1000']}, reach {r['reach@1000']}, "
          f"whole straight {r['straight_whole']}" + (f", drawn {r['drawn_whole']}" if draw else ""))
    tot = {}
    for mname in methods:
        for key in ("hits@100", "hits@1000", "reach@1000", "straight_whole", "drawn_whole", "photo_hits@100"):
            vals = [res["areas"][a][mname].get(key) for a in areas]
            if all(x is not None for x in vals):
                tot[f"{mname}:{key}"] = int(sum(vals))
        tot[f"{mname}:PR_AUC_mean"] = float(np.mean([res["areas"][a][mname]["PR_AUC"] for a in areas]))
    res["summed"] = tot
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for k, val in tot.items():
        log(f"val_{variant}", k, val, "validation", f"photo run {run}; Vienna groups 3-4 + city val districts")
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
