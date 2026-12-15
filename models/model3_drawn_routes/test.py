# score the final model once on every test area
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import pool as Q
from models.model3_drawn_routes import choose as V
from models.model3_drawn_routes.pool import K, N


CITIES = N.TRAIN_CITIES


def main(run, draw, label):
    draw = bool(int(draw))
    done = V.M3 / "results" / f"test_{label}.json"
    if done.exists():
        raise SystemExit(f"{done.name} exists: scored once only")
    cfg = K.cfg()
    v = Q.vienna(run, "fold")
    cs = {c: Q.city(c, run) for c in CITIES}
    tr = Q.merge([Q.sub(v, ~v["contested"])]
                 + [Q.sub(d, np.isin(d["role"], ["train", "val"]) & ~d["in_buffer"] & ~d["contested"]) for d in cs.values()])
    model = N.WLGBM(cfg).fit(tr["X"], tr["y_clean"])
    from missingpaths.model.baseline import LogisticBaseline, RandomRanker
    med = tr["X"].median()
    logi = LogisticBaseline(N.SEED).fit(tr["X"].fillna(med), tr["y_clean"])
    V.t(f"new ranker trained on {len(tr['ids']):,} rows, {int(tr['y_clean'].sum())} positives")
    from experiments import new_photo_ranker as PCR
    pool_m2 = K.load("fold")
    m_model2 = N.WLGBM(cfg).fit(pool_m2["X"][N.NEW][~pool_m2["contested"]], pool_m2["y_clean"][~pool_m2["contested"]])
    city_sets = {c: N.city(c) for c in CITIES}
    m_cities_photo = PCR.fit(PCR.load_run("fold", "all5"), city_sets, cfg, "a")
    te = Q.vienna(run, "test")
    areas = {"vienna_test": te, "linz": Q.city("linz", run)}
    for c, d in cs.items():
        areas[f"section_{c}"] = Q.sub(d, (d["role"] == "test") & ~d["in_buffer"])
    old = {"vienna_test": PCR.load_run("test", "all5"), "linz": N.city("linz")}
    for c, d in city_sets.items():
        old[f"section_{c}"] = N.sub(d, (d["role"] == "test") & ~d["in_buffer"])
    out = {"run": run, "draw": draw, "label": label, "areas": {}, "bootstrap": {}}
    for a, p in areas.items():
        city = "vienna" if a == "vienna_test" else a.replace("section_", "")
        k_reach = 1000
        s = model.score(p["X"])
        rep, lst, order = N.section(p, s, k_reach)
        rep["photo_hits@100"] = int(((p["src"][order[:100]] == "P") & (p["y_clean"][order[:100]] == 1)).sum())
        rep.update(V.whole_routes(city, p, order, run, draw))
        r_log, _, _ = N.section(p, logi.score(p["X"].fillna(med)), k_reach)
        r_rnd, _, _ = N.section(p, RandomRanker(N.SEED).score(p["X"]), k_reach)
        o = old[a]
        r_cp, l_cp, o_cp = N.section(o, m_cities_photo.score(o["X"][N.NEW]), k_reach)
        r_cp.update(V.whole_routes(city, o, o_cp, run, False))
        res = {"Model 3": rep, "cities + new photo model": r_cp, "logistic": r_log, "random": r_rnd}
        out["bootstrap"][f"{a}: hits@100 minus cities + new photo"] = N.boot_diff([lst], [l_cp], 100)
        if a == "vienna_test":
            t12 = K.load("test")
            t12["city"] = np.full(len(t12["ids"]), "vienna", dtype=object)
            r_m2, l_m2, o12 = N.section(t12, m_model2.score(t12["X"][N.NEW]), k_reach)
            r_m2.update(V.whole_routes("vienna", t12, o12, run, False))
            res["Model 2"] = r_m2
            out["bootstrap"]["vienna_test: hits@100 minus Model 2"] = N.boot_diff([lst], [l_m2], 100)
            out["bootstrap"]["vienna_test: hits@1000 minus Model 2"] = N.boot_diff([lst], [l_m2], 1000)
        out["areas"][a] = res
        top = order[:1000]
        pd.DataFrame({"rank": np.arange(1, len(top) + 1), "cand_id": p["ids"][top], "src": p["src"][top],
                      "score": np.round(s[top], 4), "hit": p["y_clean"][top], "gap_id": p["fid"][top],
                      **{c: p["ends"][c].to_numpy()[top] for c in ("x1", "y1", "x2", "y2")}}
                     ).to_csv(V.M3 / "results" / f"test_{label}_top1000_{a}.csv", index=False)
        for m, r in res.items():
            V.log(f"test_{label}_{a}", f"{m}:hits@100", r["hits@100"], "test",
                  f"hits@1000 {r['hits@1000']}; reach {r['reach@1000']}; PR-AUC {r['PR_AUC']:.4f}; "
                  f"whole straight {r.get('straight_whole')}; drawn {r.get('drawn_whole')}")
        V.t(f"{a}: Model 3 {rep['hits@100']}/{rep['hits@1000']} (whole {rep.get('drawn_whole', rep['straight_whole'])}), "
            f"cities + new photo {r_cp['hits@100']}/{r_cp['hits@1000']}")
    done.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out["bootstrap"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
