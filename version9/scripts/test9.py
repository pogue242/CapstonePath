# score the final model once on every test area
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "version8" / "scripts")]
import numpy as np
import pandas as pd

import pool9 as Q
import val9 as V
from pool9 import K, N
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


CITIES = N.TRAIN_CITIES


def main(run, draw, label):
    draw = bool(int(draw))
    done = V.V9 / "results" / f"test_{label}.json"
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
    import part_c_rank as PCR
    v12 = K.load("fold")
    m122 = N.WLGBM(cfg).fit(v12["X"][N.NEW][~v12["contested"]], v12["y_clean"][~v12["contested"]])
    cs8 = {c: N.city(c) for c in CITIES}
    m1214 = PCR.fit(PCR.load_run("fold", "v8_all5"), cs8, cfg, "a")
    te = Q.vienna(run, "test")
    areas = {"vienna_test": te, "linz": Q.city("linz", run)}
    for c, d in cs.items():
        areas[f"section_{c}"] = Q.sub(d, (d["role"] == "test") & ~d["in_buffer"])
    old = {"vienna_test": PCR.load_run("test", "v8_all5"), "linz": N.city("linz")}
    for c, d in cs8.items():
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
        r14, l14, o14 = N.section(o, m1214.score(o["X"][N.NEW]), k_reach)
        r14.update(V.whole_routes(city, o, o14, run, False))
        res = {"version9": rep, "12/14 model": r14, "logistic": r_log, "random": r_rnd}
        out["bootstrap"][f"{a}: hits@100 minus 12/14"] = N.boot_diff([lst], [l14], 100)
        if a == "vienna_test":
            t12 = K.load("test")
            t12["city"] = np.full(len(t12["ids"]), "vienna", dtype=object)
            r12, l12, o12 = N.section(t12, m122.score(t12["X"][N.NEW]), k_reach)
            r12.update(V.whole_routes("vienna", t12, o12, run, False))
            res["12/2 model"] = r12
            out["bootstrap"]["vienna_test: hits@100 minus 12/2"] = N.boot_diff([lst], [l12], 100)
            out["bootstrap"]["vienna_test: hits@1000 minus 12/2"] = N.boot_diff([lst], [l12], 1000)
        out["areas"][a] = res
        top = order[:1000]
        pd.DataFrame({"rank": np.arange(1, len(top) + 1), "cand_id": p["ids"][top], "src": p["src"][top],
                      "score": np.round(s[top], 4), "hit": p["y_clean"][top], "gap_id": p["fid"][top],
                      **{c: p["ends"][c].to_numpy()[top] for c in ("x1", "y1", "x2", "y2")}}
                     ).to_csv(V.V9 / "results" / f"test_{label}_top1000_{a}.csv", index=False)
        for m, r in res.items():
            V.log(f"test_{label}_{a}", f"{m}:hits@100", r["hits@100"], "test",
                  f"hits@1000 {r['hits@1000']}; reach {r['reach@1000']}; PR-AUC {r['PR_AUC']:.4f}; "
                  f"whole straight {r.get('straight_whole')}; drawn {r.get('drawn_whole')}")
        V.t(f"{a}: version9 {rep['hits@100']}/{rep['hits@1000']} (whole {rep.get('drawn_whole', rep['straight_whole'])}), "
            f"12/14 {r14['hits@100']}/{r14['hits@1000']}")
    done.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out["bootstrap"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
