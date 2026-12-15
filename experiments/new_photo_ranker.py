# rank with the new photo drawing, scored once
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import city_pools as N
from models.model3_drawn_routes.city_pools import K, R
from experiments import cities_in_training as A
from models.model2_clean_labels.osm_features import CityOSM


def osm(run):
    crs = gpd.read_file(K.ROOT / "data" / "interim" / "vienna" / "rebuild" / "vienna_gaps.gpkg", rows=1).crs
    o = CityOSM("vienna", crs)
    pfeat = pd.read_parquet(R.run_dir("vienna", run) / "p_labels.parquet", columns=["cand_id", "feature_id"]).set_index("cand_id")["feature_id"]
    for prefix in ("fold", "test"):
        old = pd.read_parquet(K.M2 / "data" / f"osm_features_{prefix}.parquet")
        old = old[old["src"] == "map"].reset_index(drop=True)
        pool = R.load_both("vienna", run, prefix)
        m = pool["src"] == "map"
        assert (pool["ids"][m] == old["cand_id"].to_numpy()).all(), "map rows changed"
        e = pool["ends"][~m]
        g = shapely.linestrings(np.stack([e[["x1", "y1"]].to_numpy(), e[["x2", "y2"]].to_numpy()], 1))
        f = o.features(g, tuple(K.OSM_COLS))
        f.insert(0, "feature_id", pfeat.reindex(pool["ids"][~m]).to_numpy())
        f.insert(0, "src", "P")
        f.insert(0, "cand_id", pool["ids"][~m])
        out = pd.concat([old[["cand_id", "src", "feature_id"] + K.OSM_COLS], f], ignore_index=True)
        out.to_parquet(K.M2 / "data" / f"osm_features_{prefix}_{run}.parquet", index=False)
        N.t(f"{prefix}: {len(out):,} rows ({int((~m).sum()):,} photo)")


def load_run(prefix, run):
    pool = R.load_both("vienna", run, prefix)
    ex = pd.read_parquet(K.M2 / "data" / f"osm_features_{prefix}_{run}.parquet")
    assert (ex["cand_id"].to_numpy() == pool["ids"]).all()
    for c in K.OSM_COLS:
        pool["X"][c] = ex[c].to_numpy()
    g = K.gaps().set_index("gap_id")
    fid = ex["feature_id"].to_numpy(dtype=object)
    clean = pd.Series(fid).map(g["clean"]).fillna(False).to_numpy(dtype=bool)
    pool["fid"] = fid
    pool["y_old"] = pool["y"].astype(int)
    pool["y_clean"] = ((pool["y_old"] == 1) & clean).astype(int)
    pool["contested"] = (pool["y_old"] == 1) & ~clean
    pool["gap_group"] = pd.Series(fid).map(g["group"]).fillna("").to_numpy(dtype=object)
    pool["city"] = np.full(len(pool["ids"]), "vienna", dtype=object)
    return pool


def fit(v, cs, cfg, w_var):
    vt = {"X": v["X"][N.NEW][~v["contested"]], "y": v["y_clean"][~v["contested"]], "city": v["city"][~v["contested"]]}
    X, y, cty = N.stack([vt] + A.city_train(cs, ["train", "val"]))
    return N.WLGBM(cfg).fit(X, y, N.weights(y, cty, w_var))


def test(run, label):
    done = N.RES / f"test_{label}.json"
    if done.exists():
        raise SystemExit(f"{done.name} exists: scored once only")
    cfg = K.cfg()
    w_var = json.loads((N.RES / "cv_cities_verdict.json").read_text(encoding="utf-8"))["chosen_weighting"]
    cs = {c: N.city(c) for c in N.TRAIN_CITIES}
    v_old, v_new = N.vienna("fold"), load_run("fold", run)
    mA, mC = fit(v_old, cs, cfg, w_var), fit(v_new, cs, cfg, w_var)
    N.t(f"step A and {label} models fitted ({len(v_new['ids']):,} Vienna rows with run {run})")
    te_old, te_new = N.vienna("test"), load_run("test", run)
    areas = {"vienna_test": (te_old, te_new), "linz": (N.city("linz"),) * 2}
    for c, d in cs.items():
        s = N.sub(d, (d["role"] == "test") & ~d["in_buffer"])
        areas[f"section_{c}"] = (s, s)
    out = {"run": run, "label": label, "areas": {}, "photo_rows_test": int((te_new["src"] == "P").sum()),
           "photo_rows_test_step_A": int((te_old["src"] == "P").sum())}
    lists = {}
    for a, (pa, pc) in areas.items():
        k_reach = 1000 if a in ("vienna_test", "linz") else 500
        ra, la, _ = N.section(pa, mA.score(pa["X"][N.NEW]), k_reach)
        sc = mC.score(pc["X"][N.NEW])
        rc, lc, order = N.section(pc, sc, k_reach)
        if a == "vienna_test":
            top = order[:1000]
            X = pc["X"].iloc[top]
            joined = (X["free_end"].to_numpy() == 0) & (X["d_end1"].fillna(0).to_numpy() <= 2) & (X["d_end2"].fillna(0).to_numpy() <= 2)
            hit = pc["y_clean"][top] == 1
            rc["hits_joined_both_ends@1000"] = int((hit & joined).sum())
            rc["photo_hits@1000"] = int((hit & (pc["src"][top] == "P")).sum())
            rep_a, _ = K.score_list(pa, np.ones(len(pa["ids"]), bool), mA.score(pa["X"][N.NEW]))
            ra["hits_joined_both_ends@1000"] = rep_a["hits_joined_both_ends@1000"]
            pd.DataFrame({"rank": np.arange(1, len(top) + 1), "cand_id": pc["ids"][top], "src": pc["src"][top],
                          "score": np.round(sc[top], 4), "hit": pc["y_clean"][top], "gap_id": pc["fid"][top],
                          **{c: pc["ends"][c].to_numpy()[top] for c in ("x1", "y1", "x2", "y2")}}
                         ).to_csv(N.RES / f"test_{label}_top1000_vienna_test.csv", index=False)
        out["areas"][a] = {"step A": ra, label: rc}
        lists[(a, "A")], lists[(a, "C")] = la, lc
        K.log(f"test_photo_{label}_{a}", "hits@100" if k_reach == 1000 else "hits@50",
              rc["hits@100"] if k_reach == 1000 else rc["hits@50"],
              "test_posthoc" if a == "vienna_test" else ("held_out_city" if a == "linz" else "city_test_section"),
              f"photo run {run}; hits@1000 {rc['hits@1000']}; reach {rc.get('reach@1000', rc.get('reach@500'))}; "
              f"step A {ra['hits@100'] if k_reach == 1000 else ra['hits@50']}")
        N.t(f"{a}: step A {ra['hits@50']}/{ra['hits@100']}/{ra['hits@1000']}, {label} {rc['hits@50']}/{rc['hits@100']}/{rc['hits@1000']}")
    secs = [a for a in areas if a.startswith("section_")]
    out["bootstrap_minus_A"] = {
        "vienna_test_hits@100": N.boot_diff([lists[("vienna_test", "C")]], [lists[("vienna_test", "A")]], 100),
        "vienna_test_hits@1000": N.boot_diff([lists[("vienna_test", "C")]], [lists[("vienna_test", "A")]], 1000),
        "linz_hits@100": N.boot_diff([lists[("linz", "C")]], [lists[("linz", "A")]], 100),
        "sections_hits@50_summed": N.boot_diff([lists[(a, "C")] for a in secs], [lists[(a, "A")] for a in secs], 50)}
    N.dump(done.name, out)
    print(json.dumps(out["bootstrap_minus_A"], indent=1))


if __name__ == "__main__":
    {"osm": lambda: osm(sys.argv[2]), "test": lambda: test(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
