# train on Vienna plus other cities, one model everywhere
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import city_pools as N
from models.model3_drawn_routes.city_pools import K, CI

DONE = N.RES / "test_A.json"


def load_all():
    v = N.vienna("fold")
    cs = {c: N.city(c) for c in N.TRAIN_CITIES}
    N.t(f"Vienna fold pool {len(v['ids']):,}; cities " + ", ".join(f"{c} {len(d['ids']):,}" for c, d in cs.items()))
    return v, cs


def city_train(cs, roles, shuffled=None):
    parts = []
    for c, d in cs.items():
        m = np.isin(d["role"], roles) & ~d["in_buffer"] & ~d["contested"]
        p = N.rows(d, m)
        if shuffled is not None:
            p["y"] = shuffled[c][m]
        parts.append(p)
    return parts


def shuffle_labels(v, cs):
    rng = np.random.default_rng(N.SEED)
    ys = v["y_clean"].copy()
    for f in sorted(set(v["fold"])):
        idx = np.flatnonzero((v["fold"] == f) & ~v["contested"])
        ys[idx] = v["y_clean"][rng.permutation(idx)]
    yc = {}
    for c in sorted(cs):
        d = cs[c]
        y = d["y_clean"].copy()
        idx = np.flatnonzero(~d["contested"])
        y[idx] = d["y_clean"][rng.permutation(idx)]
        yc[c] = y
    return ys, yc


def fit_all(vtr_mask, v, cs, ys, yc, cfg):
    vt = {"X": v["X"][N.NEW][vtr_mask], "y": v["y_clean"][vtr_mask], "city": v["city"][vtr_mask]}
    X, y, cty = N.stack([vt] + city_train(cs, ["train"]))
    vs = dict(vt, y=ys[vtr_mask])
    Xs, yss, _ = N.stack([vs] + city_train(cs, ["train"], yc))
    med = X.median()
    m = {"Model 2 (Vienna only)": (N.WLGBM(cfg).fit(vt["X"], vt["y"]), False),
         "cities (a) equal rows": (N.WLGBM(cfg).fit(X, y, N.weights(y, cty, "a")), False),
         "cities (b) equal city weight": (N.WLGBM(cfg).fit(X, y, N.weights(y, cty, "b")), False),
         "logistic, pooled": (CI.LogisticBaseline(N.SEED).fit(X.fillna(med), y), True),
         "shuffled labels, pooled": (N.WLGBM(cfg).fit(Xs, yss), False)}
    return m, med


def score(models, med, X):
    s = {k: (mdl.score(X.fillna(med)) if fill else mdl.score(X)) for k, (mdl, fill) in models.items()}
    s["random"] = CI.RandomRanker(N.SEED).score(X)
    return s


def cv():
    cfg = K.cfg()
    v, cs = load_all()
    ys, yc = shuffle_labels(v, cs)
    rows = []
    for f in sorted(set(v["fold"])):
        te, tr = v["fold"] == f, (v["fold"] != f) & ~v["contested"]
        models, med = fit_all(tr, v, cs, ys, yc, cfg)
        for name, s in score(models, med, v["X"][N.NEW][te]).items():
            rep, _ = K.score_list(v, te, s)
            rep.pop("top1000")
            rows.append({"area": "vienna_cv", "fold": f, "model": name, **rep})
        N.t(f"{f}: " + ", ".join(f"{r['model']} {r['hits@100']}" for r in rows[-6:]))
    models, med = fit_all(~v["contested"], v, cs, ys, yc, cfg)
    val = N.pool_like([N.sub(d, (d["role"] == "val") & ~d["in_buffer"]) for d in cs.values()])
    for name, s in score(models, med, val["X"]).items():
        rep, _, _ = N.section(val, s, 500)
        rows.append({"area": "city_val", "fold": "pooled", "model": name, **rep})
        for c in N.TRAIN_CITIES:
            m = val["city"] == c
            r, _, _ = N.section(N.sub(val, m), s[m], 500)
            rows.append({"area": "city_val", "fold": c, "model": name, **r})
    N.t("city validation: " + ", ".join(f"{r['model']} {r['PR_AUC']:.4f}" for r in rows if r["fold"] == "pooled"))
    df = pd.DataFrame(rows)
    df.to_csv(N.RES / "cv_cities_folds.csv", index=False)
    vcv = df[df["area"] == "vienna_cv"].groupby("model").mean(numeric_only=True)
    cval = df[(df["area"] == "city_val") & (df["fold"] == "pooled")].set_index("model")
    crit = {k: float((vcv.loc[k, "PR_AUC"] + cval.loc[k, "PR_AUC"]) / 2)
            for k in ["cities (a) equal rows", "cities (b) equal city weight"]}
    chosen = "b" if crit["cities (b) equal city weight"] > crit["cities (a) equal rows"] else "a"
    out = {"criterion_mean_of_vienna_cv_prauc_and_city_val_prauc": crit, "chosen_weighting": chosen,
           "vienna_cv_mean": vcv.round(4).to_dict(orient="index"), "city_val_pooled": cval.round(4).to_dict(orient="index"),
           "shuffled_check": {"vienna_hits100": float(vcv.loc["shuffled labels, pooled", "hits@100"]),
                              "random_hits100": float(vcv.loc["random", "hits@100"])}}
    N.dump("cv_cities_verdict.json", out)
    for k in vcv.index:
        K.log(f"cv_cities_{k}", "hits@100_mean", round(float(vcv.loc[k, 'hits@100']), 2), "cv_train_folds+city_val",
              f"Vienna CV PR-AUC {vcv.loc[k, 'PR_AUC']:.4f}; city val PR-AUC {cval.loc[k, 'PR_AUC']:.4f}; "
              f"city val hits@50 {int(cval.loc[k, 'hits@50'])}")
    print(vcv[["hits@50", "hits@100", "hits@1000", "PR_AUC", "gaps_reached@1000"]].round(3).to_string())
    print(cval[["hits@50", "reach@500", "PR_AUC", "gaps_with_candidate"]].to_string())
    N.t(f"criterion {crit}; chosen ({chosen})")


def test():
    if DONE.exists():
        raise SystemExit("test_A.json exists: step A is scored once only")
    import json
    chosen = json.loads((N.RES / "cv_cities_verdict.json").read_text(encoding="utf-8"))["chosen_weighting"]
    cfg = K.cfg()
    v, cs = load_all()
    vt = {"X": v["X"][N.NEW][~v["contested"]], "y": v["y_clean"][~v["contested"]], "city": v["city"][~v["contested"]]}
    X, y, cty = N.stack([vt] + city_train(cs, ["train", "val"]))
    med = X.median()
    new = N.WLGBM(cfg).fit(X, y, N.weights(y, cty, chosen))
    logit = CI.LogisticBaseline(N.SEED).fit(X.fillna(med), y)
    m_model2 = N.WLGBM(cfg).fit(vt["X"], vt["y"])
    m_model1 = N.WLGBM(cfg).fit(v["X"][N.OLD], v["y_old"])
    vm = v["src"] == "map"
    vmc = vm & ~v["contested"]
    m_model2_map = N.WLGBM(cfg).fit(v["X"][N.MAP_NEW][vmc], v["y_clean"][vmc])
    m_model1_map = N.WLGBM(cfg).fit(v["X"][list(CI.REBUILD_COLUMNS)][vm], v["y_old"][vm])
    N.t(f"final cities model ({chosen}) on {len(y):,} rows; comparators refitted")
    te = N.vienna("test")
    areas = {"vienna_test": te, "linz": N.city("linz")}
    for c, d in cs.items():
        areas[f"section_{c}"] = N.sub(d, (d["role"] == "test") & ~d["in_buffer"])
    out = {"chosen_weighting": chosen, "areas": {}, "bootstrap": {}}
    lists = {}
    for a, p in areas.items():
        is_v = a == "vienna_test"
        s = {"cities model": new.score(p["X"][N.NEW]),
             "Model 2": m_model2.score(p["X"][N.NEW]) if is_v else m_model2_map.score(p["X"][N.MAP_NEW]),
             "Model 1": m_model1.score(p["X"][N.OLD]) if is_v else m_model1_map.score(p["X"][list(CI.REBUILD_COLUMNS)]),
             "logistic, pooled": logit.score(p["X"][N.NEW].fillna(med)),
             "random": CI.RandomRanker(N.SEED).score(p["X"])}
        out["areas"][a] = {}
        for name, sc in s.items():
            rep, lst, order = N.section(p, sc, 1000 if a in ("vienna_test", "linz") else 500)
            lists[(a, name)] = lst
            out["areas"][a][name] = rep
            K.log(f"test_cities_{a}_{name}", "hits@100" if a in ("vienna_test", "linz") else "hits@50",
                  rep["hits@100"] if a in ("vienna_test", "linz") else rep["hits@50"],
                  "test_posthoc" if is_v else ("held_out_city" if a == "linz" else "city_test_section"),
                  f"hits@1000 {rep['hits@1000']}; reach {rep.get('reach@1000', rep.get('reach@500'))}; PR-AUC {rep['PR_AUC']:.4f}")
            if name == "cities model":
                top = order[:1000]
                pd.DataFrame({"rank": np.arange(1, len(top) + 1), "cand_id": p["ids"][top], "src": p["src"][top],
                              "score": np.round(sc[top], 4), "hit": p["y_clean"][top], "gap_id": p["fid"][top],
                              **{c: p["ends"][c].to_numpy()[top] for c in ("x1", "y1", "x2", "y2")}}
                             ).to_csv(N.RES / f"test_cities_top1000_{a}.csv", index=False)
        N.t(f"{a}: " + ", ".join(f"{k} {r['hits@50']}/{r['hits@100']}/{r['hits@1000']}" for k, r in out["areas"][a].items()))
    secs = [a for a in areas if a.startswith("section_")]
    for base in ["Model 2", "Model 1", "logistic, pooled"]:
        out["bootstrap"][f"cities minus {base}"] = {
            "vienna_test_hits@100": N.boot_diff([lists[("vienna_test", "cities model")]], [lists[("vienna_test", base)]], 100),
            "linz_hits@100": N.boot_diff([lists[("linz", "cities model")]], [lists[("linz", base)]], 100),
            "sections_hits@50_summed": N.boot_diff([lists[(a, "cities model")] for a in secs], [lists[(a, base)] for a in secs], 50)}
    sums = {name: {"hits@50": sum(out["areas"][a][name]["hits@50"] for a in secs),
                   "reach@500": sum(out["areas"][a][name]["reach@500"] for a in secs),
                   "gaps_with_candidate": sum(out["areas"][a][name]["gaps_with_candidate"] for a in secs)}
            for name in out["areas"][secs[0]]}
    out["sections_summed"] = sums
    b = out["bootstrap"]["cities minus Model 2"]
    rule = {"higher_on_linz": out["areas"]["linz"]["cities model"]["hits@100"] > out["areas"]["linz"]["Model 2"]["hits@100"],
            "higher_on_sections": sums["cities model"]["hits@50"] > sums["Model 2"]["hits@50"],
            "vienna_drop_within_interval": b["vienna_test_hits@100"]["diff"] >= 0 or b["vienna_test_hits@100"]["ci_high"] >= 0}
    rule["adding_cities_helped"] = all(rule.values())
    out["decision_rule"] = rule
    N.dump("test_A.json", out)
    K.log("test_cities_decision", "adding_cities_helped", rule["adding_cities_helped"], "test_posthoc+held_out_city",
          str(rule))
    print(pd.DataFrame(sums).T.to_string())
    print(rule)


if __name__ == "__main__":
    {"cv": cv, "test": test}[sys.argv[1]]()
