# the ranker also predicts the path type
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import city_pools as N
from models.model3_drawn_routes.city_pools import K

from experiments import cities_in_training as A

TYPE = {"footpath": 1, "estate_passage": 2, "historic_passage": 2, "other": 2, "stairs": 3}
DONE = N.RES / "test_B.json"


def classes(y, grp):
    return np.where(y == 1, pd.Series(grp).map(TYPE).fillna(1).to_numpy(), 0).astype(int)


class TypeModel:
    def __init__(self, cfg):
        self.p = dict(cfg)

    def fit(self, X, y_cls, w):
        p = dict(self.p)
        spw = float(p.pop("scale_pos_weight", 5))
        ww = w * np.where(y_cls > 0, spw, 1.0)
        self.m = lgb.LGBMClassifier(objective="multiclass", num_class=4, random_state=N.SEED, n_jobs=-1, verbose=-1,
                                    colsample_bytree=p.pop("feature_fraction", 1.0), deterministic=True,
                                    force_row_wise=True, **p)
        self.m.fit(X, y_cls, sample_weight=ww)
        return self

    def proba(self, X):
        return self.m.predict_proba(X)


def train_rows(v, vmask, cs, roles):
    vt = {"X": v["X"][N.NEW][vmask], "y": v["y_clean"][vmask], "city": v["city"][vmask], "g": v["gap_group"][vmask]}
    parts = [vt]
    for c, d in cs.items():
        m = np.isin(d["role"], roles) & ~d["in_buffer"] & ~d["contested"]
        parts.append({"X": d["X"][m], "y": d["y_clean"][m], "city": d["city"][m], "g": d["gap_group"][m]})
    X, y, cty = N.stack(parts)
    g = np.concatenate([p["g"] for p in parts])
    return X, y, cty, g


def type_counts(pool, s, grp_set, k):
    order = N.R.metrics.nms_order(pool["ends"].reset_index(drop=True), s, N.R.RADIUS)[:k]
    hit = (pool["y_clean"][order] == 1) & np.isin(pool["gap_group"][order], list(grp_set))
    return int(pd.Series(pool["fid"][order][hit]).nunique()), int(hit.sum())


COURT = {"estate_passage", "historic_passage", "other"}
STAIRS = {"stairs"}


def per_type(pool, s_yesno, P):
    out = {}
    for name, grp, col in (("courtyard", COURT, 2), ("stairs", STAIRS, 3)):
        out[name] = {"type_list_first50_gaps_hits": type_counts(pool, P[:, col], grp, 50),
                     "yesno_first50_gaps_hits": type_counts(pool, s_yesno, grp, 50),
                     "yesno_first1000_gaps_hits": type_counts(pool, s_yesno, grp, 1000),
                     "gaps_with_candidate": int(pd.Series(pool["fid"][(pool["y_clean"] == 1) &
                                                                       np.isin(pool["gap_group"], list(grp))]).nunique())}
    return out


def cv():
    cfg = K.cfg()
    w_var = json.loads((N.RES / "cv_cities_verdict.json").read_text(encoding="utf-8"))["chosen_weighting"]
    v, cs = A.load_all()
    rows, types = [], []
    for f in sorted(set(v["fold"])):
        te, tr = v["fold"] == f, (v["fold"] != f) & ~v["contested"]
        X, y, cty, g = train_rows(v, tr, cs, ["train"])
        w = N.weights(y, cty, w_var)
        yn = N.WLGBM(cfg).fit(X, y, w)
        tm = TypeModel(cfg).fit(X, classes(y, g), w)
        Xt = v["X"][N.NEW][te]
        s_yn = yn.score(Xt)
        P = tm.proba(Xt)
        for name, s in (("yes/no (Part A)", s_yn), ("type model, any path", 1 - P[:, 0])):
            rep, _ = K.score_list(v, te, s)
            rep.pop("top1000")
            rows.append({"fold": f, "model": name, **rep})
        sub = N.sub(v, te)
        pt = per_type(sub, s_yn, P)
        types.append({"fold": f, **{f"{k}_{m}": val[m][0] for k, val in pt.items() for m in val if m != "gaps_with_candidate"},
                      **{f"{k}_gaps_with_candidate": val["gaps_with_candidate"] for k, val in pt.items()}})
        N.t(f"{f}: " + ", ".join(f"{r['model']} {r['hits@100']}" for r in rows[-2:]) + f"; types {types[-1]}")
    df = pd.DataFrame(rows)
    df.to_csv(N.RES / "cv_types_folds.csv", index=False)
    tdf = pd.DataFrame(types)
    tdf.to_csv(N.RES / "cv_types_types.csv", index=False)
    mean = df.groupby("model").mean(numeric_only=True)
    a, b = mean.loc["yes/no (Part A)", "hits@100"], mean.loc["type model, any path", "hits@100"]
    replaces = bool(b >= a - 2)
    out = {"weighting": w_var, "yesno_hits100": a, "type_hits100": b, "type_model_replaces_yesno": replaces,
           "mean": mean.round(4).to_dict(orient="index"), "types_sum_over_folds": tdf.drop(columns="fold").sum().to_dict()}
    N.dump("cv_types_verdict.json", out)
    for m in mean.index:
        K.log(f"cv_types_{m}", "hits@100_mean", round(float(mean.loc[m, "hits@100"]), 2), "cv_train_folds",
              f"PR-AUC {mean.loc[m, 'PR_AUC']:.4f}; replaces: {replaces}")
    K.log("cv_types_types", "courtyard_gaps_first50_typelist_sum", int(tdf["courtyard_type_list_first50_gaps_hits"].sum()),
          "cv_train_folds", f"yes/no first 50: {int(tdf['courtyard_yesno_first50_gaps_hits'].sum())}; first 1000: "
          f"{int(tdf['courtyard_yesno_first1000_gaps_hits'].sum())}; stairs type list 50: "
          f"{int(tdf['stairs_type_list_first50_gaps_hits'].sum())} vs yes/no 1000: {int(tdf['stairs_yesno_first1000_gaps_hits'].sum())}")
    print(mean[["hits@50", "hits@100", "hits@1000", "PR_AUC"]].to_string())
    print(tdf.to_string())
    N.t(f"yes/no {a:.1f} vs type {b:.1f}: replaces {replaces}")


def test():
    if DONE.exists():
        raise SystemExit("test_B.json exists: step B is scored once only")
    cfg = K.cfg()
    w_var = json.loads((N.RES / "cv_cities_verdict.json").read_text(encoding="utf-8"))["chosen_weighting"]
    replaces = json.loads((N.RES / "cv_types_verdict.json").read_text(encoding="utf-8"))["type_model_replaces_yesno"]
    v, cs = A.load_all()
    X, y, cty, g = train_rows(v, ~v["contested"], cs, ["train", "val"])
    w = N.weights(y, cty, w_var)
    yn = N.WLGBM(cfg).fit(X, y, w)
    tm = TypeModel(cfg).fit(X, classes(y, g), w)
    areas = {"vienna_test": N.vienna("test"), "linz": N.city("linz")}
    for c, d in cs.items():
        areas[f"section_{c}"] = N.sub(d, (d["role"] == "test") & ~d["in_buffer"])
    out = {"type_model_replaces_yesno": replaces, "areas": {}, "per_type": {}}
    lists = {}
    for a, p in areas.items():
        Xa = p["X"][N.NEW]
        s_yn, P = yn.score(Xa), tm.proba(Xa)
        out["areas"][a] = {}
        for name, s in (("step A (yes/no)", s_yn), ("type model, any path", 1 - P[:, 0])):
            rep, lst, _ = N.section(p, s, 1000 if a in ("vienna_test", "linz") else 500)
            out["areas"][a][name] = rep
            lists[(a, name)] = lst
        out["per_type"][a] = per_type(p, s_yn, P)
        r = out["areas"][a]["type model, any path"]
        K.log(f"test_types_{a}_type_model", "hits@100" if a in ("vienna_test", "linz") else "hits@50",
              r["hits@100"] if a in ("vienna_test", "linz") else r["hits@50"],
              "test_posthoc" if a == "vienna_test" else ("held_out_city" if a == "linz" else "city_test_section"),
              f"hits@1000 {r['hits@1000']}; per-type {out['per_type'][a]}")
        N.t(f"{a}: " + ", ".join(f"{k} {q['hits@50']}/{q['hits@100']}/{q['hits@1000']}" for k, q in out["areas"][a].items())
            + f"; per type {out['per_type'][a]}")
    secs = [a for a in areas if a.startswith("section_")]
    out["bootstrap_type_minus_A"] = {
        "vienna_test_hits@100": N.boot_diff([lists[("vienna_test", "type model, any path")]], [lists[("vienna_test", "step A (yes/no)")]], 100),
        "linz_hits@100": N.boot_diff([lists[("linz", "type model, any path")]], [lists[("linz", "step A (yes/no)")]], 100),
        "sections_hits@50_summed": N.boot_diff([lists[(a, "type model, any path")] for a in secs],
                                               [lists[(a, "step A (yes/no)")] for a in secs], 50)}
    N.dump("test_B.json", out)


if __name__ == "__main__":
    {"cv": cv, "test": test}[sys.argv[1]]()
