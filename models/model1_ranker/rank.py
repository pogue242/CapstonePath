# rank map and traced candidates together
from pathlib import Path
import json
import sys
import time
from multiprocessing import Pool


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from missingpaths import setup_environment
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from missingpaths import config
from missingpaths import pipeline as P
from missingpaths.graph import candidates as CG
from missingpaths.graph import walknet
from missingpaths.graph.distance import NetworkDistance
from missingpaths.io import gip, osm
from missingpaths.labels import candidates_label as CL
from missingpaths.model import metrics
from missingpaths.model import splits as MS
from missingpaths.model.baseline import LogisticBaseline, RandomRanker
from missingpaths.model.train import LGBMRanker
from missingpaths.rebuild import common as C
from missingpaths.rebuild import photo_sample as PS
from missingpaths.rebuild.features import REBUILD_COLUMNS

P_ID0 = 50_000_000
P_EXTRA = ["src_P_trace", "src_P_conn", "d_end1", "d_end2", "p_width_m", "p_straightness", "p_piece_len_m"]
ALL_COLS = REBUILD_COLUMNS + PS.PH_COLS + P_EXTRA
GROUPS = ["footpath", "estate_passage", "historic_passage", "stairs", "other"]
RADIUS = config.locked()["nms_endpoint_distance_m"]


START = time.time()


def t(msg):
    print(f"[{time.time() - START:7.0f}s] {msg}", flush=True)


def run_dir(city, run):
    return C.interim(city) / "photo" / "runs" / run


def reader(city, run):
    b = osm.read_polygons(city, "buildings")
    roofs = shapely.make_valid(b.to_crs(3857).geometry.to_numpy())
    return PS.BlockReader(run_dir(city, run) / "prob_city", roofs)


def photo_for(geoms, mids, city, run, rd=None, chunk=120_000):
    rd = rd or reader(city, run)
    order = np.lexsort((np.round(mids[:, 1] / 400), np.round(mids[:, 0] / 400)))
    parts = []
    for s in range(0, len(order), chunk):
        idx = order[s:s + chunk]
        f = PS.sample_lines(geoms[idx], config.metric_crs(city), rd)
        f.index = idx
        parts.append(f)
        t(f"  photo features {s + len(idx):,}/{len(order):,}")
    return pd.concat(parts).sort_index()


def photo_map(city="vienna", run="lb2024_z19"):
    c = pd.read_parquet(C.interim(city) / "candidates.parquet", columns=["cand_id", "x1", "y1", "x2", "y2"])
    X = pd.read_parquet(C.interim(city) / "candidate_features.parquet", columns=["euclid"])
    c = c[c["cand_id"].isin(X.index)].reset_index(drop=True)
    xy = c[["x1", "y1", "x2", "y2"]].to_numpy()
    geoms = shapely.linestrings(xy.reshape(-1, 2, 2))
    f = photo_for(geoms, (xy[:, :2] + xy[:, 2:]) / 2, city, run)
    f.index = c["cand_id"].to_numpy()
    f.index.name = "cand_id"
    f.to_parquet(C.interim(city) / f"candidate_photo_{run}.parquet")
    C.log("photo_rank", "map_candidates_with_photo", int(f["ph_visible_frac"].notna().sum()), area=city, note=run)


def prep_p(city="vienna", run="lb2024_z19"):
    pc = gpd.read_file(run_dir(city, run) / "photo_candidates_city.gpkg")
    g = walknet.load_graph(P.graph_path(city, "original"))
    eidx = CG.EdgeIndex(g)
    xy = shapely.get_coordinates(pc.geometry.to_numpy()).reshape(-1, 2, 2)
    df = pd.DataFrame({"x1": xy[:, 0, 0], "y1": xy[:, 0, 1], "x2": xy[:, 1, 0], "y2": xy[:, 1, 1]})
    df["euclid"] = np.hypot(df["x2"] - df["x1"], df["y2"] - df["y1"])
    p1, p2 = shapely.points(xy[:, 0]), shapely.points(xy[:, 1])
    df["e1"], df["t1"] = eidx.locate(p1)
    df["e2"], df["t2"] = eidx.locate(p2)
    df["d_end1"] = shapely.distance(p1, eidx.geom[df["e1"].to_numpy()])
    df["d_end2"] = shapely.distance(p2, eidx.geom[df["e2"].to_numpy()])
    p = CG.GenParams.from_config(config.params())
    nd = NetworkDistance(g, cutoff=p.search_cutoff).point_dist(df["e1"].to_numpy(), df["t1"].to_numpy(),
                                                              df["e2"].to_numpy(), df["t2"].to_numpy())
    df["netdist"] = nd + df["d_end1"] + df["d_end2"]
    df["detour"] = df["netdist"] / np.maximum(df["euclid"], 1e-6)
    df["gen"] = pc["gen"].to_numpy()
    for k in ("A", "B", "C", "E"):
        df[f"gen_{k}"] = False
    df["src_P_trace"] = (df["gen"] == "P_trace").astype(int)
    df["src_P_conn"] = (df["gen"] == "P_conn").astype(int)
    df["free_end"] = (np.maximum(df["d_end1"], df["d_end2"]) > 2.0).astype(int)
    df["far_end_way_m"] = np.maximum(df["d_end1"], df["d_end2"])
    df["wall_depth_m"] = 0.0
    df["wall_start_m"] = 0.0
    tr = df["src_P_trace"] == 1
    for a, b in (("p_width_m", "width_m"), ("p_straightness", "straightness"), ("p_piece_len_m", "piece_len_m")):
        df[a] = np.where(tr, pc[b].to_numpy(), np.nan)
    kept, _ = CG.endpoint_nms(df, p.dedupe_m, -df["euclid"].to_numpy())
    df = df.iloc[np.sort(kept)].reset_index(drop=True)
    df.insert(0, "cand_id", P_ID0 + np.arange(len(df)))
    geom = shapely.linestrings(df[["x1", "y1", "x2", "y2"]].to_numpy().reshape(-1, 2, 2))
    gdf = gpd.GeoDataFrame(df.drop(columns="gen"), geometry=geom, crs=g.edges.crs)
    t(f"P candidates after dedupe: {len(gdf):,} ({int(gdf['src_P_trace'].sum()):,} traced)")
    from pipeline import candidates as RC
    lab = config.locked()["label"]
    gaps = RC.real_gaps(city)
    gl = gip.read_links(city)
    gl = gl[gl["walkable"]].explode(index_parts=False).reset_index(drop=True)
    lb, _ = CL.label_candidates(gdf, gaps, gl, P.walkable_osm(city), lab["position_tol_m"], lab["angle_deg"],
                                config.locked()["match"]["matched_min_coverage"], config.locked()["match"]["partial_min_coverage"])
    import yaml
    lk = yaml.safe_load((config.CONFIG_DIR / "rebuild_locked.yaml").read_text(encoding="utf-8"))
    folds_doc = {"test_districts": lk["vienna"]["test_districts"], "folds": lk["vienna"]["folds"]}
    d = gpd.read_file(config.interim_dir(city) / "districts.gpkg")
    gap_area = gaps.set_index("gap_id")["district"].map(MS.district_to_area(folds_doc))
    fa = pd.Series(lb["feature_id"].map(gap_area).to_numpy(), index=gdf.index)
    sp = MS.assign_areas(gdf, d, folds_doc, lk["split_buffer_m"], feature_area=fa)
    use = (~sp["in_buffer"]).to_numpy() & sp["area"].notna().to_numpy()
    t(f"labels {lb['label'].value_counts().to_dict()}; usable {int(use.sum()):,}")
    from pipeline import features as RF
    sub = pd.DataFrame(gdf.drop(columns="geometry"))[use].reset_index(drop=True)
    chunks = [sub.iloc[s:s + 60_000] for s in range(0, len(sub), 60_000)]
    with Pool(3, initializer=RF.init, initargs=(city,)) as pool:
        Xm = pd.concat(list(pool.imap(RF.work, chunks)))
    xy = sub[["x1", "y1", "x2", "y2"]].to_numpy()
    ph = photo_for(shapely.linestrings(xy.reshape(-1, 2, 2)), (xy[:, :2] + xy[:, 2:]) / 2, city, run)
    ph.index = sub["cand_id"].to_numpy()
    X = pd.concat([Xm, ph, sub.set_index("cand_id")[P_EXTRA]], axis=1)
    X.index.name = "cand_id"
    rd = run_dir(city, run)
    gdf.to_parquet(rd / "p_candidates.parquet")
    lb.to_parquet(rd / "p_labels.parquet")
    sp.to_parquet(rd / "p_split.parquet")
    X.to_parquet(rd / "p_features.parquet")
    C.log("photo_rank", "p_candidates_usable", len(X), area=city, note=f"{run}; labels {lb['label'].value_counts().to_dict()}")
    t(f"saved P features {X.shape}")


def load_both(city, run, prefix):
    rd = run_dir(city, run)
    Xm = pd.read_parquet(C.interim(city) / "candidate_features.parquet")
    phm = pd.read_parquet(C.interim(city) / f"candidate_photo_{run}.parquet")
    lm = pd.read_parquet(C.interim(city) / "candidate_labels.parquet").set_index("cand_id")
    sm = pd.read_parquet(C.interim(city) / "candidate_split.parquet").set_index("cand_id")
    em = pd.read_parquet(C.interim(city) / "candidates.parquet", columns=["cand_id", "x1", "y1", "x2", "y2"]).set_index("cand_id")
    Xm = pd.concat([Xm, phm.reindex(Xm.index)], axis=1)
    for c in P_EXTRA:
        Xm[c] = 0.0 if c.startswith("src_") or c.startswith("d_end") else np.nan
    Xm["d_end2"] = Xm["far_end_way_m"]
    Xp = pd.read_parquet(rd / "p_features.parquet")
    lp = pd.read_parquet(rd / "p_labels.parquet").set_index("cand_id")
    spp = pd.read_parquet(rd / "p_split.parquet").set_index("cand_id")
    ep = pd.read_parquet(rd / "p_candidates.parquet", columns=["cand_id", "x1", "y1", "x2", "y2"]).set_index("cand_id")
    out = {}
    for name, X, lab, sp, ends in (("map", Xm, lm, sm, em), ("P", Xp, lp, spp, ep)):
        area = sp.loc[X.index, "area"].astype(str)
        lb = lab.loc[X.index, "label"]
        keep = (area.str.startswith(prefix) & lb.isin(["positive", "negative"])).to_numpy()
        ids = X.index[keep]
        out[name] = {"ids": ids.to_numpy(), "X": X.loc[ids, ALL_COLS], "y": (lb.loc[ids] == "positive").astype(int).to_numpy(),
                     "fold": area.loc[ids].to_numpy(), "group": lab.loc[ids, "pos_cls"].fillna("").to_numpy(dtype=object),
                     "ends": ends.loc[ids].reset_index(drop=True), "src": np.full(len(ids), name)}
    both = {k: (pd.concat([out["map"][k], out["P"][k]], ignore_index=True) if isinstance(out["map"][k], pd.DataFrame)
                else np.concatenate([out["map"][k], out["P"][k]])) for k in out["map"]}
    return both


def evaluate(pool, te, s):
    ends = pool["ends"][te].reset_index(drop=True)
    y = pool["y"][te]
    rep = metrics.ranking_report(ends, s, y, RADIUS)
    grp = pool["group"][te]
    for g in GROUPS:
        m = (y == 0) | (grp == g)
        if (grp[m] == g).sum():
            r = metrics.ranking_report(ends[m].reset_index(drop=True), s[m], y[m], RADIUS, ks=(50,))
            rep[f"P@50_{g}"] = r["P@50"]
    order = metrics.nms_order(ends, s, RADIUS)[:50]
    rep["top50_share_P"] = float((pool["src"][te][order] == "P").mean())
    rep["top50_hits_from_P"] = int(((pool["src"][te][order] == "P") & (y[order] == 1)).sum())
    return rep


class Separate:

    def __init__(self, cfg, src_tr):
        self.cfg, self.src_tr = cfg, src_tr

    def fit(self, X, y):
        from sklearn.isotonic import IsotonicRegression
        self.models, self.cal = {}, {}
        rng = np.random.default_rng(42)
        for s in ("map", "P"):
            m = self.src_tr == s
            Xs, ys = X[m], y[m]
            half = rng.random(len(ys)) < 0.5
            oof = np.zeros(len(ys))
            for a in (half, ~half):
                oof[~a] = LGBMRanker(self.cfg, 42).fit(Xs[a], ys[a]).score(Xs[~a])
            self.cal[s] = IsotonicRegression(out_of_bounds="clip").fit(oof, ys)
            self.models[s] = LGBMRanker(self.cfg, 42).fit(Xs, ys)
        return self

    def score(self, X, src):
        out = np.zeros(len(X))
        for s in ("map", "P"):
            m = src == s
            if m.any():
                raw = self.models[s].score(X[m])
                out[m] = self.cal[s].predict(raw) + raw * 1e-6
        return out


def cv(city="vienna", run="lb2024_z19"):
    verdict = json.loads((C.tables() / f"{city}_ranker_cv_verdict.json").read_text(encoding="utf-8"))
    cfg = verdict["chosen_config"]
    pool = load_both(city, run, "fold")
    t(f"pool {len(pool['y']):,} (P {int((pool['src'] == 'P').sum()):,}); positives {int(pool['y'].sum())} "
      f"(P {int(pool['y'][pool['src'] == 'P'].sum())})")
    map_cols = REBUILD_COLUMNS
    rows = []
    rng = np.random.default_rng(42)
    y_perm = pool["y"].copy()
    for f in set(pool["fold"]):
        idx = np.flatnonzero(pool["fold"] == f)
        y_perm[idx] = pool["y"][rng.permutation(idx)]
    for f in sorted(set(pool["fold"])):
        te, tr = pool["fold"] == f, pool["fold"] != f
        Xtr, Xte = pool["X"][tr], pool["X"][te]
        ism = pool["src"][tr] == "map"
        res = {
            "random": RandomRanker(42).score(Xte),
            "logistic_regression": LogisticBaseline(42).fit(Xtr.fillna(Xtr.median()), pool["y"][tr]).score(Xte.fillna(Xtr.median())),
            "map_only_ranker": LGBMRanker(cfg, 42).fit(Xtr[map_cols][ism], pool["y"][tr][ism]).score(Xte[map_cols]),
            "unified_map_plus_photo": LGBMRanker(cfg, 42).fit(Xtr, pool["y"][tr]).score(Xte),
            "separate_calibrated_merged": Separate(cfg, pool["src"][tr]).fit(Xtr, pool["y"][tr]).score(Xte, pool["src"][te]),
            "unified_shuffled_labels": LGBMRanker(cfg, 42).fit(Xtr, y_perm[tr]).score(Xte),
        }
        for name, s in res.items():
            r = evaluate(pool, te, s)
            r.update(fold=f, method=name, positives=int(pool["y"][te].sum()))
            rows.append(r)
        t(f"{f}: " + ", ".join(f"{k} {evaluate(pool, te, v)['P@50']:.2f}" for k, v in list(res.items())[:5]))
    df = pd.DataFrame(rows)
    df.to_csv(C.tables() / f"{city}_photo_rank_cv_{run}.csv", index=False)
    s = df.groupby("method").mean(numeric_only=True).round(4)
    s.to_csv(C.tables() / f"{city}_photo_rank_cv_{run}_summary.csv")
    chosen = max(["unified_map_plus_photo", "separate_calibrated_merged"], key=lambda m: (s.loc[m, "P@50"], s.loc[m, "PR_AUC"]))
    strongest = max(["random", "logistic_regression", "map_only_ranker"], key=lambda m: (s.loc[m, "P@50"], s.loc[m, "PR_AUC"]))
    v = {"chosen": chosen, "strongest_baseline": strongest, "config": cfg,
         "shuffled_passed": bool(s.loc["unified_shuffled_labels", "P@50"] <= s.loc["random", "P@50"] + 0.05),
         "summary": s.to_dict(orient="index")}
    C.write_json(C.tables() / f"{city}_photo_rank_cv_{run}_verdict.json", v)
    for m in s.index:
        C.log("photo_rank_cv", "P@50", float(s.loc[m, "P@50"]), area=city, split="cv_train_folds",
              note=f"{m}; PR-AUC {s.loc[m, 'PR_AUC']}; {run}")
    t(s[["P@10", "P@50", "P@100", "PR_AUC", "top50_share_P", "top50_hits_from_P"]].to_string())
    t(f"chosen {chosen}; strongest baseline {strongest}")


def test(city="vienna", run="lb2024_z19"):
    from models.model1_ranker import map_test as RT
    from datetime import datetime, timezone
    v = json.loads((C.tables() / f"{city}_photo_rank_cv_{run}_verdict.json").read_text(encoding="utf-8"))
    cfg = v["config"]
    tr, te = load_both(city, run, "fold"), load_both(city, run, "test")
    ism = tr["src"] == "map"
    if v["chosen"] == "unified_map_plus_photo":
        model = LGBMRanker(cfg, 42).fit(tr["X"], tr["y"])
        s_model = model.score(te["X"])
        mid = RT.model_id(model, tr["X"].columns, {"cfg": cfg, "run": run, "kind": "unified"})
    else:
        model = Separate(cfg, tr["src"]).fit(tr["X"], tr["y"])
        s_model = model.score(te["X"], te["src"])
        mid = RT.model_id(model.models["P"], tr["X"].columns, {"cfg": cfg, "run": run, "kind": "separate"})
    runs = RT.guard("vienna_test_map_plus_photo_candidates", mid)
    base = {"random": RandomRanker(42).score(te["X"]),
            "logistic_regression": LogisticBaseline(42).fit(tr["X"].fillna(tr["X"].median()), tr["y"]).score(te["X"].fillna(tr["X"].median())),
            "map_only_ranker": LGBMRanker(cfg, 42).fit(tr["X"][REBUILD_COLUMNS][ism], tr["y"][ism]).score(te["X"][REBUILD_COLUMNS])}
    sel = np.ones(len(te["y"]), dtype=bool)
    res = {"model": evaluate(te, sel, s_model), **{k: evaluate(te, sel, s) for k, s in base.items()}}
    sb = base[v["strongest_baseline"]]
    ends = te["ends"]
    blocks = metrics.block_ids(((ends["x1"] + ends["x2"]) / 2).to_numpy(), ((ends["y1"] + ends["y2"]) / 2).to_numpy(), 1000.0)
    a, b = metrics.nms_order(ends, s_model, RADIUS), metrics.nms_order(ends, sb, RADIUS)
    boot = metrics.paired_block_bootstrap(blocks[a], te["y"][a], blocks[b], te["y"][b], 50, 1000, 42)
    succ = metrics.success_criterion(res["model"]["P@50"], res[v["strongest_baseline"]]["P@50"], boot["ci_low"],
                                     config.locked()["success"])
    rec = {"area": "vienna_test_map_plus_photo_candidates", "model_id": mid, "model": f"{v['chosen']} ({run})",
           "scored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "results": res,
           "strongest_baseline_by_cv": v["strongest_baseline"], "bootstrap_vs_baseline": boot, "success": succ,
           "pool": {"rows": int(len(te["y"])), "positives": int(te["y"].sum()), "P_rows": int((te["src"] == "P").sum()),
                    "P_positives": int(te["y"][te["src"] == "P"].sum())}}
    runs.append(rec)
    C.write_json(RT.RUNS, runs)
    pd.DataFrame({"cand_id": te["ids"], "src": te["src"], "score": s_model}).to_parquet(
        C.interim(city) / f"test_scores_map_plus_photo_{run}.parquet")
    for k, r in res.items():
        C.log("photo_rank_test", "P@50", r["P@50"], area="vienna_test", split="test", note=f"{k}; PR-AUC {r['PR_AUC']:.4f}; {mid}")
    print(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    setup_environment()
    globals()[sys.argv[1]](*sys.argv[2:])
