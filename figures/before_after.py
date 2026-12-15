# before and after pictures: Model 2 straight picks vs drawn routes
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.lines import Line2D
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import pool as Q
from models.model3_drawn_routes import score_routes as RS
from figures import test_routes as S
from models.model3_drawn_routes import choose as V
from models.model3_drawn_routes.pool import K, N


def before_list():
    cfg = K.cfg()
    pool_m2 = K.load("fold")
    m = N.WLGBM(cfg).fit(pool_m2["X"][N.NEW][~pool_m2["contested"]], pool_m2["y_clean"][~pool_m2["contested"]])
    t = K.load("test")
    t["city"] = np.full(len(t["ids"]), "vienna", dtype=object)
    rep, _, order = N.section(t, m.score(t["X"][N.NEW]), 1000)
    V.t(f"Model 2 refit: hits@100 {rep['hits@100']}, hits@1000 {rep['hits@1000']} (recorded 55, 217)")
    top = order[:1000]
    hit = t["y_clean"][top] == 1
    idx = top[hit]
    e = t["ends"].iloc[idx][["x1", "y1", "x2", "y2"]].reset_index(drop=True)
    e["rank"] = np.flatnonzero(hit) + 1
    e["gap_id"] = t["fid"][idx]
    return e


def best_per_gap(df, lines, g):
    df = df.copy()
    df["cover"] = [RS.cover(ln, g.loc[f]) if ln is not None else 0.0 for ln, f in zip(lines, df["gap_id"])]
    df["line"] = lines
    return df.sort_values("cover", ascending=False).drop_duplicates("gap_id").set_index("gap_id")


def on_gap(line, gap, tol=10.0, step=2.0):
    if line is None:
        return np.nan
    k = max(int(np.ceil(line.length / step)), 2)
    pts = shapely.line_interpolate_point(line, np.linspace(0, 1, k), normalized=True)
    return float(shapely.dwithin(pts, gap, tol).mean())


def draw(ax, gap, line, color, lw, extent, osm, to, title):
    tr = lambda geom: shapely.transform(geom, lambda a: np.c_[to.transform(a[:, 0], a[:, 1])])
    cx, cy, h = extent
    img, ext = S.photo("vienna", cx - h, cy - h, cx + h, cy + h)
    ax.imshow(img, extent=ext)
    box = shapely.box(cx - h, cy - h, cx + h, cy + h)
    for w in osm:
        for p in shapely.get_parts(shapely.intersection(tr(w), box)):
            if p.geom_type == "LineString":
                ax.plot(*p.xy, color="white", lw=1, alpha=0.7)
    for p in shapely.get_parts(tr(gap)):
        ax.plot(*p.xy, color="yellow", lw=4, ls="--", alpha=0.9)
    if line is not None:
        for p in shapely.get_parts(tr(line)):
            ax.plot(*p.xy, color=color, lw=lw)
    ax.set_xlim(cx - h, cx + h)
    ax.set_ylim(cy - h, cy + h)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def main(run, n=8, slide="0"):
    n = int(n)
    g = Q._gaps("vienna").geometry
    refs = RS.Refs("vienna")
    b = before_list()
    b_best = best_per_gap(b, list(shapely.linestrings(b[["x1", "y1", "x2", "y2"]].to_numpy().reshape(-1, 2, 2))), g)
    a = pd.read_csv(V.M3 / "results" / "test_final_top1000_vienna_test.csv")
    a = a[a["hit"] == 1].reset_index(drop=True)
    from models.model3_drawn_routes import draw_routes as RR
    df = RR.draw_many("vienna", K.C.interim("vienna") / "photo" / "runs" / run, a[["x1", "y1", "x2", "y2"]].to_numpy(),
                      V.crs("vienna"), workers=3)
    lines = [None if r is None else shapely.from_wkb(r) for r in df["route"]]
    jd = (df["anchored_1"].fillna(False) & df["anchored_2"].fillna(False)).to_numpy(bool)
    ok = np.ones(len(a), bool)
    w, _, op = RS.whole(lines, jd, ok, a["gap_id"].to_numpy(dtype=object), g, refs)
    a["whole"], a["onpath"] = w, op
    a["on_gap"] = [on_gap(ln, g.loc[f]) for ln, f in zip(lines, a["gap_id"])]
    wa = a[a["whole"]]
    V.t(f"Model 3 whole drawn routes {len(wa)}: share of the route within 10 m of the missing path itself "
        f"median {wa['on_gap'].median():.2f}; >= 0.8 for {int((wa['on_gap'] >= 0.8).sum())}, "
        f"< 0.5 for {int((wa['on_gap'] < 0.5).sum())}")
    a.drop(columns=[]).to_csv(S.OUT / "before_after_vienna_model3_hits.csv", index=False)
    a_best = best_per_gap(a, lines, g)
    both = a_best.index.intersection(b_best.index)
    only_a = a_best.index.difference(b_best.index)
    gain = (a_best.loc[both, "cover"] - b_best.loc[both, "cover"]).sort_values(ascending=False)
    V.t(f"missing paths found: Model 2 {len(b_best)}, Model 3 {len(a_best)}, both {len(both)}, Model 3 only "
        f"{len(only_a)}, Model 2 only {len(b_best.index.difference(a_best.index))}; drawn covers more on "
        f"{int((gain > 0.1).sum())}, less on {int((gain < -0.1).sum())}")
    tight = a_best["whole"].astype(bool) & (a_best["on_gap"] >= 0.8)
    good = gain[tight.loc[gain.index].to_numpy(bool)]
    V.t(f"of the {len(both)} found by both, Model 3's drawn route is whole for {int(a_best.loc[both, 'whole'].sum())}")
    rows = [(gid, True) for gid in good.index[:n - 2]]
    oa = a_best.loc[only_a]
    rows += [(gid, False) for gid in oa[tight.loc[only_a].to_numpy(bool)].sort_values("cover", ascending=False).index[:2]]
    summ = pd.DataFrame({"gap_id": gain.index, "cover_12_2": b_best.loc[gain.index, "cover"].to_numpy(),
                         "cover_model3": a_best.loc[gain.index, "cover"].to_numpy()})
    summ.to_csv(S.OUT / "before_after_vienna.csv", index=False)
    if int(slide) == 2:
        return slide_panels(rows, a_best, b_best, g, refs)
    if int(slide):
        return slide_sheet(rows, a_best, b_best, g, refs)
    to = Transformer.from_crs(V.crs("vienna"), 3857, always_xy=True)
    tr = lambda geom: shapely.transform(geom, lambda c: np.c_[to.transform(c[:, 0], c[:, 1])])
    fig, axs = plt.subplots(len(rows), 2, figsize=(10, 5 * len(rows)))
    for (gid, in_both), (axl, axr) in zip(rows, axs):
        gap = g.loc[gid]
        al = a_best.loc[gid]
        bl = b_best.loc[gid] if in_both else None
        geoms = [tr(gap)] + [tr(x) for x in (al["line"], None if bl is None else bl["line"]) if x is not None]
        bb = shapely.bounds(shapely.union_all(geoms))
        h = max(bb[2] - bb[0], bb[3] - bb[1]) / 2 * 1.35 + 15
        ext = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, h)
        osm = refs.lines[refs.tree.query(shapely.buffer(gap, 150))]
        draw(axl, gap, None if bl is None else bl["line"], "deepskyblue", 3, ext, osm, to,
             f"Before (Model 2): rank {int(bl['rank'])}, covers {bl['cover']:.0%}" if bl is not None
             else "Before (Model 2): not in its first 1,000")
        draw(axr, gap, al["line"], "red", 4, ext, osm, to, f"After (Model 3): rank {int(al['rank'])}, covers {al['cover']:.0%}, {al['on_gap']:.0%} of it on the path")
    fig.legend([Line2D([], [], color="yellow", lw=4, ls="--"), Line2D([], [], color="deepskyblue", lw=3),
                Line2D([], [], color="red", lw=4), Line2D([], [], color="white", lw=1)],
               ["Missing path (official key)", "Model 2 straight pick", "Model 3 drawn route", "Paths in the key or OSM today"],
               loc="lower center", ncol=2, fontsize=11, facecolor="0.85")
    fig.suptitle("Vienna test districts: the same missing paths, before (Model 2) and after (Model 3)", fontsize=13)
    fig.tight_layout(rect=(0, 0.025, 1, 0.985))
    fig.savefig(S.OUT / "before_after_vienna.png", dpi=80)


def slide_sheet(rows, a_best, b_best, g, refs, pick=(1, 2, 3)):
    to = Transformer.from_crs(V.crs("vienna"), 3857, always_xy=True)
    tr = lambda geom: shapely.transform(geom, lambda c: np.c_[to.transform(c[:, 0], c[:, 1])])
    both = [gid for gid, ok in rows if ok]
    sel = [both[i] for i in pick if i < len(both)]
    fig, axs = plt.subplots(2, len(sel), figsize=(4 * len(sel), 8.2))
    for k, gid in enumerate(sel):
        gap, al, bl = g.loc[gid], a_best.loc[gid], b_best.loc[gid]
        bb = shapely.bounds(shapely.union_all([tr(gap), tr(al["line"]), tr(bl["line"])]))
        h = max(bb[2] - bb[0], bb[3] - bb[1]) / 2 * 1.35 + 15
        ext = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, h)
        osm = refs.lines[refs.tree.query(shapely.buffer(gap, 150))]
        draw(axs[0, k], gap, bl["line"], "deepskyblue", 3, ext, osm, to, f"Before: covers {bl['cover']:.0%} of the path")
        axs[0, k].title.set_fontsize(14)
        draw(axs[1, k], gap, al["line"], "red", 4, ext, osm, to, f"After: covers {al['cover']:.0%} of the path")
        axs[1, k].title.set_fontsize(14)
    fig.legend([Line2D([], [], color="yellow", lw=4, ls="--"), Line2D([], [], color="deepskyblue", lw=3),
                Line2D([], [], color="red", lw=4), Line2D([], [], color="white", lw=1)],
               ["Official path OSM doesn't have", "Model 2's pick", "Final model's drawn route", "Paths today"],
               loc="lower center", ncol=4, fontsize=13, facecolor="0.85")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = S.OUT / "before_after_vienna_slide.png"
    fig.savefig(out, dpi=150)
    print(out, sel)


def slide_panels(rows, a_best, b_best, g, refs, pick=(1, 2, 3)):
    import json
    to = Transformer.from_crs(V.crs("vienna"), 3857, always_xy=True)
    tr = lambda geom: shapely.transform(geom, lambda c: np.c_[to.transform(c[:, 0], c[:, 1])])
    both = [gid for gid, ok in rows if ok]
    sel = [both[i] for i in pick if i < len(both)]
    to4326 = Transformer.from_crs(V.crs("vienna"), 4326, always_xy=True)
    out = S.OUT / "before_after_panels"
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for k, gid in enumerate(sel):
        gap, al, bl = g.loc[gid], a_best.loc[gid], b_best.loc[gid]
        bb = shapely.bounds(shapely.union_all([tr(gap), tr(al["line"]), tr(bl["line"])]))
        h = max(bb[2] - bb[0], bb[3] - bb[1]) / 2 * 1.35 + 15
        ext = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, h)
        osm = refs.lines[refs.tree.query(shapely.buffer(gap, 150))]
        for side, line, color, lw, cover in (("before", bl["line"], "deepskyblue", 3, bl["cover"]),
                                             ("after", al["line"], "red", 4, al["cover"])):
            fig, ax = plt.subplots(figsize=(4, 4))
            draw(ax, gap, line, color, lw, ext, osm, to, "")
            ax.set_position([0, 0, 1, 1])
            f = out / f"{side}_{k + 1}.png"
            fig.savefig(f, dpi=150)
            plt.close(fig)
            c = shapely.transform(shapely.centroid(gap), lambda a: np.c_[to4326.transform(a[:, 0], a[:, 1])])
            meta.append({"file": f.name, "side": side, "col": k + 1, "gap_id": gid, "cover": round(float(cover), 4),
                         "url": f"https://www.openstreetmap.org/#map=19/{c.y:.5f}/{c.x:.5f}"})
    (out / "panels.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(out, sel)


if __name__ == "__main__":
    main(*sys.argv[1:])
