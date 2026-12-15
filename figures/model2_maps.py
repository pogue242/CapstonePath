# map figures from the saved test lists
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from figures import map_draw as F

R = ROOT / "outputs" / "model2" / "results"
FIG = ROOT / "outputs" / "model2" / "figures"


def examples():
    new = pd.read_csv(R / "test_top1000_model2_clean_osm.csv")
    old = pd.read_csv(R / "test_top1000_model1_saved_scores.csv")
    seen = set(old.loc[old["hit"] == 1, "gap_id"])
    new["len_m"] = np.hypot(new.x2 - new.x1, new.y2 - new.y1)
    c = new[(new["hit"] == 1) & (new["len_m"] >= 15) & ~new["gap_id"].isin(seen)].drop_duplicates("gap_id")
    pick = pd.concat([c[c.gap_group == g].head(1) for g in ("estate_passage", "historic_passage", "stairs", "footpath")])
    pick = pd.concat([pick, c[~c.index.isin(pick.index)]]).head(4)
    L = F.Layers()
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    names = {"estate_passage": "courtyard path", "historic_passage": "passage", "stairs": "stairs", "footpath": "footpath"}
    for ax, x in zip(axes, pick.assign(feature_id=pick["gap_id"]).itertuples()):
        F.draw(L, ax, ("cand", x), f"Pick #{x.rank}: {names.get(x.gap_group, x.gap_group)}", half=60, fs=13)
    fig.tight_layout()
    fig.savefig(FIG / "test_found_examples.png", dpi=170, bbox_inches="tight", pad_inches=0.05)
    pick[["rank", "gap_id", "gap_group", "x1", "y1", "x2", "y2"]].to_csv(R / "test_found_examples.csv", index=False)


def chart():
    rows = [("Model 1", 0, 74), ("Logistic", 32, 122), ("New model", 55, 131)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, i, t in ((axes[0], 1, "Confirmed missing paths\nin the first 100 picks"), (axes[1], 2, "Missing paths reached in the\nfirst 1,000 picks (of 390)")):
        v = [r[i] for r in rows]
        ax.bar(range(3), v, color=["#a0aec0", "#a0aec0", "#2b6cb0"], width=0.6)
        for j, n in enumerate(v):
            ax.text(j, n + max(v) * 0.02, str(n), ha="center", va="bottom", fontweight="bold")
        ax.set_xticks(range(3), [r[0] for r in rows])
        ax.set_title(t, fontsize=12)
        ax.set_ylim(0, max(v) * 1.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "test_hits_chart.png", dpi=200)


if __name__ == "__main__" and not {"extra", "panels"} & set(sys.argv):
    chart()
    examples()


def _routes():
    r = pd.read_csv(R / "test_top1000_routes.csv")
    r["whole"] = (r["joined_both_ends"] == 1) & (r["gap_cover"] >= 0.6)
    return r


def _pick(L, ax, row, title, old=None, half=45, fs=17):
    x = row._replace(feature_id=row.gap_id) if hasattr(row, "_replace") and "feature_id" in row._fields else row
    F.draw(L, ax, ("cand", x), title, half=half, fs=fs)
    if old is not None:
        (ox, oy), _ = L.cand_xy(old)
        ax.plot(ox, oy, color="#1f6fd1", lw=3.0, zorder=5, solid_capstyle="round")


def routes_examples():
    r = _routes()
    n = r[(r.model == "new") & (r.hit == 1)].assign(feature_id=lambda d: d.gap_id)
    o = r[(r.model == "old") & (r.hit == 1)]
    whole = n[n.whole & (n.len_m >= 15)].drop_duplicates("gap_id").head(2)
    close = n[(n.gap_cover >= 0.6) & (n.joined_both_ends == 0) & (n.len_m >= 15)].drop_duplicates("gap_id").head(2)
    piece = n[(n.gap_cover < 0.3) & (n.joined_both_ends == 0) & (n.len_m >= 10)].drop_duplicates("gap_id").head(2)
    ow = o.groupby("gap_id")["whole"].max()
    imp_ids = [g for g in n.loc[n.whole, "gap_id"].unique() if g in ow.index and not ow[g]][:2]
    L = F.Layers()
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    panels = [(whole, "Whole route"), (close, "Close, not joined"), (piece, "Only a piece")]
    flat = axes.ravel()
    i = 0
    for df, lab in panels:
        for x in df.itertuples():
            _pick(L, flat[i], x, f"{lab} (pick #{x.rank})")
            i += 1
    for g in imp_ids:
        x = next(n[(n.gap_id == g) & n.whole].itertuples())
        ob = next(o[o.gap_id == g].sort_values("rank").itertuples())
        _pick(L, flat[i], x, f"Improved: #{ob.rank} to #{x.rank}", old=ob)
        i += 1
    for ax in flat[i:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "test_route_examples.png", dpi=150, bbox_inches="tight", pad_inches=0.05)


def courtyard_examples():
    r = _routes()
    n = r[(r.model == "new") & (r.hit == 1) & (r.gap_group.isin(["estate_passage", "historic_passage"]))].assign(feature_id=lambda d: d.gap_id)
    old_ids = set(r.loc[(r.model == "old") & (r.hit == 1), "gap_id"])
    best = n[~n.gap_id.isin(old_ids)].sort_values(["gap_id", "whole", "gap_cover"], ascending=[True, False, False]).drop_duplicates("gap_id").sort_values("rank")
    L = F.Layers()
    fig, axes = plt.subplots(1, len(best), figsize=(3.4 * len(best), 3.9))
    for ax, x in zip(np.atleast_1d(axes), best.itertuples()):
        state = ("whole route" if x.whole else "close, not joined" if x.gap_cover >= 0.6
                 else "covers little" if x.joined_both_ends else "only a piece")
        _pick(L, ax, x, f"Pick #{x.rank}: {state}", half=50)
    fig.tight_layout()
    fig.savefig(FIG / "test_courtyard_examples.png", dpi=160, bbox_inches="tight", pad_inches=0.05)
    best[["rank", "gap_id", "whole", "joined_both_ends", "gap_cover"]].to_csv(R / "test_courtyard_examples.csv", index=False)


if __name__ == "__main__" and "extra" in sys.argv:
    routes_examples()
    courtyard_examples()


def _save_panel(L, row, path, old=None, half=45):
    fig, ax = plt.subplots(figsize=(4, 4))
    F.draw(L, ax, ("cand", row), "", half=half)
    if old is not None:
        (ox, oy), _ = L.cand_xy(old)
        ax.plot(ox, oy, color="#1f6fd1", lw=3.4, zorder=5, solid_capstyle="round")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _osm_url(L, row):
    from pyproj import Transformer
    _, (cx, cy) = L.cand_xy(row)
    lon, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(cx, cy)
    return f"https://www.openstreetmap.org/#map=19/{lat:.5f}/{lon:.5f}"


def panels():
    out = FIG / "panels"
    out.mkdir(exist_ok=True)
    L = F.Layers()
    r = _routes()
    n = r[(r.model == "new") & (r.hit == 1)].assign(feature_id=lambda d: d.gap_id)
    o = r[(r.model == "old") & (r.hit == 1)]
    names = {"estate_passage": "Courtyard path", "historic_passage": "Passage", "stairs": "Stairs", "footpath": "Footpath"}
    rows = []

    def add(slide, i, row, title, old=None, half=45):
        f = out / f"{slide}_{i}.png"
        _save_panel(L, row, f, old=old, half=half)
        rows.append({"slide": slide, "order": i, "title": title, "file": f.name, "url": _osm_url(L, row)})

    ex = pd.read_csv(R / "test_found_examples.csv")
    for i, e in enumerate(ex.itertuples()):
        row = next(n[(n["rank"] == e.rank)].itertuples())
        add("found", i, row, f"Pick #{e.rank}: {names.get(e.gap_group, e.gap_group).lower()}", half=60)
    whole = n[n.whole & (n.len_m >= 15)].drop_duplicates("gap_id").head(2)
    close = n[(n.gap_cover >= 0.6) & (n.joined_both_ends == 0) & (n.len_m >= 15)].drop_duplicates("gap_id").head(2)
    piece = n[(n.gap_cover < 0.3) & (n.joined_both_ends == 0) & (n.len_m >= 10)].drop_duplicates("gap_id").head(2)
    i = 0
    for df, lab in ((whole, "Whole route"), (close, "Close, not joined"), (piece, "Only a piece")):
        for x in df.itertuples():
            add("routes", i, x, f"{lab}, pick #{x.rank}")
            i += 1
    ow = o.groupby("gap_id")["whole"].max()
    for g in [g for g in n.loc[n.whole, "gap_id"].unique() if g in ow.index and not ow[g]][:2]:
        x = next(n[(n.gap_id == g) & n.whole].itertuples())
        ob = next(o[o.gap_id == g].sort_values("rank").itertuples())
        add("routes", i, x, f"Improved, #{ob.rank} to #{x.rank}", old=ob)
        i += 1
    cy = pd.read_csv(R / "test_courtyard_examples.csv")
    for i, c in enumerate(cy.itertuples()):
        x = next(n[(n["rank"] == c.rank)].itertuples())
        st = ("whole route" if x.whole else "close, not joined" if x.gap_cover >= 0.6
              else "covers little" if x.joined_both_ends else "only a piece")
        add("courtyards", i, x, f"Pick #{x.rank}: {st}", half=50)
    pd.DataFrame(rows).to_csv(out / "panels.csv", index=False)


if __name__ == "__main__" and "panels" in sys.argv:
    panels()
