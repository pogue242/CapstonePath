# figures from the saved cross-validation tables
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

V8 = Path(__file__).resolve().parents[1]
FIG = V8 / "figures"
NAMES = {"v2_as_presented": "11/23 model", "clean": "Clean labels", "clean_osm": "Clean labels +\nOSM features",
         "logistic_clean_osm": "Logistic\n(same features)", "shuffled_clean_osm": "Shuffled labels", "random": "Random"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})


def hits():
    d = pd.read_csv(V8 / "results" / "cv_folds.csv")
    order = ["random", "shuffled_clean_osm", "v2_as_presented", "logistic_clean_osm", "clean", "clean_osm"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, m in enumerate(order):
        v = d.loc[d["model"] == m, "hits@100"]
        ax.bar(i, v.mean(), color="#2b6cb0" if m == "clean_osm" else "#a0aec0", width=0.65)
        ax.scatter([i] * len(v), v, color="#1a1a1a", s=18, zorder=3)
        ax.text(i, v.max() + 2, f"{v.mean():.1f}", ha="center", va="bottom", fontweight="bold")
    ax.set_xticks(range(len(order)), [NAMES[m] for m in order], fontsize=10.5)
    ax.set_ylabel("Confirmed missing paths\nin the first 100 picks")
    ax.set_ylim(0, 60)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Training districts, 5 held-out groups (bar = average, dots = each group)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG / "cv_hits100.png", dpi=200)


def kinds(test=False):
    if test:
        import json
        t = json.loads((V8 / "results" / "test.json").read_text(encoding="utf-8"))["models"]
        c = pd.DataFrame({"v2_as_presented": t["deck_v2_saved_scores"]["top1000"], "clean_osm": t["version8_clean_osm"]["top1000"]}).T.fillna(0)
        rows = ["v2_as_presented", "clean_osm"]
    else:
        c = pd.read_csv(V8 / "results" / "cv_top1000_kinds.csv", index_col=0) / 5
        rows = ["v2_as_presented", "clean", "clean_osm"]
    cols = [("confirmed gap", "Confirmed missing path", "#2f855a"),
            ("official path OSM tags private", "Official path OSM tags private", "#dd6b20"),
            ("official path OSM draws otherwise", "Official path OSM draws otherwise", "#f6ad55"),
            ("along an OSM line", "Along a line OSM has", "#718096"),
            ("beside a road", "Beside a road", "#a0aec0"),
            ("in a parking lot", "Parking lot", "#4a5568"),
            ("elsewhere", "Nothing in either map", "#e2e8f0")]
    fig, ax = plt.subplots(figsize=(10, 3.2 if test else 3.9))
    for i, m in enumerate(rows):
        left = 0
        for key, label, col in cols:
            v = c.loc[m, key] if key in c.columns else 0
            ax.barh(i, v, left=left, color=col, label=label if i == 0 else None, edgecolor="white", linewidth=0.5)
            if v >= 60:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if col in ("#2f855a", "#dd6b20", "#718096", "#4a5568") else "#1a1a1a")
            left += v
    ax.set_yticks(range(len(rows)), ["New model" if test and m == "clean_osm" else NAMES[m].replace("\n", " ") for m in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1000)
    ax.set_xlabel("First 1,000 picks, four test districts" if test else "First 1,000 picks (average per held-out group)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.45, -0.26), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / ("test_top1000_kinds.png" if test else "cv_top1000_kinds.png"), dpi=200)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    hits()
    kinds()
    kinds(test=True)
