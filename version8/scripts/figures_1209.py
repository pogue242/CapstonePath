# figures for the 12/9 results
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

V8 = Path(__file__).resolve().parents[1]
RES, FIG = V8 / "results", V8 / "figures"
COL = {"11/23 model": "#B8C2CC", "12/2 model": "#5B6770", "12/9 model": "#2F6DB5", "logistic, pooled": "#E0A040"}
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})


def steps():
    a = json.loads((RES / "test_A.json").read_text(encoding="utf-8"))
    secs = [k for k in a["areas"] if k.startswith("section_")]
    f7 = RES / "test_step7.json"
    if f7.exists():
        s7 = json.loads(f7.read_text(encoding="utf-8"))["areas"]
        for k in a["areas"]:
            a["areas"][k]["final (step 7)"] = s7[k]["step7"]
        COL["final (step 7)"] = "#7FA8D9"
    fc = RES / "test_stepC_posthoc.json"
    if fc.exists():
        sc = json.loads(fc.read_text(encoding="utf-8"))["areas"]
        for k in a["areas"]:
            a["areas"][k]["step C, post hoc"] = sc[k]["stepC_posthoc"]
        COL["step C, post hoc"] = "#D9D9D9"
    panels = [("Vienna test districts\nconfirmed paths in the first 100", lambda m: a["areas"]["vienna_test"][m]["hits@100"]),
              ("Linz (held out)\nconfirmed paths in the first 100", lambda m: a["areas"]["linz"][m]["hits@100"]),
              ("City test sections\nconfirmed paths in each first 50, added up",
               lambda m: sum(a["areas"][s][m]["hits@50"] for s in secs))]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (title, f) in zip(axs, panels):
        names = list(COL)
        vals = [f(m) for m in names]
        bars = ax.bar(range(len(names)), vals, color=[COL[n] for n in names])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v), ha="center", va="bottom")
        wrap = {"final (step 7)": "final\n(step 7)", "step C, post hoc": "step C\npost hoc"}
        ax.set_xticks(range(len(names)), [wrap.get(n, n.replace(", ", "\n").replace(" model", "\nmodel")) for n in names],
                      fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(vals) * 1.2 + 1)
    fig.tight_layout()
    fig.savefig(FIG / "1209_steps.png", dpi=200)


def label_types():
    d = pd.read_csv(RES / "labels_compare.csv").set_index("city")
    d.index = [c.capitalize() for c in d.index]
    cols = {"share_footpath": ("Footpath", "#5B6770"), "share_courtyard/passage": ("Courtyard or passage", "#2F6DB5"),
            "share_stairs": ("Stairs", "#E0A040"), "share_other": ("Other", "#B8C2CC")}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    left = pd.Series(0.0, index=d.index)
    for c, (lab, colr) in cols.items():
        ax.barh(d.index, d[c], left=left, color=colr, label=lab)
        left += d[c]
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of confirmed missing paths")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "1209_label_types.png", dpi=200)


def partc():
    names = [("baseline", "Today"), ("c1", "C1 tracing fixes"), ("c2", "C2 clDice"), ("c1c2", "C1 + C2")]
    rows = [json.loads((RES / f"partc_{n}.json").read_text(encoding="utf-8")) | {"label": lab}
            for n, lab in names if (RES / f"partc_{n}.json").exists()]
    if not rows:
        return
    d = pd.DataFrame(rows).set_index("label")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (c, t) in zip(axs, [("apls_mean", "APLS (route agreement)"), ("gaps_traced_end_to_end", "Missing paths traced end to end"),
                                ("pixel_iou", "Pixel IoU")]):
        bars = ax.bar(d.index, d[c], color=["#5B6770"] + ["#2F6DB5"] * (len(d) - 1))
        for b, v in zip(bars, d[c]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if v < 1 else f"{int(v)}", ha="center", va="bottom")
        ax.set_title(t)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "1209_partc.png", dpi=200)


if __name__ == "__main__":
    steps()
    label_types()
    partc()
