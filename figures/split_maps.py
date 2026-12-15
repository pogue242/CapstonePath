# maps of the district splits
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]

D = ROOT / "outputs" / "model2" / "data" / "cities"
FIG = ROOT / "outputs" / "model2" / "figures"
COL = {"Training": "#DCE5F4", "Validation": "#F9E5C4", "Test": "#5B6770", "Held-out city (test only)": "#2F3A44"}
DARK = {"Test", "Held-out city (test only)"}
SMALL = {"klagenfurt": 2.0}

SPLIT = {
    "graz": {"Test": ["Gries", "Liebenau"], "Validation": ["Geidorf"]},
    "klagenfurt": {"Test": ["Innere Stadt", "Völkermarkter Vorstadt"], "Validation": ["St. Ruprecht"]},
    "salzburg": {"Test": ["Altstadt", "Maxglan"], "Validation": ["Parsch"]},
    "innsbruck": {"Test": ["Wilten"], "Validation": ["Pradl"]},
    "linz": "held_out",
}
TITLE = {"vienna": "Vienna", "linz": "Linz", "graz": "Graz", "klagenfurt": "Klagenfurt", "salzburg": "Salzburg",
         "innsbruck": "Innsbruck"}


def fix(name):
    try:
        return name.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def city_roles(city):
    d = gpd.read_file(D / f"{city}_districts.gpkg")
    d["name"] = d["name"].map(fix)
    s = SPLIT[city]
    if s == "held_out":
        d["role"] = "Held-out city (test only)"
    else:
        d["role"] = "Training"
        for role, names in s.items():
            missing = set(names) - set(d["name"])
            assert not missing, f"{city}: {missing} not in district names"
            d.loc[d["name"].isin(names), "role"] = role
    return d


def vienna_roles():
    lk = yaml.safe_load((ROOT / "config" / "test_districts.yaml").read_text(encoding="utf-8"))["vienna"]
    role = {d: "Test" for d in lk["test_districts"]}
    for f, ds in lk["folds"].items():
        for d in ds:
            role[d] = "Training"
    d = gpd.read_file(ROOT / "data" / "interim" / "vienna" / "districts.gpkg")
    d["name"] = d["district"]
    d["role"] = d["name"].map(role)
    return d


def draw(ax, d, title=None, label_min_km2=1.0, fs=7, label_roles=None, small_km2=1.5):
    for r, c in COL.items():
        sub = d[d["role"] == r]
        if len(sub):
            sub.plot(ax=ax, color=c, edgecolor="white", linewidth=1.2)
    x0, y0, x1, y1 = d.total_bounds
    side = 0
    for _, row in d.sort_values("role").iterrows():
        km2 = row.geometry.area / 1e6
        if label_roles is not None and row["role"] not in label_roles:
            continue
        if label_roles is None and km2 < label_min_km2 and row["role"] in ("Training", "Held-out city (test only)"):
            continue
        p = row.geometry.representative_point()
        if km2 < small_km2 and row["role"] != "Training":
            tx = x1 - 0.02 * (x1 - x0)
            ty = p.y + (0.14 - 0.1 * side) * (y1 - y0)
            ax.annotate(row["name"], (p.x, p.y), (tx, ty), fontsize=fs, ha="right",
                        va="center", color="#1A1A1A", arrowprops={"arrowstyle": "-", "color": "#555", "lw": 0.7})
            side += 1
            continue
        ax.text(p.x, p.y, row["name"], fontsize=fs, ha="center", va="center",
                color="white" if row["role"] in DARK else "#1A1A1A")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=12)


def legend(ax, roles, fs=9):
    ax.legend(handles=[Patch(fc=COL[r], ec="#999", label=r) for r in COL if r in roles],
              loc="upper left", fontsize=fs, frameon=False)


def main():
    FIG.mkdir(exist_ok=True)
    maps = {"vienna": vienna_roles(), **{c: city_roles(c) for c in SPLIT}}
    for city, d in maps.items():
        fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=170)
        draw(ax, d, label_min_km2={"vienna": 7.0, "linz": 1e9}.get(city, 2.5), small_km2=SMALL.get(city, 0))
        legend(ax, set(d["role"]))
        fig.savefig(FIG / f"split_{city}.png", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print(city, d["role"].value_counts().to_dict())
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2), dpi=150)
    for ax, city in zip(axes.flat, ["vienna", "linz", "graz", "klagenfurt", "salzburg", "innsbruck"]):
        roles = set() if city == "linz" else ({"Test"} if city == "vienna" else {"Test", "Validation"})
        draw(ax, maps[city], TITLE[city], fs=8, label_roles=roles, small_km2=SMALL.get(city, 0))
    fig.legend(handles=[Patch(fc=c, ec="#999", label=r) for r, c in COL.items()], loc="lower center", ncol=4,
               fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "split_all.png", bbox_inches="tight", pad_inches=0.05)


if __name__ == "__main__":
    main()


KM_PER_IN = 3.0


def scale_bar(ax, d, km=5):
    x0, y0, x1, y1 = d.total_bounds
    ax.plot([x0, x0 + km * 1000], [y0 - 600, y0 - 600], color="#1A1A1A", lw=2.5, solid_capstyle="butt")
    ax.text(x0 + km * 500, y0 - 900, f"{km} km", ha="center", va="top", fontsize=8)


def to_scale(maps):
    ext = {c: (d.total_bounds[2] - d.total_bounds[0], d.total_bounds[3] - d.total_bounds[1]) for c, d in maps.items()}
    pad = 0.45
    for city, d in maps.items():
        w, h = ext[city][0] / 1000 / KM_PER_IN, (ext[city][1] / 1000 + 1.6) / KM_PER_IN
        fig = plt.figure(figsize=(w + 2 * pad, h + 2 * pad), dpi=170)
        ax = fig.add_axes((pad / (w + 2 * pad), pad / (h + 2 * pad), w / (w + 2 * pad), h / (h + 2 * pad)))
        roles = set() if city == "linz" else ({"Test"} if city == "vienna" else {"Test", "Validation"})
        draw(ax, d, None, fs=7, label_roles=roles, small_km2=SMALL.get(city, 0))
        x0, y0, x1, y1 = d.total_bounds
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_ylim(y0 - 1600, y1)
        scale_bar(ax, d)
        ax.text(x0, y1, TITLE[city], fontsize=12, ha="left", va="bottom")
        fig.savefig(FIG / f"split_scaled_{city}.png")
        plt.close(fig)
    rows = [["vienna", "linz", "graz"], ["klagenfurt", "salzburg", "innsbruck"]]
    BAR = 1.6
    size = {c: (ext[c][0] / 1000 / KM_PER_IN, (ext[c][1] / 1000 + BAR) / KM_PER_IN) for c in maps}
    row_h = [max(size[c][1] for c in r) + 2 * pad for r in rows]
    W = max(sum(size[c][0] + 2 * pad for c in r) for r in rows)
    H = sum(row_h) + 0.5
    fig = plt.figure(figsize=(W, H), dpi=150)
    y = H - 0.5
    for r, rh in zip(rows, row_h):
        y -= rh
        x = 0.0
        for city in r:
            w, h = size[city]
            d = maps[city]
            ax = fig.add_axes(((x + pad) / W, (y + pad + (rh - 2 * pad - h)) / H, w / W, h / H))
            roles = set() if city == "linz" else ({"Test"} if city == "vienna" else {"Test", "Validation"})
            draw(ax, d, None, fs=6.5, label_roles=roles, small_km2=SMALL.get(city, 0))
            x0, y0, x1, y1 = d.total_bounds
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0 - BAR * 1000, y1)
            ax.set_aspect("equal")
            ax.text(x0, y1 + 300, TITLE[city], fontsize=12, ha="left", va="bottom")
            scale_bar(ax, d)
            x += w + 2 * pad
    fig.legend(handles=[Patch(fc=c, ec="#999", label=r) for r, c in COL.items()], loc="upper left", ncol=4,
               fontsize=11, frameon=False, bbox_to_anchor=(0.01, 0.995))
    fig.text(0.99, 0.005, f"All maps at the same scale (1 inch = {KM_PER_IN:g} km)", ha="right", va="bottom", fontsize=9, color="#555")
    fig.savefig(FIG / "split_all_to_scale.png")
    plt.close(fig)


if __name__ == "__main__":
    to_scale({"vienna": vienna_roles(), **{c: city_roles(c) for c in SPLIT}})
