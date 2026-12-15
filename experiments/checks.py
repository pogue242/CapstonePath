# extra checks on the cities results
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import city_pools as N
from models.model3_drawn_routes.city_pools import K, CI
from experiments import cities_in_training as A

REV = K.M2 / "review"


def main():
    REV.mkdir(exist_ok=True)
    chosen = json.loads((N.RES / "cv_cities_verdict.json").read_text(encoding="utf-8"))["chosen_weighting"]
    cfg = K.cfg()
    v, cs = A.load_all()
    vt = {"X": v["X"][N.NEW][~v["contested"]], "y": v["y_clean"][~v["contested"]], "city": v["city"][~v["contested"]]}
    X, y, cty = N.stack([vt] + A.city_train(cs, ["train", "val"]))
    new = N.WLGBM(cfg).fit(X, y, N.weights(y, cty, chosen))
    m_model2 = N.WLGBM(cfg).fit(vt["X"], vt["y"])
    vmc = (v["src"] == "map") & ~v["contested"]
    m_model2_map = N.WLGBM(cfg).fit(v["X"][N.MAP_NEW][vmc], v["y_clean"][vmc])
    te = N.vienna("test")
    areas = {"Vienna test districts": te, "Linz": N.city("linz")}
    secs = {c: N.sub(d, (d["role"] == "test") & ~d["in_buffer"]) for c, d in cs.items()}
    filled = gpd.read_file(K.ROOT / "data" / "interim" / "vienna@261011" / "rebuild" / "filled_since_baseline.gpkg")
    ids = set(filled["gap_id"])
    in_test = sorted(set(te["fid"][np.isin(te["fid"], list(ids))]))
    osm = {"filled_since_input_total": len(ids), "filled_in_test_districts_with_candidate": in_test, "models": {}}
    for name, s in (("cities model", new.score(te["X"][N.NEW])), ("Model 2", m_model2.score(te["X"][N.NEW]))):
        _, (b, yy), order = N.section(te, s, 1000)
        top = order[:1000]
        osm["models"][name] = sorted(set(te["fid"][top][(te["y_clean"][top] == 1) & np.isin(te["fid"][top], list(ids))]))
    N.dump("checks_osm_volunteers.json", osm)
    K.log("check_osm_volunteers", "filled_in_test_found_by_cities_model", len(osm["models"]["cities model"]), "test_posthoc",
          json.dumps(osm))
    rng = np.random.default_rng(N.SEED)
    rows = []

    def take(area, pool, s_new, s_old, n_each):
        for model, s in (("cities model", s_new), ("Model 2", s_old)):
            order = N.R.metrics.nms_order(pool["ends"].reset_index(drop=True), s, N.R.RADIUS)[:100]
            pick = rng.choice(len(order), min(n_each, len(order)), replace=False)
            for r in sorted(pick):
                i = order[r]
                e = pool["ends"].iloc[i]
                rows.append({"area": area, "city": pool["city"][i], "model": model, "rank": int(r) + 1,
                             "cand_id": pool["ids"][i], "official_map_label": "confirmed missing" if pool["y_clean"][i]
                             else ("official path OSM draws" if pool["contested"][i] else "not on the official map"),
                             "x1": e["x1"], "y1": e["y1"], "x2": e["x2"], "y2": e["y2"]})

    for area, p in areas.items():
        is_v = area.startswith("Vienna")
        take(area, p, new.score(p["X"][N.NEW]), (m_model2 if is_v else m_model2_map).score(p["X"][N.NEW if is_v else N.MAP_NEW]), 10)
    per = {c: n for c, n in zip(secs, [4, 2, 2, 2])}
    for c, p in secs.items():
        take("City test sections", p, new.score(p["X"][N.NEW]), m_model2_map.score(p["X"][N.MAP_NEW]), per[c])
    key = pd.DataFrame(rows)
    key = key.sample(frac=1, random_state=N.SEED).drop_duplicates(["city", "cand_id"]).reset_index(drop=True)
    key.insert(0, "review_id", [f"R{i + 1:02d}" for i in range(len(key))])
    crs = {"vienna": 31256, "graz": 31256, "salzburg": 31255, "innsbruck": 31254, "linz": 31255, "klagenfurt": 31255}
    lon, lat, lon1, lat1, lon2, lat2 = (np.zeros(len(key)) for _ in range(6))
    for c, ix in key.groupby("city").groups.items():
        to_ll = Transformer.from_crs(f"EPSG:{crs[c]}", "EPSG:4326", always_xy=True)
        k = key.loc[ix]
        ix = key.index.get_indexer(ix)
        lon[ix], lat[ix] = to_ll.transform(((k["x1"] + k["x2"]) / 2).to_numpy(), ((k["y1"] + k["y2"]) / 2).to_numpy())
        lon1[ix], lat1[ix] = to_ll.transform(k["x1"].to_numpy(), k["y1"].to_numpy())
        lon2[ix], lat2[ix] = to_ll.transform(k["x2"].to_numpy(), k["y2"].to_numpy())
    sheet = pd.DataFrame({
        "review_id": key["review_id"], "city": key["city"],
        "line_start_lat": np.round(lat1, 6), "line_start_lon": np.round(lon1, 6),
        "line_end_lat": np.round(lat2, 6), "line_end_lon": np.round(lon2, 6),
        "osm_link": [f"https://www.openstreetmap.org/#map=20/{a:.6f}/{o:.6f}" for a, o in zip(lat, lon)],
        "mapillary_link": [f"https://www.mapillary.com/app/?lat={a:.6f}&lng={o:.6f}&z=19" for a, o in zip(lat, lon)],
        "verdict (walkable path / not a path / can't tell)": "", "path type (footpath / courtyard / stairs / other)": "",
        "notes": ""})
    sheet.to_csv(REV / "blind_review_sheet.csv", index=False, encoding="utf-8-sig")
    key.to_csv(REV / "blind_review_key.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(osm, indent=1))
    print(key.groupby(["area", "model"]).size())


if __name__ == "__main__":
    main()
