# can a classifier tell Vienna rows from other-city rows
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.model3_drawn_routes import city_pools as N

N_PER = 150_000


def auc_cv(X, y):
    aucs, gain = [], np.zeros(X.shape[1])
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=N.SEED).split(X, y):
        m = lgb.LGBMClassifier(random_state=N.SEED, n_jobs=-1, verbose=-1, importance_type="gain", n_estimators=200)
        m.fit(X.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
        gain += m.feature_importances_
    return float(np.mean(aucs)), pd.Series(gain / gain.sum(), index=X.columns)


def main():
    rng = np.random.default_rng(N.SEED)
    v = N.vienna("fold")
    vX = v["X"][N.MAP_NEW][v["src"] == "map"].reset_index(drop=True)
    cs = {c: N.city(c) for c in N.TRAIN_CITIES}
    cX = {c: d["X"][N.MAP_NEW][np.isin(d["role"], ["train", "val"]) & ~d["in_buffer"]].reset_index(drop=True)
          for c, d in cs.items()}
    N.t(f"Vienna map rows {len(vX):,}; city rows " + ", ".join(f"{c} {len(x):,}" for c, x in cX.items()))

    def sample(df, n):
        return df.iloc[rng.choice(len(df), min(n, len(df)), replace=False)]

    out, feats = {"inputs": N.MAP_NEW, "per_city": {}}, []
    allc = pd.concat(list(cX.values()), ignore_index=True)
    a = sample(vX, N_PER)
    b = sample(allc, N_PER)
    X = pd.concat([a, b], ignore_index=True)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    auc, gain = auc_cv(X, y)
    out["vienna_vs_all_cities_auc"] = auc
    single = {}
    for col in X.columns:
        s = X[col].fillna(X[col].median()).to_numpy()
        u = roc_auc_score(y, s) if np.nanstd(s) > 0 else 0.5
        single[col] = max(u, 1 - u)
    f = pd.DataFrame({"gain_share": gain, "single_feature_auc": pd.Series(single)}).sort_values("gain_share", ascending=False)
    f.round(4).to_csv(N.RES / "domain_shift_features.csv")
    N.t(f"Vienna vs all cities: AUC {auc:.3f}")
    for c, x in cX.items():
        b = sample(x, N_PER)
        a = sample(vX, len(b))
        auc_c, g = auc_cv(pd.concat([a, b], ignore_index=True), np.r_[np.zeros(len(a)), np.ones(len(b))])
        out["per_city"][c] = {"auc": auc_c, "top_features": g.sort_values(ascending=False).head(5).round(3).to_dict()}
        N.t(f"Vienna vs {c}: AUC {auc_c:.3f}; top {list(g.sort_values(ascending=False).head(3).index)}")
    out["top_features"] = f.head(10).round(4).to_dict(orient="index")
    N.dump("domain_shift.json", out)
    N.K.log("domain_shift_vienna_vs_cities", "auc_cv5", round(auc, 4), "train_rows_only",
            "adversarial validation, map+OSM inputs, balanced 150k vs 150k; top gain: " + ", ".join(f.index[:3]))
    print(f.head(15).to_string())


if __name__ == "__main__":
    main()
