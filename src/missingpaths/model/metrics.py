# ranking scores, duplicate removal and the bootstrap
from __future__ import annotations

import numpy as np
import pandas as pd

from missingpaths.graph.candidates import endpoint_nms


def nms_order(df: pd.DataFrame, scores: np.ndarray, radius: float) -> np.ndarray:
    kept, _ = endpoint_nms(df.reset_index(drop=True), radius, np.asarray(scores, float))
    return kept[np.argsort(-np.asarray(scores)[kept], kind="stable")]


def precision_at_k(y_ranked: np.ndarray, k: int) -> float:
    if len(y_ranked) < k:
        return float("nan")
    return float(np.mean(y_ranked[:k]))


def average_precision(y_ranked: np.ndarray) -> float:
    y = np.asarray(y_ranked, float)
    if y.sum() == 0:
        return 0.0
    hits = np.cumsum(y)
    prec = hits / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def recall_at_precision(y_ranked: np.ndarray, min_precision: float = 0.9) -> float:
    y = np.asarray(y_ranked, float)
    if y.sum() == 0:
        return 0.0
    hits = np.cumsum(y)
    prec = hits / np.arange(1, len(y) + 1)
    ok = prec >= min_precision
    return float(hits[ok].max() / y.sum()) if ok.any() else 0.0


def ranking_report(df: pd.DataFrame, scores: np.ndarray, y: np.ndarray, radius: float,
                   ks=(10, 25, 50, 100), strata: np.ndarray | None = None) -> dict:
    order = nms_order(df, scores, radius)
    yr = np.asarray(y)[order]
    rep = {f"P@{k}": precision_at_k(yr, k) for k in ks}
    rep["PR_AUC"] = average_precision(yr)
    rep["R@P90"] = recall_at_precision(yr, 0.9)
    rep["n_ranked"] = int(len(order))
    rep["n_pos_ranked"] = int(yr.sum())
    if strata is not None:
        sr = np.asarray(strata, dtype=object)[order]
        for k in ks:
            top = sr[:k][yr[:k] == 1]
            for s in pd.unique(np.asarray(strata, dtype=object)[np.asarray(y) == 1]):
                rep[f"hits@{k}_{s}"] = int((top == s).sum())
    return rep


def block_ids(x: np.ndarray, y: np.ndarray, block_m: float) -> np.ndarray:
    bx = np.floor(np.asarray(x) / block_m).astype(np.int64)
    by = np.floor(np.asarray(y) / block_m).astype(np.int64)
    return pd.factorize(pd.Series(bx.astype(str)) + "_" + pd.Series(by.astype(str)))[0]


def paired_block_bootstrap(blocks_a: np.ndarray, y_a: np.ndarray, blocks_b: np.ndarray, y_b: np.ndarray,
                           k: int, reps: int, seed: int, ci: float = 0.95) -> dict:
    rng = np.random.default_rng(seed)
    all_blocks = np.union1d(np.unique(blocks_a), np.unique(blocks_b))
    diffs = np.empty(reps)
    for r in range(reps):
        draw = rng.choice(all_blocks, size=len(all_blocks), replace=True)
        mult = pd.Series(draw).value_counts()
        pa = _p_at_k_resampled(blocks_a, y_a, mult, k)
        pb = _p_at_k_resampled(blocks_b, y_b, mult, k)
        diffs[r] = pa - pb
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.percentile(diffs, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]) if len(diffs) else (np.nan, np.nan)
    return {"diff_mean": float(np.mean(diffs)) if len(diffs) else np.nan,
            "ci_low": float(lo), "ci_high": float(hi), "reps_used": int(len(diffs))}


def _p_at_k_resampled(blocks: np.ndarray, y: np.ndarray, mult: pd.Series, k: int) -> float:
    m = mult.reindex(blocks).fillna(0).astype(int).to_numpy()
    yr = np.repeat(np.asarray(y), m)
    return precision_at_k(yr, k)


def success_criterion(model_p: float, base_p: float, ci_low: float, cfg: dict) -> dict:
    rel = cfg["min_relative_improvement"]
    if base_p == 0:
        margin_ok = model_p >= cfg["baseline_zero_min_precision"]
    else:
        margin_ok = model_p >= (1 + rel) * base_p
    ci_ok = (ci_low > 0) if cfg["require_ci_excludes_zero"] else True
    return {"margin_ok": bool(margin_ok), "ci_excludes_zero": bool(ci_ok), "met": bool(margin_ok and ci_ok)}
