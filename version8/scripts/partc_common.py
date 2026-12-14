# shared drawing code for the new photo model
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "photo")]
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree
from skimage.draw import line as draw_line
from skimage.morphology import remove_small_objects, skeletonize

SCALE = 1.0 / np.cos(np.radians(48.2))
PART_C = ROOT / "version8" / "data" / "partc"
SPUR_M, BRIDGE_M, BRIDGE_DEG, BRIDGE_P = 3.0, 8.0, 35.0, 0.2
OFFS = [(0, 1), (1, 0), (1, 1), (1, -1)]


def binarise(p, px_merc):
    walk = remove_small_objects(p >= 0.5, min_size=int(8 * SCALE ** 2 / px_merc ** 2 * 10))
    return walk, skeletonize(walk)


def graph(sk, px_g):
    rr, cc = np.nonzero(sk)
    n = len(rr)
    idx = -np.ones(sk.shape, dtype=np.int64)
    idx[rr, cc] = np.arange(n)
    H, W = sk.shape
    a, b, w = [], [], []
    for dr, dc in OFFS:
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        j = np.full(n, -1)
        j[ok] = idx[r2[ok], c2[ok]]
        m = j >= 0
        a.append(np.flatnonzero(m))
        b.append(j[m])
        w.append(np.full(int(m.sum()), px_g * (np.sqrt(2) if dr and dc else 1.0)))
    a, b, w = np.concatenate(a), np.concatenate(b), np.concatenate(w)
    G = sparse.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    return G, rr, cc


def degrees(G):
    return np.diff(G.indptr)


def prune_spurs(sk, px_g, max_m=SPUR_M):
    sk = sk.copy()
    G, rr, cc = graph(sk, px_g)
    deg = degrees(G)
    drop = []
    for e in np.flatnonzero(deg == 1):
        path, prev, cur, length = [e], -1, e, 0.0
        while True:
            nb = [k for k in G.indices[G.indptr[cur]:G.indptr[cur + 1]] if k != prev]
            if len(nb) != 1:
                break
            nxt = nb[0]
            length += G[cur, nxt]
            if length > max_m:
                break
            if deg[nxt] >= 3:
                drop += path
                break
            prev, cur = cur, nxt
            path.append(cur)
    if drop:
        sk[rr[drop], cc[drop]] = False
    return sk


def bridge(sk, prob, px_g, max_m=BRIDGE_M, max_deg=BRIDGE_DEG, min_p=BRIDGE_P):
    sk = sk.copy()
    G, rr, cc = graph(sk, px_g)
    if len(rr) == 0:
        return sk, 0
    ncomp, comp = csgraph.connected_components(G, directed=False)
    deg = degrees(G)
    tree = cKDTree(np.c_[rr, cc])
    back_px = int(round(3.0 / px_g))
    cos_min = np.cos(np.radians(max_deg))
    added = 0
    for e in np.flatnonzero(deg == 1):
        prev, cur = -1, e
        for _ in range(back_px):
            nb = [k for k in G.indices[G.indptr[cur]:G.indptr[cur + 1]] if k != prev]
            if len(nb) != 1:
                break
            prev, cur = cur, nb[0]
        d = np.array([rr[e] - rr[cur], cc[e] - cc[cur]], float)
        if np.hypot(*d) < 1:
            continue
        d /= np.hypot(*d)
        cand = tree.query_ball_point([rr[e], cc[e]], max_m / px_g)
        best, best_dist = None, np.inf
        for j in cand:
            if comp[j] == comp[e]:
                continue
            v = np.array([rr[j] - rr[e], cc[j] - cc[e]], float)
            dist = np.hypot(*v)
            if dist < 1 or dist >= best_dist or (v @ d) / dist < cos_min:
                continue
            lr, lc = draw_line(rr[e], cc[e], rr[j], cc[j])
            if prob[lr, lc].mean() < min_p:
                continue
            best, best_dist = (lr, lc), dist
        if best is not None:
            sk[best[0], best[1]] = True
            added += 1
    return sk, added


def draw(prob, px_merc, variant):
    px_g = px_merc / SCALE
    walk, sk = binarise(prob, px_merc)
    bridges = 0
    if variant == "c1":
        sk = prune_spurs(sk, px_g)
        sk, bridges = bridge(sk, prob, px_g)
    return walk, sk, bridges


def apls_half(sk_a, sk_b, px_g, valid, rng, grid_m=20.0, max_ctrl=40, snap_m=4.0):
    Ga, ra, ca = graph(sk_a, px_g)
    if len(ra) < 2:
        return None
    keep = valid[ra, ca]
    cell = (ra // int(grid_m / px_g)) * 10_000 + (ca // int(grid_m / px_g))
    order = np.flatnonzero(keep)
    _, first = np.unique(cell[order], return_index=True)
    ctrl = order[first]
    if len(ctrl) > max_ctrl:
        ctrl = rng.choice(ctrl, max_ctrl, replace=False)
    if len(ctrl) < 2:
        return None
    La = csgraph.dijkstra(Ga, directed=False, indices=ctrl)[:, ctrl]
    Gb, rb, cb = graph(sk_b, px_g)
    if len(rb):
        dist, snap = cKDTree(np.c_[rb, cb]).query(np.c_[ra[ctrl], ca[ctrl]])
        ok = dist * px_g <= snap_m
        Lb = np.full(La.shape, np.inf)
        if ok.any():
            sub = csgraph.dijkstra(Gb, directed=False, indices=snap[ok])[:, snap[ok]]
            Lb[np.ix_(ok, ok)] = sub
    else:
        Lb = np.full(La.shape, np.inf)
    iu = np.triu_indices(len(ctrl), 1)
    la, lb = La[iu], Lb[iu]
    m = np.isfinite(la) & (la > 0)
    if not m.any():
        return None
    s = np.where(np.isfinite(lb[m]), 1 - np.minimum(1, np.abs(la[m] - lb[m]) / la[m]), 0.0)
    return float(s.mean())


def centreline_pr(sk_pred, walk_pred, sk_true, walk_true, valid):
    return (int((sk_pred & walk_true & valid).sum()), int((sk_pred & valid).sum()),
            int((sk_true & walk_pred & valid).sum()), int((sk_true & valid).sum()))


def gap_traced(sk, gap_rc, px_g, tol_m=3.0, need=0.9):
    G, rr, cc = graph(sk, px_g)
    if len(rr) == 0 or len(gap_rc) < 2:
        return False
    _, comp = csgraph.connected_components(G, directed=False)
    near = cKDTree(np.c_[rr, cc]).query_ball_point(gap_rc, tol_m / px_g)
    comps = [set(comp[n]) for n in near]
    for c in set().union(*comps):
        hit = np.array([c in s for s in comps])
        if hit.mean() >= need and hit[0] and hit[-1]:
            return True
    return False
