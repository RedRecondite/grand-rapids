"""Cuts what a build stage made for a whole rectangle (absolute game metres) into the tiles that own it. See "Ownership" in docs/MAP_FORMAT.md."""
import numpy as np
from common import CELL, CHUNK, TILE, WX0, WZ0
import pack

K = TILE // CELL


def _weld(P):
    """For every deck vertex the first one at the same place (2 cm in plan, 5 cm in height, as the game does)."""
    q = np.round(P * [50, 20, 50]).astype(np.int64); _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True); return first[inv.ravel()]


def deck_normals(P, I):
    """Area-weighted unit normals (nx, nz), averaged over vertices at the same place."""
    w = _weld(P); A, B, C = (P[I[:, k]] for k in range(3)); n = np.cross(B - A, C - A); n[n[:, 1] < 0] *= -1; N = np.zeros_like(P)
    for k in range(3): np.add.at(N, w[I[:, k]], n)
    N = N[w]; l = np.linalg.norm(N, axis=1); N[l < 1e-9] = [0, 1, 0]; return N[:, [0, 2]] / np.maximum(l, 1e-9)[:, None]


def deck_sides(P, I):
    """Per triangle, bit k = edge k -> k+1 has no neighbour: the outline of the whole deck."""
    w = _weld(P)[I]; e = np.stack([w, np.roll(w, -1, 1)], -1).reshape(-1, 2).astype(np.int64); n = len(P); key, rev = e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0]
    return (~np.isin(rev, key)).reshape(-1, 3) @ [1, 2, 4]


def free_ends(W, barrier=1):
    """Per wall, which barrier ends no other barrier continues (1 = a, 2 = b), so that a car can slip past them."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(W), int); b = np.nonzero(W[:, 6] == barrier)[0]
    if not len(b): return out
    E = np.concatenate([W[b][:, [0, 1]], W[b][:, [2, 3]]]); n = np.array([len(q) for q in cKDTree(E).query_ball_point(E, .37)]); own = np.where(np.hypot(W[b, 2] - W[b, 0], W[b, 3] - W[b, 1]) < .37, 2, 1); f = n <= np.r_[own, own]
    out[b] = f[:len(b)] * 1 + f[len(b):] * 2; return out


def tiles(owned, x0, z0, T, landcover, surface, drapes, tint=None, deck=None, walls=None, bld=None, **points):
    """Yields (i, j, arguments for pack.tile_bytes) for every tile (i, j) in `owned`.
    x0, z0   north-west corner of the rectangle, on the chunk grid. T, landcover, tint on its 6 m vertices, surface on its 2 m cells; they must reach one vertex past every owned tile, or are repeated there.
    drapes   [(layer, chunk column, chunk row, XZ 0..4369, triangles)], columns and rows counted from x0, z0
    deck     dict(pos, idx, paint_pos, paint_idx, paint_color, edges, piers)            walls  n x 7 (ends are found here) or n x 8
    bld      (info n x 10 with vStart, vCount, ...; ring vertices)
    points   trees = n x 6 (x, z, height, radius, kind, tint); lamps, signals = n x 4 (x, y, z, yaw); signs = n x 5 (x, y, z, yaw, kind); solids = n x 9"""
    ox, oz = int(x0 - WX0), int(z0 - WZ0); assert ox % CHUNK == 0 and oz % CHUNK == 0; nt = lambda x, z: (np.floor((np.asarray(x) - WX0) / TILE).astype(int), np.floor((np.asarray(z) - WZ0) / TILE).astype(int))
    group = lambda i, j: {(int(a), int(b)): g for (a, b), g in _groups(i, j)}; by = {}
    for d in drapes: gx, gz = d[1] + ox // CHUNK, d[2] + oz // CHUNK; by.setdefault((gx // 15, gz // 15), []).append((d[0], gx % 15, gz % 15, d[3], d[4]))
    dk = {}; ed = {}; pr = {}; pt = {}; wl = {}; bl = {}; pg = {}
    if deck is not None and len(deck["idx"]):
        P, I = np.asarray(deck["pos"], float), np.asarray(deck["idx"], int).reshape(-1, 3); N, side = deck_normals(P, I), deck_sides(P, I); c = P[I].mean(1); ck = (np.floor((c[:, 2] - WZ0) / CHUNK) * 100000 + np.floor((c[:, 0] - WX0) / CHUNK)); o = np.lexsort((c[:, 0] // 6, c[:, 2] // 6, ck)); I, side, c = I[o], side[o], c[o]; dk = group(*nt(c[:, 0], c[:, 2]))
        edges = np.asarray(deck.get("edges", ()), float).reshape(-1, 6); ed = group(*nt((edges[:, 0] + edges[:, 3]) / 2, (edges[:, 2] + edges[:, 5]) / 2)); piers = np.asarray(deck.get("piers", ()), float).reshape(-1, 5); pr = group(*nt(piers[:, 0], piers[:, 1]))
        Q, J, col = np.asarray(deck.get("paint_pos", ()), float).reshape(-1, 3), np.asarray(deck.get("paint_idx", ()), int).reshape(-1, 3), np.asarray(deck.get("paint_color", ()), int); c = Q[J].mean(1); pt = group(*nt(c[:, 0], c[:, 2])) if len(J) else {}
    if walls is not None and len(walls):
        W = np.asarray(walls, float); W = np.column_stack([W, free_ends(W)]) if W.shape[1] == 7 else W; wl = group(*nt((W[:, 0] + W[:, 2]) / 2, (W[:, 1] + W[:, 3]) / 2))
    if bld is not None and len(bld[0]):
        B, R = np.asarray(bld[0], float), np.asarray(bld[1], float); v0, vn = B[:, 0].astype(int), B[:, 1].astype(int); cen = np.array([_centroid(R[a:a + n]) for a, n in zip(v0, vn)]); bl = group(*nt(cen[:, 0], cen[:, 1]))
    for k, v in list(points.items()): points[k] = v = np.asarray(v, float).reshape(-1, dict(trees=6, lamps=4, signals=4, signs=5, solids=9)[k]); pg[k] = group(*nt(v[:, 1 if k == "solids" else 0], v[:, dict(trees=1, solids=3).get(k, 2)]))
    for i, j in owned:
        a, b = (i * TILE - ox) // CELL, (j * TILE - oz) // CELL; X, Z = WX0 + i * TILE, WZ0 + j * TILE; g = lambda M: M[np.clip(np.arange(b - 1, b + K + 2), 0, M.shape[0] - 1)][:, np.clip(np.arange(a - 1, a + K + 2), 0, M.shape[1] - 1)]
        r = np.full((720, 720), 0, "u1"); s = surface[b * 3:b * 3 + 720, a * 3:a * 3 + 720]; r[:s.shape[0], :s.shape[1]] = s; out = dict(terrain=g(T), landcover=g(landcover), surface=r, drapes=by.get((i, j), []))
        if tint is not None and g(tint).any(): out["tint"] = g(tint)
        if (i, j) in dk: q = dk[i, j]; u, inv = np.unique(I[q], return_inverse=True); out["deck"] = dict(pos=P[u] - [X, 0, Z], n=N[u], idx=inv.reshape(-1, 3), side=side[q])
        if (i, j) in ed: out["deckEdges"] = edges[ed[i, j]] - [X, 0, Z, X, 0, Z]
        if (i, j) in pr: out["piers"] = piers[pr[i, j]] - [X, Z, 0, 0, 0]
        if (i, j) in pt: u, inv = np.unique(J[pt[i, j]], return_inverse=True); out |= dict(deckPaintPos=Q[u] - [X, 0, Z], deckPaintIdx=inv.ravel(), deckPaintColor=col[u])
        if (i, j) in wl: out["walls"] = W[wl[i, j]] - [X, Z, X, Z, 0, 0, 0, 0]
        if (i, j) in bl:
            q = bl[i, j]; I2 = B[q].copy(); rings = [R[v0[k]:v0[k] + vn[k]] - [X, Z] for k in q]; I2[:, 0] = np.r_[0, np.cumsum(vn[q])[:-1]]; out |= dict(bldXZ=np.concatenate(rings), bldInfo=I2)
        for k, m in pg.items():
            if (i, j) not in m: continue
            v = points[k][m[i, j]].copy()
            if k == "trees":
                v[:, :2] -= [X, Z]; v = v[np.argsort(pack.morton((v[:, 0] * 8).astype(int), (v[:, 1] * 8).astype(int)))]; out |= dict(treeXZ=v[:, :2], treeInfo=np.clip(np.round(v[:, 2:] * [4, 10, 1, 1]), 0, 255).astype(int))
            elif k == "solids":
                beam = v[:, 0] == 3; v[:, [1, 3]] -= [X, Z]; v[beam, 5] -= X; v[beam, 7] -= Z; out[k] = v
            else: v[:, [0, 2]] -= [X, Z]; out[k] = v
        yield i, j, out


def _groups(i, j):
    if not len(i): return
    k = j.astype(np.int64) * 100000 + i; o = np.argsort(k, kind="stable"); u, at = np.unique(k[o], return_index=True)
    for q, g in zip(u, np.split(o, at[1:])): yield (q % 100000, q // 100000), g


def _centroid(r):
    x, z = r.T; x2, z2 = np.roll(x, -1), np.roll(z, -1); c = x * z2 - x2 * z; a = c.sum()
    return r.mean(0) if abs(a) < 1e-6 else np.array([((x + x2) * c).sum(), ((z + z2) * c).sum()]) / (3 * a)
