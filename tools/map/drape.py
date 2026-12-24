"""Cutting polygons along the terrain triangulation, so every piece lies exactly in one triangle's plane."""
import numpy as np, shapely, mapbox_earcut as earcut
from common import *
from corridor import areas_of, polys_of

EPS = dict(white=.02, yellow=.02, pool=.1, gravel=.15, drive=.2, sidewalk=.25, path=.25, parking=.35, sand=.4, water=.4)      # how far an outline may be simplified, else .12
LAP = .3                # a layer goes on at least this far under the one drawn over it: more than both outlines may have moved


def clip_to_tris(poly, cell, x0, z0, nx, nz, crumb=.07, only=None):
    """poly within the lattice x0.. (nx,nz cells). Returns vertices (n,2) and CCW-from-above triangles.
    CCW from above with +Z south means (b-a)x(c-a) < 0 in the x,z plane.
    Pieces smaller than crumb (m2) are dropped: fine on the ground, a hole in a deck. Not at the rim, where the neighbour would show the gap.
    With `only`, just the triangles that this part touches, and at the rim no more than the part."""
    poly = shapely.make_valid(shapely.set_precision(poly, 1e-4)) if not poly.is_empty else poly
    if poly.is_empty: return np.zeros((0, 2)), np.zeros((0, 3), int)
    if only is not None: only = shapely.intersection(only, poly)
    shapely.prepare(poly); ci, cj = np.meshgrid(np.arange(nx), np.arange(nz)); ci, cj = ci.ravel(), cj.ravel()
    x, z = x0 + ci * cell, z0 + cj * cell; box = shapely.box(x, z, x + cell, z + cell)
    hit = shapely.intersects(poly, box); ci, cj, x, z, box = ci[hit], cj[hit], x[hit], z[hit], box[hit]
    full = shapely.contains_properly(poly, box) & (only is None); V, F = [], []; nv = 0
    if full.any():
        xf, zf = x[full], z[full]; n = len(xf)
        V.append(np.stack([np.stack([xf, zf], 1), np.stack([xf, zf + cell], 1), np.stack([xf + cell, zf + cell], 1), np.stack([xf + cell, zf], 1)], 1).reshape(-1, 2))
        b = np.arange(n)[:, None] * 4; F.append(np.concatenate([b + [0, 1, 2], b + [0, 2, 3]])); nv += 4 * n
    xp, zp = x[~full], z[~full]
    if len(xp):
        A, B, C, D_ = (np.stack(q, 1) for q in ((xp, zp), (xp, zp + cell), (xp + cell, zp + cell), (xp + cell, zp)))
        tri = np.concatenate([np.stack([A, B, C, A], 1), np.stack([A, C, D_, A], 1)]); tp = shapely.polygons(tri); q = 4 * cell
        def near(g, at): x, z = tri[at, 0].T; k = np.floor((x - x0) / q) * 1000 + np.floor((z - z0) / q); u, i = np.unique(k, return_inverse=True); x, z = x0 + u // 1000 * q, z0 + u % 1000 * q; return shapely.intersection(shapely.intersection(g, shapely.box(x, z, x + q, z + q))[i], tp[at])      # small pieces first: far quicker than cutting all of it for every triangle
        if only is not None:
            a, b = tri.min(1), tri.max(1); rim = (a[:, 0] < x0 + 1) | (a[:, 1] < z0 + 1) | (b[:, 0] > x0 + nx * cell - 1) | (b[:, 1] > z0 + nz * cell - 1); k = shapely.area(near(only, np.arange(len(tp)))) > np.where(rim, .003, .03); tri, tp, rim = tri[k], tp[k], rim[k]
        inside = shapely.contains_properly(poly, tp)
        if only is not None: inside &= ~rim
        if inside.any(): V.append(tri[inside][:, :3].reshape(-1, 2)); F.append(np.arange(inside.sum() * 3).reshape(-1, 3) + nv); nv += inside.sum() * 3
        rest = np.nonzero(~inside)[0]; parts = near(poly, rest)
        if only is not None: k = rim[rest]; parts[k] = near(only, rest[k])
        for g in parts:
            for p in polys_of(g):
                if p.area < crumb and (p.area < .003 or (p.bounds[0] > x0 + 1e-6 and p.bounds[1] > z0 + 1e-6 and p.bounds[2] < x0 + nx * cell - 1e-6 and p.bounds[3] < z0 + nz * cell - 1e-6)): continue
                c = [np.asarray(r.coords)[:-1] for r in (p.exterior, *p.interiors)]; v = np.concatenate(c); ends = np.cumsum([len(q) for q in c]).astype(np.uint32)
                if len(c) == 1 and len(v) == 3: f = np.array([[0, 1, 2]])
                else: f = earcut.triangulate_float64(v, ends).reshape(-1, 3).astype(int)
                if len(f): V.append(v); F.append(f + nv); nv += len(v)
    if not V: return np.zeros((0, 2)), np.zeros((0, 3), int)
    V, F = np.concatenate(V), np.concatenate(F); return weld(V, F)


def weld(V, F, q=512.0):
    k = np.round(V * q).astype(np.int64); _, first, inv = np.unique(k[:, 0] * (1 << 32) + k[:, 1], return_index=True, return_inverse=True)
    V, F = V[first], inv.ravel()[F]; a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    s = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); F[s > 0] = F[s > 0][:, ::-1]
    return V, F[np.abs(s) > 1e-3]


def drape(K, layers, under):
    """layers {name: one shape per chunk of K} -> [(layer, chunk column, chunk row, vertices 0..4369, triangles)]
    under {name: shapes of the layers drawn over it}: the layer goes on below them, LAP metres or to the end of the terrain triangle. That saves the common edge, and no gap can show there."""
    out = []
    for name, G in layers.items():
        O = areas_of(shapely.intersection, shapely.simplify(shapely.buffer(G, LAP, 2), .08), K.box) if name in under else None
        if O is not None: G = areas_of(shapely.union, shapely.buffer(G, .02, 1), under[name])      # 2 cm wider, or the two would only touch, and what is left of G in a chunk is too thin alone
        G = K.cut(G, EPS.get(name, .12))
        for c in np.nonzero(~shapely.is_empty(G if O is None else O))[0]:
            q, F = _quantised(*clip_to_tris(G[c], CELL, K.x[c], K.z[c], CHUNK // CELL, CHUNK // CELL, only=None if O is None else O[c]), [K.x[c], K.z[c]], 1 if name in ("white", "yellow") else 4)
            if len(F): out.append((name, int(K.cx[c]), int(K.cz[c]), q, F))
    return out


def strips(F):
    """The triangles in an order in which one mostly shares an edge with the one before, each beginning with that edge: the files are 3 % smaller than row by row."""
    T = F.tolist(); by = {}; done = [False] * len(T); out = []
    for t, (a, b, c) in enumerate(T):
        for e in ((a, b), (b, c), (c, a)): by.setdefault((min(e), max(e)), []).append(t)
    for seed in range(len(T)):
        todo = [(seed, 0)]
        while todo:
            t, r = todo.pop()
            if done[t]: continue
            done[t] = True; a, b, c = f = T[t][r:] + T[t][:r]; out.append(f)
            for e in ((a, b), (b, c), (c, a)): todo += [(o, (next(i for i in range(3) if T[o][i] not in e) + 1) % 3) for o in by[min(e), max(e)] if not done[o]]
    return np.array(out)


ROWS = np.round(np.arange(CHUNK // CELL + 1) * 4369 / (CHUNK // CELL)).astype(np.int64)


def _quantised(V, F, corner, step):
    """In steps of the format from the corner of the chunk, without triangles that collapse. With step = 4 points move by up to 4 cm along or between the lines of the terrain, never off them:
    a tenth less to download."""
    q = np.clip(np.round((V - corner) * 4369 / CHUNK), 0, 4369).astype(np.int64)
    if not len(F): return q, F
    if step > 1:
        k = np.clip(np.searchsorted(ROWS, q, "right") - 1, 0, len(ROWS) - 2); w = ROWS[k + 1] - ROWS[k]; d = q - ROWS[k]; n = np.where(w - d <= step // 2, w, np.round(d / step).astype(np.int64) * step)
        side = lambda d, slack: np.sign(d[:, 0] - d[:, 1]) * (np.abs(d[:, 0] - d[:, 1]) > slack); m = (side(d, 1) != side(n, 0)) | (side(d, 1) == 0); n[m, 1] = np.where(n[m, 0] == w[m, 0], w[m, 1], n[m, 0]); q = ROWS[k] + n      # on the diagonal, or across it by now
    k, inv = np.unique(q[:, 0] << 16 | q[:, 1], return_inverse=True); F = inv.ravel()[F]; q = np.stack([k >> 16, k & 65535], 1)
    a, b, c = q[F[:, 0]], q[F[:, 1]], q[F[:, 2]]; s = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); F = F[s < 0]
    if not len(F): return q, F
    # triangles in strips and vertices in the order of first use: half the download
    c = q[F].mean(1) // 273; F = strips(F[np.lexsort((c[:, 0], c[:, 1]))])
    u, first = np.unique(F.ravel(), return_index=True); o = u[np.argsort(first)]; m = np.empty(len(q), int); m[o] = np.arange(len(o)); q, F = q[o], m[F]
    return q, F
