"""Cutting polygons along the terrain triangulation, so every piece lies exactly in one triangle's plane."""
import numpy as np, shapely, mapbox_earcut as earcut
from multiprocessing import Pool
from common import *
from corridor import tiles


def clip_to_tris(poly, cell, x0, z0, nx, nz, crumb=.07):
    """poly within the lattice x0.. (nx,nz cells). Returns vertices (n,2) and CCW-from-above triangles.
    CCW from above with +Z south means (b-a)x(c-a) < 0 in the x,z plane.
    Pieces smaller than crumb (m2) are dropped: fine for paint on the ground, a hole in a deck."""
    poly = shapely.make_valid(shapely.set_precision(poly, 1e-4)) if not poly.is_empty else poly
    if poly.is_empty: return np.zeros((0, 2)), np.zeros((0, 3), int)
    shapely.prepare(poly); ci, cj = np.meshgrid(np.arange(nx), np.arange(nz)); ci, cj = ci.ravel(), cj.ravel()
    x, z = x0 + ci * cell, z0 + cj * cell; box = shapely.box(x, z, x + cell, z + cell)
    hit = shapely.intersects(poly, box); ci, cj, x, z, box = ci[hit], cj[hit], x[hit], z[hit], box[hit]
    full = shapely.contains_properly(poly, box); V, F = [], []; nv = 0
    if full.any():
        xf, zf = x[full], z[full]; n = len(xf)
        V.append(np.stack([np.stack([xf, zf], 1), np.stack([xf, zf + cell], 1), np.stack([xf + cell, zf + cell], 1), np.stack([xf + cell, zf], 1)], 1).reshape(-1, 2))
        b = np.arange(n)[:, None] * 4; F.append(np.concatenate([b + [0, 1, 2], b + [0, 2, 3]])); nv += 4 * n
    xp, zp = x[~full], z[~full]
    if len(xp):
        A, B, C, D_ = (np.stack(q, 1) for q in ((xp, zp), (xp, zp + cell), (xp + cell, zp + cell), (xp + cell, zp)))
        tri = np.concatenate([np.stack([A, B, C, A], 1), np.stack([A, C, D_, A], 1)]); tp = shapely.polygons(tri)
        inside = shapely.contains_properly(poly, tp)
        if inside.any(): V.append(tri[inside][:, :3].reshape(-1, 2)); F.append(np.arange(inside.sum() * 3).reshape(-1, 3) + nv); nv += inside.sum() * 3
        for g in shapely.intersection(poly, tp[~inside]):
            for p in _polys(g):
                if p.area < crumb: continue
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


def _polys(g):
    if g.geom_type == "Polygon": return [] if g.is_empty else [g]
    return [p for q in getattr(g, "geoms", []) for p in _polys(q)]


def _chunk(a):
    layer, cx, cz, eps, wkb = a; V, F = clip_to_tris(shapely.from_wkb(wkb) if eps > .8 else shapely.simplify(shapely.from_wkb(wkb), eps), CELL, X0 + cx * CHUNK, Z0 + cz * CHUNK, CHUNK // CELL, CHUNK // CELL)
    # quantise to the chunk, dropping triangles that collapse
    q = np.clip(np.round((V - [X0 + cx * CHUNK, Z0 + cz * CHUNK]) * 4369 / CHUNK), 0, 4369).astype(np.int64) * 15
    if len(F):
        k, inv = np.unique(q[:, 0] << 16 | q[:, 1], return_inverse=True); F = inv.ravel()[F]; q = np.stack([k >> 16, k & 65535], 1)
        a, b, c = q[F[:, 0]], q[F[:, 1]], q[F[:, 2]]; s = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); F = F[s < 0]
        used = np.unique(F); m = np.full(len(q), -1); m[used] = np.arange(len(used)); q, F = q[used], m[F]
    if len(F):
        # spatial triangle order and first-use vertex order: about half the gzip size
        c = q[F].mean(1) // 4096; F = F[np.lexsort((c[:, 0], c[:, 1]))]; k = F.argmin(1); F = np.take_along_axis(F, (k[:, None] + [0, 1, 2]) % 3, 1)
        u, first = np.unique(F.ravel(), return_index=True); o = u[np.argsort(first)]; m = np.empty(len(q), int); m[o] = np.arange(len(o)); q, F = q[o], m[F]
    return layer, cx, cz, q.astype(np.uint16), F


def drape_layers(layers):
    """layers: [(name, polygon or list of polygons)] -> list of (layer, cx, cz, verts u16, tris)"""
    cxs, czs = np.meshgrid(np.arange(NCX), np.arange(NCZ)); cxs, czs = cxs.ravel(), czs.ravel()
    cb = shapely.box(X0 + cxs * CHUNK, Z0 + czs * CHUNK, X0 + (cxs + 1) * CHUNK, Z0 + (czs + 1) * CHUNK); jobs = []
    for name, g in layers:
        parts = np.array([p for q in (g if isinstance(g, (list, np.ndarray)) else [g]) for p in (_polys(q) if name in ('white', 'yellow') else tiles(q, 400))], object)
        if not len(parts): continue
        tree = shapely.STRtree(parts); ci, pi = tree.query(cb, predicate="intersects"); by = {}
        clipped = shapely.intersection(parts[pi], cb[ci])
        for c, p in zip(ci, clipped): by.setdefault(c, []).append(p)
        eps = dict(white=.02, yellow=.02, sidewalk=.25, parking=.35, path=.25, water=.4).get(name, .12)
        for c, ps in by.items(): jobs.append((name, int(cxs[c]), int(czs[c]), eps, shapely.to_wkb(shapely.union_all(ps))))
    with Pool(4) as pool: out = pool.map(_chunk, jobs, chunksize=24)
    return [o for o in out if len(o[4])]
