#!/usr/bin/env python3
"""Numeric checks of the built map. Reads only the finished files, asks for the ground the way the game does.

  python3 tools/map/verify.py [public/map] [--tiles i0,j0,ni,nj] [--sample N] [--jobs 6] [--lines 8] [--no-dem]
  python3 tools/map/verify.py --pack assets/city.pack

PASS, FAIL (makes the exit code 1) or OVER (not fatal); the numbers are failures of things looked at, worst places first.
OVER is either a note, or a hard check with a few spots that nobody can see or feel: how large, how many and why is said in LET, and every such place is printed.
Everything is counted in the tile it lies in and judged with the tiles around it. --sample N takes N tiles at random. Which check is how strict: CHECKS.
"""
import argparse, multiprocessing, pathlib, sys, time
from functools import cached_property
import numpy as np
from common import CELL, CHUNK, TILE, WX0, WZ0, WNX, WNZ, HERE, CACHE, CITY
import pack
from pack import LAYERS, NV, UNIT

MAP = HERE.parent.parent / "public" / "map"
K, NS = TILE // CELL, TILE // 2                                     # terrain cells and surface cells along a tile
AT = dict(walls=((0, 2), (1, 3)), piers=((0,), (1,)), deckEdges=((0, 3), (2, 5)), deckPos=((0,), (2,)), deckPaintPos=((0,), (2,)), lamps=((0,), (2,)), signals=((0,), (2,)), signs=((0,), (2,)), treeXZ=((0,), (1,)), bldXZ=((0,), (1,)), solids=((1,), (3,)))      # columns holding x and z


class Source:
    """The files of a folder, or of a pack."""
    def __init__(s, path):
        s.path = pathlib.Path(path); s.files = pack.read_pack(s.path) if s.path.is_file() else None; w = s.raw("world.bin.gz")
        if w is None: raise SystemExit(f"{path}: no map here, world.bin.gz is missing")
        s.world = pack.World(w)
    def raw(s, name):
        if s.files is not None: return s.files.get(name)
        p = s.path / name; return p.read_bytes() if p.exists() else None
    def tile(s, i, j):
        b = s.raw(f"t_{i}_{j}.bin.gz"); return pack.Tile(b) if b else None


class One:
    """A source with a single tile."""
    def __init__(s, t): s.t = t
    def tile(s, i, j): return s.t


class Tris:
    """Triangles in plan, found by the 6 m cells they touch."""
    def __init__(s, A, B, C, x0, z0, nx):
        s.A, s.B, s.C, s.x0, s.z0, s.nx = A, B, C, x0, z0, nx; s.den = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])
        X = np.stack([A, B, C]); lo, hi = (np.floor((f(0) - [x0, z0]) / CELL + e).astype(int) for f, e in ((X.min, -1e-6), (X.max, 1e-6))); ks, ts = [], []
        for dx in range(3):
            for dz in range(3): q = lo + [dx, dz]; m = np.nonzero((q <= hi).all(1))[0]; ks.append(q[m, 1] * nx + q[m, 0]); ts.append(m)
        k, t = np.concatenate(ks), np.concatenate(ts); o = np.argsort(k, kind="stable"); s.ck, s.ct = k[o], t[o]
    def hits(s, x, z):
        """(point, triangle, weight of its corner B, of C) for every triangle over every point"""
        k = np.floor((z - s.z0) / CELL).astype(int) * s.nx + np.floor((x - s.x0) / CELL).astype(int); a, b = np.searchsorted(s.ck, k), np.searchsorted(s.ck, k, "right"); n = b - a
        p = np.repeat(np.arange(len(k)), n); t = s.ct[np.repeat(a, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))]; A, B, C, D = s.A[t], s.B[t], s.C[t], s.den[t]; px, pz = x[p] - A[:, 0], z[p] - A[:, 1]
        with np.errstate(all="ignore"): u = (px * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * pz) / D; v = ((B[:, 0] - A[:, 0]) * pz - px * (B[:, 1] - A[:, 1])) / D; m = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0001)
        return p[m], t[m], u[m], v[m]


class Area:
    """Tiles i0..i0+ni-1, j0..j0+nj-1 joined, in absolute metres. Ground that does not exist is nan."""
    def __init__(s, src, i0, j0, ni, nj):
        s.alone = {}; s.i0, s.j0, s.ni, s.nj = i0, j0, ni, nj; s.x0, s.z0 = WX0 + i0 * TILE, WZ0 + j0 * TILE; s.x1, s.z1 = s.x0 + ni * TILE, s.z0 + nj * TILE
        s.tiles = {(i, j): t for j in range(j0, j0 + nj) for i in range(i0, i0 + ni) if 0 <= i < WNX and 0 <= j < WNZ and (t := src.tile(i, j))}
        s.T = np.full((nj * K + 3, ni * K + 3), np.nan); s.landcover = np.zeros(s.T.shape, "u1"); s.surface = np.zeros((nj * NS, ni * NS), "u1")      # T, landcover: with the apron
        for r in (0, 1):                                            # aprons first, so that every tile's own vertices win
            for (i, j), t in s.tiles.items(): a, b = (i - i0) * K, (j - j0) * K; w = slice(r, NV - r); q = slice(b + r, b + NV - r), slice(a + r, a + NV - r); s.T[q] = t.T[w, w]; s.landcover[q] = t.landcover[w, w]
        for (i, j), t in s.tiles.items(): a, b = (i - i0) * NS, (j - j0) * NS; s.surface[b:b + NS, a:a + NS] = t.surface

    def join(s, name):
        """One section of all tiles, positions made absolute."""
        l = [np.zeros((0, pack.STRIDE[name]))]
        for t in s.tiles.values():
            a = getattr(t, name).astype(float); X, Z = AT[name]; a[:, list(X)] += t.x; a[:, list(Z)] += t.z
            if name == "solids": m = a[:, 0] == 3; a[m, 5] += t.x; a[m, 7] += t.z
            l.append(a)
        return np.concatenate(l)

    def index(s, name, of):
        """An index section, renumbered for the joined `of`."""
        l, n = [np.zeros((0, 3), int)], 0
        for t in s.tiles.values(): l.append(getattr(t, name).astype(int) + n); n += len(getattr(t, of))
        return np.concatenate(l)

    @cached_property
    def bld(s):
        """(info with vStart into the joined rings, rings)"""
        l, n = [np.zeros((0, 10))], 0
        for t in s.tiles.values(): q = t.bldInfo.astype(float); q[:, 0] += n; l.append(q); n += len(t.bldXZ)
        return np.concatenate(l), s.join("bldXZ")

    @cached_property
    def deck(s): return s.join("deckPos"), s.index("deckIdx", "deckPos")

    @cached_property
    def _dt(s): P, I = s.deck; return Tris(*(P[I[:, k]][:, [0, 2]] for k in range(3)), s.x0, s.z0, s.ni * K + 2)

    @cached_property
    def drape(s):
        """(vertices, triangles, layer of every triangle)"""
        P, F, L, o = [np.zeros((0, 2))], [np.zeros(0, int)], [np.zeros(0, int)], 0
        for t in s.tiles.values():
            D = np.array(t.hdr["drapes"], int).reshape(-1, 5); nv, ni = D[:, 3], D[:, 4]; P.append(t.drapeXZ * UNIT + np.repeat(D[:, 1:3] * CHUNK, nv, 0) + [t.x, t.z])
            F.append(t.drapeIdx.astype(int).ravel() + np.repeat(np.cumsum(nv) - nv, ni) + o); L.append(np.repeat(D[:, 0], ni // 3)); o += len(t.drapeXZ)
        return np.concatenate(P), np.concatenate(F).reshape(-1, 3), np.concatenate(L)

    @cached_property
    def _rt(s): P, F, _ = s.drape; return Tris(*(P[F[:, k]] for k in range(3)), s.x0, s.z0, s.ni * K + 2)

    def terrain(s, x, z):                                                                       # NaN where nothing is loaded
        fx, fz = (x - s.x0) / CELL + 1, (z - s.z0) / CELL + 1; i = np.clip(np.floor(fx).astype(int), 0, s.T.shape[1] - 2); j = np.clip(np.floor(fz).astype(int), 0, s.T.shape[0] - 2); u, v = fx - i, fz - j; T = s.T
        a, d = T[j, i], T[j + 1, i + 1]; off = (np.minimum(u, v) < 0) | (np.maximum(u, v) > 1); return np.where(off, np.nan, np.where(v >= u, a + v * (T[j + 1, i] - a) + u * (d - T[j + 1, i]), a + u * (T[j, i + 1] - a) + v * (d - T[j, i + 1])))

    def deck_hits(s, x, z):
        """(point index, height) for every deck triangle over every point"""
        P, I = s.deck; p, t, u, v = s._dt.hits(x, z); y = P[:, 1]; a = y[I[t, 0]]; return p, a + u * (y[I[t, 1]] - a) + v * (y[I[t, 2]] - a)

    def ground(s, x, z, yref):
        """(height, whether it is a deck): the highest surface not above yref, as WorldSim.groundAt"""
        y = s.terrain(x, z); top = np.where(y <= yref, y - .005, -np.inf); p, h = s.deck_hits(x, z); m = h <= yref[p]; best = np.full(len(x), -np.inf); np.maximum.at(best, p[m], h[m]); on = best > top
        return np.where(on, best, y), on

    def layers_near(s, t, n, x, z):
        """`layers` for points in tile t or its neighbour n, without hashing the whole area."""
        out = np.zeros(len(x), int)
        for q in (t, n):
            if q is None: continue
            if q not in s.alone: s.alone[q] = Area(One(q), q.i, q.j, 1, 1)
            m = (x >= q.x) & (x < q.x + TILE) & (z >= q.z) & (z < q.z + TILE); out[m] = s.alone[q].layers(x[m], z[m])
        return out

    def layers(s, x, z):
        """Bit mask of the drape layers over every point."""
        p, t, _, _ = s._rt.hits(x, z); out = np.zeros(len(x), int); np.bitwise_or.at(out, p, 1 << s.drape[2][t]); return out


def around(x0, z0, x1, z1):
    """i0, j0, ni, nj of the tiles that touch a rectangle."""
    f = lambda v, o, n: int(np.clip((v - o) // TILE, 0, n - 1)); i0, j0 = f(x0, WX0, WNX), f(z0, WZ0, WNZ); return i0, j0, f(x1, WX0, WNX) - i0 + 1, f(z1, WZ0, WNZ) - j0 + 1


STEP_UP = 1.2                                                       # as in WorldSim.groundAt callers
GRADE = dict(motorway=.0605, ramp=.0905, primary=.12, secondary=.12, tertiary=.12, residential=.15, service=.18)
BLOCK = 4                                                           # tiles along a block: one job, loaded with one more tile all around
# every check, in the order printed: name -> how strict. "hard" = one failure is fatal, "note" = reported only, a number = tolerance in metres, one sample outside is fatal; LET is the only exception
CHECKS = {
    "files present, right size, same build": "hard", "pack holds the central tiles, byte for byte": "hard", "tiles under every road inside the playable area": "hard", "indices, order, finite values": "hard", "all triangles face up": "hard", "drapes inside their chunk": "hard", "drapes follow the terrain triangles": "hard",
    "terrain identical on tile lines": "hard", "ground colours identical on tile lines": "note", "surfaces continue across chunk and tile lines": "hard", "no cracks along chunk and tile lines": "hard", "hairlines up to 3 cm in a road along chunk and tile lines": "hard", "surface edges along chunk and tile lines": "note", "surface raster agrees with the drapes": "note",
    "owned by the right tile": "hard", "stored only once": "hard", "nothing missing along tile lines": "note", "reach outside the tile within `overhang`": "hard",
    "graph connected": "hard", "graph well formed": "hard", "outside flag agrees with the ring": "hard", "every place can be left again (one-way streets)": "note", "grades": "hard", "motorway crests keep the car down at 60 m/s": "hard",
    "deck centreline within 5 cm": .05, "deck sides +-40% within 5 cm": .05, "ground and seated deck centreline within 10 cm": .10, "ground and seated deck sides +-40% within 10 cm": .10, "sides inside junctions within 60 cm": .60,
    "step where a deck meets the ground under 3 cm": "hard", "no steps anywhere on the way": "hard", "road surface under every centreline": "hard", "gravel exactly on unpaved roads": "hard", "clear height under decks >= 5 m (1 m slab)": "hard", "terrain never above a deck": "hard",
    "no pinholes in decks": "hard", "decks continuous, also across tile lines": "hard", "no deck outline flags inside a deck": "note", "deck paint lies on the deck": "hard", "no wall or building inside a driving lane": "hard", "no tree, lamp, signal or solid inside a driving lane": "hard", "props off the roads": "note", "nothing stands on a road surface": "hard",
    "signs stand on the ground beside the road and face the driver they stop": "hard", "nothing hides a sign": "hard", "no sign or traffic light inside a building": "hard", "traffic lights stand where the road graph has them, and nowhere else": "hard", "a line on the road before every stop sign": "note",
    "buildings well formed": "hard", "buildings off roads, sidewalks and decks": "hard", "nothing stands twice in one place": "note", "buildings stand on the ground": "note", "trees below the bridges": "note", "roads above the water beside them": "note", "terrain close to the elevation data (over 15 m off)": "hard", "embankments and cuttings over 15 m": "note", "terrain close to the elevation data (over 5 m off)": "note",
}
# single spots of a hard check that may pass: name -> (largest size, so many in one block of tiles, or this share of what is looked at there, why). By block, so that a fault of one tile does not drown in the
# county. Nothing here for missing ground, terrain above a deck, walls, buildings or bodies in a lane, or cracks wider than 3 cm in a road. A road is a smooth ribbon but the ground under it has one height every
# 6 m: where two roads of different height share a vertex, neither gets all of what it wants. All cars stand on the ground that is drawn, so a difference from the graph is only a slope across the lane; a sudden one
# is caught by "no steps anywhere on the way".
LET = {
    "hairlines up to 3 cm in a road along chunk and tile lines": (.03, 3, 0, "3 cm of grass across a road are less than one pixel high from 6 m on, and no wheel feels them: the ground goes on"),
    "deck centreline within 5 cm": (.10, 10, .002, "10 cm in the middle of a bridge are spread over its slab, steps are looked for apart"),
    "deck sides +-40% within 5 cm": (.20, 20, .003, "20 cm at the side of a ramp are a cross slope of 1 in 16, as in a banked curve"),
    "ground and seated deck centreline within 10 cm": (.20, 10, .0002, "a wave of 20 cm over a cell of 6 m or more, about the travel of the suspension"),
    "ground and seated deck sides +-40% within 10 cm": (.50, 60, .002, "50 cm at the side of a street 12 m wide are a cross slope of 1 in 10 over one cell of 6 m"),
    "step where a deck meets the ground under 3 cm": (.04, 3, .01, "4 cm are a quarter of the travel of the suspension, and a line less than one pixel thick from 40 m on"),
}


class Found:
    """What a block of tiles, or all of them together, has to say about each check."""
    def __init__(s): s.c, s.count, s.dem, s.many = {}, {}, np.zeros(2000, int), {}
    def add(s, name, n, size=(), say=None, dist=None, key=None):
        """`n` things looked at, `size` = how bad each failure is, say(k) describes failure k, key(k) names what may be listed only once, dist = the deviation of everything looked at."""
        assert name in CHECKS, name; size = np.abs(np.asarray(size, float).ravel()); w, seen = [], set()
        for k in np.argsort(-size, kind="stable")[:99999 if name in LET else 1000]:
            q = key(k) if key else k
            if q not in seen: seen.add(q); w.append((float(size[k]), str(q), say(k)))
            if len(w) >= (999 if name in LET else 60): break
        h = np.histogram(np.abs(dist), np.r_[np.arange(0, 2, .001), np.inf])[0] if dist is not None and len(dist) else 0; s._sum(name, [int(n), len(size), h, float(np.abs(dist).max()) if dist is not None and len(dist) else 0., w])
    def _sum(s, name, v):
        if name not in s.c: s.c[name] = v; return
        a = s.c[name]; w, seen = [], set()
        for q in sorted(a[4] + v[4], key=lambda q: -q[0]):
            if q[1] not in seen: seen.add(q[1]); w.append(q)
        s.c[name] = [a[0] + v[0], a[1] + v[1], a[2] + v[2], max(a[3], v[3]), w[:9999 if name in LET else 60]]
    def total(s, **k):
        for a, b in k.items(): s.count[a] = s.count.get(a, 0) + b
    def settle(s, at):
        """At the end of a block: does a check fail in more spots here than LET allows?"""
        s.many = {n: [f"{s.c[n][1]:,} of {s.c[n][0]:,} in the block at tile {at[0]},{at[1]}"] for n, (_, few, share, _) in LET.items() if n in s.c and s.c[n][1] > max(few, share * s.c[n][0])}; return s
    def merge(s, o):
        for k, v in o.many.items(): s.many.setdefault(k, []).extend(v)
        for k, v in o.c.items(): s._sum(k, v)
        s.total(**o.count); s.dem += o.dem
    def show(s, lines=8):
        fails = []
        for name, how in CHECKS.items():
            if name not in s.c: continue
            n, bad, h, top, w = s.c[name]; let = LET.get(name); hard = bad and how != "note" and not (let and w[0][0] <= let[0] and name not in s.many); fails += [name] * bool(hard); d = ""
            if np.ndim(h): d = f", p99.9 {np.searchsorted(np.cumsum(h), .999 * h.sum()) / 1000:.3f}, max {top:.3f}"
            print(f"{'PASS' if not bad else 'FAIL' if hard else 'OVER'} {name}: {bad:,} of {n:,}{d}")
            for q in w[:lines if hard else lines // 2]: print("       " + q[2])
            if let and hard: print(f"       up to {let[0] * 100:.0f} cm would pass" + "".join("; too many: " + q for q in s.many.get(name, [])[:9]))
            if let and bad and not hard: print(f"       let pass, at most {let[0] * 100:.0f} cm and in a block of tiles {let[1]} spots or {let[2]:.2%}: {let[3]}. " + (f"The other {len(w) - lines // 2} places: " + "; ".join(q[2].split(" at ")[-1].split(" (graph")[0] for q in w[lines // 2:]) if len(w) > lines // 2 else ""))
        return fails


class Roads:
    """The graph as flat arrays, and points along it."""
    def __init__(s, W):
        s.W, E, s.n = W, W.edge, len(W.edge["a"]); s.of = np.repeat(np.arange(s.n), np.diff(W.at)); s.p2 = W.pts[:, [0, 2]]; d = np.r_[0, np.hypot(*np.diff(s.p2, axis=0).T)]; d[W.at[:-1]] = 0; c = np.cumsum(d); s.s = c - c[W.at[:-1]][s.of]
        s.len = s.s[W.at[1:] - 1]; s.g0 = np.r_[0, np.cumsum(s.len + 10)[:-1]]; s.g = s.g0[s.of] + s.s; m = s.of[1:] == s.of[:-1]; s.seg = np.nonzero(m)[0]                                                   # segment k runs from point seg[k] to the next
        s.sl = np.maximum(np.diff(s.g)[s.seg], 1e-6); s.sd = np.diff(s.p2, axis=0)[s.seg] / s.sl[:, None]; s.gm = (s.g[s.seg] + s.g[s.seg + 1]) / 2; k = np.searchsorted(s.of[s.seg], np.arange(s.n)); s.first, s.last = k, np.r_[k[1:], len(s.seg)] - 1
        s.lo = np.minimum.reduceat(s.p2, W.at[:-1]); s.hi = np.maximum.reduceat(s.p2, W.at[:-1]); N = len(W.nodes); ends = np.r_[E["a"], E["b"]]; s.deg = np.bincount(ends, minlength=N); s.rad = np.zeros(N); np.maximum.at(s.rad, ends, np.r_[E["width"], E["width"]] / 2)
        v = np.concatenate([s.sd[s.first], -s.sd[s.last]]); o = np.argsort(ends, kind="stable"); at = np.cumsum(s.deg) - s.deg; two = np.nonzero(s.deg == 2)[0]; s.bend = s.deg > 2; s.bend[two] = (v[o[at[two]]] * v[o[at[two] + 1]]).sum(1) > -.9      # a sharp bend at a two-way node behaves like a junction
        s.tree = None
    def name(s, e): W = s.W; return f"{W.classes[W.edge['cls'][e]]} {W.names[W.edge['name'][e]] or '-'} #{e}"
    def where(s, x, z):
        """A position with its tile and the closest street."""
        from scipy.spatial import cKDTree
        if s.tree is None: s.tree = cKDTree(s.p2)
        d, k = s.tree.query([x, z]); return f"x={x:.1f} z={z:.1f} (tile {int((x - WX0) // TILE)},{int((z - WZ0) // TILE)}, {d:.0f} m from {s.name(s.of[k])})"
    def near(s, x0, z0, x1, z1): return np.nonzero((s.lo[:, 0] <= x1) & (s.hi[:, 0] >= x0) & (s.lo[:, 1] <= z1) & (s.hi[:, 1] >= z0))[0]
    def crossed(s, e, x, z):
        """Whether a road of the other kind, gravel or asphalt, covers this point of road e as well: a crossing, a fork, the first metres of a side road. 1 m to spare: where the width changes along an edge the file only has one for all of it."""
        f, w = s.W.edge["flags"], s.W.edge["width"] / 2 + 1; es = s.near(x - 25, z - 25, x + 25, z + 25)
        for o in es[(f[es] ^ f[e]) & 8 > 0]:
            k = np.arange(s.first[o], s.last[o] + 1); r = np.array([x, z]) - s.p2[s.seg[k]]; d = r - s.sd[k] * np.clip((r * s.sd[k]).sum(1), 0, s.sl[k])[:, None]
            if np.hypot(*d.T).min() < w[o]: return True
        return False
    def along(s, es, step):
        """Points about every `step` metres along the edges `es`, both ends included: (edge, metres from its start, xyz, direction in plan)."""
        n = np.maximum(2, np.ceil(s.len[es] / step).astype(int) + 1); e = np.repeat(es, n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); t = k * np.repeat(s.len[es] / (n - 1), n); g = s.g0[e] + t
        q = np.stack([np.interp(g, s.g, s.W.pts[:, c]) for c in range(3)], 1); gm = np.clip(g, s.gm[s.first[e]], s.gm[s.last[e]]); d = np.stack([np.interp(gm, s.gm, s.sd[:, c]) for c in (0, 1)], 1); return e, t, q, d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]


def strips(R, x0, z0, x1, z1):
    """Road segments with their middle in the rectangle: (segment, its two ends, quad covering the driving lanes (+-35 % of the width), height)."""
    W = R.W; k = R.seg; m = (R.p2[k] + R.p2[k + 1]) / 2; q = np.nonzero((m[:, 0] >= x0) & (m[:, 0] < x1) & (m[:, 1] >= z0) & (m[:, 1] < z1))[0]; a, b = R.p2[k[q]], R.p2[k[q] + 1]; e = R.of[k[q]]
    g = R.gm; d = lambda p: (lambda v: v / np.maximum(np.hypot(*v.T), 1e-9)[:, None])(np.stack([np.interp(np.clip(R.g[p], g[R.first[e]], g[R.last[e]]), g, R.sd[:, c]) for c in (0, 1)], 1)); w = W.edge["width"][e][:, None] * .35
    n0, n1 = (np.stack([-v[:, 1], v[:, 0]], 1) * w for v in (d(k[q]), d(k[q] + 1))); return e, a, b, np.stack([a + n0, b + n1, b - n1, a - n0], 1), (W.pts[k[q], 1] + W.pts[k[q] + 1, 1]) / 2


def cover(t, col, side):
    """Which stretches of the chunk lines a tile's surfaces touch: bool [line, layer, position], position in drape steps along the whole tile. col 0: lines x = const, side 0: chunks to the east/south of the line."""
    D = np.array(t.hdr["drapes"], int).reshape(-1, 5); n = 15 * 4369; out = np.zeros((15, len(LAYERS), n + 1), np.int32)
    if not len(D): return out[..., :n] > 0
    F = t.drapeIdx.astype(int).ravel() + np.repeat(np.cumsum(D[:, 3]) - D[:, 3], D[:, 4]); d = np.repeat(np.arange(len(D)), D[:, 4] // 3); V = t.drapeXZ.astype(int); F = F.reshape(-1, 3); on = V[:, col] == (0 if side == 0 else 4369)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        k = np.nonzero(on[F[:, a]] & on[F[:, b]])[0]; u, v = V[F[k, a], 1 - col], V[F[k, b], 1 - col]; q = D[d[k]]; base = q[:, 2 - col] * 4369; np.add.at(out, (q[:, 1 + col], q[:, 0], base + np.minimum(u, v)), 1); np.add.at(out, (q[:, 1 + col], q[:, 0], base + np.maximum(u, v)), -1)
    return np.cumsum(out, -1)[..., :n] > 0


def check_seams(F, R, M, i, j):
    """Everything two neighbours must agree on: this tile with the ones east and south of it, and its own chunk lines."""
    t = M.tiles[i, j]
    for col, n in ((0, M.tiles.get((i + 1, j))), (1, M.tiles.get((i, j + 1)))):
        L, G = cover(t, col, 1), cover(t, col, 0); far = cover(n, col, 0)[:1] if n else L[14:]; G = np.concatenate([G[1:], far]); F.add("surfaces continue across chunk and tile lines", int((L | G).any(-1).sum())); gaps = []
        for line, l in zip(*np.nonzero((L != G).any(-1))):
            e = np.diff(np.r_[0, (L[line, l] != G[line, l]).astype(np.int8), 0]); a, b = np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]; k = (b - a) * UNIT > .25; gaps.append(np.column_stack([np.full(k.sum(), line), np.full(k.sum(), l), a[k], b[k], np.where(L[line, l, a[k]], 1, -1)]))
        if gaps and len(g := np.concatenate(gaps)):
            # One side has nothing right at the line. What does it have a little further in? The same surface, or one that looks and drives like it: a crack, as wide as it takes to get there. Nothing, although
            # the surface raster goes on for two cells: a lost piece. Nothing in the raster either: the outline just happens to run along the line.
            line, l, a, b, into = g.T; size = (b - a) * UNIT; c = (line + 1) * CHUNK
            def side(f, deep): u, v = c + into * deep, (a + (b - a) * f) * UNIT; return (u + t.x, v + t.z) if col == 0 else (v + t.x, u + t.z)
            seen = np.any([(M.layers_near(t, n, *side(f, .02)) >> l + 1 == 0) & (M.layers_near(t, n, *side(f, -.02)) >> l + 1 == 0) for f in (.1, .3, .5, .7, .9)], 0); line, l, a, b, into, size, c = (v[seen] for v in (line, l, a, b, into, size, c))      # below a road, on either side, nobody sees where a sidewalk ends
            if not len(l): continue
            code = np.array([pack.SURFACE_OF.get(q) or 99 for q in LAYERS]); like = ((code[:, None] == code) << np.arange(len(LAYERS))).sum(1)[l]; code = code[l]; road = code == pack.SURFACE_OF["road"]; more = size > 1; wide = np.full(len(l), np.inf)
            for deep in (1, .8, .65, .5, .4, .25, .2, .15, .12, .09, .06, .03, .01): wide[np.sum([M.layers_near(t, n, *side(f, deep)) & like > 0 for f in (.2, .5, .8)], 0) > 1] = deep
            for deep in (1, 3): x, z = side(.5, deep); more &= (M.surface[((z - M.z0) // 2).astype(int), ((x - M.x0) // 2).astype(int)] == code) & (M.layers_near(t, n, x, z) & like == 0)
            crack = (wide > .01) & (wide <= np.where(road, 1, .25)) & (size > 2 * wide); hair = crack & road & (wide <= .03)
            for nm, m in (("no cracks along chunk and tile lines", crack & ~hair), ("hairlines up to 3 cm in a road along chunk and tile lines", hair), ("surfaces continue across chunk and tile lines", ~crack & more), ("surface edges along chunk and tile lines", ~crack & ~more)):
                k = np.nonzero(m)[0]; F.add(nm, 0 if nm.startswith("surfaces") else len(g), (wide if nm.startswith("hair") else size)[k], lambda q: f"{LAYERS[l[k[q]]]}, {size[k[q]]:.1f} m{f' long and {wide[k[q]] * 100:.0f} cm wide' if wide[k[q]] < 9 else ''} along a {'tile' if line[k[q]] == 14 else 'chunk'} line at {R.where(*(p[k[q]] for p in side(.5, 0)))}", key=lambda q: (i, j, col, line[k[q]], l[k[q]]))
        if n is None: continue
        A, B = ((t.T[:, -3:], n.T[:, :3]) if col == 0 else (t.T[-3:], n.T[:3])); d = np.abs(A - B); q = np.argwhere(d > .0101); ax = lambda k: (t.x + (K - 1 + q[k][1]) * CELL, t.z + (q[k][0] - 1) * CELL) if col == 0 else (t.x + (q[k][1] - 1) * CELL, t.z + (K - 1 + q[k][0]) * CELL)
        F.add("terrain identical on tile lines", d.size, d[d > .0101], lambda k: f"tiles {i},{j} and {n.i},{n.j} differ by {d[tuple(q[k])]:.2f} m at {R.where(*ax(k))}", key=lambda k: (i, j, col))
        A, B = ((t.landcover[:, -3:], n.landcover[:, :3]) if col == 0 else (t.landcover[-3:], n.landcover[:3])); m = (A != B).sum(); F.add("ground colours identical on tile lines", A.size, [m] if m else [], lambda k: f"tiles {i},{j} and {n.i},{n.j}: land cover differs on {m} vertices")
        if len(t.tint) and len(n.tint):
            A, B = (q.reshape(NV, NV, 3) for q in (t.tint, n.tint)); A, B = (A[:, -3:], B[:, :3]) if col == 0 else (A[-3:], B[:3]); m2 = (np.abs(A.astype(int) - B) > 2).any(-1).sum(); F.add("ground colours identical on tile lines", A.size // 3, [m2] if m2 else [], lambda k: f"tiles {i},{j} and {n.i},{n.j}: tint differs on {m2} vertices")


def check_tile(F, R, t, over):
    """What one tile must get right by itself."""
    i, j, h = t.i, t.j, t.hdr; D = np.array(h["drapes"], int).reshape(-1, 5); nm = f"tile {i},{j}"; bad = []; no = lambda ok, what: ok or bad.append(what); sec = h["sections"]
    no((t.x, t.z) == (WX0 + i * TILE, WZ0 + j * TILE), "corner"); no(all(q["offset"] % 4 == 0 for q in sec.values()), "alignment"); no(all(np.isfinite(getattr(t, k)).all() for k, q in pack.TILE_SECTIONS.items() if q[0] == "f32"), "not finite")
    no(t.terrainH.size == NV * NV and t.surface.size == NS * NS and t.landcover.size == NV * NV and len(t.tint) in (0, NV * NV), "grid sizes"); no(t.landcover.max() <= 7 and t.surface.max() <= 7, "land cover or surface code")
    F_ = t.drapeIdx.astype(int).ravel(); no(D[:, 3].sum() == len(t.drapeXZ) and D[:, 4].sum() == len(F_) and (D[:, 4] % 3 == 0).all(), "drape counts"); no((np.diff(D[:, 0]) >= 0).all() and len(np.unique(D[:, :3], axis=0)) == len(D) and (D[:, 0] < len(LAYERS)).all() and ((D[:, 1:3] >= 0) & (D[:, 1:3] < 15)).all(), "drape list"); no((F_ < np.repeat(D[:, 3], D[:, 4])).all(), "drapeIdx")
    P, I = t.deckPos.astype(float), t.deckIdx.astype(int); no(not len(I) or I.max() < len(P), "deckIdx"); no(len(t.deckSide) == len(I) and len(t.deckN) == len(P) and sum(q[2] for q in h["deckChunks"]) == I.size, "deck counts")
    Q, J = t.deckPaintPos.astype(float), t.deckPaintIdx.astype(int); no(not len(J) or J.max() < len(Q), "deckPaintIdx"); no(len(t.deckPaintColor) == len(Q) and not (t.deckPaintColor > 1).any(), "deckPaintColor"); B, X = t.bldInfo.astype(float), t.bldXZ; no(not len(B) or (B[:, 0] + B[:, 1]).max() <= len(X), "building rings")
    no(not (t.walls[:, 6] > 3).any() and not (t.walls[:, 7] > 3).any(), "wall kind"); no(not (t.treeInfo[:, 2] > 2).any() and len(t.treeInfo) == len(t.treeXZ), "tree kind"); no(len(t.treeXZ) < 65536 and (not len(t.treeInfo) or t.treeInfo[:, :2].min() > 0), "tree count or size"); no(not (t.solids[:, 0] > 3).any(), "solid shape"); no(np.isin(t.signs[:, 4], (1, 2, 3)).all(), "sign kind"); F.add("indices, order, finite values", 1, np.ones(len(bad)), lambda k: f"{nm}: {bad[k]}")
    if bad: return False
    cr = lambda a, b, c: (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); V = t.drapeXZ.astype(np.int64); f = (F_ + np.repeat(np.cumsum(D[:, 3]) - D[:, 3], D[:, 4])).reshape(-1, 3); of = np.repeat(np.arange(len(D)), D[:, 4] // 3)
    F.add("drapes inside their chunk", len(V), np.maximum(V.max(1) - 4369, 0)[V.max(1) > 4369], lambda k: f"{nm}: a drape vertex {(V.max() - 4369) * UNIT:.2f} m outside its chunk"); L = V * UNIT; A, B_, C = (L[f[:, k]] for k in range(3)); s = [cr(A, B_, C) >= 0]
    for p, x in ((P, I), (Q, J)): s.append(cr(*(p[x[:, k]][:, [0, 2]] for k in range(3))) >= 0)
    F.add("all triangles face up", sum(map(len, s)), np.ones(sum(int(q.sum()) for q in s)), lambda k: f"{nm}: {int(s[0].sum())} surface, {int(s[1].sum())} deck, {int(s[2].sum())} paint triangles", key=lambda k: 0)
    c = np.floor((A + B_ + C) / 3 / CELL) * CELL; m = (A + B_ + C) / 3 - c; low = m[:, 1] >= m[:, 0]; e = np.zeros(len(f))                                          # how far a corner reaches out of the terrain triangle under the middle
    for q in (A, B_, C): u, v = (q - c).T; e = np.maximum(e, np.maximum(np.maximum(-np.minimum(u, v), np.maximum(u, v) - CELL), np.where(low, u - v, v - u) / 1.414))
    k = np.nonzero(e > .05)[0]; F.add("drapes follow the terrain triangles", len(f), e[k], lambda q: f"{LAYERS[D[of[k[q]], 0]]} triangle reaches {e[k[q]]:.2f} m into the next one at {R.where(*(L[f[k[q], 0]] + D[of[k[q]], 1:3] * CHUNK + [t.x, t.z]))}", key=lambda q: (i, j))
    # ownership and reach
    W = t.walls.astype(float); cen = _centroids(B, X); pts = dict(buildings=cen, walls=(W[:, :2] + W[:, 2:4]) / 2, trees=t.treeXZ, lamps=t.lamps[:, [0, 2]], signals=t.signals[:, [0, 2]], signs=t.signs[:, [0, 2]], solids=t.solids[:, [1, 3]], piers=t.piers[:, :2], decks=P[I].mean(1)[:, [0, 2]] if len(I) else P[:, [0, 2]], paint=Q[J].mean(1)[:, [0, 2]] if len(J) else Q[:, [0, 2]])
    for n, p in pts.items(): p = np.asarray(p, float); o = np.maximum(-p.min(1, initial=0), p.max(1, initial=0) - TILE); k = np.nonzero(o > .04)[0]; F.add("owned by the right tile", len(p), o[k], lambda q: f"{nm}: {n} {o[k[q]]:.2f} m outside, at {R.where(*(p[k[q]] + [t.x, t.z]))}", key=lambda q: (i, j, n))
    a = np.concatenate([X, W[:, :2], W[:, 2:4]]); o = np.maximum(-a.min(1), a.max(1) - TILE) if len(a) else np.zeros(0); k = np.nonzero(o > over)[0]; F.add("reach outside the tile within `overhang`", len(a), o[k], lambda q: f"{nm}: {o[k[q]]:.1f} m outside, overhang says {over:.0f}, at {R.where(*(a[k[q]] + [t.x, t.z]))}", key=lambda q: (i, j)); F.total(reach=0)
    for n, p in pts.items():                                        # how much lies within 12 m of the tile's own outline: 3.3 % if nothing went missing there
        if n in ("buildings", "trees", "lamps") and len(p): q = np.asarray(p); m = np.minimum(q.min(1), (TILE - q).min(1)); F.total(**{n: len(q), n + "_rim": int((m < 12).sum())})
    F.total(solids=len(t.solids), signals=len(t.signals), signs=len(t.signs), walls=len(W), deck_triangles=len(I), surface_triangles=len(f), tinted_tiles=int(len(t.tint) > 0), **{f"surface_{k}": int(v) for k, v in enumerate(np.bincount(t.surface.ravel(), minlength=8))})
    # buildings
    if len(B):
        v0, n = B[:, 0].astype(int), B[:, 1].astype(int); at = np.repeat(np.arange(len(B)), n); k = np.concatenate([np.arange(a, a + b) for a, b in zip(v0, n)]); nx = np.concatenate([np.r_[np.arange(a + 1, a + b), a] for a, b in zip(v0, n)]); area = np.bincount(at, X[k, 0] * X[nx, 1] - X[nx, 0] * X[k, 1], len(B)) / 2
        w = {"fewer than 3 corners": n < 3, "not counter-clockwise or empty": area >= -1, "height": (B[:, 3] < 1.5) | (B[:, 3] > 260), "kind": B[:, 4] > 4, "roof form": (B[:, 6] > 5) | (B[:, 7] < 0) | (B[:, 7] > 60), "roof needs four corners": np.isin(B[:, 6], (2, 3, 4)) & (n != 4), "roof over a crooked outline": np.isin(B[:, 6], (2, 3, 4)) & (n == 4) & (_crooked(X, v0) > .1), "seed": (B[:, 5] < 0) | (B[:, 5] > 1), "colour": (B[:, 8:].max(1) > 0xffffff) | (B[:, 8:].min(1) < -1)}
        for why, m in w.items(): q = np.nonzero(m)[0]; F.add("buildings well formed", len(B) if why == "kind" else 0, np.ones(len(q)), lambda k: f"{why}: {B[q[k], 1:8].round(2).tolist()} at {R.where(*(cen[q[k]] + [t.x, t.z]))}", key=lambda k: (i, j, why))
    return True


def _centroids(B, X):
    if not len(B): return np.zeros((0, 2))
    from cut import _centroid
    return np.array([_centroid(X[int(a):int(a + n)]) for a, n in B[:, :2]])


def _crooked(X, v0):
    """How far four corners from v0 on are from a rectangle: metres between the middles of the diagonals, or that a corner of 90 degrees would lie elsewhere."""
    a, b, c, d = (X[np.minimum(v0 + k, len(X) - 1)].astype(float) for k in range(4)); u, v = b - a, d - a; return np.maximum(np.hypot(*((a + c - b - d) / 2).T), np.abs((u * v).sum(1)) / np.maximum(np.maximum(np.hypot(*u.T), np.hypot(*v.T)), .1))


def check_surface(F, R, M, t, S):
    """Drapes against the raster, and roads against both. S = samples on the ground of this tile, at the middle of a road."""
    g = t.surface; same = np.zeros_like(g, bool); same[1:-1, 1:-1] = np.all([g[1:-1, 1:-1] == g[1 + a:NS - 1 + a, 1 + b:NS - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0); rng = np.random.default_rng(t.i * 100 + t.j); a, b = rng.integers(0, NS, (2, 6000)); a, b = a[same[a, b]], b[same[a, b]]
    x, z = t.x + b * 2 + 1., t.z + a * 2 + 1.; m = M.layers_near(t, None, x, z); want = np.zeros(len(x), int)
    for l, n in enumerate(LAYERS):
        if n in pack.SURFACE_OF: want[(m >> l & 1) > 0] = pack.SURFACE_OF[n]
    k = np.nonzero(want != g[a, b])[0]; F.add("surface raster agrees with the drapes", len(x), np.ones(len(k)), lambda q: f"raster {g[a[k[q]], b[k[q]]]}, drape {want[k[q]]} at {R.where(x[k[q]], z[k[q]])}", key=lambda q: (t.i, t.j, want[k[q]]))
    e, x, z = S
    if not len(e): return
    m = M.layers_near(t, None, x, z); r = g[np.clip(((z - t.z) // 2).astype(int), 0, NS - 1), np.clip(((x - t.x) // 2).astype(int), 0, NS - 1)]; road = (m >> LAYERS.index("road") & 1 | m >> LAYERS.index("highway") & 1 | m >> LAYERS.index("gravel") & 1) > 0
    k = np.nonzero(~road | (r != 1))[0]; F.add("road surface under every centreline", len(e), np.ones(len(k)), lambda q: f"{R.name(e[k[q]])} at x={x[k[q]]:.0f} z={z[k[q]]:.0f}: {'nothing drawn' if not road[k[q]] else 'drawn'}, raster says {r[k[q]]}", key=lambda q: e[k[q]])
    un = (R.W.edge["flags"][e] & 8) > 0; gr = (m >> LAYERS.index("gravel") & 1) > (m >> LAYERS.index("road") & 1 | m >> LAYERS.index("highway") & 1); k = np.nonzero(road & (un != gr))[0]; k = k[[not R.crossed(e[q], x[q], z[q]) for q in k]] if len(k) else k; F.add("gravel exactly on unpaved roads", int(road.sum()), np.ones(len(k)), lambda q: f"{R.name(e[k[q]])} at x={x[k[q]]:.0f} z={z[k[q]]:.0f} is {'unpaved but drawn as asphalt' if un[k[q]] else 'paved but drawn as gravel'}", key=lambda q: e[k[q]])


def check_block(F, R, src, bi, bj, want, dem):
    """All checks of the tiles `want` in the block that starts at tile (bi, bj). Tiles around it are loaded too; whatever is looked at counts where it lies."""
    n = src.block; M = Area(src, bi - 1, bj - 1, n + 2, n + 2); W = R.W; own = np.zeros((WNZ + 2, WNX + 2), bool); mine = [q for q in want if q in M.tiles]; lost = [q for q in want if q not in M.tiles]
    F.add("files present, right size, same build", 0, np.ones(len(lost)), lambda k: "t_%d_%d.bin.gz: " % lost[k] + src.broken.get(lost[k], "cannot be read"))
    for i, j in list(mine):
        if check_tile(F, R, M.tiles[i, j], W.hdr["overhang"]): own[j + 1, i + 1] = True
        else: mine.remove((i, j)); M.tiles.pop((i, j))
    inown = lambda x, z: own[np.clip(np.floor((z - WZ0) / TILE).astype(int), -1, WNZ) + 1, np.clip(np.floor((x - WX0) / TILE).astype(int), -1, WNX) + 1]
    for i, j in mine: check_seams(F, R, M, i, j)
    box = WX0 + bi * TILE, WZ0 + bj * TILE, WX0 + (bi + n) * TILE, WZ0 + (bj + n) * TILE; es = R.near(box[0] - 20, box[1] - 20, box[2] + 20, box[3] + 20); P, I = M.deck; Dt = M._dt
    # drive every road: middle and +-40 % of the width every 2 m, following the level
    e, t, q, d = R.along(es, 2); X = np.concatenate([np.column_stack([q[:, 0] - d[:, 1] * o * W.edge["width"][e], q[:, 2] + d[:, 0] * o * W.edge["width"][e]]) for o in (0, -.4, .4)]); O = np.repeat([0, -.4, .4], len(e)); I_, SG, Y = np.tile(e, 3), np.tile(t, 3), np.tile(q[:, 1], 3); k = inown(*X.T); X, O, I_, SG, Y = X[k], O[k], I_[k], SG[k], Y[k]
    ter = M.terrain(*X.T); k = np.isfinite(ter); X, O, I_, SG, Y, ter = X[k], O[k], I_[k], SG[k], Y[k], ter[k]; y, on = M.ground(*X.T, Y + STEP_UP); er = y - Y; a0, a1, back = W.edge["a"][I_], W.edge["b"][I_], R.len[I_] - SG
    lip = (R.deg[a0] == 1) & (SG < 1.5) | (R.deg[a1] == 1) & (back < 1.5); nearj = R.bend[a0] & (SG < R.rad[a0] * 1.6 + 6) | R.bend[a1] & (back < R.rad[a1] * 1.6 + 6); DK = (W.edge["flags"][I_] & 2 > 0) & on & (ter < y - .07)                   # the first metres of a deck lie on the ground and count as ground
    for nm, m in (("deck centreline within 5 cm", DK & (O == 0)), ("deck sides +-40% within 5 cm", DK & (O != 0) & ~nearj), ("ground and seated deck centreline within 10 cm", ~DK & (O == 0)), ("ground and seated deck sides +-40% within 10 cm", ~DK & (O != 0) & ~nearj), ("sides inside junctions within 60 cm", (O != 0) & nearj)):
        k = np.nonzero(m & ~lip)[0]; b = k[np.abs(er[k]) > CHECKS[nm]]; F.add(nm, len(k), er[b], lambda q: f"{R.name(I_[b[q]])} at x={X[b[q], 0]:.0f} z={X[b[q], 1]:.0f} side {O[b[q]]:+.1f}: {er[b[q]]:+.2f} m (graph y {Y[b[q]]:.1f}, deck={int(DK[b[q]])}, near junction={bool(nearj[b[q]])})", dist=er[k], key=lambda q: I_[b[q]])
    F.total(road_m=int(np.round(R.len[es] @ inown(*((R.lo[es] + R.hi[es]) / 2).T)))); ground = (O == 0) & ~on & ~lip
    for i, j in mine: k = np.nonzero(ground & (X[:, 0] >= M.tiles[i, j].x) & (X[:, 0] < M.tiles[i, j].x + TILE) & (X[:, 1] >= M.tiles[i, j].z) & (X[:, 1] < M.tiles[i, j].z + TILE))[0]; check_surface(F, R, M, M.tiles[i, j], (I_[k], X[k, 0], X[k, 1]))
    wet = M.landcover == 3; from scipy.ndimage import maximum_filter; lev = maximum_filter(np.where(wet & np.isfinite(M.T), M.T, -1e3), 5); k = np.nonzero(ground)[0]; up = lev[np.round((X[k, 1] - M.z0) / CELL).astype(int) + 1, np.round((X[k, 0] - M.x0) / CELL).astype(int) + 1] - Y[k]; b = np.nonzero(up > .3)[0]
    F.add("roads above the water beside them", len(k), up[b], lambda q: f"{R.name(I_[k[b[q]]])} at x={X[k[b[q]], 0]:.0f} z={X[k[b[q]], 1]:.0f}: {up[b[q]]:.1f} m below water within 12 m", key=lambda q: I_[k[b[q]]])
    # smoothness of the driven surface: height jump between samples 25 cm apart, beyond what the grade explains
    for part in np.array_split(es, max(1, int(R.len[es].sum() // 60000))):
        if not len(part): continue
        e, t, q, d = R.along(part, .25); w = W.edge["width"][e]; dead = (R.deg[W.edge["a"][e]] == 1) & (t < 8) | (R.deg[W.edge["b"][e]] == 1) & (R.len[e] - t < 8)
        for o in (0, -.35, .35):
            x = np.column_stack([q[:, 0] - d[:, 1] * o * w, q[:, 2] + d[:, 0] * o * w]); k = np.nonzero(inown(*x.T) & ~dead)[0]; ter = M.terrain(*x[k].T); f = np.isfinite(ter); k = k[f]; ter = ter[f]
            if len(k) < 2: continue
            x, y0, ei = x[k], q[k, 1], e[k]; y, on = M.ground(*x.T, y0 + STEP_UP); same = (np.diff(k) == 1) & (ei[1:] == ei[:-1]) & (np.hypot(*np.diff(x, axis=0).T) < .6); dy = np.diff(y); sw = same & (on[1:] != on[:-1]); jj = np.abs(dy - np.diff(y0))
            s = np.nonzero(sw)[0]; b = s[jj[s] >= .03]; F.add("step where a deck meets the ground under 3 cm", len(s), jj[b], lambda c: f"{R.name(ei[b[c]])} at x={x[b[c], 0]:.0f} z={x[b[c], 1]:.0f} side {o:+.2f}: {jj[b[c]]:.3f} m beyond the slope", dist=jj[s], key=lambda c: ei[b[c]])
            s = np.nonzero(same & ~sw)[0]; b2 = s[np.abs(dy[s]) >= .08]; F.add("no steps anywhere on the way", len(s), dy[b2], lambda c: f"{R.name(ei[b2[c]])} at x={x[b2[c], 0]:.0f} z={x[b2[c], 1]:.0f} side {o:+.2f}: {dy[b2[c]]:+.3f} m in 25 cm", dist=dy[s], key=lambda c: ei[b2[c]])
            p, hh = M.deck_hits(*x.T); up = hh - y[p] - 1.; m = up > -.65; clr = np.full(len(x), np.inf); np.minimum.at(clr, p[m], up[m]); b3 = np.nonzero(clr < 5)[0]; F.add("clear height under decks >= 5 m (1 m slab)", int(np.isfinite(clr).sum()), 5 - clr[b3], lambda c: f"{R.name(ei[b3[c]])} at x={x[b3[c], 0]:.0f} z={x[b3[c], 1]:.0f} side {o:+.2f}: {clr[b3[c]]:.2f} m", key=lambda c: ei[b3[c]])
    check_decks(F, R, M, mine, inown)
    check_lanes(F, R, M, box, inown)
    check_places(F, R, M, inown)
    check_controls(F, R, M, box, inown)
    if dem: check_dem(F, R, M, mine)


def check_decks(F, R, M, mine, inown):
    P, I = M.deck
    if not len(I): return
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree
    A, B, C = (P[I[:, k]] for k in range(3)); c = np.concatenate([(A + B + C) / 3, (A + B) / 2, P]); c = c[inown(c[:, 0], c[:, 2])]; po = M.terrain(c[:, 0], c[:, 2]) - c[:, 1]; k = np.nonzero(po > .001)[0]; F.add("terrain never above a deck", len(c), po[k], lambda q: f"{po[k[q]]:.2f} m at {R.where(c[k[q], 0], c[k[q], 2])}", key=lambda q: tuple(c[k[q], [0, 2]] // 40))
    # pinholes: open mesh edges that close into a small loop
    u, inv = np.unique(np.round(P * 256).astype(np.int64), axis=0, return_inverse=True); T = inv.ravel()[I]; ed = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); ed, cnt = np.unique(ed, axis=0, return_counts=True); ed = ed[cnt == 1]
    _, lab = connected_components(coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), (len(u), len(u))), False); per = np.bincount(lab[ed[:, 0]], np.hypot(*(u[ed[:, 0]] - u[ed[:, 1]])[:, [0, 2]].T) / 256); at = np.zeros((len(per), 3)); at[lab[ed[:, 0]]] = u[ed[:, 0]] / 256
    pin = np.nonzero((per > 0) & (per < 10) & inown(at[:, 0], at[:, 2]))[0]; F.add("no pinholes in decks", int(((per > 0) & inown(at[:, 0], at[:, 2])).sum()), per[pin], lambda k: f"loop {per[pin[k]]:.2f} m long at {R.where(at[pin[k], 0], at[pin[k], 2])}")
    # outline flags against the joined mesh: a missing neighbour is a crack, at a tile line it means that a piece got lost
    w = np.unique(np.round(P * [50, 20, 50]).astype(np.int64), axis=0, return_inverse=True)[1].ravel()[I]; a, b = w.ravel(), np.roll(w, -1, 1).ravel(); n = len(P); lone = ~np.isin(a * n + b, b * n + a); side = (np.concatenate([t.deckSide for t in M.tiles.values()])[:, None] >> np.arange(3) & 1).ravel() > 0
    va, vb = P[I.ravel()], P[np.roll(I, -1, 1).ravel()]; m = (va + vb) / 2; k = np.nonzero((lone != side) & inown(m[:, 0], m[:, 2]))[0]
    if len(k):                                                      # rounding may split what belongs together: look once more within 3 cm
        k2 = k[lone[k]]; near = cKDTree(m).query_ball_point(m[k2], .03); fine = np.array([any(np.abs(va[o] - vb[q]).max() < .05 and np.abs(vb[o] - va[q]).max() < .05 for o in l if o != q) for q, l in zip(k2, near)], bool); k = np.setdiff1d(k, k2[fine])
    def leaves(q):                                                  # the deck goes on into a tile that is not there: reported with the tiles, not a hole
        for c, o in ((0, WX0), (2, WZ0)):
            u = (np.array([va[q, c], vb[q, c]]) - o) / TILE; r = int(np.round(u[0]))
            if np.abs(u - r).max() * TILE < .02: v = int(np.floor((m[q, 2 - c] - (WZ0 if c == 0 else WX0)) / TILE)); return any(((g, v) if c == 0 else (v, g)) not in M.tiles for g in (r - 1, r))
        return False
    k = k[[not (lone[q] and leaves(q)) for q in k]] if len(k) else k
    on = int(inown(m[:, 0], m[:, 2]).sum()); h = lone[k]; say = lambda s, w: lambda q: f"{w}, {np.hypot(*(va[s[q]] - vb[s[q]])[[0, 2]]):.1f} m, at {R.where(m[s[q], 0], m[s[q], 2])}"; key = lambda s: lambda q: tuple(m[s[q], [0, 2]] // 40)
    F.add("decks continuous, also across tile lines", on, np.ones(h.sum()), say(k[h], "hole or crack: open edge that is not marked as outline"), key=key(k[h])); F.add("no deck outline flags inside a deck", on, np.ones((~h).sum()), say(k[~h], "marked as outline"), key=key(k[~h]))
    ti = np.repeat(np.arange(len(M.tiles)), [len(t.deckPos) for t in M.tiles.values()]); N = np.concatenate([t.deckN for t in M.tiles.values()]) / 32767; g = inv.ravel(); o = np.lexsort((ti, g)); q = np.nonzero((g[o][1:] == g[o][:-1]) & (ti[o][1:] != ti[o][:-1]))[0]; p, r = o[q], o[q + 1]; k = np.nonzero(inown(P[p, 0], P[p, 2]) & (np.abs(N[p] - N[r]).max(1) > .02))[0]
    F.add("decks continuous, also across tile lines", 0, np.abs(N[p] - N[r]).max(1)[k], lambda s: f"normals differ by {np.abs(N[p[k[s]]] - N[r[k[s]]]).max():.2f} at {R.where(P[p[k[s]], 0], P[p[k[s]], 2])}", key=lambda s: tuple(P[p[k[s]], [0, 2]] // 40))
    Q, J = M.join("deckPaintPos"), M.index("deckPaintIdx", "deckPaintPos")
    if len(J):
        c = Q[J].mean(1); c = c[inown(c[:, 0], c[:, 2])]; p, hh = M.deck_hits(c[:, 0], c[:, 2]); g = np.full(len(c), 99.); d = c[p, 1] - hh; np.minimum.at(g, p, np.abs(d - .03)); k = np.nonzero(g > .15)[0]
        F.add("deck paint lies on the deck", len(c), g[k], lambda q: f"{'no deck under it' if g[k[q]] > 90 else f'{g[k[q]]:.2f} m off'} at {R.where(c[k[q], 0], c[k[q], 2])}", key=lambda q: tuple(c[k[q], [0, 2]] // 40))


def check_lanes(F, R, M, box, inown):
    """Nothing solid where cars drive."""
    import shapely
    e, a, b, quad, y = strips(R, box[0], box[1], box[2], box[3]); mid = (a + b) / 2; k = inown(*mid.T); e, a, b, quad, y, mid = e[k], a[k], b[k], quad[k], y[k], mid[k]
    if not len(e): return
    W = M.join("walls"); info, X = M.bld; nw = len(W)
    if len(info):
        v0, n = info[:, 0].astype(int), info[:, 1].astype(int); at = np.repeat(np.arange(len(info)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); p, q = X[v0[at] + k], X[v0[at] + (k + 1) % n[at]]; W = np.vstack([W, np.column_stack([p, q, info[at, 2], info[at, 2] + info[at, 3], np.zeros((len(at), 2))])])
    hull = shapely.convex_hull(shapely.linestrings(quad)); qa, wb = shapely.STRtree(shapely.linestrings(W[:, :4].reshape(-1, 2, 2))).query(hull, predicate="intersects"); k = np.nonzero((W[wb, 4] < y[qa] + 1.6) & (W[wb, 5] > y[qa] + .25))[0]; qa, wb = qa[k], wb[k]; kind = np.where(wb >= nw, 4, W[wb, 6]).astype(int)
    F.add("no wall or building inside a driving lane", len(W), np.ones(len(qa)), lambda q: f"{R.name(e[qa[q]])} at x={mid[qa[q], 0]:.0f} z={mid[qa[q], 1]:.0f} y {y[qa[q]]:.1f}: {['pier/abutment', 'barrier', 'boundary', 'ramp', 'building'][kind[q]]} y {W[wb[q], 4]:.1f}..{W[wb[q], 5]:.1f}", key=lambda q: (e[qa[q]], kind[q]))
    line = shapely.linestrings(np.stack([a, b], 1)); tree = shapely.STRtree(line); hw = R.W.edge["width"][e] / 2; T = M.join("treeXZ"); S = M.join("solids"); S = S[S[:, 0] != 3]; S = S[S[:, 6] > .15]; B = M.join("solids"); B = B[B[:, 0] == 3]
    things = [("tree", T, M.terrain(*T.T) if len(T) else np.zeros(0), .15), ("solid", S[:, [1, 3]], S[:, 2], np.minimum(S[:, 5], S[:, 7]) / 2), ("beam", (B[:, [1, 3]] + B[:, [5, 7]]) / 2, (B[:, 2] + B[:, 6]) / 2, 0), ("foot of a beam", np.vstack([B[:, [1, 3]], B[:, [5, 7]]]), np.r_[B[:, 2], B[:, 6]], 0)] + [(n[:-1], (v := M.join(n))[:, [0, 2]], v[:, 1], 0) for n in ("lamps", "signals", "signs")]
    for n, p, py, r in things:
        if not len(p): continue
        r0 = r
        pi, si = tree.query(shapely.points(p), predicate="dwithin", distance=float(hw.max() + 3)); r = np.broadcast_to(r, len(p)); d = shapely.distance(shapely.points(p[pi]), line[si]) - r[pi]; lvl = np.abs(py[pi] - y[si]) < 3
        for nm, lim in (("no tree, lamp, signal or solid inside a driving lane", .7), ("props off the roads", .97)):
            k = np.nonzero(lvl & (d < hw[si] * lim))[0]; k = k[np.unique(pi[k], return_index=True)[1]]; F.add(nm, len(p), (hw[si] - d)[k], lambda q: f"{n} {max(d[k[q]], 0):.1f} m from the middle of {R.name(e[si[k[q]]])} ({2 * hw[si[k[q]]]:.1f} m wide) at x={p[pi[k[q]], 0]:.0f} z={p[pi[k[q]], 1]:.0f}", key=lambda q: (n, e[si[k[q]]]))
        # and off everything that is drawn as a road, also where the graph has none: tracks, corners, the last metres of the map
        k = np.nonzero(inown(*p.T) & (np.abs(py - M.terrain(*p.T)) < 2))[0]
        if n == "beam" or not len(k): continue
        a = np.arange(8) * np.pi / 4; c = np.concatenate([p[k]] + [p[k] + np.outer(np.broadcast_to(np.maximum(r0, .1), len(p))[k], [np.cos(q), np.sin(q)]) for q in a]); on = (M.layers(*c.T) & sum(1 << LAYERS.index(q) for q in ("road", "highway", "gravel")) > 0).reshape(9, -1).any(0); b = k[on]
        F.add("nothing stands on a road surface", len(k), np.ones(len(b)), lambda q: f"{n} at {R.where(*p[b[q]])}", key=lambda q: tuple(p[b[q]] // 8))


def check_places(F, R, M, inown):
    """Houses and trees on their ground, and nothing stored in two tiles."""
    info, X = M.bld; ti = lambda name: np.repeat(np.arange(len(M.tiles)), [len(getattr(t, name)) for t in M.tiles.values()])
    if len(info):
        v0, n = info[:, 0].astype(int), info[:, 1].astype(int); at = np.repeat(np.arange(len(info)), n); k_ = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); p, q = X[v0[at] + k_], X[v0[at] + (k_ + 1) % n[at]]; c = np.column_stack([np.bincount(at, p[:, k]) / n for k in (0, 1)]); low = np.full(len(info), np.inf)
        high, on = np.full(len(info), -np.inf), np.zeros(len(info), bool); hard = sum(1 << LAYERS.index(l) for l in ("road", "highway", "gravel", "sidewalk")); mine = inown(*c.T)
        for f in (0, .5):
            g = p + (q - p) * f; y = M.terrain(*g.T); np.minimum.at(low, at, np.nan_to_num(y, nan=1e9)); np.maximum.at(high, at, np.nan_to_num(y, nan=-1e9)); w = np.nonzero(mine[at])[0]; g = g[w]; on[at[w[(M.layers(*g.T) & hard) > 0]]] = True; on[at[w[M.deck_hits(*g.T)[0]]]] = True
        k = np.nonzero(mine & on)[0]; F.add("buildings off roads, sidewalks and decks", int(mine.sum()), np.ones(len(k)), lambda s: f"at {R.where(*c[k[s]])}, height {info[k[s], 3]:.0f} m", key=lambda s: tuple(c[k[s]] // 100))
        ok = mine & (low < 1e8); top = info[:, 2] + info[:, 3]; d = np.where(info[:, 2] - low > .05, info[:, 2] - low, np.where(info[:, 2] - low < -4, info[:, 2] - low, np.minimum(top + info[:, 7] - high - 1.5, 0))); m = np.nonzero(ok & (d != 0))[0]; F.add("buildings stand on the ground", int(ok.sum()), d[m], lambda s: f"{'floats' if d[m[s]] > 0 else 'sunk'} {abs(d[m[s]]):.1f} m at {R.where(*c[m[s]])}", key=lambda s: tuple(c[m[s]] // 200))
        import shapely
        G = shapely.polygons(shapely.linearrings(X[v0[at] + k_], indices=at)); area = shapely.area(G); S = M.join("solids"); S = S[(S[:, 0] == 1) & (S[:, 5] >= 3) & (S[:, 6] > 3)]; tree = shapely.STRtree(G); i, j = tree.query(shapely.buffer(G, -.2), predicate="intersects"); w = (i < j) & (info[i, 5] != info[j, 5]); i, j = i[w], j[w]; both = shapely.area(shapely.intersection(G[i], G[j])) / np.minimum(area[i], area[j])
        a, b = tree.query(shapely.points(S[:, [1, 3]]), predicate="intersects"); two = np.concatenate([c[i[both > .5]], c[b]]); two = two[inown(*two.T)]; F.add("nothing stands twice in one place", int(mine.sum()), np.ones(len(two)), lambda s: f"two buildings, or one and a tank, at {R.where(*two[s])}", key=lambda s: tuple(two[s] // 20))
    else: c = np.zeros((0, 2))
    W = M.join("walls"); W = W[:, :6]; sets = dict(building=(c, ti("bldInfo")), tree=(M.join("treeXZ"), ti("treeXZ")), lamp=(M.join("lamps"), ti("lamps")), signal=(M.join("signals"), ti("signals")), sign=(M.join("signs"), ti("signs")), wall=(W, ti("walls")), pier=(M.join("piers"), ti("piers")), solid=(M.join("solids"), ti("solids")))
    for nm, (p, i) in sets.items():
        if not len(p): continue
        q = np.round(p * 32).astype(np.int64); u, g = np.unique(q, axis=0, return_inverse=True); g = g.ravel(); o = np.lexsort((i, g)); m = np.nonzero((g[o][1:] == g[o][:-1]) & (i[o][1:] != i[o][:-1]))[0]; z = {"wall": 1, "building": 1, "tree": 1, "pier": 1, "solid": 3}.get(nm, 2); a = 1 if nm == "solid" else 0; r = p[o[m]]; r = r[inown(r[:, a], r[:, z])] if len(r) else r
        F.add("stored only once", len(p), np.ones(len(r)), lambda k: f"{nm} in two tiles at {R.where(r[k][a], r[k][z])}", key=lambda k: (nm, tuple(r[k][[a, z]] // 200)))
    T, h = M.join("treeXZ"), np.concatenate([t.treeInfo for t in M.tiles.values()] or [np.zeros((0, 4))])[:, 0] / 4.; k = np.nonzero(inown(*T.T))[0] if len(T) else []
    if len(k):
        T, h = T[k], h[k]; g = M.terrain(*T.T); p, y = M.deck_hits(*T.T); m = np.nonzero((y > g[p]) & (y < g[p] + h[p]))[0]; F.add("trees below the bridges", len(T), (g[p] + h[p] - y)[m], lambda q: f"{h[p[m[q]]]:.0f} m tree {(g[p] + h[p] - y)[m[q]]:.1f} m through the deck at {R.where(*T[p[m[q]]])}", key=lambda q: tuple(T[p[m[q]]] // 40))


def check_controls(F, R, M, box, inown):
    """Signs and traffic lights against the road graph alone, without asking where they came from."""
    import shapely
    from scipy.spatial import cKDTree
    W = R.W; E = W.edge; N = W.nodes[:, [0, 2]]; S, L = M.join("signs"), M.join("signals"); T, I = M.join("treeXZ"), np.concatenate([t.treeInfo for t in M.tiles.values()] or [np.zeros((0, 4))]).astype(float); near = cKDTree(N); cross = R.deg > 2
    rim = shapely.union_all([shapely.LinearRing(np.array(r).reshape(-1, 2)) for r in W.hdr["edge"]]); k = np.nonzero(inown(S[:, 0], S[:, 2]) & (shapely.distance(shapely.points(S[:, [0, 2]]), rim) > 40))[0] if len(S) else []      # at the rim of the pack the junction may be outside
    if len(k):
        S = S[k]; e, t, q, d = R.along(R.near(box[0] - 60, box[1] - 60, box[2] + 60, box[3] + 60), 1); road = cKDTree(q[:, [0, 2]]); f = -np.column_stack([np.sin(S[:, 3]), np.cos(S[:, 3])]); y = M.terrain(S[:, 0], S[:, 2]); bad, line = [], []                # f = the way the driver goes
        for n, (p, g) in enumerate(zip(S[:, [0, 2]], f)):
            c = np.array(road.query_ball_point(p, 24)); r = p - q[c][:, [0, 2]] if len(c) else np.zeros((0, 2)); along = (d[c] * g).sum(1) if len(c) else np.zeros(0); side = r @ [-g[1], g[0]]; hw = E["width"][e[c]] / 2 if len(c) else side       # right of the driver, no further off than a road's edge and a verge
            m = (np.abs(along) > .7) & (np.abs(r @ g) < 1) & (side > hw * .8) & (side < hw + 8) & (np.abs(q[c, 1] - S[n, 1]) < 2.5) & ((along > 0) | (E["flags"][e[c]] & 1 == 0)) if len(c) else np.zeros(0, bool)
            w = near.query_ball_point(p + g * 18, 26); ahead = [v for v in w if cross[v] and (N[v] - p) @ g > -2 and abs((N[v] - p) @ [-g[1], g[0]]) < 16]
            if abs(S[n, 1] - y[n]) > .1: bad.append((n, f"{S[n, 1] - y[n]:+.1f} m off the ground"))
            elif not m.any(): bad.append((n, "no road to the left of it on which traffic comes that way"))
            elif not ahead and not (cross[v := np.where(along > 0, E["b"][e[c]], E["a"][e[c]])[m]] & (np.hypot(*(N[v] - p).T) < 40)).any(): bad.append((n, "no junction ahead"))      # or, round a bend, where its road ends
            if m.any() and S[n, 4] < 3:
                b = c[m][np.argmin(side[m])]; line.append((n, b, E["width"][e[b]] / 2, e[b]))
        F.add("signs stand on the ground beside the road and face the driver they stop", len(S), np.ones(len(bad)), lambda q: f"{bad[q][1]}: {R.where(S[bad[q][0], 0], S[bad[q][0], 2])}", key=lambda q: bad[q][0])
        # crowns as the game draws them: an egg from a quarter of the height up, a cone from the ground, a bush
        q = S[:, [0, 2]]; hid = np.zeros(len(S)); tree = cKDTree(T) if len(T) else None
        for back in (0, 5, 10):                                  # at the sign, and where the driver looks past to see it
            x = q - f * back - np.column_stack([-f[:, 1], f[:, 0]]) * back * 3 / 16; g = M.terrain(*x.T)
            for n, c in enumerate(tree.query_ball_point(x, 14) if tree else []):
                if not c: continue
                h, r, kind = I[c, 0] / 4, I[c, 1] / 10, I[c, 2]; u = 2.2 + np.nan_to_num(g[n] - M.terrain(*T[c].T)); lo = np.where(kind == 0, h / 4, 0); v = np.clip((u - lo) / np.maximum(h - lo, .1), 0, 1); w = np.where(kind == 1, r * (1 - v), r * np.sqrt(np.maximum(1 - (2 * v - 1) ** 2, 0))); hid[n] = max(hid[n], (w - np.hypot(*(T[c] - x[n]).T)).max())
        k = np.nonzero(hid > .15)[0]; F.add("nothing hides a sign", len(S), hid[k], lambda q: f"{hid[k[q]]:.1f} m of a tree before the sign at {R.where(S[k[q], 0], S[k[q], 2])}", key=lambda q: k[q])
        paved = [l for l in line if not E["flags"][l[3]] & 10]; miss = []                             # neither gravel nor bridge
        if paved:
            n, b, hw, _ = (np.array(v) for v in zip(*paved)); q, g = S[n][:, [0, 2]], f[n]; right = np.column_stack([-g[:, 1], g[:, 0]]); off = ((q - road.data[b]) * right).sum(1); s = np.arange(-6, 26, .25); hit = np.zeros(len(n), bool)
            for o in (.3, .5, .7): x = (q - right * (off - hw * o)[:, None])[:, None] + g[:, None] * s[None, :, None]; hit |= (M.layers(*x.reshape(-1, 2).T) >> LAYERS.index("white") & 1).reshape(len(n), -1).any(1)
            miss = n[~hit]
        F.add("a line on the road before every stop sign", len(paved), np.ones(len(miss)), lambda q: R.where(S[miss[q], 0], S[miss[q], 2]), key=lambda q: miss[q])
    B, X = M.bld; q = np.concatenate([v[:, [0, 2]] for v in (S, L)]); q = q[inown(*q.T)] if len(q) else q
    if len(q): g = shapely.STRtree(shapely.polygons(shapely.linearrings(X[:, :2], indices=np.repeat(np.arange(len(B)), B[:, 1].astype(int)))) if len(B) else []); k = np.unique(g.query(shapely.points(q), predicate="within")[0]); F.add("no sign or traffic light inside a building", len(q), np.ones(len(k)), lambda v: R.where(*q[k[v]]), key=lambda v: k[v])
    lit = np.nonzero(W.node_flags & 1)[0]; a = lit[inown(*N[lit].T)] if len(lit) else lit; bad = []
    if len(a): far = cKDTree(L[:, [0, 2]]).query(N[a])[0] if len(L) else np.full(len(a), 99.); bad += [(float(v), f"lights in the road graph, no pole within 45 m: {R.where(*N[n])}") for v, n in zip(far, a) if v > 45]
    p = L[inown(L[:, 0], L[:, 2])][:, [0, 2]] if len(L) else L
    if len(p): far = cKDTree(N[lit]).query(p)[0] if len(lit) else np.full(len(p), 99.); bad += [(float(v), f"traffic light {v:.0f} m from any junction with lights: {R.where(*x)}") for v, x in zip(far, p) if v > 45]
    F.add("traffic lights stand where the road graph has them, and nowhere else", len(a) + len(p), [v for v, _ in bad], lambda q: bad[q][1], key=lambda q: q)


def check_dem(F, R, M, mine):
    from common import Dem
    from scipy.spatial import cKDTree
    D = Dem((M.x0, M.z0, M.x1, M.z1), 60); P = R.W.pts; P = P[(P[:, 0] > M.x0 - 40) & (P[:, 0] < M.x1 + 40) & (P[:, 2] > M.z0 - 40) & (P[:, 2] < M.z1 + 40)]; road = cKDTree(P[:, [0, 2]]) if len(P) else None
    for i, j in mine:
        t = M.tiles[i, j]; a = np.arange(0, NV, 2); X, Z = np.meshgrid(t.x + (a - 1) * CELL, t.z + (a - 1) * CELL); d = t.T[a][:, a] - D(X.ravel(), Z.ravel()).reshape(X.shape); F.dem += np.histogram(np.abs(d), np.r_[np.arange(2000) * .01, np.inf])[0]
        # far off, but only filled up or dug out as far as a road within 30 m, which itself leaves the ground there by over 5 m: a road over a ravine is an embankment, a road through a hill a cutting
        far = np.abs(d) > 15; made = np.zeros(d.shape, bool); q = np.argwhere(far)
        if len(q) and road:
            l, k = road.query(np.column_stack([X[far], Z[far]])); y = P[k, 1]; up = np.sign(d[far]); made[far] = (l < 30) & ((y - D(P[k, 0], P[k, 2])) * up > 5) & ((t.T[a][:, a][far] - y) * up < 1)
        for nm, m in (("terrain close to the elevation data (over 15 m off)", far & ~made), ("embankments and cuttings over 15 m", made), ("terrain close to the elevation data (over 5 m off)", (np.abs(d) > 5) & (np.abs(d) <= 15))): q = np.argwhere(m); F.add(nm, d.size, d[m], lambda k: f"{d[tuple(q[k])]:+.1f} m at {R.where(X[tuple(q[k])], Z[tuple(q[k])])}", key=lambda k: tuple(q[k] // 20))


def check_graph(F, R, src, want):
    """The road graph as a whole, and which files there are."""
    import shapely; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    W, E = R.W, R.W.edge; N = W.nodes; n = len(N); size = W.tile_size.astype(int); H = W.hdr; bad = []
    for j, i in np.argwhere(size > 0):
        f = f"t_{i}_{j}.bin.gz"; s = src.length(f)
        if s != size[j, i]: bad.append(f"{f}: {'missing' if s is None else f'{s} bytes'}, world.bin.gz says {size[j, i]}")
    bad += [f"{f}: not named in world.bin.gz" for f in src.names() if f.startswith("t_") and not size[tuple(int(v) for v in f[2:-7].split("_"))[::-1]]]; F.add("files present, right size, same build", int((size > 0).sum()) + 1, np.ones(len(bad)), lambda k: bad[k])
    have, inl = np.zeros((2, len(R.p2)), bool)
    for u in (-.01, .01):                                           # a point on a tile line stands on the edge of both tiles, one of them is enough
        for v in (-.01, .01): T = np.floor((R.p2 + [u, v] - [WX0, WZ0]) / TILE).astype(int); q = ((T >= 0) & (T < [WNX, WNZ])).all(1); inl |= q; have[q] |= size[T[q, 1], T[q, 0]] > 0
    out = (E["flags"] & 4) > 0; k = np.nonzero(~have & ~out[R.of])[0]
    F.add("tiles under every road inside the playable area", int((~out[R.of]).sum()), np.ones(len(k)), lambda q: f"{R.name(R.of[k[q]])} at x={R.p2[k[q], 0]:.0f} z={R.p2[k[q], 1]:.0f}: no tile", key=lambda q: R.of[k[q]]); F.total(graph_points_beyond_the_tiles=int((~have).sum()), graph_points_beyond_the_lattice=int((~inl).sum()))
    P = E["a"], E["b"]; w = {"sorted by a, then b": np.r_[False, (np.diff(P[0]) < 0) | (np.diff(P[0]) == 0) & (np.diff(P[1]) < 0)], "node index": np.maximum(*P) >= n, "name or class index": (E["name"] >= len(W.names)) | (E["cls"] >= len(W.classes)), "length under 0.5 m": R.len < .5, "width": (E["width"] < 3) | (E["width"] > 45), "lanes": (E["lanes"] < 1) | (E["lanes"] > 12), "speed": (E["speed"] < 3) | (E["speed"] > 45)}
    gap = np.zeros(R.n); np.maximum.at(gap, R.of[R.seg], R.sl); w["points over 60 m apart"] = gap > 60
    for why, m in w.items(): k = np.nonzero(m)[0]; F.add("graph well formed", R.n if why == "speed" else 0, np.ones(len(k)), lambda q: f"{why}: {R.name(k[q])}, {R.len[k[q]]:.1f} m, {E['width'][k[q]]:.1f} m wide, {E['lanes'][k[q]]} lanes, {E['speed'][k[q]]} m/s at x={R.p2[W.at[k[q]], 0]:.0f} z={R.p2[W.at[k[q]], 1]:.0f}", key=lambda q: (why, k[q]))
    g = lambda m: coo_matrix((np.ones(m.sum()), (P[0][m], P[1][m])), (n, n))
    for nm, m in (("everything", np.ones(R.n, bool)), ("inside the playable area", ~out)):
        c = connected_components(g(m), False)[1][P[0][m]]; b = np.bincount(c); big = b.argmax(); k = np.nonzero(m)[0][c != big]; F.add("graph connected", int(m.sum()), np.ones(len(k)), lambda q: f"{nm}: {R.name(k[q])} at x={R.p2[W.at[k[q]], 0]:.0f} z={R.p2[W.at[k[q]], 1]:.0f} is cut off", key=lambda q: (nm, c[c != big][q]))
    ring = shapely.union_all([shapely.make_valid(shapely.Polygon(np.array(r).reshape(-1, 2))) for r in H["edge"]]); shapely.prepare(ring); sm = (R.p2[R.seg] + R.p2[R.seg + 1]) / 2; ins = np.bincount(R.of[R.seg], shapely.contains_xy(ring, *sm.T) * R.sl, R.n); wrong = np.where(out, ins, R.len - ins); reach = np.zeros(n, bool); reach[np.r_[P[0][~out], P[1][~out]]] = True
    k = np.nonzero(((wrong > 60) & (wrong > .5 * R.len) | (wrong > 250)) & (~out | reach[P[0]] | reach[P[1]]))[0]                                                    # what can only be reached from outside is rightly flagged
    F.add("outside flag agrees with the ring", R.n, wrong[k], lambda q: f"{R.name(k[q])} at x={R.p2[W.at[k[q]], 0]:.0f} z={R.p2[W.at[k[q]], 1]:.0f}: flagged {'outside' if out[k[q]] else 'inside'}, but {wrong[k[q]]:.0f} of {R.len[k[q]]:.0f} m lie {'inside' if out[k[q]] else 'outside'}")
    # one-way traps. Where a road leaves the playable area the game turns the car round, so all those places count as joined
    rim = reach & (shapely.distance(shapely.points(N[:, [0, 2]]), shapely.boundary(ring)) < 30); rim[np.r_[P[0][out], P[1][out]]] = True; rim = np.nonzero(rim & reach)[0]; hub = np.full(len(rim), n); m = ~out; two = m & (E["flags"] & 1 == 0); G = coo_matrix((np.ones(m.sum() + two.sum() + 2 * len(rim)), (np.r_[P[0][m], P[1][two], rim, hub], np.r_[P[1][m], P[0][two], hub, rim])), (n + 1, n + 1)); c = connected_components(G, True, "strong")[1]; big = np.bincount(c[P[0][m]]).argmax(); k = np.nonzero(m & ((c[P[0]] != big) | (c[P[1]] != big)))[0]
    F.add("every place can be left again (one-way streets)", int(m.sum()), R.len[k], lambda q: f"{R.name(k[q])} at x={R.p2[W.at[k[q]], 0]:.0f} z={R.p2[W.at[k[q]], 1]:.0f}, {R.len[k[q]]:.0f} m", key=lambda q: (min(c[P[0][k[q]]], c[P[1][k[q]]])))
    # profiles
    y = W.pts[:, 1]; gr = np.diff(y)[R.seg] / np.maximum(R.sl, .5); q = np.nonzero(R.of[R.seg[1:]] == R.of[R.seg[:-1]])[0]; cv = -(gr[q + 1] - gr[q]) / np.maximum((R.sl[q] + R.sl[q + 1]) / 2, 1); es, ec = R.of[R.seg], R.of[R.seg[q]]; print("     class        km       max grade   takeoff samples at 60 m/s (v^2*k > 21)   sharpest crest 1/m")
    for c, cn in enumerate(W.classes):
        m, k = E["cls"][es] == c, E["cls"][ec] == c
        if not m.any(): continue
        a = np.abs(gr) * m; b = np.nonzero(a > GRADE[cn])[0]; F.add("grades", int(m.sum()), a[b], lambda s: f"{R.name(es[b[s]])} {a[b[s]] * 100:.1f}% (limit {GRADE[cn] * 100:.0f}%) at x={sm[b[s], 0]:.0f} z={sm[b[s], 1]:.0f}", key=lambda s: es[b[s]]); f = k & (cv * 3600 > 21); print(f"     {cn:12s}{R.len[E['cls'] == c].sum() / 1000:7.0f}     {a.max() * 100:5.1f}%      {int(f.sum()):7,d} of {int(k.sum()):9,d}                     {cv[k].max() if k.any() else 0:.4f}")
        if c == 0: s = np.nonzero(f)[0]; F.add("motorway crests keep the car down at 60 m/s", int(k.sum()), cv[s], lambda z: f"{R.name(ec[s[z]])} at x={R.p2[R.seg[q[s[z]]] + 1, 0]:.0f} z={R.p2[R.seg[q[s[z]]] + 1, 1]:.0f}", key=lambda z: ec[s[z]])
    print(f"     {n:,} nodes, {R.n:,} edges, {R.len.sum() / 1000:,.0f} km, {R.len[~out].sum() / 1000:,.0f} km of them inside the playable area ({ring.area / 1e6:,.0f} km2), {R.len[E['flags'] & 2 > 0].sum() / 1000:.1f} km on decks, {R.len[E['flags'] & 8 > 0].sum() / 1000:,.0f} km unpaved, {int(W.node_flags.sum())} signals, {len(H['places'])} places, {len(H['landmarks'])} landmarks")


def check_pack(F, src):
    """The built-in part: exactly the tiles of common.CITY, and the same bytes as in the folder if that is the same build."""
    want = {f"t_{i}_{j}.bin.gz" for a, b, ni, nj in CITY for i in range(a, a + ni) for j in range(b, b + nj)}; have = {f for f in src.files if f != "world.bin.gz"}; bad = [f"{f} missing" for f in sorted(want - have)] + [f"{f} does not belong there" for f in sorted(have - want)]
    if (MAP / "world.bin.gz").exists() and pack.World(MAP / "world.bin.gz").hdr["build"] == src.world.hdr["build"]: bad += [f"{f} differs from {MAP / f}" for f in sorted(have) if not (MAP / f).exists() or (MAP / f).read_bytes() != src.files[f]]
    F.add("pack holds the central tiles, byte for byte", len(want | have), np.ones(len(bad)), lambda k: bad[k])


def _job(a):
    F = Found(); t = time.time()
    try: check_block(F, ROADS, SRC, *a, dem=DEM)
    except Exception as ex:
        import traceback; F.add("files present, right size, same build", 0, [1], lambda k: f"block at tile {a[0]},{a[1]} could not be checked: {type(ex).__name__} {ex} {traceback.format_exc(limit=-2).splitlines()[-3:]}")
    return F.settle(a[:2]), a[:2], time.time() - t


class Files(Source):
    """A Source that keeps the last tiles, notes broken ones, and knows what lies on disk."""
    def __init__(s, path, block): super().__init__(path); s.block, s.kept, s.broken = block, {}, {}
    def length(s, f): return (len(s.files[f]) if f in s.files else None) if s.files is not None else (s.path / f).stat().st_size if (s.path / f).exists() else None
    def names(s): return list(s.files) if s.files is not None else [p.name for p in s.path.glob("*.bin.gz")]
    def tile(s, i, j):
        if not s.world.tile_size[j, i]: return None
        if (i, j) not in s.kept:
            while len(s.kept) > (s.block + 2) ** 2 * 1.5: s.kept.pop(next(iter(s.kept)))
            try: t = super().tile(i, j); assert t is None or t.hdr["build"] == s.world.hdr["build"], "other build"; assert t is None or (t.i, t.j) == (i, j), "wrong place"
            except Exception as ex: t = None; s.broken[i, j] = f"{type(ex).__name__} {ex}"
            s.kept[i, j] = t
        return s.kept[i, j]


def main(path, tiles=None, jobs=6, sample=0, lines=8, dem=True):
    global ROADS, SRC, DEM
    t0 = time.time(); src = Files(path, BLOCK); W = src.world; F = Found(); R = Roads(W); have = [(int(i), int(j)) for j, i in np.argwhere(W.tile_size > 0)]; print(f"{path}: build {W.hdr['build']}, {len(have)} tiles"); check_graph(F, R, src, have)
    if src.files is not None: check_pack(F, src)
    if tiles: i0, j0, ni, nj = tiles; have = [q for q in have if i0 <= q[0] < i0 + ni and j0 <= q[1] < j0 + nj]
    if sample and sample < len(have): have = [have[k] for k in np.random.default_rng(3).choice(len(have), sample, replace=False)]; src.block = 1
    by = {}
    for i, j in have: by.setdefault((i // src.block * src.block, j // src.block * src.block), []).append((i, j))
    R.where(0, 0); ROADS, SRC, DEM = R, src, dem and (CACHE / "dem.npy").exists(); slow = []; work = sorted(((*k, v) for k, v in by.items()), key=lambda q: -sum(int(W.tile_size[j, i]) for i, j in q[2]))
    with multiprocessing.get_context("fork").Pool(min(jobs, len(work)) or 1) as p:
        for f, at, dt in p.imap_unordered(_job, work): F.merge(f); slow.append((dt, at))
    c = F.count
    for n in ("buildings", "trees", "lamps"):
        if c.get(n): r = c[n + "_rim"] / c[n] / (1 - (1 - 24 / TILE) ** 2); F.add("nothing missing along tile lines", 1, [abs(1 - r)] if c[n] * .033 > 300 and not .8 < r < 1.25 else [], lambda k: f"{n}: {r:.2f} times the usual density within 12 m of tile lines")
    print(); fails = F.show(lines); print()
    if DEM and F.dem.sum(): q = np.cumsum(F.dem) / F.dem.sum(); print("     terrain against the elevation data: " + ", ".join(f"p{p:g} {np.searchsorted(q, p / 100) / 100:.2f} m" for p in (50, 90, 99, 99.9)))
    elif not DEM: print("     elevation data not checked" + ("" if not dem else ": tools/map/raw/cache is missing"))
    s = np.array([c.get(f"surface_{k}", 0) for k in range(8)], float); print("     surface share: " + ", ".join(f"{n} {v:.1%}" for n, v in zip(["grass", "road", "sidewalk", "parking", "water", "deck", "ramp", "path"], s / max(s.sum(), 1)) if v)); print("     " + ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in c.items() if not k.startswith("surface_") and not k.endswith("_rim") or k == "surface_triangles"))
    Z = W.tile_size.astype(int); z = Z[Z > 0]; w = len(src.raw("world.bin.gz")); print(f"     size: world {w / 1e6:.2f} MB, {len(z)} tiles {z.sum() / 1e6:.1f} MB, mean {z.sum() / max(len(z), 1) / 1e3:.0f} kB, largest " + ", ".join(f"{i},{j} {Z[j, i] / 1e3:.0f} kB" for j, i in sorted(np.argwhere(Z > 0).tolist(), key=lambda q: -Z[q[0], q[1]])[:4]))
    print(f"     {len(have)} tiles checked in {time.time() - t0:.0f} s, slowest block {max(slow)[1]} {max(slow)[0]:.0f} s" if slow else "     no tiles checked"); print(f"\n{'ALL HARD CHECKS PASS' if not fails else 'FAILED: ' + ', '.join(fails)}"); return bool(fails)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("map", nargs="?", default=str(MAP)); ap.add_argument("--pack"); ap.add_argument("--tiles"); ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--sample", type=int, default=0); ap.add_argument("--lines", type=int, default=8); ap.add_argument("--no-dem", action="store_true")
    a = ap.parse_args(); sys.exit(main(a.pack or a.map, tuple(map(int, a.tiles.split(","))) if a.tiles else None, a.jobs, a.sample, a.lines, not a.no_dem))
