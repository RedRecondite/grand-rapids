"""Lamps, signals and the simple bodies (pylons, water towers, silos, canopies, playgrounds) that make a place recognisable.

Every choice left to chance comes from `rnd` of a map position or an OSM id, so nothing depends on the block that happens to be built."""
import numpy as np, shapely, shapely.affinity
from scipy.spatial import cKDTree
from common import *
from county import controls
from ground import WALK, at_grid, metres
from terrain import raster, sample

STEEL, POLE, TANK, CONCRETE, SILO, WHITE, RED, WOOD = 0x9aa2a8, 0x6d5a45, 0xe4e8ea, 0xb9b7b0, 0xc9ccd0, 0xf0f0ec, 0x9c2f26, 0x7a5a3a


def rnd(k, salt=0):
    """A fixed number 0..1 for every integer key."""
    v = np.asarray(k, np.int64).astype(np.uint64) + np.uint64(salt * 0x9E3779B9 + 0x5851F42D4C957F2D & (1 << 64) - 1)
    for s, m in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)): v = (v ^ v >> np.uint64(s)) * np.uint64(m)
    return ((v ^ v >> np.uint64(31)) >> np.uint64(11)).astype(float) / (1 << 53)


def spot_key(P): return np.floor((P[:, 0] - WX0 + 5000) * 8).astype(np.int64) * (1 << 24) + np.floor((P[:, 1] - WZ0 + 5000) * 8).astype(np.int64)


def noise(x, z, size, salt=0):
    """Smooth random field 0..1 with patches of about `size` metres."""
    fx, fz = (x - WX0) / size, (z - WZ0) / size; i, j = np.floor(fx).astype(np.int64), np.floor(fz).astype(np.int64); u, v = fx - i, fz - j; u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v); f = lambda a, b: rnd((i + a) * 100003 + j + b, salt)
    return (f(0, 0) * (1 - u) + f(1, 0) * u) * (1 - v) + (f(0, 1) * (1 - u) + f(1, 1) * u) * v


class Taken:
    """Where nothing may stand: polygons, asked for many points at once."""
    def __init__(s, shapes): g = shapely.get_parts(np.concatenate([np.asarray(q, object).ravel() for q in shapes])); s.tree = shapely.STRtree(g[~shapely.is_empty(g)])
    def near(s, P, d):
        r = np.zeros(len(P), bool)
        if len(P): r[s.tree.query(shapely.points(P), predicate="dwithin", distance=d)[0]] = True
        return r
    def hit(s, g): return len(s.tree.query(g, predicate="intersects")) > 0
    def closer(s, G, d):
        """Which of the shapes G come closer than d to one of these."""
        r = np.zeros(len(G), bool); r[s.tree.query(G, predicate="dwithin", distance=d)[0]] = True; return r
    def away(s, P):
        """Metres from each point to the nearest shape."""
        r = np.full(len(P), np.inf)
        if len(P) and len(s.tree.geometries): (i, _), d = s.tree.query_nearest(shapely.points(P), return_distance=True, all_matches=False); r[i] = d
        return r


def ends(net, far=25.0):
    """The way ahead where a road leaves the map: nothing stands in line with it."""
    out = []
    for n in range(net.nn):
        if len(net.nodeedges[n]) != 1: continue
        (i, st), = net.nodeedges[n]; e = net.edges[i]; k = e.s0 if st else e.s0 + e.n; p = net.x[k]
        if WX0 + 60 < p[0] < WX1 - 60 and WZ0 + 60 < p[1] < WZ1 - 60: continue
        d = net.t[k] * (-1 if st else 1); r = np.array([-d[1], d[0]]) * net.w[k]; out.append(shapely.Polygon([p + r, p + r + d * far, p - r + d * far, p - r]))
    return np.array(out + [None], object)[:-1]


def footprint(r):
    """What a body of solids() covers in plan: a turned rectangle or a disc."""
    if r[0]: return shapely.Point(r[1], r[3]).buffer(max(r[5], r[7]) / 2, 6)
    c, q = np.cos(r[4]), np.sin(r[4]); return shapely.Polygon([(r[1] + c * u + q * v, r[3] - q * u + c * v) for u, v in ((-r[5] / 2, -r[7] / 2), (r[5] / 2, -r[7] / 2), (r[5] / 2, r[7] / 2), (-r[5] / 2, r[7] / 2))])


def clear(rows, y, roads, gap=.3):
    """Bodies as solids() makes them, none of them on a road: what stands there steps aside, up to 5 m, with everything that hangs on it; what finds no room is left out. y = height of the ground under each."""
    A = rows.copy(); beam = A[:, 0] == 3; r = np.where(A[:, 0] == 0, np.hypot(A[:, 5], A[:, 7]), np.maximum(A[:, 5], A[:, 7])) / 2; gone = np.zeros(len(A), bool); a = np.arange(16) * np.pi / 8; by = (np.arange(.25, 5.1, .25)[:, None, None] * np.column_stack([np.cos(a), np.sin(a)])).reshape(-1, 2)
    low = np.nonzero(~beam & (A[:, 2] < y + 4))[0]
    for i in low[roads.away(A[low][:, [1, 3]]) < r[low] + 6].tolist():                                # a body moved with another one before may have come closer
        p = A[i, [1, 3]].copy(); f = footprint(A[i])
        if gone[i] or not roads.closer(np.array([f]), gap)[0]: continue
        k = np.nonzero(~roads.closer(np.array([shapely.affinity.translate(f, *v) for v in by]), gap))[0]; near = lambda c: shapely.dwithin(shapely.points(A[:, c]), f, .1) | (np.hypot(*(A[:, c] - p).T) < 1.5); own = ~beam & near([1, 3]); a_, b_ = beam & near([1, 3]), beam & near([5, 7])
        if len(k): v = by[k[0]]; A[np.ix_(own, [1, 3])] += v; A[np.ix_(a_, [1, 3])] += v; A[np.ix_(b_, [5, 7])] += v
        else: gone |= own | a_ | b_
    return A[~gone]


# ── along the streets ─────────────────────────────────

def stations(net, gap, pick, phase=.5):
    """Points every `gap` metres along strokes, for the edges `pick`: edge, metres from its start, and +1 or -1 in turn, seen along the edge. The count goes on from edge
    to edge, so the spacing does too."""
    E, U, N = [], [], []; fwd = {i: f for ch in net.strokes for i, f in ch}
    for i in np.nonzero(pick)[0].tolist():
        e = net.edges[i]; f = fwd[i]; L = float(net.slen[e.s0 - i:e.s0 - i + e.n].sum()); n = np.arange(int(np.ceil(e.along / gap - phase)), int(np.floor((e.along + L) / gap - phase)) + 1); u = (n + phase) * gap - e.along; k = (u >= 0) & (u < L); n, u = n[k], u[k]
        E.append(np.full(len(n), i)); U.append(u if f else L - u); N.append(np.where(n % 2 == f, 1, -1))
    return (np.concatenate(E), np.concatenate(U), np.concatenate(N)) if E else (np.zeros(0, int), np.zeros(0), np.zeros(0, int))


def place(net, E, U):
    """Centre point, right-hand normal, half width and slice for stations."""
    s0 = np.array([e.s0 for e in net.edges], int); cum = np.r_[0, np.cumsum(net.slen)]; g = cum[s0[E] - E] + U; q = np.clip(np.searchsorted(cum, g, "right") - 1, s0[E] - E, s0[E] - E + np.array([e.n for e in net.edges], int)[E] - 1); f = np.clip((g - cum[q]) / np.maximum(net.slen[q], 1e-9), 0, 1); a, b = net.sa[q], net.sb[q]
    return net.x[a] * (1 - f)[:, None] + net.x[b] * f[:, None], net.nrm[a], net.w[a] * (1 - f) + net.w[b] * f, q, f


def lamps(net, h, sheet, S, roads, street, T):
    """Street lights where the city is dense or has sidewalks, on highways where the city is close. `street` = only the surfaces on the ground."""
    out = []; kind = net.ecls; lit = S.dense | S.sides.any(1); foot = np.array([e.foot for e in net.edges], bool); town = np.bincount(net.seid, S.dense, len(kind)) > .3 * np.bincount(net.seid, minlength=len(kind))
    for gap, pick in ((60.0, kind <= RAMP), (38.0, (kind > RAMP) & (kind <= TER) | foot), (72.0, kind == RES)):
        E, U, N = stations(net, gap, pick)
        if not len(E): continue
        x, n, w, q, f = place(net, E, U); on = sheet[q] >= 0; hw = kind[E] <= RAMP; k = lit[q] | foot[E] | hw & town[E]; ok = np.zeros(len(E), bool); pos = np.zeros((len(E), 2)); way = np.zeros(len(E))
        for t in (1, -1):
            sd = np.where(hw, t, N * t); p = x + n * (sd * (w + np.where(on, .35, 1.3)))[:, None]; free = k & ~ok & (on | ~roads.near(p, .6)); pos[free] = p[free]; way[free] = sd[free]; ok |= free
        y = np.where(on, h[net.u[net.sa[q]]] * (1 - f) + h[net.u[net.sb[q]]] * f, sample(T, pos[:, 0], pos[:, 1]) - .05); d = -n * way[:, None]; out.append(np.column_stack([pos[:, 0], y, pos[:, 1], np.arctan2(-d[:, 0], -d[:, 1])])[ok])
    L = np.concatenate(out) if out else np.zeros((0, 4))
    L = L[(L[:, 1] > sample(T, L[:, 0], L[:, 2]) + 2) | (street.away(L[:, [0, 2]]) > .3)]        # beside the end of a deck another road or a track may join
    # none in a lane of any road near its own height
    pi, si, t, d = net.segs_near(L[:, [0, 2]], net.w.max() + .2); w = net.w[net.sa[si]] * (1 - t) + net.w[net.sb[si]] * t; hs = h[net.u[net.sa[si]]] * (1 - t) + h[net.u[net.sb[si]]] * t; k = np.ones(len(L), bool); k[pi[(d < w + .15) & (np.abs(hs - L[pi, 1]) < 4)]] = False; return L[k]


def signals(net, h, sheet, con, roads, T, houses):
    """Traffic lights: a pole for every arm on which traffic arrives, at the right on the far side of the junction, its mast arm over the road. Where that place is taken, or lies far below the road, up to
    8 m further on or aside; on a bridge on its edge, like the lamps; or else on the near side beside the stop line. No arm reaches into one of the `houses` where
    another place is free. `con` = controls.block"""
    out = []; m, q = np.meshgrid(np.arange(9.0), np.arange(9.0)); o = np.argsort((m + q + abs(m - q) * .1).ravel(), kind="stable"); step = np.column_stack([m.ravel(), q.ravel()])[o]; end = lambda j, sj: net.edges[j].s0 + (0 if sj else net.edges[j].n)
    for k in np.flatnonzero(con.kind == controls.SIGNAL).tolist():
        i, st = int(con.edge[k]), bool(con.start[k]); a = end(i, st); x = net.x[a]; d = -net.t[a] * (1 if st else -1); r = np.array([-d[1], d[0]])     # d = travel direction into the junction, r = right
        if not (FR.x0 + 40 < x[0] < FR.x1 - 40 and FR.z0 + 40 < x[1] < FR.z1 - 40): continue
        arms = [(j, sj) for j, sj in net.nodeedges[int(con.node[k])] if j != i]; far = max([net.w[end(*q)] for q in arms] or [6]) + 1.5
        def beside(j, sj, s, off):
            """Places `off` metres off the right edge of an arm, s from the junction, with their height; `off` None = on the edge of a bridge, where there is one."""
            L = net.slen[net.edges[j].s0 - j:net.edges[j].s0 - j + net.edges[j].n].sum(); s = np.broadcast_to(s, np.shape(s) if off is None else np.shape(off)); s = s[s < L - 1]
            if not len(s): return np.zeros((0, 3))
            y, n, w, q, f = place(net, np.full(len(s), j), s if sj else L - s); p = y + n * (np.sign(n @ r) * (w + (.35 if off is None else off[:len(s)])))[:, None]; z = h[net.u[net.sa[q]]] * (1 - f) + h[net.u[net.sb[q]]] * f
            if off is not None: return ground(p)
            pi, si, t, g = net.segs_near(p, net.w.max() + .2); v = lambda c: c[net.sa[si]] * (1 - t) + c[net.sb[si]] * t; ok = sheet[q] >= 0; ok[pi[(g < v(net.w) + .15) & (np.abs(v(h[net.u]) - z[pi]) < 4)]] = False; return np.column_stack([p[:, 0], z, p[:, 1]])[ok]
        def ground(p):
            y = sample(T, p[:, 0], p[:, 1]); ok = ~roads.near(p, .7) & ~houses.near(p, .4) & (np.abs(y - h[net.u[a]]) < 1.5)
            if strict: ok[ok] = ~houses.closer(shapely.linestrings(np.stack([p[ok], p[ok] - r * 6.4], 1)), .3)
            return np.column_stack([p[:, 0], y, p[:, 1]])[ok]
        on = [q for q in arms if net.t[end(*q)] @ d * (1 if q[1] else -1) > .8][:1]; s = con.line[k] if np.isfinite(con.line[k]) else 10.0
        for strict, find in ((c, g) for c in (True, False) for g in (lambda: ground(x + d * (far + step[:, :1]) + r * (net.w[a] + 1.2 + step[:, 1:])), lambda: beside(*on[0], far + np.arange(0, 9, 2.0), None) if on else (), lambda: beside(i, st, s, 1.2 + np.arange(0, 4.5, .5)), lambda: beside(i, st, s + np.arange(0, 7, 2.0), None))):
            p = find()
            if len(p): out.append((*p[0], np.arctan2(r[0], r[1]))); break       # arm reaches left, over the road
    return np.array(out).reshape(-1, 4)


def signs(net, h, con, T, roads, lots, walks, posts, houses):
    """Signs, n x 5: x, y, z, yaw, kind. The places come from controls.py, which knows the roads and the real houses. Here each is looked over again among all that the game has put there: `roads`, `lots` = houses,
    parking, drives, paths, water, `posts` = lamps and traffic lights. What is not free moves up to 9 m back along the street or 3 m to the side, off the `walks` if it can, but
    rather on them than where one of the `houses` hides it from the driver 18 m before the line. Without a place, or where the ground lies
    far below the road (beside a bridge), there is no sign."""
    P, K = con.signs, con.sign_arm; m = (P[:, 0] > FR.x0 + CHUNK) & (P[:, 0] < FR.x1 - CHUNK) & (P[:, 1] > FR.z0 + CHUNK) & (P[:, 1] < FR.z1 - CHUNK); P, K = P[m], K[m]; n = len(P)
    if not n: return np.zeros((0, 5))
    E, st = con.edge[K], con.start[K]; U, off, length = np.zeros((3, n))
    for q, i in enumerate(E.tolist()):                           # where along its street, and how far beside the middle, each one stands
        e = net.edges[i]; a = net.x[e.s0:e.s0 + e.n]; v = net.x[e.s0 + 1:e.s0 + e.n + 1] - a; l = net.slen[e.s0 - i:e.s0 - i + e.n]; t = np.clip(((P[q, :2] - a) * v).sum(1) / l ** 2, 0, 1); d = np.hypot(*(a + v * t[:, None] - P[q, :2]).T); s = int(d.argmin()); U[q], off[q], length[q] = l[:s].sum() + t[s] * l[s], d[s], l.sum()
    def judge(p, q):
        """What each place costs, in metres of walking away from the one it should have. inf = impossible"""
        level = np.abs(sample(T, p[:, 0], p[:, 1]) - road[q]); hidden = houses.closer(shapely.linestrings(np.stack([p, eye[q]], 1)), .2); bad = roads.near(p, .45) | lots.near(p, .5) | (level > 1.5) | (cKDTree(posts[:, [0, 2]]).query(p)[0] < 1 if len(posts) else False)
        return np.where(bad, np.inf, 6.0 * walks.near(p, .15) + 12.0 * hidden + 3 * np.maximum(level - .5, 0))
    _, _, _, s, f = place(net, E, U); road = h[net.u[net.sa[s]]] * (1 - f) + h[net.u[net.sb[s]]] * f; at = P[:, :2].copy(); g = np.minimum(np.nan_to_num(con.line[K]) + 18, length); x, r, w, *_ = place(net, E, np.where(st, g, length - g)); eye = x + r * (np.where(st, -.5, .5) * w * [not net.edges[i].oneway for i in E.tolist()])[:, None]; cost = judge(at, np.arange(n)); k = np.flatnonzero(cost > 0)
    if len(k):
        a, b = (v.ravel() for v in np.meshgrid(np.arange(0, 9.1, 1.5), np.arange(-2.4, 3.1, .6))); q = np.repeat(k, len(a)); a, b = np.tile(a, len(k)), np.tile(b, len(k)); u = np.where(st[q], U[q] + a, U[q] - a); x, r, w, *_ = place(net, E[q], np.clip(u, 0, length[q])); side = np.where(st[q], -1, 1)      # right of the traffic that arrives
        p = x + r * (side * (off[q] + b))[:, None]; c = judge(p, q) + a + 1.6 * np.abs(b); c[(np.where(st[q], u, length[q] - u) > .8 * length[q]) & (a > 0) | (off[q] + b < w + .45) | (off[q] + b > w + 7.5)] = np.inf
        c = np.column_stack([cost[k], c.reshape(len(k), -1)]); j = c.argmin(1); best = c[np.arange(len(k)), j]; go = j > 0; at[k[go]] = p.reshape(len(k), -1, 2)[np.flatnonzero(go), j[go] - 1]; U[k[go]] = u.reshape(len(k), -1)[np.flatnonzero(go), j[go] - 1]; cost[k] = best
    s = np.minimum(np.nan_to_num(con.line[K]), length); x, y = (place(net, E, np.where(st, v, length - v))[0] for v in (s, np.minimum(s + 15, length))); d = y - x; short = np.hypot(*d.T) < 3; yaw = np.where(short, P[:, 2], np.arctan2(d[:, 0], d[:, 1]))     # it faces those who come along the last 15 m, also where the street bends before the line,
    c = np.clip(U, .5, np.maximum(length - .5, .5)); v = (place(net, E, np.minimum(c + .5, length))[0] - place(net, E, c - .5)[0]) * np.where(st, 1, -1)[:, None]; lane = np.arctan2(v[:, 0], v[:, 1]); turn = (yaw - lane + np.pi) % (2 * np.pi) - np.pi; yaw = lane + np.clip(turn, -.2, .2)       # but never more than 11 degrees away from the lane beside it
    ok = np.isfinite(cost); return np.column_stack([at[:, 0], sample(T, at[:, 0], at[:, 1]), at[:, 1], yaw, P[:, 3]])[ok]


def views(light, sign):
    """Where no tree may stand so that drivers see a sign and the lights: a strip from the sign to the edge of the road 16 m before it, and the length of the mast arm."""
    f = lambda A: (A[:, [0, 2]], np.column_stack([np.sin(A[:, 3]), np.cos(A[:, 3])])); (p, d), (q, r) = f(sign), f(light); right = np.column_stack([d[:, 1], -d[:, 0]])
    return np.concatenate([shapely.buffer(shapely.linestrings(np.stack([p, p + d * 16 - right * 3], 1)), 1.0, quad_segs=2), shapely.buffer(shapely.linestrings(np.stack([q, q - r * 6], 1)), 1.5, quad_segs=2)])

def sight(tree, light, sign, wood):
    """Crowns that would hide a sign or the lights on their arm become narrower, as if cut back; where less than a third would be left, the tree goes. tree = n x 6 as trees.trees makes them,
    wood = which of them stand in a forest: there the game draws some broad crowns down to the ground."""
    f = lambda A: (A[:, [0, 2]], np.column_stack([np.sin(A[:, 3]), np.cos(A[:, 3])])); (p, d), (q, r) = f(sign), f(light); right = np.column_stack([d[:, 1], -d[:, 0]]); part = np.ones(len(tree))
    for a, b, low, high in ((p, p + d * 16 - right * 3, 1.4, 2.8), (q, q - r * 6, 4.8, 6.6)):          # from the ground to the eye and the top of the sign; the heads that hang from the arm
        if not len(a) or not len(tree): continue
        i, j = shapely.STRtree(shapely.linestrings(np.stack([a, b], 1))).query(g := shapely.points(tree[:, :2]), predicate="dwithin", distance=tree[:, 3] + .3); h, w, cone = tree[i, 2], tree[i, 3], tree[i, 4] == 1; leafy = wood[i] & (tree[i, 4] == 0); foot = np.where((tree[i, 4] == 0) & ~leafy, h / 4, 0)
        u = np.clip((np.stack([np.full(len(i), low), np.full(len(i), high), np.clip((foot + h) / 2, low, high)]) - foot) / (h - foot), 0, 1); ball = 2 * np.sqrt(u * (1 - u)).max(0); wide = np.where(cone, 1 - u[0], np.where(leafy, np.sqrt(ball), ball)) * w       # a cone from the ground, an egg from a quarter of the height, a ball: as the game draws them
        room = shapely.distance(g[i], shapely.linestrings(np.stack([a, b], 1))[j]) - .3; m = wide > room; np.minimum.at(part, i[m], np.maximum(room[m], 0) / wide[m])
    out = tree.copy(); k = part < 1; out[k, 3] = np.maximum(np.floor(tree[k, 3] * part[k] / .2 + 1e-6) * .2, .2); return out[part > .33]


# ── simple bodies ─────────────────────────────────────

class Solids:
    """Collects bodies and, for what should stop a car, walls. y counts from the ground."""
    def __init__(s, T, roads): s.T, s.roads, s.rows, s.walls = T, roads, [], []
    def ground(s, x, z): return float(sample(s.T, [x], [z])[0])
    def put(s, shape, x, y, z, yaw, sx, sy, sz, colour): s.rows.append((shape, x, y, z, yaw, sx, sy, sz, colour))
    def beam(s, a, b, thick, colour): s.rows.append((3, *a, thick, *b, colour))
    def room(s, x, z, d):
        """The width a body of width d may have here to stay off the roads: 0 if too little of it would be left."""
        w = min(d, 2 * (float(s.roads.away(np.array([[x, z]]))[0]) - .4)); return w if w >= .6 * d else 0.0
    def stop(s, x, z, r, h, n=4):
        """Walls around a body, n corners r / cos(pi / n) from its middle."""
        y = s.ground(x, z); a = np.pi * (2 * np.arange(n) - 3) / n; c = [(x + u, z + v) for u, v in (np.column_stack([np.cos(a), np.sin(a)]) * r / np.cos(np.pi / n)).tolist()] if n > 4 else [(x - r, z - r), (x + r, z - r), (x + r, z + r), (x - r, z + r)]
        for a, b in zip(c, c[1:] + c[:1]): s.walls.append((*a, *b, y - .5, y + h, WALL_BUILDING))


def solids(osm, areas, T, taken, roads, covered):
    """`taken` = where nothing small may stand, `roads` = where nothing at all may; `covered` [(x, z, yaw, length, width, y)] = covered bridges."""
    S = Solids(T, roads); inside = lambda p: FR.x0 + 60 < p[0] < FR.x1 - 60 and FR.z0 + 60 < p[1] < FR.z1 - 60; way = {}
    for w in osm.ways.values():
        if w["tags"].get("power") in ("line", "minor_line"):
            l = [n for n in w["nodes"] if n in osm.xy]
            for a, b in zip(l, l[1:]): d = np.subtract(osm.xy[b], osm.xy[a]); d = d / max(np.hypot(*d), 1e-6); way.setdefault(a, []).append(d); way.setdefault(b, []).append(d)
    P = [(i, osm.xy[i], n["tags"]) for i, n in osm.nodes.items() if inside(osm.xy[i]) and ("power" in n["tags"] or "man_made" in n["tags"] or n["tags"].get("aeroway") == "tower")]; spots = np.array([p for _, p, _ in P]).reshape(-1, 2)
    for (i, (x, z), t), no, by in zip(P, taken.near(spots, .8), taken.near(spots, 5.5) | roads.near(spots, 5.5)):
        d = way.get(i, [np.array([1.0, 0.0])]); v = d[0] + (d[-1] if d[0] @ d[-1] > 0 else -d[-1]); v = v / max(np.hypot(*v), 1e-6); s = np.array([-v[1], v[0]]); y = S.ground(x, z); r = float(rnd([i])[0]); at = lambda u, w, h: (x + s[0] * u + v[0] * w, y + h, z + s[1] * u + v[1] * w); kind = t.get("power"); made = t.get("man_made")
        if kind == "tower":
            h = metres(t.get("height"), 30 + 6 * r)
            if no or by and S.room(x, z, 1.0) < 1: continue            # it has walls and may not step aside later
            if by: S.put(1, x, y - .5, z, 0, 1.0, h + .5, 1.0, STEEL); S.stop(x, z, .5, 6)             # no room for four legs beside a road
            else: S.stop(x, z, 3.4, 6)
            for a, b in () if by else ((-1, -1), (1, -1), (1, 1), (-1, 1)): S.beam(at(3.4 * a, 3.4 * b, -.3), at(.7 * a, .7 * b, h * .62), .3, STEEL)
            if not by: S.beam(at(0, 0, h * .6), at(0, 0, h), 1.0, STEEL)
            for q, l in ((.66, 7.5), (.8, 6.2), (.94, 5.0)): S.beam(at(-l, 0, h * q), at(l, 0, h * q), .4, STEEL)
        elif no: continue
        elif kind == "pole" or made == "utility_pole": S.put(1, x, y - .3, z, 0, .34, 11.3, .34, POLE); S.beam(at(-1.2, 0, 10.2), at(1.2, 0, 10.2), .16, POLE)
        elif made in ("mast", "tower") and "power" not in t or t.get("aeroway") == "tower":
            if t.get("aeroway") == "tower": h = metres(t.get("height"), 48); S.put(1, x, y - .5, z, 0, 9, h * .8, 9, CONCRETE); S.put(1, x, y + h * .8, z, 0, 15, h * .13, 15, 0x3d5566); S.put(1, x, y + h * .93, z, 0, 13, 1.2, 13, CONCRETE); S.stop(x, z, 4.2, h)
            else: h = metres(t.get("height"), 10 if made == "mast" and "tower:type" not in t else 45 + 25 * r); S.put(1, x, y - .5, z, 0, .3 + h * .012, h + .5, .3 + h * .012, STEEL)
        elif made == "flagpole": S.put(1, x, y - .2, z, 0, .16, 9.2, .16, WHITE)
        elif made == "water_tower": water_tower(S, x, z, 13, r)
        elif made in ("silo", "storage_tank", "chimney"): round_body(S, x, z, 5.5, 3 * made.count("i") + 12, made)
    for t, g in areas:
        c = g.centroid
        if not inside((c.x, c.y)): continue
        made = t.get("man_made"); r = float(rnd([t["@id"]])[0]); size = float(np.sqrt(4 * g.area / np.pi))
        if made == "water_tower": water_tower(S, c.x, c.y, np.clip(size, 9, 24), r)
        elif made in ("silo", "storage_tank") : round_body(S, c.x, c.y, min(size, 60), 16 + 6 * r if made == "silo" else 10, made)
        elif t.get("building") in ("roof", "carport", "canopy") or t.get("amenity") == "shelter" and "building" not in t: taken.hit(g) or canopy(S, g, 5.2 if g.area > 120 else 2.9)
        elif t.get("leisure") == "playground" and not taken.near(np.array([[c.x, c.y]]), 4)[0] and S.room(c.x, c.y, 18) >= 18: playground(S, c.x, c.y, r)
    if S.rows: b = np.array(S.rows, float); S.rows = clear(b, sample(T, b[:, 1], b[:, 3]), roads).tolist()
    for x, z, yaw, L, W, y in covered:
        c, q = np.cos(yaw), np.sin(yaw); at = lambda u, v, h: (x + c * u + q * v, y + h, z - q * u + c * v)       # u across, v along
        for sd in (-1, 1): a = at(sd * W / 2, 0, -.6); S.put(0, *a, yaw, .3, 5.4, L, RED); a = at(sd * W * .27, 0, 5.6); S.put(0, *a, yaw, W * .56, .35, L + 1.6, WOOD)
        a = at(0, 0, 5.95); S.put(0, *a, yaw, W * .5, .9, L + 1.6, WOOD)
    return np.array(S.rows, float).reshape(-1, 9), np.array(S.walls, float).reshape(-1, 7)


def water_tower(S, x, z, d, r):
    if S.room(x, z, d * .4) < d * .4: return
    y = S.ground(x, z); h = 30 + 8 * r; S.put(1, x, y - .5, z, 0, d * .28, h + .5, d * .28, TANK); S.put(2, x, y + h - d * .2, z, 0, d, d * .72, d, TANK); S.stop(x, z, d * .14, h)


def round_body(S, x, z, d, h, made):
    d = S.room(x, z, d)
    if not d: return
    y = S.ground(x, z); col = SILO if made == "silo" else CONCRETE if made == "chimney" else WHITE; S.put(1, x, y - .5, z, 0, d, h + .5, d, col)
    if made == "silo": S.put(2, x, y + h - d * .3, z, 0, d * .98, d * .6, d * .98, STEEL)
    S.stop(x, z, d * .46, h, 8)


def canopy(S, g, h):
    """A flat roof on four posts: filling stations, picnic shelters, carports."""
    c = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4] if g.minimum_rotated_rectangle.geom_type == "Polygon" else None
    if c is None: return
    a, b = c[1] - c[0], c[2] - c[1]; m = c.mean(0); la, lb = np.hypot(*a), np.hypot(*b); y = max(S.ground(*q) for q in c)
    if min(la, lb) < 1.5 or max(la, lb) > 120: return
    S.put(0, m[0], y + h, m[1], float(np.arctan2(-a[1], a[0])), la, .9 if h > 4 else .3, lb, WHITE if h > 4 else WOOD)
    for q in c: p = m + (q - m) * .82; S.put(0, p[0], S.ground(*p) - .3, p[1], 0, .35, y + h - S.ground(*p) + .3, .35, STEEL)


def playground(S, x, z, r):
    y = S.ground(x, z); a = 2 * np.pi * r; c, s = np.cos(a), np.sin(a); at = lambda u, v, h: (x + c * u - s * v, y + h, z + s * u + c * v); bright = (0xd8402f, 0x2f6fd0, 0xe9b520, 0x2f9a55)[int(r * 3.99)]
    for u, v in ((-1.1, -1.1), (1.1, -1.1), (1.1, 1.1), (-1.1, 1.1)): S.beam(at(u, v, -.2), at(u, v, 3.0), .14, STEEL)
    S.put(0, *at(0, 0, 1.4), -a, 2.3, .14, 2.3, WOOD); S.put(0, *at(0, 0, 3.0), -a, 2.6, .16, 2.6, bright); S.beam(at(1.2, 0, 1.45), at(4.2, 0, .15), .55, 0xe9b520)
    for u in (-3.5, -7.5): S.beam(at(u, -1.2, -.2), at(u, 0, 2.5), .12, bright); S.beam(at(u, 1.2, -.2), at(u, 0, 2.5), .12, bright)
    S.beam(at(-3.5, 0, 2.5), at(-7.5, 0, 2.5), .12, bright)
