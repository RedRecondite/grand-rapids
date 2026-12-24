"""Deck meshes, side barriers, piers and abutment walls."""
import numpy as np, shapely
from common import *
from decks import Blend, quads, SEAT
from corridor import areas_of, junction_shapes, pinned, polys_of, tapers
from drape import clip_to_tris, weld
from terrain import sample, tri_weights

DCELL, LIFT = 3, 0.014      # deck lattice nests in the terrain lattice, so a seated deck is parallel to the ground
OWN = 3                     # a road on a deck is level up to its own edge and ends where it ends, also with a ramp beside it that is higher or goes on (Blend). More makes a crease of a junction's corner


class Decks:
    """All decks in the chunks K. Polygons and meshes are made per sheet and chunk, so that two blocks agree where a bridge crosses from one into the other.
    T0 = the ground before the decks pushed it down (terrain.Store), G = the ground the deck ends lie on: T0 at first, the final ground after push_down and finish."""
    def __init__(self, net, h, dend, sheet, T0, K):
        self.net, self.h, self.T0, self.G, self.K = net, h, T0, T0, K; ua, ub = net.u[net.sa], net.u[net.sb]; ids, at = np.unique(sheet, return_inverse=True); at = at - (ids[0] < 0) if len(ids) else at; self.sheet, self.ns = at, len(ids) - (len(ids) > 0 and ids[0] < 0)
        self.poly, self.H, self.E, self.cell = [], [], [], []; ed = np.minimum(dend, 100.0); on = at >= 0; pos, own_, idx, nv = [], [], [], 0
        for s in range(self.ns):
            segs = np.nonzero(at == s)[0]; ends = np.unique(np.r_[ua[segs], ub[segs]]); ends = ends[ends < net.nn].tolist(); P = K.gather(np.r_[quads(net, segs), np.array(junction_shapes(net, at == s, ends)[1] + tapers(net, at == s, ends)[1], object)])
            # closes hairlines only: two roads half a metre apart may differ by a metre in height, and must not be joined by a slope
            P = K.tidy(shapely.buffer(shapely.buffer(P, .08, join_style="mitre"), -.08, join_style="mitre")); P = areas_of(shapely.intersection, P, K.box); cells = []
            for c in np.nonzero(shapely.area(P) > .05)[0]: P[c] = pinned(P[c], K.x[c], K.z[c], .03); cells.append(c)
            self.cell += [(s, c, P[c]) for c in cells]; self.poly.append(shapely.union_all(P[cells]) if cells else shapely.Polygon())
            # where a deck continues in another sheet both see the same slices around the seam, so their heights agree there
            more = at == s; near = np.zeros(net.nu, bool)
            for _ in range(2): near[ua[more]] = near[ub[more]] = True; more |= (near[ua] | near[ub]) & on
            own = Blend(net, segs, h); ad = np.nonzero(more & (at != s))[0]
            if len(ad):                                     # but not a slice that passes over or under this sheet
                y, _ = own((net.x[net.sa[ad]] + net.x[net.sb[ad]]) / 2, 14.0); y = np.abs(y - (h[ua[ad]] + h[ub[ad]]) / 2); own = Blend(net, np.r_[segs, ad[~(y > .4)]], h)
            self.H.append(own); self.E.append(Blend(net, segs, ed)); Vs, Fs, k = [], [], 0
            for c in cells: V, F = clip_to_tris(P[c], DCELL, K.x[c], K.z[c], CHUNK // DCELL, CHUNK // DCELL, 1e-3); Vs.append(V); Fs.append(F + k); k += len(V)
            if not k: continue
            V, F = weld(np.round(np.concatenate(Vs) * 256) / 256, np.concatenate(Fs)); pos.append(np.column_stack([V[:, 0], np.zeros(len(V)), V[:, 1]])); own_.append(np.stack(self.lie(s, V), 1)); idx.append(F + nv); nv += len(V)
        self.pos, self.own, self.idx = (np.concatenate(pos), np.concatenate(own_), np.concatenate(idx)) if pos else (np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), int)); self.settle(T0); self.edges, self.piers, self.walls = np.zeros((0, 6)), np.zeros((0, 5)), np.zeros((0, 7))
        self.cs = np.array([s for s, _, _ in self.cell], int); self.tree = shapely.STRtree(np.array([g for _, _, g in self.cell], object))

    def settle(self, G):
        """Lay the ends of the decks on the ground G."""
        self.G = G; y, k = self.own.T; self.pos[:, 1] = y * k + sample(G, self.pos[:, 0], self.pos[:, 2]) * (1 - k) + LIFT

    def push_down(self):
        """The ground with every corner lowered that still pokes through a deck triangle. The deck ends follow it down, so that there is no step where another deck beside them did that."""
        if not len(self.idx): return self.T0.copy()
        n0 = self.T0.ravel(); T = n0.copy(); at = self.pos[:, [0, 2]]; i, w = tri_weights(*np.concatenate([at, at[self.idx].mean(1)]).T)
        for _ in range(8):
            moved = False; y = np.concatenate([self.pos[:, 1], self.pos[self.idx, 1].mean(1)])
            for _ in range(12):
                ex = (T[i] * w).sum(1) - y + .012; k = ex > 1e-3
                if not k.any(): break
                moved = True; np.subtract.at(T, i[k], (w[k] * (ex[k] / (w[k] ** 2).sum(1))[:, None]) * .5)
            T = np.where(T < n0, np.floor(T * 100 + 1e-6) / 100, T); self.settle(T.reshape(self.T0.shape))
            if not moved: break
        return self.G

    def finish(self, T, roads):
        """Everything that needs the final ground T and the road shapes on it (list of polygons)."""
        self.T = T; self.settle(T)
        if not len(self.idx): return self
        tree = shapely.STRtree(np.asarray(roads, object)); self.edges = self.barriers(); self.piers, w = self.supports(tree); y = self.edges[:, [1, 4]]
        rail = np.column_stack([self.edges[:, [0, 2, 3, 5]], y.min(1) - 1.0, y.max(1) + 1.1, np.full(len(y), WALL_BARRIER)]); self.walls = np.concatenate([np.array(q, float).reshape(-1, 7) for q in (rail, w, self.abutments(tree))]); return self

    def lie(self, s, V):
        """(height of the road, how much of it counts): near its ends a deck eases onto the ground."""
        y = self.H[s](V, 12, own=OWN)[0]; e = self.E[s](V, 12, own=OWN)[0]; bad = np.isnan(y)
        if bad.any(): y[bad] = self.H[s](V[bad], 60)[0]; e[bad] = self.E[s](V[bad], 60)[0]
        k = np.clip((e - (SEAT - 2)) / 5, 0, 1); k = k * k * (3 - 2 * k); g = sample(self.T0, V[:, 0], V[:, 1])
        return y, np.where(np.abs(g - y) > .4, 1, k)               # never pulled down to a neighbour's ground

    def height(self, s, V): y, k = self.lie(s, V); return y * k + sample(self.G, V[:, 0], V[:, 1]) * (1 - k) + LIFT

    def heights(self, s, V):
        """As height, for a sheet per point."""
        y = np.empty(len(V))
        for q in np.unique(s): m = s == q; y[m] = self.height(q, V[m])
        return y

    def others(self, V, s, reach=0.0):
        """(point, height there) for every other sheet than its own that lies within reach of a point."""
        p, c = self.tree.query(shapely.points(V), **(dict(predicate="dwithin", distance=reach) if reach else dict(predicate="intersects"))); r = self.cs[c]; k = r != s[p]; p, r = p[k], r[k]; return p, self.heights(r, V[p])

    def barriers(self):
        """Along the outline of every sheet, in pieces of up to 3 m that start anew at every chunk line."""
        A, B, S = [], [], []; K = self.K
        for s, c, g in self.cell:
            for poly in shapely.orient_polygons(np.array(polys_of(g), object)) if not g.is_empty else []:
                for ring in (poly.exterior, *poly.interiors):
                    q = np.asarray(shapely.segmentize(ring, 3.0).coords); a, b = q[:-1], q[1:]; on = np.zeros(len(a), bool)
                    for k, v in ((0, K.x[c]), (0, K.x[c] + CHUNK), (1, K.z[c]), (1, K.z[c] + CHUNK)): on |= (np.abs(a[:, k] - v) < 1e-6) & (np.abs(b[:, k] - v) < 1e-6)      # where the chunk was cut out
                    k = ~on & (np.hypot(*(b - a).T) > .02); A.append(a[k]); B.append(b[k]); S.append(np.full(k.sum(), s))
        A, B, S = np.concatenate(A), np.concatenate(B), np.concatenate(S); d = B - A; L = np.hypot(*d.T); n = np.stack([d[:, 1], -d[:, 0]], 1) / L[:, None]; m = (A + B) / 2     # n points off the deck
        inside = (m[:, 0] > WX0 + 4) & (m[:, 0] < WX1 - 4) & (m[:, 1] > WZ0 + 4) & (m[:, 1] < WZ1 - 4); ya, yb = self.heights(S, A), self.heights(S, B); y = (ya + yb) / 2; low = np.zeros(len(m), bool)
        for f in (.1, .5, .9):
            for o in (.7, 1.8, 3.2): q = np.clip(A + d * f + n * o, [FR.x0 + .1, FR.z0 + .1], [FR.x1 - .1, FR.z1 - .1]); low |= sample(self.T, q[:, 0], q[:, 1]) < ya + (yb - ya) * f - .75
        never = ~inside | self.across(A, B, y) | self.cut_off(m); keep = low & ~never
        for o in (.1, .5): p, yo = self.others(m + n * o, S); keep[p[np.abs(yo - y[p]) < .7]] = False      # no barrier where another sheet goes on
        # close holes that no car fits through, drop lone pieces
        key = lambda P: list(zip(S.tolist(), *np.round(P * 100).astype(int).T.tolist())); at = {k: i for i, k in enumerate(key(A))}; me = np.arange(len(A)); nx = np.array([at.get(k, i) for i, k in enumerate(key(B))]); pv = me.copy(); pv[nx[nx != me]] = me[nx != me]
        for i in np.nonzero(keep & ~keep[nx])[0]:
            j, run = nx[i], []
            while not keep[j] and not never[j] and j not in run and L[run].sum() + L[j] < 3.05: run.append(j); j = nx[j]
            if run and keep[j] and low[run].any(): keep[run] = True
        keep &= keep[pv] & (pv != me) | keep[nx] & (nx != me); A, B, ya, yb = A[keep], B[keep], ya[keep], yb[keep]
        return np.column_stack([A[:, 0], ya, A[:, 1], B[:, 0], yb, B[:, 1]])

    def across(self, A, B, y):
        """Which pieces A-B at height y stand in a driving lane of a road on their level: no barrier belongs there, whatever the outlines say."""
        net = self.net; hit = np.zeros(len(A), bool); a, b = net.sa, net.sb; q = np.nonzero(((np.minimum(net.x[a], net.x[b]) < A.max(0) + 20) & (np.maximum(net.x[a], net.x[b]) > A.min(0) - 20)).all(1))[0] if len(A) else []
        if not len(q): return hit
        a, b = a[q], b[q]; p, k = shapely.STRtree(quads(net, q, -.3 * np.minimum(net.w[a], net.w[b]))).query(shapely.linestrings(np.stack([A, B], 1)), predicate="intersects"); hit[p[np.abs((self.h[net.u[a]] + self.h[net.u[b]])[k] / 2 - y[p]) < 1.6]] = True; return hit

    def cut_off(self, m):
        """Which points m lie on the end of a road that the edge of the lattice cuts off: the road goes on there, so nothing closes it."""
        net = self.net; hit = np.zeros(len(m), bool)
        for n, l in net.nodeedges.items():
            x = net.ux[n]
            if len(l) > 1 or min(x[0] - WX0, WX1 - x[0], x[1] - WZ0, WZ1 - x[1]) > 6: continue
            (i, st), = l; e = net.edges[i]; k = e.s0 + (0 if st else e.n); v = m - x; hit |= (v @ net.t[k] * (-1 if st else 1) > -1) & (np.abs(v @ net.nrm[k]) < net.w[k] + 1) & (np.hypot(*v.T) < net.w[k] + 6)
        return hit

    def supports(self, roads):
        """Columns every ~30 m, never within reach of a road or on a lower deck."""
        net, P, W = self.net, [], []; used = {}
        def free(s, x, y):
            if len(roads.query(shapely.Point(*x), predicate="dwithin", distance=1.9)): return False
            _, yo = self.others(x[None], np.array([s]), 1.5); return not (yo < y + 1.5).any()
        near = lambda x: any(np.hypot(p[0] - x[0], p[1] - x[1]) < 9 for a in (-1, 0, 1) for b in (-1, 0, 1) for p in used.get((int(x[0] // 9) + a, int(x[1] // 9) + b), ()))
        for i in np.unique(net.seid[self.sheet >= 0]).tolist():
            e = net.edges[i]; s0 = e.s0 - i; cum = np.r_[0, np.cumsum(net.slen[s0:s0 + e.n])]; at = [cum[-1] / 2] if cum[-1] < 30 else np.arange(12, cum[-1], 30.0)
            for c in at:
                for sh in (0, 5, -5, 10, -10, 14):
                    t = c + sh
                    if not 1 < t < cum[-1] - 1: continue
                    k = min(int(np.searchsorted(cum, t) - 1), e.n - 1); s = self.sheet[s0 + k]
                    if s < 0: continue
                    f = (t - cum[k]) / net.slen[s0 + k]; a = e.s0 + k; x = net.x[a] * (1 - f) + net.x[a + 1] * f; n = net.nrm[a]; w = net.w[a]
                    if not (FR.x0 + CHUNK < x[0] < FR.x1 - CHUNK and FR.z0 + CHUNK < x[1] < FR.z1 - CHUNK): break
                    xs = np.array([x + n * w * .55, x - n * w * .55] if w > 5 else [x]); ys = self.height(s, xs); g = sample(self.T, xs[:, 0], xs[:, 1])
                    if (ys - g).min() < 3.2 or not all(free(s, q, y) for q, y in zip(xs, ys)): continue
                    if any(near(q) for q in xs): break
                    for q, y, gg in zip(xs, ys, g):
                        r = .8 if w > 5 else .6; P.append((q[0], q[1], gg - .5, y - .9, r)); used.setdefault((int(q[0] // 9), int(q[1] // 9)), []).append(q)
                        for ax, az, bx, bz in ((-1, -1, 1, -1), (1, -1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, -1)):
                            W.append((q[0] + ax * r, q[1] + az * r, q[0] + bx * r, q[1] + bz * r, gg - .5, y - .9, WALL_BUILDING))
                    break
        return np.array(P).reshape(-1, 5), W

    def abutments(self, roads):
        """Under a deck the bank rises until a car would wedge: stop it with a wall where 2.2 m is left."""
        net, W = self.net, []; q = np.nonzero(self.sheet >= 0)[0]; f = np.tile(np.arange(0, 1, .125), len(q)); q = np.repeat(q, 8); a, b = net.sa[q], net.sb[q]
        x = net.x[a] * (1 - f)[:, None] + net.x[b] * f[:, None]; y = self.h[net.u[a]] * (1 - f) + self.h[net.u[b]] * f; ok = (x[:, 0] > FR.x0 + 30) & (x[:, 0] < FR.x1 - 30) & (x[:, 1] > FR.z0 + 30) & (x[:, 1] < FR.z1 - 30)
        side = np.zeros(len(q), bool); side[ok] = y[ok] - sample(self.T, x[ok, 0], x[ok, 1]) > 2.2; turn = np.r_[False, (side[1:] != side[:-1]) & (net.seid[q[1:]] == net.seid[q[:-1]]) & (q[1:] - q[:-1] <= 1) & ok[1:] & ok[:-1]]
        for k in np.nonzero(turn)[0]:
            n, w = net.nrm[a[k]], net.w[a[k]]; m = max(2, int(np.ceil(2 * w / 3))); p = x[k] + n * np.linspace(-w, w, m + 1)[:, None]; g = sample(self.T, p[:, 0], p[:, 1]); hit = np.zeros(m, bool); hit[roads.query(shapely.linestrings(np.stack([p[:-1], p[1:]], 1)), predicate="intersects")[0]] = True
            W += [(*p[u], *p[u + 1], min(g[u], g[u + 1]) - .5, y[k] - .5, WALL_BUILDING) for u in np.nonzero(~hit)[0]]
        return W
