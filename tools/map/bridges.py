"""Deck meshes, side barriers, piers and abutment walls."""
import numpy as np, shapely
from multiprocessing import Pool
from common import *
from decks import Blend, quads, SEAT
from corridor import junction_shapes, clean, polys_of
from drape import clip_to_tris, weld
from terrain import sample, tri_weights

DCELL, LIFT = 3, 0.014      # deck lattice nests in the terrain lattice, so a seated deck is parallel to the ground


def _clip(a):
    s, cx, cz, wkb = a; V, F = clip_to_tris(shapely.from_wkb(wkb), DCELL, X0 + cx * CHUNK, Z0 + cz * CHUNK, CHUNK // DCELL, CHUNK // DCELL, 1e-3); return s, V, F


class Decks:
    def __init__(self, net, h, deck, dend, sheet, ns, T, ground_poly, keep_clear):
        self.net, self.h, self.sheet, self.ns, self.T = net, h, sheet, ns, T
        ua, ub = net.u[net.sa], net.u[net.sb]
        self.poly, self.H, self.E = [], [], []
        ed = np.minimum(dend, 100.0)
        nodes_on = [np.unique([n for n in np.r_[ua[sheet == s], ub[sheet == s]] if n < net.nn]) for s in range(ns)]
        for s in range(ns):
            segs = np.nonzero(sheet == s)[0]; _, js = junction_shapes(net, sheet == s, nodes_on[s])
            self.poly.append(clean(shapely.union_all(list(quads(net, segs)) + js).buffer(.25, join_style="mitre").buffer(-.25, join_style="mitre"), .03).intersection(shapely.box(X0, Z0, X1, Z1)))
            # where a deck continues in another sheet both see the same slices around the seam, so their heights agree there
            more = sheet == s; on = np.zeros(int(max(ua.max(), ub.max())) + 1, bool)
            for _ in range(2): on[ua[more]] = on[ub[more]] = True; more |= (on[ua] | on[ub]) & (sheet >= 0)
            own = Blend(net, segs, h); ad = np.nonzero(more & (sheet != s))[0]
            if len(ad):                                     # but not a slice that passes over or under this sheet
                y, _ = own((net.x[net.sa[ad]] + net.x[net.sb[ad]]) / 2, 14.0); y = np.abs(y - (h[ua[ad]] + h[ub[ad]]) / 2); own = Blend(net, np.r_[segs, ad[~(y > .4)]], h)
            self.H.append(own); self.E.append(Blend(net, segs, ed))
        jobs = []
        for s, g in enumerate(self.poly):
            x0, z0, x1, z1 = g.bounds
            for cx in range(int((x0 - X0) // CHUNK), int((x1 - X0 - .01) // CHUNK) + 1):
                for cz in range(int((z0 - Z0) // CHUNK), int((z1 - Z0 - .01) // CHUNK) + 1):
                    q = g.intersection(shapely.box(X0 + cx * CHUNK, Z0 + cz * CHUNK, X0 + (cx + 1) * CHUNK, Z0 + (cz + 1) * CHUNK))
                    if q.area > .05: jobs.append((s, cx, cz, shapely.to_wkb(q)))
        with Pool(4) as p: res = p.map(_clip, jobs, chunksize=4)
        self.pos, self.idx, self.vs, nv = [], [], [], 0
        for s in range(ns):
            Vs, Fs, k = [], [], 0
            for r, V, F in res:
                if r == s: Vs.append(V); Fs.append(F + k); k += len(V)
            V, F = weld(np.round(np.concatenate(Vs) * 256) / 256, np.concatenate(Fs)); y = self.height(s, V)
            self.pos.append(np.column_stack([V[:, 0], y, V[:, 1]])); self.idx.append(F + nv); nv += len(V)
        self.pos, self.idx = np.concatenate(self.pos), np.concatenate(self.idx)
        self.sink_terrain(); self.edges = self.barriers(); self.piers, self.pierwalls = self.supports(keep_clear); self.abut = self.abutments(ground_poly)
        log(f"decks: {ns} sheets, {len(self.idx)} triangles, {len(self.edges)} barrier pieces, {len(self.piers)} piers, {len(self.abut)} abutment walls")

    def sink_terrain(self):
        """Last word on the ground under decks: lower any terrain corner that still pokes through a deck triangle."""
        P = np.concatenate([self.pos, self.pos[self.idx].mean(1)]); i, w = tri_weights(P[:, 0], P[:, 2]); T = self.T.ravel(); n0 = T.copy()
        for _ in range(12):
            ex = (T[i] * w).sum(1) - P[:, 1] + .012; k = ex > 1e-3
            if not k.any(): break
            np.subtract.at(T, i[k], (w[k] * (ex[k] / (w[k] ** 2).sum(1))[:, None]) * .5)
        T[:] = np.where(T < n0, np.floor(T * 100) / 100, T); log(f"  terrain lowered under decks at {(T < n0 - 1e-6).sum()} corners, at most {(n0 - T).max():.2f} m")

    def height(self, s, V):
        """Deck height: road blend, easing onto the terrain near the ends."""
        y = self.H[s](V, 12)[0]; e = self.E[s](V, 12)[0]; bad = np.isnan(y)
        if bad.any(): y[bad] = self.H[s](V[bad], 60)[0]; e[bad] = self.E[s](V[bad], 60)[0]
        k = np.clip((e - (SEAT - 2)) / 5, 0, 1); k = k * k * (3 - 2 * k); g = sample(self.T, V[:, 0], V[:, 1])
        k = np.where(np.abs(g - y) > .4, 1, k)                     # never pulled down to a neighbour's ground
        return y * k + g * (1 - k) + LIFT

    def barriers(self):
        out = []; net = self.net; self.deadends = [(net.ux[n], net.t[k], net.w[k]) for n, l in net.nodeedges.items() if len(l) == 1 and min(net.ux[n, 0] - X0, X1 - net.ux[n, 0], net.ux[n, 1] - Z0, Z1 - net.ux[n, 1]) < 15 for k in [net.edges[l[0][0]].s0 + (0 if l[0][1] else net.edges[l[0][0]].n)] if self.sheet[min(k, net.ne - 1) - l[0][0] - (0 if l[0][1] else 1)] >= 0]
        for p in range(self.ns): shapely.prepare(self.poly[p])
        for s, g in enumerate(self.poly):
            for poly in polys_of(g):
                for ring in (poly.exterior, *poly.interiors):
                    c = np.asarray(shapely.segmentize(ring, 3.0).coords); a, b = c[:-1], c[1:]; L = np.hypot(*(b - a).T); k = L > .02; a, b, L = a[k], b[k], L[k]
                    m = (a + b) / 2; d = (b - a) / L[:, None]; n = np.stack([d[:, 1], -d[:, 0]], 1)
                    q = m + n * .15; n[shapely.contains_xy(self.poly[s], q[:, 0], q[:, 1])] *= -1       # point off the deck
                    y = self.height(s, m); keep = np.ones(len(m), bool); low = np.zeros(len(m), bool)
                    for o in (.7, 1.8, 3.2):
                        q = np.clip(m + n * o, [X0 + .1, Z0 + .1], [X1 - .1, Z1 - .1]); low |= sample(self.T, q[:, 0], q[:, 1]) < y - .75
                    keep &= low
                    for o in (.5, 1.0):
                        q = m + n * o
                        for r in range(self.ns):
                            if r == s: continue
                            ins = shapely.contains_xy(self.poly[r], q[:, 0], q[:, 1])
                            if ins.any(): keep[np.nonzero(ins)[0][np.abs(self.height(r, q[ins]) - y[ins]) < .7]] = False
                    m2 = (m[:, 0] > X0 + 4) & (m[:, 0] < X1 - 4) & (m[:, 1] > Z0 + 4) & (m[:, 1] < Z1 - 4); keep &= m2
                    for x, d_, w in self.deadends:                    # a road cut off at the edge of the map stays open
                        keep &= ~((np.hypot(*(m - x).T) < w + 1) & (np.abs(d @ d_) < .5))
                    # close one-piece holes, drop lone pieces
                    if len(keep) > 4: keep = (keep | (np.roll(keep, 1) & np.roll(keep, -1) & low)) & (np.roll(keep, 1) | np.roll(keep, -1))
                    if keep.any():
                        ya, yb = self.height(s, a[keep]), self.height(s, b[keep]); out.append(np.column_stack([a[keep][:, 0], ya, a[keep][:, 1], b[keep][:, 0], yb, b[keep][:, 1]]))
        return np.concatenate(out)

    def supports(self, clear):
        """Columns every ~30 m, never within reach of a road or on a lower deck."""
        net, P, W = self.net, [], []; shapely.prepare(clear)
        def free(s, x, y):
            if clear.dwithin(shapely.Point(*x), 1.9): return False
            for r in range(self.ns):
                if r != s and self.poly[r].dwithin(shapely.Point(*x), 1.5) and self.height(r, x[None])[0] < y + 1.5: return False
            return True
        for i, e in enumerate(net.edges):
            s0 = e.s0 - i; cum = np.r_[0, np.cumsum(net.slen[s0:s0 + e.n])]
            if not (self.sheet[s0:s0 + e.n] >= 0).any(): continue
            at = cum[-1] / 2 if cum[-1] < 30 else None
            for c in ([at] if at else np.arange(12, cum[-1], 30.0)):
                for sh in (0, 5, -5, 10, -10, 14):
                    t = c + sh
                    if not 1 < t < cum[-1] - 1: continue
                    k = min(int(np.searchsorted(cum, t) - 1), e.n - 1); s = self.sheet[s0 + k]
                    if s < 0: continue
                    f = (t - cum[k]) / net.slen[s0 + k]; a = e.s0 + k; x = net.x[a] * (1 - f) + net.x[a + 1] * f; n = net.nrm[a]; w = net.w[a]
                    xs = [x + n * w * .55, x - n * w * .55] if w > 5 else [x]; ys = self.height(s, np.array(xs)); g = sample(self.T, np.array(xs)[:, 0], np.array(xs)[:, 1])
                    if (ys - g).min() < 3.2 or not all(free(s, q, y) for q, y in zip(xs, ys)): continue
                    if any(np.hypot(p[0] - q[0], p[1] - q[1]) < 9 for p in P[-60:] for q in xs): break
                    for q, y, gg in zip(xs, ys, g):
                        r = .8 if w > 5 else .6; P.append((q[0], q[1], gg - .5, y - .9, r))
                        for ax, az, bx, bz in ((-1, -1, 1, -1), (1, -1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, -1)):
                            W.append((q[0] + ax * r, q[1] + az * r, q[0] + bx * r, q[1] + bz * r, gg - .5, y - .9, WALL_BUILDING))
                    break
        return np.array(P), W

    def abutments(self, ground_poly):
        """Under a deck the bank rises until a car would wedge: stop it with a wall where 2.2 m is left."""
        net, W = self.net, []; shapely.prepare(ground_poly)
        for i, e in enumerate(net.edges):
            s0 = e.s0 - i; k = np.nonzero(self.sheet[s0:s0 + e.n] >= 0)[0]
            if not len(k): continue
            last = None
            for q in k:
                a = e.s0 + q
                for f in np.arange(0, 1, .125):
                    x = net.x[a] * (1 - f) + net.x[a + 1] * f; cl = net.h_at(a, f) - sample(self.T, x[0:1], x[1:2])[0]; side = cl > 2.2
                    if last is not None and side != last[0] and (q - last[1]) <= 1:
                        n, w = net.nrm[a], net.w[a]; m = max(2, int(np.ceil(2 * w / 3))); t = np.linspace(-w, w, m + 1); p = x + n * t[:, None]; g = sample(self.T, np.clip(p[:, 0], X0, X1), np.clip(p[:, 1], Z0, Z1))
                        for u in range(m):
                            if not ground_poly.intersects(shapely.LineString(p[u:u + 2])): W.append((*p[u], *p[u + 1], min(g[u], g[u + 1]) - .5, net.h_at(a, f) - .5, WALL_BUILDING))
                    last = (side, q)
        return W

    def wall_rows(self):
        E = self.edges; y = E[:, [1, 4]]
        return np.column_stack([E[:, 0], E[:, 2], E[:, 3], E[:, 5], y.min(1) - 1.0, y.max(1) + 1.1, np.full(len(E), WALL_BARRIER)])
