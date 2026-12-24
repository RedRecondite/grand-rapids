"""Relations between neighbouring roads, local width limits, and the single height solve for the whole network."""
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from common import *
from network import find_crossings
from decks import allow

DECK_TO_ROAD = 6.15          # target; >= 5 m stays clear below a 1 m thick deck
GEO = 220.0
WMIN = {MOT: 0.72, RAMP: 0.68, PRI: 0.66, SEC: 0.66, TER: 0.66, RES: 0.66, SVC: 0.8}   # share of the widened width that is never given up


class Pairs:
    """For each edge-sample i the closest point on every other nearby edge: seg j, param t, distance d. dot = cosine between the two directions, over = metres past the end of j."""
    def __init__(s, net, reach=14.0, part=60000):
        s.net = net; out = []; R = net.w + net.w.max() + reach
        for k in range(0, net.ne, part):
            pi, si, t, d = net.segs_near(net.x[k:k + part], R[k:k + part]); ov = net.over; pi = pi + k
            m = net.eid[pi] != net.seid[si]; pi, si, t, d, ov = pi[m], si[m], t[m], d[m], ov[m]
            o = np.lexsort((d, net.seid[si], pi)); pi, si, t, d, ov = pi[o], si[o], t[o], d[o], ov[o]
            first = np.r_[True, (pi[1:] != pi[:-1]) | (net.seid[si[1:]] != net.seid[si[:-1]])][:len(pi)]; out.append([q[first] for q in (pi, si, t, d, ov)])
        s.i, s.j, s.t, s.d, s.over = (np.concatenate(q) for q in zip(*out)); s.dot = (net.t[s.i] * net.t[net.sa[s.j]]).sum(1); s.nearx = np.zeros(len(s.i), bool)
    def wj(s): net = s.net; return net.w[net.sa[s.j]] * (1 - s.t) + net.w[net.sb[s.j]] * s.t
    def gap(s): return s.d - s.net.w[s.i] - s.wj()
    def room(s):
        """Like gap, but true also for roads at an angle: from the line straight across road i at the sample to the edge of j. Seen this way a street 16 m up from a junction
        is not beside the cross street, however wide it is itself."""
        return s.d - s.wj() - s.net.w[s.i] * np.where(s.d < .1, 1, np.abs((s.to() * s.net.nrm[s.i]).sum(1)))
    def to(s): net = s.net; a = net.sa[s.j]; return (net.x[a] + (net.x[net.sb[s.j]] - net.x[a]) * s.t[:, None] - net.x[s.i]) / np.maximum(s.d, .1)[:, None]
    def reach(s):
        """How far a terrain triangle stretches from road i towards j, where they run side by side: 6 m along the grid, 8.5 m along its diagonals. A longer one touches both roads and tilts their edges."""
        x, z = s.to().T; return np.where(np.abs(s.dot) > .8, CELL * np.maximum(1, np.abs(x + z)), CELL)


def relate(net, P, dem_u):
    """rel: 0 same level, +1 i passes over j, -1 i passes under j. geo: driving distance when it matters."""
    cross, bad = find_crossings(net); mid = lambda s: ((net.x[net.sa[s]] + net.x[net.sb[s]]) / 2).round()
    for a, b in bad: log("roads cross on the same level without a junction:", net.edges[net.seid[a]].name or "-", "/", net.edges[net.seid[b]].name or "-", mid(a))
    ui, uj = net.u[P.i], np.where(P.t < .5, net.u[net.sa[P.j]], net.u[net.sb[P.j]])
    cost = np.full(len(P.i), np.inf); sign = np.zeros(len(P.i), int); M = net.matrix(); loc = np.full(net.nu, -1); by = np.argsort(ui, kind="stable"); at = np.searchsorted(ui[by], np.arange(net.nu + 1)); ox = np.argsort(net.ux[:, 0]); xs = net.ux[ox, 0]
    for a, b in cross:
        x, z = net.x[net.sa[a]]; r = GEO + 20; n = ox[np.searchsorted(xs, x - r):np.searchsorted(xs, x + r)]; n = np.sort(n[np.abs(net.ux[n, 1] - z) < r]); sub = M[n][:, n]; loc[n] = np.arange(len(n))
        fa, fb = (dijkstra(sub, True, loc[[net.u[net.sa[sg]], net.u[net.sb[sg]]]], limit=GEO, min_only=True) for sg in (a, b)); q = n[np.isfinite(np.minimum(fa, fb))]
        c = at[q + 1] - at[q]; k = by[np.repeat(at[q] - np.r_[0, np.cumsum(c)[:-1]], c) + np.arange(c.sum())]; k = k[loc[uj[k]] >= 0]; i, j = loc[ui[k]], loc[uj[k]]
        for c, sg in ((fa[i] + fb[j], 1), (fb[i] + fa[j], -1)):
            m = c < cost[k]; cost[k[m]] = c[m]; sign[k[m]] = sg
        loc[n] = -1
    geo = np.full(len(P.i), np.inf); gap = P.gap()
    need = np.isfinite(cost) | ((np.abs(dem_u[ui] - dem_u[uj]) > .5) & (gap < 14))
    lv = net.slvl + .5 * net.sbr
    li = np.full(net.ne, -9.0); np.maximum.at(li, net.sa, lv); np.maximum.at(li, net.sb, lv)
    need |= (li[P.i] != lv[P.j]) & (gap < 4)
    need |= (net.ecls[net.eid[P.i]] <= RAMP) & (net.ecls[net.seid[P.j]] <= RAMP) & (gap < 4)
    geo[need] = net.geodesics(ui[need], uj[need], 2 * GEO)
    rel = np.where(np.isfinite(cost) & (cost < geo), sign, 0)
    # No crossing nearby: a highway viaduct running along a city street is above it. Twin carriageways are never separated.
    hw = lambda c: (c == MOT) | (c == RAMP)
    ci, cj = net.ecls[net.eid[P.i]], net.ecls[net.seid[P.j]]
    m = (rel == 0) & ~np.isfinite(cost) & (geo > 160) & (li[P.i] != lv[P.j]) & need & (hw(ci) != hw(cj))
    rel[m] = np.where(li[P.i][m] > lv[P.j][m], 1, -1)
    # Side by side and neither on a bridge: the ground itself shows that they are level (an exit lane beside its highway, long before the overpass)
    m = (rel != 0) & (np.abs(P.dot) > .9) & (gap < 3) & (li[P.i] % 1 == 0) & (lv[P.j] % 1 == 0) & (np.abs(dem_u[ui] - dem_u[uj]) < 1); rel[m] = 0
    P.nearx = np.isfinite(cost)
    return cross, rel, geo


def needed_gap(dh):
    """Room a grass or wall-less slope needs between two at-grade roads with a height difference dh."""
    return np.where(dh < .4, 0.0, 3.0 + dh * 1.6)


def limit_widths(net, P, rel, geo, dem_u):
    """Pull widened edges back where they would swallow a median or a road on another level."""
    w0 = net.w.copy(); ei, ej = net.eid[P.i], net.seid[P.j]; ci, cj = net.ecls[ei], net.ecls[ej]
    hw = lambda c: (c == MOT) | (c == RAMP)
    uj = np.where(P.t < .5, net.u[net.sa[P.j]], net.u[net.sb[P.j]]); dh = np.abs(dem_u[net.u[P.i]] - dem_u[uj])
    anti = (P.dot < -.8) & net.eone[ei] & net.eone[ej] & (rel == 0)
    want = np.full(len(P.i), -1e9)
    want[anti & hw(ci) & hw(cj)] = 2.2; m = anti & ~(hw(ci) & hw(cj)); want[m] = .3
    m = (rel == 0) & (geo > 160) & (dh > .8) & (np.abs(P.dot) > .5); want[m] = np.maximum(want[m], needed_gap(dh[m]))
    # a viaduct edge directly beside or above a parallel road: do not overhang it
    m = (rel != 0) & (np.abs(P.dot) > .94); want[m] = np.maximum(want[m], .5)
    # two parallel one-way roads in the same direction that never meet (collector / distributor)
    m = (rel == 0) & (geo > 260) & hw(ci) & hw(cj) & (P.dot > .9); want[m] = np.maximum(want[m], 2.2)
    # a ramp that has just flown over and comes down beside the road it will join: stay clear until close to the merge
    m = (rel == 0) & P.nearx & (geo > 120) & hw(ci) & hw(cj); want[m] = np.maximum(want[m], 1.2)
    m = want > -1e8; i, d, wj, want = P.i[m], P.d[m], P.wj()[m], want[m]
    cmin = np.array([WMIN[c] for c in range(7)])[net.ecls[net.eid]] * w0
    f = np.clip((d - want) / (w0[i] + wj), 0, 1); lim = np.full(net.ne, np.inf); np.minimum.at(lim, i, w0[i] * f)
    net.w = taper(net, np.maximum(np.minimum(w0, lim), np.minimum(cmin, w0)))


def taper(net, w):
    """Half widths that change by no more than 1:14 along the road."""
    lk = links(net)
    for _ in range(60):
        n = w.copy()
        for a, b, l in lk: np.minimum.at(n, a, w[b] + l / 14); np.minimum.at(n, b, w[a] + l / 14)
        if np.abs(n - w).max() < .01: break
        w = n
    return w


def make_room(net, P, m, dv):
    """Two streets on a steep hillside, too close for the bank between them: both give up as much of their widened edges as that bank needs, if they have it."""
    i, j = P.i[m], P.j[m]; short = np.maximum(3.01 + (np.abs(dv[m]) - .12) / .36 - P.gap()[m], 0); least = np.array([WMIN[c] for c in range(7)])[net.ecls[net.eid]] * np.array([e.width / 2 for e in net.edges])[net.eid]
    spare = np.maximum(net.w - least, 0); a, b = net.sa[j], net.sb[j]; si, sj = spare[i], np.minimum(spare[a], spare[b]); f = np.minimum(short / np.maximum(si + sj, 1e-6), 1); w = net.w.copy()
    np.minimum.at(w, i, net.w[i] - f * si); np.minimum.at(w, a, net.w[a] - f * sj); np.minimum.at(w, b, net.w[b] - f * sj); net.w = taper(net, w)


def links(net):
    """Pairs of edge-samples that are consecutive along a stroke of one class: inside edges, and across nodes."""
    a, b, l = [net.sa], [net.sb], [net.slen]
    na, nb = [], []
    for ch in net.strokes:
        for (i, f), (j, g) in zip(ch, ch[1:]):
            e, q = net.edges[i], net.edges[j]
            if e.cls != q.cls: continue
            na.append(e.s0 + (e.n if f else 0)); nb.append(q.s0 + (0 if g else q.n))
    return [(np.concatenate(a), np.concatenate(b), np.concatenate(l)), (np.array(na, int), np.array(nb, int), np.zeros(len(na)))]


# class -> (smoothing length m, max grade, max crest curvature 1/m, max sag curvature)
PROFILE = {MOT: (70, .055, .0032, .0040), RAMP: (32, .085, .0050, .0060), PRI: (26, .10, .0068, .0080), SEC: (24, .11, .0072, .0090),
           TER: (18, .115, .0090, .011), RES: (14, .13, .013, .016), SVC: (11, .14, .018, .02)}


def node_pairs(net):
    """All pairs of road ends that meet at a node: node, sample at the node and direction (+1 the road leaves from it) of the one and of the other."""
    out = [(n, *(net.edges[i].s0 + (0 if s else net.edges[i].n) for i, s in (p, q)), 1 if p[1] else -1, 1 if q[1] else -1) for n, l in net.nodeedges.items() for k, p in enumerate(l) for q in l[k + 1:]]
    return np.array(out, int).reshape(-1, 5).T


def triples(net):
    """(u0,u1,u2,l1,l2,cls) for the bending terms, including across nodes for every near-straight pair of edges."""
    s = np.flatnonzero(net.seid[1:] == net.seid[:-1]); a = net.sa[s]; T = np.stack([net.u[a], net.u[a + 1], net.u[a + 2]], 1); l1, l2, c = net.slen[s], net.slen[s + 1], net.ecls[net.seid[s]]
    n, p, q, dp, dq = node_pairs(net); up, uq = net.u[p + dp], net.u[q + dq]; k = (-(net.t[p] * net.t[q]).sum(1) * dp * dq >= .82) & (up != uq); n, p, q, dp, dq = n[k], p[k], q[k], dp[k], dq[k]
    seg = lambda e, d: e - net.eid[e] - (d < 0); cp, cq = net.ecls[net.eid[p]], net.ecls[net.eid[q]]; lo, hi = np.minimum(cp, cq), np.maximum(cp, cq)
    return np.r_[T, np.stack([up[k], n, uq[k]], 1)], np.r_[l1, net.slen[seg(p, dp)]], np.r_[l2, net.slen[seg(q, dq)]], np.r_[c, np.where(lo > RAMP, hi, lo)]


class Rows:
    def __init__(s, n): s.n, s.r, s.c, s.v, s.b, s.k = n, [], [], [], [], 0
    def add(s, cols, vals, rhs, wt):
        """cols (m,q), vals (m,q), rhs (m), wt (m) or scalar"""
        m = len(cols)
        if not m: return
        wt = np.broadcast_to(wt, (m,)); s.r.append(np.repeat(np.arange(s.k, s.k + m), cols.shape[1])); s.c.append(cols.ravel())
        s.v.append((vals * wt[:, None]).ravel()); s.b.append(rhs * wt); s.k += m
    def solve(s, h=None, open_=None):
        """Least squares. With `open_`, only those unknowns move, the others stay as in h."""
        A = coo_matrix((np.concatenate(s.v), (np.concatenate(s.r), np.concatenate(s.c))), (s.k, s.n)).tocsr(); b = np.concatenate(s.b)
        if open_ is not None: A = A.tocsc(); b = b - A[:, ~open_] @ h[~open_]; A = A[:, open_].tocsr()
        x = splu((A.T @ A).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(A.T @ b)
        if open_ is None: return x
        h = h.copy(); h[open_] = x; return h


def around(net, u, cell=400.0):
    """The unknowns within about a kilometre of the unknowns u: far more than a change of height reaches."""
    g = np.floor((net.ux - net.ux.min(0)) / cell).astype(int); m = np.zeros(g.max(0) + 1, bool); m[tuple(g[u].T)] = True; return binary_dilation(m, np.ones((5, 5), bool))[tuple(g.T)]


def solve(net, P, rel, geo, dem_u, free_pairs=None, river=None, iters=28, verbose=True, start=None, loose=None):
    """Returns h per unknown and the height difference of every pair. free_pairs = same-level pairs released because the upper road became a deck,
    loose = pairs that count by their real room (see strained).
    start = (h of an earlier solve, unknowns where something is different now)."""
    n = net.nu; ln = np.zeros(n); np.add.at(ln, net.u[net.sa], net.slen / 2); np.add.at(ln, net.u[net.sb], net.slen / 2)
    # DEM weight: none on bridges, fading back in over the abutments where the bare-earth model is unreliable
    br = np.zeros(n, bool); br[net.u[net.sa[net.sbr]]] = br[net.u[net.sb[net.sbr]]] = True
    dist = net.distance(np.flatnonzero(br), 50)
    wd = np.sqrt(ln) * np.clip((dist - 4) / 26, 0, 1) + 1e-3
    tri, l1, l2, tc = triples(net); lm = (l1 + l2) / 2
    prof = np.array([PROFILE[c] for c in range(7)])
    # d2 = curvature
    cv = np.stack([1 / l1, -1 / l1 - 1 / l2, 1 / l2], 1) / lm[:, None]
    lam = prof[tc, 0] ** 2 * np.sqrt(lm); crest, sag = prof[tc, 2], prof[tc, 3]
    gu = np.stack([net.u[net.sa], net.u[net.sb]], 1); gv = np.stack([-1 / net.slen, 1 / net.slen], 1); gm = prof[net.ecls[net.seid], 1]
    pc = np.stack([net.u[P.i], net.u[net.sa[P.j]], net.u[net.sb[P.j]]], 1); pv = np.stack([np.ones(len(P.i)), -(1 - P.t), -P.t], 1)
    # repeated unknowns inside a row are summed by the sparse constructor, so shared nodes are harmless
    gap = P.gap(); room = gap if loose is None else np.where(loose, P.room(), gap); same = (rel == 0) & (P.over < 1)
    if free_pairs is not None: same &= ~free_pairs
    eq = same & (room < np.where(P.nearx & (geo > 120), .3, .8))
    inter = same & (room >= .8) & (room < 14); bi = br[net.u[P.i]] | br[net.u[net.sa[P.j]]] | br[net.u[net.sb[P.j]]]
    inter &= ~bi                                                 # a deck may leave its neighbour freely
    lim_dh = allow(room, P.reach())
    lim = np.where(np.abs(P.dot) > .9, .4, 2.5); up = (rel == 1) & (gap < lim); lo = (rel == -1) & (gap < lim)   # side by side is not over and under
    clr = up | lo; csgn = np.where(up, 1.0, -1.0)
    h, W = dem_u.copy(), 60.0; open_ = None
    if start: h, open_ = start[0], around(net, start[1])
    for it in range(1 if start else 0, iters):
        R = Rows(n)
        R.add(np.arange(n)[:, None], np.ones((n, 1)), dem_u, wd)
        R.add(tri, cv, np.zeros(len(tri)), lam)
        R.add(pc[eq], pv[eq], np.zeros(eq.sum()), 14.0)
        if it:
            c = (h[tri] * cv).sum(1); m = c < -crest; R.add(tri[m], cv[m], -crest[m], 6e4 * np.ones(m.sum()))
            m = c > sag; R.add(tri[m], cv[m], sag[m], 6e4 * np.ones(m.sum()))
            g = (h[gu] * gv).sum(1); m = np.abs(g) > gm; R.add(gu[m], gv[m], np.sign(g[m]) * gm[m], 900.0)
            dv = (h[pc] * pv).sum(1)
            m = clr & (dv * csgn < DECK_TO_ROAD + .02); R.add(pc[m], pv[m], csgn[m] * DECK_TO_ROAD, W)
            m = inter & (np.abs(dv) > lim_dh); R.add(pc[m], pv[m], np.sign(dv[m]) * lim_dh[m], 10.0)
            if river is not None:
                ri, rl = river; m = h[ri] < rl; R.add(ri[m][:, None], np.ones((m.sum(), 1)), rl[m], W)
        hn = R.solve(h, open_); d = np.abs(hn - h); ch = d.max(); h = hn if it < 12 else h + .7 * (hn - h)
        if it > 3 and ch < .004:
            if open_ is None: break
            open_ = None                                         # settled where it still moved: once more all together
        elif it > 3: open_ = around(net, d > 1e-3)
    if verbose:
        dv = (h[pc] * pv).sum(1); c = (h[tri] * cv).sum(1); g = (h[gu] * gv).sum(1)
        log(f"heights: {it + 1} iterations, last change {ch:.3f} m; clearance min {(dv * csgn)[clr].min(initial=99):.2f}; |h-dem| off bridges p50/p95/max "
            f"{np.percentile(np.abs(h - dem_u)[dist > 40], [50, 95, 100]).round(2)}; equal pairs max {np.abs(dv[eq]).max(initial=0):.2f}")
        for k in range(7): 
            m = tc == k; s = net.ecls[net.seid] == k; log(f"  {CLASSES[k]:12s} grade max {np.abs(g[s]).max(initial=0):.3f}  crest {-c[m].min(initial=0):.4f} sag {c[m].max(initial=0):.4f}")
    return h, (h[pc] * pv).sum(1)


def strained(net, P, rel, dv, loose):
    """Up to a junction a street is level with the cross street over half the width of both, which makes a gentle junction. Where the hill is too steep for that the two pull at each
    other and the street gets a kink instead. There only what really touches the cross street has to be level with it. Returns the pairs concerned."""
    could = (rel == 0) & (P.over < 1) & (P.gap() < .8) & (P.room() >= .8) & ~loose; key = net.eid[P.i].astype(np.int64) * len(net.edges) + net.seid[P.j]; return could & np.isin(key, key[could & (np.abs(dv) > .3)])


def conflicts(net, P, rel, deck, dv, loose):
    """Neighbouring ground-level roads whose solved heights still differ too much for the gap between them.
    Where narrower roads help, they become narrower. Returns slices to turn into decks (the upper road), the pairs that no longer constrain each other, and those that got more room.
    Not where a street climbs away from a junction (loose): no bridge there."""
    on = np.zeros(net.ne, bool); on[net.sa[deck]] = on[net.sb[deck]] = True; far = lambda: np.abs(dv) > allow(P.gap()) + .45
    m = (rel == 0) & (P.over < 1) & (P.gap() < 14) & (np.abs(P.dot) > .6) & far() & ~loose & ~deck[P.j] & ~on[P.i]; all_ = m
    if m.any(): make_room(net, P, m, dv); m = m & far()
    es = np.zeros(net.ne, bool); es[P.i[m & (dv > 0)]] = True; more = es[net.sa] | es[net.sb]
    lowj = P.j[m & (dv < 0)]; more[lowj] = True
    return more & ~deck, m, all_ & ~m
