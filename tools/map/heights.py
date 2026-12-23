"""Relations between neighbouring roads, local width limits, and the single height solve for the whole network."""
import numpy as np
from collections import defaultdict
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import splu
from common import *
from network import find_crossings, build_strokes
from decks import allow

DECK_TO_ROAD = 6.15          # target; >= 5 m stays clear below a 1 m thick deck
GEO = 220.0
WMIN = {MOT: 0.72, RAMP: 0.68, PRI: 0.66, SEC: 0.66, TER: 0.66, RES: 0.66, SVC: 0.8}   # share of the widened width that is never given up


class Pairs:
    """For each edge-sample i the closest point on every other nearby edge: seg j, param t, distance d."""
    def __init__(s, net, reach=14.0):
        R = net.w + net.w.max() + reach
        pi, si, t, d = net.segs_near(net.x, R); ov = net.over
        m = net.eid[pi] != net.seid[si]; pi, si, t, d, ov = pi[m], si[m], t[m], d[m], ov[m]
        o = np.lexsort((d, net.seid[si], pi)); pi, si, t, d, ov = pi[o], si[o], t[o], d[o], ov[o]
        first = np.r_[True, (pi[1:] != pi[:-1]) | (net.seid[si[1:]] != net.seid[si[:-1]])]
        s.i, s.j, s.t, s.d, s.over = pi[first], si[first], t[first], d[first], ov[first]
        s.net = net
        s.wj = lambda: net.w[net.sa[s.j]] * (1 - s.t) + net.w[net.sb[s.j]] * s.t
        s.dot = (net.t[s.i] * net.t[net.sa[s.j]]).sum(1)
    def gap(s): return s.d - s.net.w[s.i] - s.wj()


def relate(net, P, dem_u):
    """rel: 0 same level, +1 i passes over j, -1 i passes under j. geo: driving distance when it matters."""
    cross, bad = find_crossings(net)
    ui, uj = net.u[P.i], np.where(P.t < .5, net.u[net.sa[P.j]], net.u[net.sb[P.j]])
    cost = np.full(len(P.i), np.inf); sign = np.zeros(len(P.i), int); full = np.full(net.nu, np.inf)
    for a, b in cross:
        def field(sg):
            f = full.copy()
            for q in (net.u[net.sa[sg]], net.u[net.sb[sg]]):
                for k, v in net.geodesic(int(q), GEO).items(): f[k] = min(f[k], v)
            return f
        fa, fb = field(a), field(b)
        for c, sg in ((fa[ui] + fb[uj], 1), (fb[ui] + fa[uj], -1)):
            m = c < cost; cost[m] = c[m]; sign[m] = sg
    geo = np.full(len(P.i), np.inf)
    need = np.isfinite(cost) | ((np.abs(dem_u[ui] - dem_u[uj]) > .5) & (P.gap() < 14))
    lv = net.slvl + .5 * net.sbr
    li = np.full(net.ne, -9.0); np.maximum.at(li, net.sa, lv); np.maximum.at(li, net.sb, lv)
    need |= (li[P.i] != lv[P.j]) & (P.gap() < 4)
    need |= (net.ecls[net.eid[P.i]] <= RAMP) & (net.ecls[net.seid[P.j]] <= RAMP) & (P.gap() < 4)
    idx = np.nonzero(need)[0]; order = idx[np.argsort(ui[idx], kind="stable")]; last, g = -1, None
    for k in order:
        if ui[k] != last: last = ui[k]; g = net.geodesic(int(last), 2 * GEO)
        geo[k] = g.get(int(uj[k]), np.inf)
    rel = np.where(np.isfinite(cost) & (cost < geo), sign, 0)
    # No crossing nearby: a highway viaduct running along a city street is above it. Twin carriageways are never separated.
    hw = lambda c: (c == MOT) | (c == RAMP)
    ci, cj = net.ecls[net.eid[P.i]], net.ecls[net.seid[P.j]]
    m = (rel == 0) & ~np.isfinite(cost) & (geo > 160) & (li[P.i] != lv[P.j]) & need & (hw(ci) != hw(cj))
    rel[m] = np.where(li[P.i][m] > lv[P.j][m], 1, -1)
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
    w = np.maximum(np.minimum(w0, lim), np.minimum(cmin, w0))
    lk = links(net)
    for _ in range(60):                                          # taper at 1:14 along the road
        n = w.copy()
        for a, b, l in lk: np.minimum.at(n, a, w[b] + l / 14); np.minimum.at(n, b, w[a] + l / 14)
        if np.abs(n - w).max() < .01: break
        w = n
    net.w = w
    return w0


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


def triples(net):
    """(u0,u1,u2,l1,l2,cls) for the bending terms, including across nodes for every near-straight pair of edges."""
    rows = []
    for e in net.edges:
        u, l = e.u, net.slen[_seg0(net, e):_seg0(net, e) + e.n]
        for k in range(1, e.n): rows.append((u[k - 1], u[k], u[k + 1], l[k - 1], l[k], e.cls))
    for n, l in net.nodeedges.items():
        for x in range(len(l)):
            for y in range(x + 1, len(l)):
                (i, sa), (j, sb) = l[x], l[y]; e, f = net.edges[i], net.edges[j]
                ta = net.t[e.s0 if sa else e.s0 + e.n] * (1 if sa else -1); tb = net.t[f.s0 if sb else f.s0 + f.n] * (1 if sb else -1)
                if -(ta @ tb) < .82: continue
                ua, ub = e.u[1 if sa else -2], f.u[1 if sb else -2]
                la, lb = net.slen[_seg0(net, e) + (0 if sa else e.n - 1)], net.slen[_seg0(net, f) + (0 if sb else f.n - 1)]
                if ua == ub: continue
                rows.append((ua, n, ub, la, lb, max(e.cls, f.cls) if min(e.cls, f.cls) > RAMP else min(e.cls, f.cls)))
    a = np.array(rows); return a[:, :3].astype(int), a[:, 3], a[:, 4], a[:, 5].astype(int)


def _seg0(net, e): return e.s0 - e.eid          # segs are numbered like samples minus one per preceding edge


class Rows:
    def __init__(s, n): s.n, s.r, s.c, s.v, s.b, s.k = n, [], [], [], [], 0
    def add(s, cols, vals, rhs, wt):
        """cols (m,q), vals (m,q), rhs (m), wt (m) or scalar"""
        m = len(cols)
        if not m: return
        wt = np.broadcast_to(wt, (m,)); s.r.append(np.repeat(np.arange(s.k, s.k + m), cols.shape[1])); s.c.append(cols.ravel())
        s.v.append((vals * wt[:, None]).ravel()); s.b.append(rhs * wt); s.k += m
    def solve(s):
        A = coo_matrix((np.concatenate(s.v), (np.concatenate(s.r), np.concatenate(s.c))), (s.k, s.n)).tocsr(); b = np.concatenate(s.b)
        return splu((A.T @ A).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(A.T @ b)


def solve(net, P, rel, geo, dem_u, free_pairs=None, river=None, iters=28, verbose=True):
    """Returns h per unknown. free_pairs = same-level pairs released because the upper road became a deck."""
    n = net.nu; ln = np.zeros(n); np.add.at(ln, net.u[net.sa], net.slen / 2); np.add.at(ln, net.u[net.sb], net.slen / 2)
    # DEM weight: none on bridges, fading back in over the abutments where the bare-earth model is unreliable
    dist = np.full(n, 1e9); br = np.zeros(n, bool); br[net.u[net.sa[net.sbr]]] = br[net.u[net.sb[net.sbr]]] = True
    for q in np.nonzero(br)[0]: dist[q] = 0
    for _ in range(6):
        for a, b in ((net.u[net.sa], net.u[net.sb]), (net.u[net.sb], net.u[net.sa])): np.minimum.at(dist, a, dist[b] + net.slen)
    wd = np.sqrt(ln) * np.clip((dist - 4) / 26, 0, 1) + 1e-3
    tri, l1, l2, tc = triples(net); lm = (l1 + l2) / 2
    prof = np.array([PROFILE[c] for c in range(7)])
    # d2 = curvature
    cv = np.stack([1 / l1, -1 / l1 - 1 / l2, 1 / l2], 1) / lm[:, None]
    lam = prof[tc, 0] ** 2 * np.sqrt(lm); crest, sag = prof[tc, 2], prof[tc, 3]
    gu = np.stack([net.u[net.sa], net.u[net.sb]], 1); gv = np.stack([-1 / net.slen, 1 / net.slen], 1); gm = prof[net.ecls[net.seid], 1]
    pc = np.stack([net.u[P.i], net.u[net.sa[P.j]], net.u[net.sb[P.j]]], 1); pv = np.stack([np.ones(len(P.i)), -(1 - P.t), -P.t], 1)
    # repeated unknowns inside a row are summed by the sparse constructor, so shared nodes are harmless
    gap = P.gap(); same = (rel == 0) & (P.over < 1)
    if free_pairs is not None: same &= ~free_pairs
    eq = same & (gap < np.where(P.nearx & (geo > 120), .3, .8))
    inter = same & (gap >= .8) & (gap < 14); bi = br[net.u[P.i]] | br[net.u[net.sa[P.j]]] | br[net.u[net.sb[P.j]]]
    inter &= ~bi                                                 # a deck may leave its neighbour freely
    lim_dh = allow(gap)
    lim = np.where(np.abs(P.dot) > .9, .4, 2.5); up = (rel == 1) & (gap < lim); lo = (rel == -1) & (gap < lim)   # side by side is not over and under
    clr = up | lo; csgn = np.where(up, 1.0, -1.0)
    h = dem_u.copy(); W = 60.0
    for it in range(iters):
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
        hn = R.solve(); ch = np.abs(hn - h).max(); h = hn if it < 12 else h + .7 * (hn - h)
        if it > 3 and ch < .004: break
    if verbose:
        dv = (h[pc] * pv).sum(1); c = (h[tri] * cv).sum(1); g = (h[gu] * gv).sum(1)
        log(f"heights: {it + 1} iterations, last change {ch:.3f} m; clearance min {(dv * csgn)[clr].min():.2f}; |h-dem| off bridges p50/p95/max "
            f"{np.percentile(np.abs(h - dem_u)[dist > 40], [50, 95, 100]).round(2)}; equal pairs max {np.abs(dv[eq]).max():.2f}")
        for k in range(7): 
            m = tc == k; s = net.ecls[net.seid] == k; log(f"  {CLASSES[k]:12s} grade max {np.abs(g[s]).max():.3f}  crest {-c[m].min():.4f} sag {c[m].max():.4f}")
    return h, (h[pc] * pv).sum(1)


def conflicts(net, P, rel, deck, dv):
    """Neighbouring ground-level roads whose solved heights still differ too much for the gap between them.
    Returns slices to turn into decks (the upper road) and the pairs that no longer constrain each other."""
    gap = P.gap(); on = np.zeros(net.ne, bool); on[net.sa[deck]] = on[net.sb[deck]] = True
    lim = allow(gap) + .45
    m = (rel == 0) & (P.over < 1) & (gap < 14) & (np.abs(P.dot) > .6) & (np.abs(dv) > lim) & ~deck[P.j] & ~on[P.i]
    es = np.zeros(net.ne, bool); es[P.i[m & (dv > 0)]] = True; more = es[net.sa] | es[net.sb]
    lowj = P.j[m & (dv < 0)]; more[lowj] = True
    return more & ~deck, m
