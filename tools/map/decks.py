"""Which stretches are bridges, how they group into sheets, and height blending between overlapping roads."""
import numpy as np, shapely
from collections import defaultdict, deque
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from common import *

OPEN = 29.0        # a deck reaches at least this far past the edge of the road below (terrain needs room to climb)
SEAT = 15.0        # the first metres of a deck lie on the ground: two slices, so that the terrain falling away behind them cannot tilt the corner under the very end


def allow(gap, reach=6.0):
    """Height difference two ground-level roads may have for the room between their edges, on a 6 m terrain grid. reach = Pairs.reach(): where a triangle is longer, less."""
    return .12 + .36 * np.maximum(0, gap - 3.0 - 1.2 * (reach - 6))


def quads(net, segs, extra=0.0, lo=None, hi=None):
    """Corridor polygons of road slices. Hull of the four offset points, so tight bends never fold over."""
    a, b = net.sa[segs], net.sb[segs]; wa, wb = net.w[a] + extra, net.w[b] + extra
    p = np.stack([net.x[a] + net.nrm[a] * wa[:, None], net.x[b] + net.nrm[b] * wb[:, None],
                  net.x[b] - net.nrm[b] * wb[:, None], net.x[a] - net.nrm[a] * wa[:, None]], 1)
    return shapely.convex_hull(shapely.multipoints(shapely.points(p)))


def flag_decks(net, P, rel, forced, h, du):
    """Per slice: does it run on a deck? Starts from OSM bridges, grows until every opening, junction and merge is consistent. h, du = height of the road and of the ground per unknown."""
    ns = len(net.sa); ua, ub = net.u[net.sa], net.u[net.sb]; deck = net.sbr.copy(); deck |= forced
    # reach over whatever passes underneath
    m = rel == 1; keys = set(zip(P.i[m].tolist(), net.seid[P.j[m]].tolist())); up = np.unique(P.i[m])
    esd = np.zeros(net.ne, bool)
    for off in (-1, 0, 1):
        pts = net.x[up] + net.nrm[up] * (net.w[up] * off)[:, None]; pi, si, t, d = net.segs_near(pts, net.w.max() + OPEN)
        g = d - np.minimum(net.w[net.sa[si]], net.w[net.sb[si]])
        for k in np.nonzero(g < OPEN)[0]:
            if (int(up[pi[k]]), int(net.seid[si[k]])) in keys: esd[up[pi[k]]] = True
    deck |= esd[net.sa] | esd[net.sb]
    par = (rel == 0) & (P.gap() < 1.0) & (np.abs(P.dot) > .8) & (P.over < 1)
    pi, pj = P.i[par], P.j[par]; nodeseg = lambda n: [(net.edges[i].s0 - i + (0 if s else net.edges[i].n - 1), i, s) for i, s in net.nodeedges[n]]
    # ends grow by a seat length beyond the OSM bridge
    base = deck.copy(); dist = net.distance(np.unique(np.r_[ua[deck], ub[deck]]), 60); deck |= np.minimum(dist[ua], dist[ub]) < .5; deck |= np.maximum(dist[ua], dist[ub]) < SEAT + 4
    # and by another slice where the ground drops away below the seat: the wall of a cutting begins before the place where the map data start the bridge. Not into a junction
    dend, _ = end_distance(net, deck); hang = h - du
    for out, inn, o in ((ua, ub, -1), (ub, ua, 1)):
        for s in np.nonzero(deck & (dend[out] < SEAT - 1) & (dend[inn] >= SEAT - 1) & (hang[inn] > 3) & (hang[out] < 1.5))[0].tolist():
            if 0 <= (q := s + 2 * o) < ns and net.seid[q] == net.seid[s] and deck[s + o] and (out[q] >= net.nn or len(net.nodeedges[int(out[q])]) < 3): deck[q] = True
    hj = h[net.u[net.sa[P.j]]] * (1 - P.t) + h[net.u[net.sb[P.j]]] * P.t; drop = h[net.u[P.i]] - hj; below = (P.gap() < 9.5) & (drop > .1)
    steep = (P.gap() < 14) & (drop > .2 + .8 * allow(P.gap())) & (P.over < 1) & (np.abs(P.dot) > .6)
    for it in range(60):
        n0 = deck.sum()
        # junctions: a deck that touches a real junction carries the whole junction
        for n in np.unique(np.r_[ua[deck], ub[deck]]).tolist():
            if n >= net.nn: break
            inc = nodeseg(n)
            if len(inc) < 3 or not any(deck[s] for s, _, _ in inc) or all(deck[s] for s, _, _ in inc) and it: continue
            wmax = max(net.w[net.edges[i].s0 + (0 if st else net.edges[i].n)] for _, i, st in inc)
            for s, i, st in inc:
                e = net.edges[i]; L = 0; k = 0
                while k < e.n and L < wmax + 9:
                    q = s + k if st else s - k; deck[q] = True; L += net.slen[q]; k += 1
        # roads merging side by side share the deck
        esdeck = np.zeros(net.ne, bool); esdeck[net.sa[deck]] = True; esdeck[net.sb[deck]] = True
        hit = pi[deck[pj]]; f = np.zeros(net.ne, bool); f[hit] = True; deck |= f[net.sa] & f[net.sb]
        # ground cannot rise to a road right beside a lower deck, so the higher road stays on its own deck until it is clear
        dend, _ = end_distance(net, deck); seat = deck & (np.minimum(dend[ua], dend[ub]) < SEAT - 1); m = below & deck[P.j] & ~seat[P.j]
        on = np.zeros(net.ne, bool); on[net.sa[deck]] = on[net.sb[deck]] = True; m |= steep & on[P.i] & ~deck[P.j]          # nor can a bank fit between a seated deck end and a much lower street
        f = np.zeros(net.ne, bool); f[P.i[m]] = True; f = f[net.sa] | f[net.sb]; low = f & (seat | ~deck)
        if low.any():
            deck |= low; near = np.zeros(net.nu, bool); near[ua[low & seat]] = near[ub[low & seat]] = True; deck |= near[ua] | near[ub]
        # no short islands of ground between two decks
        for e in (net.edges[i] for i in np.unique(net.seid[deck]).tolist()):
            s = e.s0 - e.eid; d = deck[s:s + e.n]
            if d.all(): continue
            k = 0
            while k < e.n:
                if d[k]: k += 1; continue
                q = k
                while q < e.n and not d[q]: q += 1
                if k > 0 and q < e.n and net.slen[s + k:s + q].sum() < 34: deck[s + k:s + q] = True
                k = q
        if deck.sum() == n0: break
    return deck


def end_distance(net, deck):
    """Metres along the deck to its nearest end, per unknown (1e9 off the decks and far from any end)."""
    ua, ub = net.u[net.sa], net.u[net.sb]; on = np.zeros(net.nu, bool); off = np.zeros(net.nu, bool)
    on[ua[deck]] = on[ub[deck]] = True; off[ua[~deck]] = off[ub[~deck]] = True; ends = np.nonzero(on & off)[0]
    return net.distance(ends, 480, deck), ends


class Blend:
    """Height at any (x,z) from a set of road slices: flat across a road, blended where several overlap."""
    def __init__(s, net, segs, h):
        s.net, s.segs = net, np.asarray(segs); a, b = net.sa[s.segs], net.sb[s.segs]
        s.a, s.v = net.x[a], net.x[b] - net.x[a]; s.l2 = np.maximum((s.v ** 2).sum(1), 1e-9)
        s.wa, s.wb, s.ha, s.hb = net.w[a], net.w[b], h[net.u[a]], h[net.u[b]]
        s.tree = shapely.STRtree(shapely.linestrings(np.stack([net.x[a], net.x[b]], 1))); s.wmax = max(s.wa.max(), s.wb.max())

    def __call__(s, pts, reach, beyond=1e9, own=0, ahead=None):
        """-> height (nan if nothing near), lateral gap to the nearest road edge. own: how much sooner a road beside the one the point lies on is left out; roads that cross flow into each other.
        ahead (n, 2): how many times a metre counts before the start and beyond the end of every slice, after the first 4 m"""
        pts = np.asarray(pts, float); n = len(pts); H = np.full(n, np.nan); G = np.full(n, np.inf)
        pi, si = s.tree.query(shapely.points(pts), predicate="dwithin", distance=s.wmax + reach)
        r = pts[pi] - s.a[si]; raw = (r * s.v[si]).sum(1) / s.l2[si]; t = np.clip(raw, 0, 1); L = np.sqrt(s.l2[si])
        over = np.abs(raw - t) * L; d = np.hypot(*(r - s.v[si] * t[:, None]).T); w = s.wa[si] * (1 - t) + s.wb[si] * t
        lat = np.sqrt(np.maximum(d * d - over * over, 0)); g = np.where(over > .01, np.hypot(np.maximum(lat - w, 0), over if ahead is None else over + (ahead[si, (raw > 1).astype(int)] - 1) * np.maximum(over - 4, 0)), d - w)     # corridor slices have flat ends
        k = (g < reach) & (over < beyond); pi, si, t, over, d, g = pi[k], si[k], t[k], over[k], d[k], g[k]
        np.minimum.at(G, pi, g); g = np.maximum(g, 0)
        if own:
            o = np.lexsort((s.v[si, 0], d, g, pi)); f = o[np.r_[True, np.diff(pi[o]) > 0][:len(o)]]; near = np.zeros(n, int); near[pi[f]] = si[f]; near = near[pi]
            c = np.abs((s.v[si] * s.v[near]).sum(1)) / np.sqrt(s.l2[si] * s.l2[near]); g = g + own * np.clip((c - .7) / .2, 0, 1) * (g - np.maximum(G[pi], 0))
        wt = np.exp(-np.minimum(over / .6, 60)) / (.15 * d + g + .25) ** 3 + 1e-30
        sw = np.bincount(pi, wt, n)
        hh = s.ha[si] * (1 - t) + s.hb[si] * t; m = sw > 0
        H[m] = np.bincount(pi, wt * hh, n)[m] / sw[m]; return H, G


def sheets(net, deck, h, rel, P):
    """Group deck slices so that no sheet lies over itself. Returns sheet id per slice (-1 = ground)."""
    if not deck.any(): return np.full(len(net.sa), -1), 0
    segs = np.nonzero(deck)[0]; idx = np.full(len(net.sa), -1); idx[segs] = np.arange(len(segs)); q = quads(net, segs, .4)
    tree = shapely.STRtree(q); i, j = tree.query(q, predicate="intersects"); k = i < j; i, j = i[k], j[k]
    si, sj = segs[i], segs[j]; mid = lambda s: (h[net.u[net.sa[s]]] + h[net.u[net.sb[s]]]) / 2
    c = lambda s: (net.x[net.sa[s]] + net.x[net.sb[s]]) / 2
    # compare heights at the point of j closest to the middle of i
    a, v = net.x[net.sa[sj]], net.x[net.sb[sj]] - net.x[net.sa[sj]]; t = np.clip(((c(si) - a) * v).sum(1) / (v * v).sum(1), 0, 1)
    hj = h[net.u[net.sa[sj]]] * (1 - t) + h[net.u[net.sb[sj]]] * t; dh = np.abs(mid(si) - hj)
    ua, ub = net.u[net.sa], net.u[net.sb]
    cons = (ua[si] == ua[sj]) | (ua[si] == ub[sj]) | (ub[si] == ua[sj]) | (ub[si] == ub[sj])
    conf = (dh > 1.2) & ~cons; tie = ~conf & ~cons
    n = len(segs); _, grp = connected_components(coo_matrix((np.ones(tie.sum()), (i[tie], j[tie])), (n, n)), False)
    ng = grp.max() + 1; bad = defaultdict(set); lk = defaultdict(set)
    for a, b in zip(grp[i[conf]], grp[j[conf]]):
        if a == b: log("WARNING sheet group overlaps itself near", c(segs[grp == a][:1]).round()); continue
        bad[a].add(b); bad[b].add(a)
    byu = defaultdict(set)
    for g, s in zip(grp, segs): byu[ua[s]].add(g); byu[ub[s]].add(g)
    for gs in byu.values():
        for a in gs:
            for b in gs:
                if a != b: lk[a].add(b)
    sheet = np.full(ng, -1); ns = 0
    for r in range(ng):
        if sheet[r] >= 0: continue
        members = {r}; sheet[r] = ns; Q = deque([r]); banned = set(bad[r])
        while Q:
            a = Q.popleft()
            for b in lk[a]:
                if sheet[b] < 0 and b not in banned: sheet[b] = ns; members.add(b); banned |= bad[b]; Q.append(b)
        ns += 1
    out = np.full(len(net.sa), -1); out[segs] = sheet[grp]; return out, ns
