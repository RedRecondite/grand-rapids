"""OSM ways -> widened, horizontally smoothed road network sampled every ~8 m, plus which road passes over which."""
import heapq, math
from collections import defaultdict
import numpy as np, shapely
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from common import *

CLS_OF = {"motorway": MOT, "motorway_link": RAMP, "trunk": PRI, "trunk_link": PRI, "primary": PRI, "primary_link": PRI,
          "secondary": SEC, "secondary_link": SEC, "tertiary": TER, "tertiary_link": TER, "unclassified": TER,
          "residential": RES, "living_street": RES, "service": SVC}
DEF_LANES2 = {MOT: 6, RAMP: 2, PRI: 4, SEC: 4, TER: 2, RES: 2, SVC: 1}
DEF_LANES1 = {MOT: 3, RAMP: 1, PRI: 2, SEC: 2, TER: 2, RES: 1, SVC: 1}
LANE = 3.4
SHOULDER = {MOT: 1.4, RAMP: 1.4, PRI: 0.6, SEC: 0.6, TER: 1.6, RES: 1.4, SVC: 0.6}   # real metres added to lanes
SPEED = {MOT: 26, RAMP: 17, PRI: 15, SEC: 14, TER: 13, RES: 11, SVC: 6}
STEP = 8.0
# The two pedestrian truss bridges, opened up as shortcuts. (name, bridge way, west / east connector points in x,z)
FOOT_DECKS = [("Blue Bridge", 183671861), ("Gillett Bridge", 540327390)]


class Edge:
    __slots__ = ("a", "b", "p", "lvl", "br", "cls", "name", "lanes", "oneway", "width", "speed", "foot", "s0", "n", "u", "w", "eid")
    def __init__(s, a, b, p, lvl, br, cls, name, lanes, oneway, width, speed, foot=False):
        s.a, s.b, s.p, s.lvl, s.br, s.cls, s.name, s.lanes, s.oneway, s.width, s.speed, s.foot = a, b, p, lvl, br, cls, name, lanes, oneway, width, speed, foot


def seg_len(p): return np.hypot(*np.diff(p, axis=0).T)


def way_attrs(t, scale, foot=False):
    if foot: return dict(cls=SVC, name="", lanes=1, oneway=False, width=7.6, speed=SPEED[SVC])
    cls = CLS_OF[t["highway"]]
    ow = t.get("oneway") in ("yes", "1", "-1", "true") or cls == MOT and t.get("oneway") != "no" or t.get("junction") in ("roundabout", "circular")
    try: lanes = int(float(t["lanes"].split(";")[0]))
    except Exception: lanes = (DEF_LANES1 if ow else DEF_LANES2)[cls]
    lanes = max(1, min(lanes, 7))
    if cls == SVC: lanes, w = 1, max(7.0, 4.4 * scale)
    else:
        w = (lanes * LANE + SHOULDER[cls]) * scale
        w = max(w, 8.0 if cls == RAMP else 11.0 if not ow else 9.0)
        w = min(w, 26.0)
    return dict(cls=cls, name=t.get("name") or ({"US 131": "US-131", "I 196": "I-196"}.get(t.get("ref"), t.get("ref") or "")),
                lanes=lanes, oneway=ow, width=w, speed=SPEED[cls])


def drivable(t):
    h = t.get("highway")
    if h not in CLS_OF or t.get("area") == "yes": return False
    if h == "service":
        if not (t.get("service") == "alley" or t.get("name") and "Entrance" not in t["name"]): return False
        if t.get("tunnel") or t.get("covered") == "yes": return False
        if t.get("access") in ("private", "no"): return False
    return True


def layer_of(t):
    try: l = int(t["layer"])
    except Exception: l = None
    br = t.get("bridge", "no") != "no"
    if t.get("tunnel", "no") != "no": return (l if l is not None else -1), False
    if br: return (l if l else 1), True
    return (l or 0), False


def load_edges(osm, scale):
    ways = [w for w in osm.ways.values() if drivable(w.get("tags", {}))]
    use = defaultdict(int)
    for w in ways:
        for k, n in enumerate(w["nodes"]): use[n] += 2 if k in (0, len(w["nodes"]) - 1) else 1
    pos, edges = {}, []
    for w in ways:
        t = w["tags"]; at = way_attrs(t, scale); lvl, br = layer_of(t)
        ns = [n for n in w["nodes"] if n in osm.xy]
        if t.get("oneway") == "-1": ns.reverse()
        if len(ns) < 2: continue
        cur = [ns[0]]
        for n in ns[1:]:
            if n == cur[-1]: continue
            cur.append(n)
            if use[n] >= 2 or n == ns[-1]:
                parts = [cur] if cur[0] != cur[-1] else [cur[:len(cur) // 2 + 1], cur[len(cur) // 2:]]
                for c in parts:
                    if len(c) < 2: continue
                    p = np.array([osm.xy[q] for q in c]); pos[c[0]] = p[0]; pos[c[-1]] = p[-1]
                    edges.append(Edge(c[0], c[-1], p, np.full(len(p) - 1, lvl), np.full(len(p) - 1, br), **at))
                cur = [n]
    # traffic signals sit on the approaches, assign to the closest real junction later
    sig = np.array([osm.xy[i] for i, n in osm.nodes.items() if n.get("tags", {}).get("highway") == "traffic_signals"])
    return add_foot_decks(osm, edges, pos), pos, sig


def add_foot_decks(osm, edges, pos):
    nid = -1000
    for name, wid in FOOT_DECKS:
        if wid not in osm.ways: log("missing foot deck", name); continue
        p = np.array(osm.line(osm.ways[wid])); at = way_attrs({}, 1, True); at["name"] = name
        p = p[[0, -1]] if len(p) > 2 else p                     # both are straight spans
        ends = []
        for end, inner in ((p[0], p[-1]), (p[-1], p[0])):
            d = (end - inner) / np.hypot(*(end - inner)); best = None
            for e in edges:                                      # connect to the nearest street ahead of the bridge end
                if e.cls in (MOT, RAMP) or e.foot: continue
                ls = shapely.LineString(e.p)
                if ls.distance(shapely.Point(end)) > 140: continue
                for off in (0, 10, 25, 45, 70, 100, 130):
                    q = end + d * off; s = ls.project(shapely.Point(q)); c = np.array(ls.interpolate(s).coords[0]); v = c - end
                    L = np.hypot(*v)
                    if L < 12: continue
                    cosang = v @ d / L
                    if cosang < .55: continue
                    cost = L * (1 + 1.5 * (1 - cosang))
                    if best is None or cost < best[0]: best = (cost, e, s, c)
            if best is None: log("no street near", name, end); ends.append(None); continue
            _, e, s, c = best; L = seg_len(e.p).sum()
            if s < 14: node = e.a
            elif s > L - 14: node = e.b
            else:
                nid -= 1; node = nid; pos[node] = c
                cum = np.r_[0, np.cumsum(seg_len(e.p))]; k = int(np.searchsorted(cum, s) - 1)
                edges.remove(e)
                for a, b, pp, sl in ((e.a, node, np.vstack([e.p[:k + 1], c]), slice(0, k + 1)), (node, e.b, np.vstack([c, e.p[k + 1:]]), slice(k, None))):
                    edges.append(Edge(a, b, pp, e.lvl[sl], e.br[sl], e.cls, e.name, e.lanes, e.oneway, e.width, e.speed))
            ends.append((node, pos[node]))
        pts, lv, br = [p[0], p[-1]], [1], [True]
        if ends[0]: pts.insert(0, ends[0][1]); lv.insert(0, 0); br.insert(0, False)
        if ends[1]: pts.append(ends[1][1]); lv.append(0); br.append(False)
        ids = []
        for en, q in zip(ends, (pts[0], pts[-1])):
            if en: ids.append(en[0])
            else: nid -= 1; pos[nid] = q; ids.append(nid)
        edges.append(Edge(ids[0], ids[1], np.array(pts), np.array(lv), np.array(br), foot=True, **at))
        log("foot deck", name, "length", round(seg_len(np.array(pts)).sum()), "ends", [tuple(np.round(q)) for q in (pts[0], pts[-1])])
    return edges


def clip_to_bounds(edges, pos):
    m = 3.0; box = shapely.box(X0 + m, Z0 + m, X1 - m, Z1 - m); out = []; nid = -5000
    inside = lambda q: X0 + m < q[0] < X1 - m and Z0 + m < q[1] < Z1 - m
    for e in edges:
        if all(inside(q) for q in e.p): out.append(e); continue
        g = shapely.LineString(e.p).intersection(box)
        for l in ([g] if g.geom_type == "LineString" else [q for q in getattr(g, "geoms", []) if q.geom_type == "LineString"]):
            if l.is_empty or l.length < 25: continue
            p = np.array(l.coords); full = shapely.LineString(e.p); cum = np.r_[0, np.cumsum(seg_len(e.p))]
            mid = [full.project(shapely.Point((p[k] + p[k + 1]) / 2)) for k in range(len(p) - 1)]
            k = np.clip(np.searchsorted(cum, mid) - 1, 0, len(e.lvl) - 1)
            ends = []
            for q, orig in ((p[0], e.a), (p[-1], e.b)):
                if inside(q) and np.hypot(*(np.array(pos[orig]) - q)) < 1e-6: ends.append(orig)
                else: nid -= 1; pos[nid] = q; ends.append(nid)
            out.append(Edge(ends[0], ends[1], p, e.lvl[k], e.br[k], e.cls, e.name, e.lanes, e.oneway, e.width, e.speed, e.foot))
    return out


def largest_component(edges):
    par = {}
    def f(a):
        while par.setdefault(a, a) != a: par[a] = par[par[a]]; a = par[a]
        return a
    for e in edges: par[f(e.a)] = f(e.b)
    L = defaultdict(float)
    for e in edges: L[f(e.a)] += seg_len(e.p).sum()
    r = max(L, key=L.get); keep = [e for e in edges if f(e.a) == r]
    log(f"component keeps {len(keep)}/{len(edges)} edges, {L[r] / 1000:.0f} of {sum(L.values()) / 1000:.0f} km"); return keep


def merge_degree2(edges):
    """Join edges at nodes where nothing changes, so an edge runs junction to junction."""
    inc = defaultdict(list)
    for e in edges: inc[e.a].append(e); inc[e.b].append(e)
    alive = {id(e): e for e in edges}
    for n in list(inc):
        l = inc[n]
        if len(l) != 2 or l[0] is l[1]: continue
        e, f = l
        if (e.cls, e.name, e.lanes, e.oneway, e.foot) != (f.cls, f.name, f.lanes, f.oneway, f.foot): continue
        if e.b != n and f.b == n: e, f = f, e
        rev = lambda q: (q.p[::-1], q.lvl[::-1], q.br[::-1], q.b, q.a)
        ep = (e.p, e.lvl, e.br, e.a, e.b) if e.b == n else None if e.oneway else rev(e)
        fp = (f.p, f.lvl, f.br, f.a, f.b) if f.a == n else None if f.oneway else rev(f)
        if ep is None or fp is None or ep[3] == fp[4]: continue
        g = Edge(ep[3], fp[4], np.vstack([ep[0], fp[0][1:]]), np.r_[ep[1], fp[1]], np.r_[ep[2], fp[2]], e.cls, e.name, e.lanes, e.oneway, e.width, e.speed, e.foot)
        for q in (e, f): alive.pop(id(q), None)
        alive[id(g)] = g
        for m, old in ((ep[3], e), (fp[4], f)): inc[m][next(i for i, q in enumerate(inc[m]) if q is old)] = g
        inc[n] = []
    return list(alive.values())


def end_dir(p, at_start, reach=14):
    """Unit direction leaving the node along the edge."""
    q = p if at_start else p[::-1]
    c = np.r_[0, np.cumsum(seg_len(q))]; r = min(reach, c[-1])
    v = np.array([np.interp(r, c, q[:, 0]), np.interp(r, c, q[:, 1])]) - q[0]
    return v / (np.hypot(*v) + 1e-9)


def build_strokes(edges, max_defl=45):
    """Chains of edges that read as one continuous road. Returns list of [(edge index, forward?)...]."""
    inc = defaultdict(list)
    for i, e in enumerate(edges): inc[e.a].append((i, True)); inc[e.b].append((i, False))
    link = {}
    for n, l in inc.items():
        cand = []
        for x in range(len(l)):
            for y in range(x + 1, len(l)):
                (i, sa), (j, sb) = l[x], l[y]; e, f = edges[i], edges[j]
                if i == j: continue
                d = math.degrees(math.acos(np.clip(-(end_dir(e.p, sa) @ end_dir(f.p, sb)), -1, 1)))
                if d > max_defl: continue
                if e.oneway and f.oneway and sa == sb: continue      # both leave or both enter
                cost = d + (0 if e.name == f.name else 15) + 12 * abs(e.cls - f.cls)
                cand.append((cost, (i, sa), (j, sb)))
        for c, a, b in sorted(cand, key=lambda q: q[0]):
            if (a not in link) and (b not in link): link[a] = b; link[b] = a
    seen, strokes = set(), []
    for start in range(len(edges)):
        if start in seen: continue
        i, end = start, True                                     # walk backwards from the start end
        guard = 0
        while (i, end) in link and guard < 10000:
            j, e2 = link[(i, end)]; i, end = j, not e2; guard += 1
            if i == start: break
        chain = []; fwd = end
        while i not in seen:
            seen.add(i); chain.append((i, fwd)); nx = link.get((i, not fwd))
            if nx is None: break
            i, fwd = nx
        strokes.append(chain)
    return strokes


def smooth_horizontal(edges, pos):
    """High-speed curves must not be polygonal: resample at 4 m and relax curvature change along whole strokes."""
    L = {MOT: 26.0, RAMP: 16.0, PRI: 12.0, SEC: 10.0, TER: 9.0, RES: 7.0, SVC: 4.0}
    strokes = build_strokes(edges); order = sorted(range(len(strokes)), key=lambda s: min(edges[i].cls for i, _ in strokes[s]))
    fixed = {}
    for s in order:
        ch = strokes[s]; pts, own, nodeat = [], [], []
        for k, (i, f) in enumerate(ch):
            e = edges[i]; p = e.p if f else e.p[::-1]
            c = np.r_[0, np.cumsum(seg_len(p))]; n = max(1, round(c[-1] / 4)); t = np.linspace(0, c[-1], n + 1)
            q = np.stack([np.interp(t, c, p[:, 0]), np.interp(t, c, p[:, 1])], 1)
            nodeat.append((len(pts), e.a if f else e.b)); own.append(len(pts)); pts += list(q[:-1])
        e, f = edges[ch[-1][0]], ch[-1][1]
        own.append(len(pts)); nodeat.append((len(pts), e.b if f else e.a)); pts.append((e.p[-1] if f else e.p[0]))
        P = np.array(pts); n = len(P)
        if n >= 5:
            Ls = np.zeros(n)
            for k, (i, f) in enumerate(ch): Ls[own[k]:own[k + 1] + 1] = L[edges[i].cls]
            w = np.ones(n)
            T = P.copy()
            for k, nd in nodeat:
                if nd in fixed: T[k] = fixed[nd]; w[k] = 3000
                elif k in (0, n - 1): w[k] = 3000
            lam = (Ls[1:-1] / 4.0) ** 4 / 16                      # second-difference penalty
            r = np.arange(n - 2); D = coo_matrix((np.r_[np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], (np.r_[r, r, r], np.r_[r, r + 1, r + 2])), (n - 2, n)).tocsr()
            A = (D.T @ D.multiply(lam[:, None]).tocsr() + coo_matrix((w, (np.arange(n), np.arange(n))), (n, n))).tocsc()
            P = np.stack([spsolve(A, w * T[:, 0]), spsolve(A, w * T[:, 1])], 1)
        for k, nd in nodeat:
            if nd in fixed: P[k] = fixed[nd]
            fixed[nd] = P[k].copy()
        for k, (i, f) in enumerate(ch):
            e = edges[i]; q = P[own[k]:own[k + 1] + 1]; q = q if f else q[::-1]
            old = np.r_[0, np.cumsum(seg_len(e.p))]; cur = np.r_[0, np.cumsum(seg_len(q))]; mid = (cur[1:] + cur[:-1]) / 2 * old[-1] / cur[-1]
            kk = np.clip(np.searchsorted(old, mid) - 1, 0, len(e.lvl) - 1); e.lvl, e.br, e.p = e.lvl[kk], e.br[kk], q
    for e in edges: e.p[0], e.p[-1] = fixed[e.a], fixed[e.b]; pos[e.a], pos[e.b] = e.p[0], e.p[-1]


class Net:
    """Flat arrays. es = edge-sample (node samples repeated per edge); u = height unknown shared at nodes; seg = es k -> k+1."""
    def __init__(self, edges, pos):
        self.edges = edges
        ids = {}
        for e in edges:
            for n in (e.a, e.b): ids.setdefault(n, len(ids))
        self.nodeid = ids; nu = len(ids); ux = np.array([pos[n] for n in ids])
        X, U, EI, K, W, SE, SL, SB = [], [], [], [], [], [], [], []; inner = []; ne = 0
        for i, e in enumerate(edges):
            c = np.r_[0, np.cumsum(seg_len(e.p))]; n = max(1, round(c[-1] / STEP)); t = np.linspace(0, c[-1], n + 1)
            q = np.stack([np.interp(t, c, e.p[:, 0]), np.interp(t, c, e.p[:, 1])], 1); q[0], q[-1] = e.p[0], e.p[-1]
            mid = (t[1:] + t[:-1]) / 2; kk = np.clip(np.searchsorted(c, mid) - 1, 0, len(e.lvl) - 1)
            e.s0, e.n, e.eid = ne, n, i
            e.u = np.r_[ids[e.a], nu + np.arange(n - 1), ids[e.b]].astype(int); nu += n - 1
            X.append(q); U.append(e.u); EI += [i] * (n + 1); K += range(n + 1); W += [e.width / 2] * (n + 1); inner.append(q[1:-1])
            SE.append(ne + np.arange(n)); SL.append(e.lvl[kk]); SB.append(e.br[kk]); ne += n + 1
        self.x = np.vstack(X); self.u = np.concatenate(U); self.eid = np.array(EI); self.k = np.array(K); self.w = np.array(W, float)
        self.ux = np.vstack([ux] + inner); self.nu = nu; self.nn = len(ids)
        self.sa = np.concatenate(SE); self.sb = self.sa + 1; self.slvl = np.concatenate(SL).astype(int); self.sbr = np.concatenate(SB).astype(bool)
        self.seid = self.eid[self.sa]; self.ecls = np.array([e.cls for e in edges]); self.eone = np.array([e.oneway for e in edges])
        self.slen = np.hypot(*(self.x[self.sb] - self.x[self.sa]).T); self.ne = ne
        self.strokes = build_strokes(edges)
        t = np.zeros((ne, 2)); d = (self.x[self.sb] - self.x[self.sa]) / np.maximum(self.slen, 1e-6)[:, None]
        np.add.at(t, self.sa, d); np.add.at(t, self.sb, d); self.t = t / np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        # tangents at through nodes follow the stroke, so strips meet without a notch
        for ch in self.strokes:
            for (i, f), (j, g) in zip(ch, ch[1:]):
                a = edges[i].s0 + (edges[i].n if f else 0); b = edges[j].s0 + (0 if g else edges[j].n)
                sa, sb_ = (1 if f else -1), (1 if g else -1); m = self.t[a] * sa + self.t[b] * sb_; m /= max(np.hypot(*m), 1e-9)
                self.t[a], self.t[b] = m * sa, m * sb_
        self.nrm = np.stack([-self.t[:, 1], self.t[:, 0]], 1)      # right-hand side when x east, z south
        self.adj = defaultdict(list)
        for k in range(len(self.sa)):
            a, b, l = int(self.u[self.sa[k]]), int(self.u[self.sb[k]]), float(self.slen[k])
            self.adj[a].append((b, l)); self.adj[b].append((a, l))
        self.nodeedges = defaultdict(list)                       # node unknown -> [(edge, at start?)]
        for i, e in enumerate(edges): self.nodeedges[ids[e.a]].append((i, True)); self.nodeedges[ids[e.b]].append((i, False))

    def geodesic(self, src, limit):
        d = {src: 0.0}; h = [(0.0, src)]
        while h:
            c, a = heapq.heappop(h)
            if c > d[a]: continue
            for b, l in self.adj[a]:
                n = c + l
                if n < limit and n < d.get(b, 1e9): d[b] = n; heapq.heappush(h, (n, b))
        return d

    def segs_near(self, pts, r):
        """(point index, seg index, param, distance) for all segments within r of each point (r scalar or per point)."""
        ls = shapely.linestrings(np.stack([self.x[self.sa], self.x[self.sb]], 1))
        tree = shapely.STRtree(ls); g = shapely.points(pts)
        pi, si = tree.query(g, predicate="dwithin", distance=r)
        a, b = self.x[self.sa[si]], self.x[self.sb[si]]; v = b - a
        l2 = np.maximum((v * v).sum(1), 1e-9); raw = ((pts[pi] - a) * v).sum(1) / l2; t = np.clip(raw, 0, 1)
        self.over = np.abs(raw - t) * np.sqrt(l2)                # metres the foot point lies beyond the segment's end
        return pi, si, t, np.hypot(*(pts[pi] - a - v * t[:, None]).T)


def find_crossings(net):
    """Centrelines that cross without sharing a node: [(upper seg, lower seg)]."""
    ls = shapely.linestrings(np.stack([net.x[net.sa], net.x[net.sb]], 1)); tree = shapely.STRtree(ls)
    i, j = tree.query(ls, predicate="intersects"); m = i < j; i, j = i[m], j[m]
    ua, ub = net.u[net.sa], net.u[net.sb]
    share = (ua[i] == ua[j]) | (ua[i] == ub[j]) | (ub[i] == ua[j]) | (ub[i] == ub[j]); i, j = i[~share], j[~share]
    out, bad = [], []
    for a, b in zip(i, j):
        la, lb = net.slvl[a] + .5 * net.sbr[a], net.slvl[b] + .5 * net.sbr[b]
        if la == lb: bad.append((a, b)); continue
        out.append((a, b) if la > lb else (b, a))
    return out, bad
