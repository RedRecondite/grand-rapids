"""OSM ways -> widened, horizontally smoothed road network sampled every ~8 m, plus which road passes over which."""
import math
from collections import defaultdict
import numpy as np, shapely
from scipy.linalg import solveh_banded
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from common import *

CLS_OF = {"motorway": MOT, "motorway_link": RAMP, "trunk": PRI, "trunk_link": PRI, "primary": PRI, "primary_link": PRI,
          "secondary": SEC, "secondary_link": SEC, "tertiary": TER, "tertiary_link": TER, "unclassified": TER,
          "residential": RES, "living_street": RES, "service": SVC}
DEF_LANES2 = {MOT: 6, RAMP: 2, PRI: 4, SEC: 4, TER: 2, RES: 2, SVC: 1}
DEF_LANES1 = {MOT: 3, RAMP: 1, PRI: 2, SEC: 2, TER: 2, RES: 1, SVC: 1}
LANE = 3.4
SHOULDER = {MOT: 1.4, RAMP: 1.4, PRI: 0.6, SEC: 0.6, TER: 1.6, RES: 1.4, SVC: 0.6}   # real metres added to lanes
SPEED = {MOT: 26, RAMP: 17, PRI: 15, SEC: 14, TER: 13, RES: 11, SVC: 6}             # city traffic, m/s; faster where a sign says 45 mph or more
UNPAVED = {"unpaved", "gravel", "dirt", "compacted", "fine_gravel", "ground", "sand", "earth", "pebblestone", "grass"}
GRAVEL_REAL, GRAVEL_SCALE, GRAVEL_SPEED = 7.0, 1.4, 14.0                            # real width of a gravel road, its share of widening, traffic speed
STEP = 8.0
# The two pedestrian truss bridges, opened up as shortcuts. (name, bridge way, west / east connector points in x,z)
FOOT_DECKS = [("Blue Bridge", 183671861), ("Gillett Bridge", 540327390)]


class Edge:
    """A stretch of road from node a to node b along the polyline p; lvl and br (level, on a bridge) per piece of p. Net adds where its samples are (s0, n, u, eid),
    county.block how far along its stroke it begins (along)."""
    __slots__ = ("a", "b", "p", "lvl", "br", "cls", "name", "lanes", "oneway", "width", "speed", "foot", "gravel", "s0", "n", "u", "eid", "along")
    def __init__(s, a, b, p, lvl, br, cls, name, lanes, oneway, width, speed, foot=False, gravel=False):
        s.a, s.b, s.p, s.lvl, s.br, s.cls, s.name, s.lanes, s.oneway, s.width, s.speed, s.foot, s.gravel = a, b, p, lvl, br, cls, name, lanes, oneway, width, speed, foot, gravel
    @property
    def kind(s): return dict(cls=s.cls, name=s.name, lanes=s.lanes, oneway=s.oneway, width=s.width, speed=s.speed, foot=s.foot, gravel=s.gravel)


def seg_len(p): return np.hypot(*np.diff(p, axis=0).T)


def mph(t):
    try: return float(t["maxspeed"].split()[0]) * (1 if "mph" in t["maxspeed"] else .621)
    except Exception: return None


def road_name(t):
    """The name, or the number of a highway: US-131, M-37, I-196 Business."""
    r = t.get("ref", "").split(";")[0].strip(); bus = r.startswith("BS "); return t.get("name") or (r[3:] if bus else r).replace(" ", "-") + " Business" * bus


def way_attrs(t, scale, dense=True):
    """`dense` = built-up surroundings: tells how wide a main road without a lane count is."""
    cls = CLS_OF[t["highway"]]; v = mph(t); gravel = t.get("surface") in UNPAVED and cls > SEC
    ow = t.get("oneway") in ("yes", "1", "-1", "true") or cls == MOT and t.get("oneway") != "no" or t.get("junction") in ("roundabout", "circular")
    try: lanes = int(float(t["lanes"].split(";")[0]))
    except Exception:
        lanes = (DEF_LANES1 if ow else DEF_LANES2)[cls]
        if cls in (PRI, SEC) and (not dense or v and v >= 50): lanes = 1 if ow else 2
    lanes = max(1, min(lanes, 7)); speed = SPEED[cls]
    if v and cls == MOT: speed = max(speed, .414 * v)
    elif v and v >= 45 and cls != SVC: speed = max(speed, .3636 * v)
    if gravel and cls != SVC: lanes, w, speed = min(lanes, 2), GRAVEL_REAL * (1 + (scale - 1) * (GRAVEL_SCALE - 1) / .5), GRAVEL_SPEED if (v or 55) >= 45 else speed
    elif cls == SVC: lanes, w = 1, max(7.0, 4.4 * scale)
    else:
        w = (lanes * LANE + SHOULDER[cls]) * scale
        w = max(w, 8.0 if cls == RAMP else 11.0 if not ow else 9.0)
        w = min(w, 26.0)
    return dict(cls=cls, name=road_name(t), lanes=lanes, oneway=ow, width=w, speed=speed, gravel=gravel)


def drivable(t):
    h = t.get("highway")
    if h not in CLS_OF or t.get("area") == "yes": return False
    if h != "service" and t.get("access") in ("private", "no") and "name" not in t: return False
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


def built_up(osm, ways):
    """Per way: does the land beside it count as developed (low density and up) for the most part, within about 100 m?"""
    P = [np.array(osm.line(w)) for w in ways]; n = [len(p) for p in P]; own = np.repeat(np.arange(len(ways)), n); P = np.concatenate(P); r = 90.0; hit = np.zeros(len(P))
    for dx, dz in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)): hit += np.isin(nlcd_at(P[:, 0] + dx, P[:, 1] + dz), (22, 23, 24)) / 5
    return np.bincount(own, hit, len(ways)) / np.maximum(n, 1) > .55


def load_edges(osm, scale):
    ways = [w for w in osm.ways.values() if drivable(w.get("tags", {})) and len(osm.line(w)) > 1]; dense = built_up(osm, ways)
    use = defaultdict(int)
    for w in ways:
        for k, n in enumerate(w["nodes"]): use[n] += 2 if k in (0, len(w["nodes"]) - 1) else 1
    pos, edges = {}, []
    for w, d in zip(ways, dense.tolist()):
        t = w["tags"]; at = way_attrs(t, scale, d); lvl, br = layer_of(t)
        ns = [n for n in w["nodes"] if n in osm.xy]
        if t.get("oneway") == "-1": ns.reverse()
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
        p = np.array(osm.line(osm.ways[wid])); at = dict(cls=SVC, name=name, lanes=1, oneway=False, width=7.6, speed=SPEED[SVC], foot=True)
        p = p[[0, -1]] if len(p) > 2 else p                     # both are straight spans
        ends = []
        for end, inner in ((p[0], p[-1]), (p[-1], p[0])):
            d = (end - inner) / np.hypot(*(end - inner)); best = None
            for e in edges:                                      # connect to the nearest street ahead of the bridge end
                if e.cls in (MOT, RAMP) or e.foot or (e.p.min(0) - end).max() > 140 or (end - e.p.max(0)).max() > 140: continue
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
                    edges.append(Edge(a, b, pp, e.lvl[sl], e.br[sl], **e.kind))
            ends.append((node, pos[node]))
        pts, lv, br = [p[0], p[-1]], [1], [True]
        if ends[0]: pts.insert(0, ends[0][1]); lv.insert(0, 0); br.insert(0, False)
        if ends[1]: pts.append(ends[1][1]); lv.append(0); br.append(False)
        ids = []
        for en, q in zip(ends, (pts[0], pts[-1])):
            if en: ids.append(en[0])
            else: nid -= 1; pos[nid] = q; ids.append(nid)
        edges.append(Edge(ids[0], ids[1], np.array(pts), np.array(lv), np.array(br), **at))
        log("foot deck", name, "length", round(seg_len(np.array(pts)).sum()), "ends", [tuple(np.round(q)) for q in (pts[0], pts[-1])])
    return edges


def clip_to_bounds(edges, pos):
    m = 3.0; box = shapely.box(FR.x0 + m, FR.z0 + m, FR.x1 - m, FR.z1 - m); out = []; nid = -5000
    inside = lambda q: FR.x0 + m < q[0] < FR.x1 - m and FR.z0 + m < q[1] < FR.z1 - m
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
            out.append(Edge(ends[0], ends[1], p, e.lvl[k], e.br[k], **e.kind))
    return out


def largest_component(edges):
    _, ab = np.unique([(e.a, e.b) for e in edges], return_inverse=True); ab = ab.reshape(-1, 2); n = ab.max() + 1
    lab = connected_components(coo_matrix((np.ones(len(ab)), (ab[:, 0], ab[:, 1])), (n, n)), False)[1][ab[:, 0]]; L = np.bincount(lab, [seg_len(e.p).sum() for e in edges]); r = L.argmax()
    log(f"component keeps {(lab == r).sum()}/{len(edges)} edges, {L[r] / 1000:.0f} of {L.sum() / 1000:.0f} km"); return [e for e, l in zip(edges, lab) if l == r]


def merge_degree2(edges):
    """Join edges at nodes where nothing changes, so an edge runs junction to junction."""
    inc = defaultdict(list)
    for e in edges: inc[e.a].append(e); inc[e.b].append(e)
    alive = {id(e): e for e in edges}
    for n in list(inc):
        l = inc[n]
        if len(l) != 2 or l[0] is l[1]: continue
        e, f = l
        if e.kind != f.kind: continue
        if e.b != n and f.b == n: e, f = f, e
        rev = lambda q: (q.p[::-1], q.lvl[::-1], q.br[::-1], q.b, q.a)
        ep = (e.p, e.lvl, e.br, e.a, e.b) if e.b == n else None if e.oneway else rev(e)
        fp = (f.p, f.lvl, f.br, f.a, f.b) if f.a == n else None if f.oneway else rev(f)
        if ep is None or fp is None or ep[3] == fp[4]: continue
        g = Edge(ep[3], fp[4], np.vstack([ep[0], fp[0][1:]]), np.r_[ep[1], fp[1]], np.r_[ep[2], fp[2]], **e.kind)
        for q in (e, f): alive.pop(id(q), None)
        alive[id(g)] = g
        for m, old in ((ep[3], e), (fp[4], f)): inc[m][next(i for i, q in enumerate(inc[m]) if q is old)] = g
        inc[n] = []
    return list(alive.values())


def even(lines, step):
    """All polylines cut into equal pieces of about `step` metres -> points, points per line, for every piece the segment of its own line it came from."""
    m = np.array([len(p) for p in lines]); P = np.concatenate(lines); at = np.r_[0, np.cumsum(m)[:-1]]; d = np.r_[0, seg_len(P)]; d[at] = 0; cum = np.cumsum(d); L = cum[at + m - 1] - cum[at]
    c = cum + np.repeat(np.arange(len(m)), m)                     # a metre between lines keeps them apart
    n = np.maximum(1, np.round(L / step)).astype(int); o = np.r_[0, np.cumsum(n + 1)[:-1]]; own = np.repeat(np.arange(len(m)), n + 1); k = np.arange(len(own)) - o[own]; t = k * (L / n)[own]; g = c[at][own]
    q = np.column_stack([np.interp(t + g, c, P[:, 0]), np.interp(t + g, c, P[:, 1])]); q[o], q[o + n] = P[at], P[at + m - 1]
    j = k < n[own]; seg = np.searchsorted(c, (t + g)[j] + (L / n / 2)[own][j]) - 1 - at[own[j]]; return q, n + 1, np.clip(seg, 0, m[own[j]] - 2)


def end_dirs(edges, reach=14):
    """Unit directions leaving the first and the last node along every edge (n, 2, 2)."""
    out = np.empty((len(edges), 2, 2))
    for i, e in enumerate(edges):
        for k, q in enumerate((e.p, e.p[::-1])):
            r = reach; v = q[-1] - q[0]
            for a, b in zip(q[:-1].tolist(), q[1:].tolist()):
                l = math.hypot(b[0] - a[0], b[1] - a[1])
                if l >= r: f = r / l; v = np.array([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]) - q[0]; break
                r -= l
            out[i, k] = v / (math.hypot(*v) + 1e-9)
    return out


def build_strokes(edges, max_defl=45):
    """Chains of edges that read as one continuous road. Returns list of [(edge index, forward?)...]."""
    inc = defaultdict(list)
    for i, e in enumerate(edges): inc[e.a].append((i, True)); inc[e.b].append((i, False))
    link = {}; D = end_dirs(edges).tolist()
    for n, l in inc.items():
        cand = []
        for x in range(len(l)):
            for y in range(x + 1, len(l)):
                (i, sa), (j, sb) = l[x], l[y]; e, f = edges[i], edges[j]
                if i == j: continue
                u, v = D[i][not sa], D[j][not sb]; d = math.degrees(math.acos(min(1, max(-1, -(u[0] * v[0] + u[1] * v[1])))))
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
        while (i, end) in link:
            j, e2 = link[(i, end)]; i, end = j, not e2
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
    Q, m, _ = even([e.p for e in edges], 4.0); at = np.r_[0, np.cumsum(m)]; fixed = {}; new = [None] * len(edges)
    for s in order:
        ch = strokes[s]; pts, own, nodeat = [], [0], []
        for i, f in ch:
            e = edges[i]; q = Q[at[i]:at[i + 1]]; q = q if f else q[::-1]; nodeat.append((own[-1], e.a if f else e.b)); own.append(own[-1] + len(q) - 1); pts.append(q[:-1])
        nodeat.append((own[-1], e.b if f else e.a)); pts.append(q[-1:]); P = np.concatenate(pts); n = len(P)
        if n >= 5:
            Ls = np.zeros(n)
            for k, (i, f) in enumerate(ch): Ls[own[k]:own[k + 1] + 1] = L[edges[i].cls]
            w = np.ones(n); w[0] = w[-1] = 3000
            for k, nd in nodeat:
                if nd in fixed: P[k] = fixed[nd]; w[k] = 3000
            lam = (Ls[1:-1] / 4.0) ** 4 / 16; A = np.zeros((3, n)); A[2] = w     # second-difference penalty, five diagonals
            A[2, :-2] += lam; A[2, 1:-1] += 4 * lam; A[2, 2:] += lam; A[1, 1:-1] -= 2 * lam; A[1, 2:] -= 2 * lam; A[0, 2:] = lam
            P = solveh_banded(A, w[:, None] * P, overwrite_ab=True, overwrite_b=True, check_finite=False)
        for k, nd in nodeat:
            if nd in fixed: P[k] = fixed[nd]
            fixed[nd] = P[k].copy()
        for k, (i, f) in enumerate(ch): q = P[own[k]:own[k + 1] + 1]; new[i] = q if f else q[::-1]
    for e, q in zip(edges, new):
        q = q.copy(); q[0], q[-1] = fixed[e.a], fixed[e.b]; old = np.r_[0, np.cumsum(seg_len(e.p))]; cur = np.r_[0, np.cumsum(seg_len(q))]; mid = (cur[1:] + cur[:-1]) / 2 * old[-1] / cur[-1]
        k = np.clip(np.searchsorted(old, mid) - 1, 0, len(e.lvl) - 1); e.lvl, e.br, e.p = e.lvl[k], e.br[k], q; pos[e.a], pos[e.b] = q[0], q[-1]


def trim_ends(edges, pos, ground, steep=.3, drop=4.0, keep=25.0):
    """A dead end that the map data let run on over the brink of a bluff stops at the top. Nothing can drive down there, and a road that goes straight on would end on a wall of earth.
    `ground` gives the height at points; steep = rise per metre, over 8 m, that no street has; drop = how far the ground must fall below the steepest road that could follow it."""
    deg = defaultdict(int); m = 3.5; ends = []
    for e in edges: deg[e.a] += 1; deg[e.b] += 1
    for e in edges:
        L = seg_len(e.p).sum()
        for n, f in ((e.a, 1), (e.b, -1)):
            x, z = pos[n]
            if deg[n] == 1 and e.cls > RAMP and L > keep + 8 and FR.x0 + m < x < FR.x1 - m and FR.z0 + m < z < FR.z1 - m: ends.append((e, n, f, L))
    if not ends: return
    s = np.arange(0, 61, 4.0); D = ground(np.concatenate([_from_end(e, f, np.minimum(s, L)) for e, _, f, L in ends])).reshape(len(ends), -1)
    for (e, n, f, L), d in zip(ends, D):
        up = d[2:] - d[:-2] > 8 * steep; k = len(up) if up.all() else int(np.argmin(up)); cut = min(s[k], L - keep)
        if (d - .14 * s).max() - d[0] < drop or cut <= 0: continue
        p, lv, br = e.p[::f], e.lvl[::f], e.br[::f]; q = int(np.searchsorted(np.r_[0, np.cumsum(seg_len(p))], cut, "right"))
        if br[:q].any(): continue
        p = np.vstack([_from_end(e, f, [cut]), p[q:]]); e.p, e.lvl, e.br = p[::f], lv[q - 1:][::f], br[q - 1:][::f]; pos[n] = p[0].copy(); log(f"dead end taken back {cut:.0f} m to the top of a bluff: {e.name or '-'}", p[0].round())


def _from_end(e, f, s):
    """Points s metres along an edge from its start (f = 1) or its end (-1)."""
    p = e.p[::f]; c = np.r_[0, np.cumsum(seg_len(p))]; return np.column_stack([np.interp(s, c, p[:, 0]), np.interp(s, c, p[:, 1])])


class Net:
    """Flat arrays. es = edge-sample (node samples repeated per edge); u = height unknown shared at nodes; seg = es k -> k+1 (numbered like samples minus one per
    preceding edge). x, t, nrm, w per es: position, unit tangent, right-hand side, half width; ux per unknown, the first nn of them are the nodes."""
    def __init__(self, edges, pos):
        self.edges = edges; ids = {}
        for e in edges:
            for n in (e.a, e.b): ids.setdefault(n, len(ids))
        self.nodeid = ids; q, m, kk = even([e.p for e in edges], STEP); at = np.r_[0, np.cumsum(m)]
        u = np.empty(at[-1], int); inner = np.ones(at[-1], bool); inner[at[:-1]] = inner[at[1:] - 1] = False; u[inner] = len(ids) + np.arange(inner.sum()); u[at[:-1]] = [ids[e.a] for e in edges]; u[at[1:] - 1] = [ids[e.b] for e in edges]
        sm = np.array([len(e.lvl) for e in edges]); kk = kk + np.repeat(np.r_[0, np.cumsum(sm)[:-1]], m - 1); lvl, br = np.concatenate([e.lvl for e in edges]).astype(int)[kk], np.concatenate([e.br for e in edges]).astype(bool)[kk]
        self._bridges(edges, m - 1, br)
        self._fill(edges, m, q, u, lvl, br, np.repeat([e.width / 2 for e in edges], m)); self.strokes = build_strokes(edges); self._tangents(); self.along()

    def _bridges(self, edges, n, br):
        """A bridge shorter than a slice still gets the slice it lies in: the ground below it is the stream, not the road."""
        s = np.r_[0, np.cumsum(n)]
        for i, e in enumerate(edges):
            if not e.br.any(): continue
            c = np.r_[0, np.cumsum(seg_len(e.p))]; d = np.flatnonzero(np.diff(np.r_[0, e.br, 0]))
            for a, b in zip(d[::2], d[1::2]):
                k0, k1 = (np.clip(int(v / c[-1] * n[i]), 0, n[i] - 1) for v in (c[a], c[b]))
                if not br[s[i] + k0:s[i] + k1 + 1].any(): br[s[i] + np.clip(int((c[a] + c[b]) / 2 / c[-1] * n[i]), 0, n[i] - 1)] = True

    def _fill(self, edges, m, x, u, lvl, br, w):
        """Everything that follows from samples per edge, positions, unknowns, levels and half widths."""
        ne = len(x); at = np.r_[0, np.cumsum(m)]; self.eid = np.repeat(np.arange(len(m)), m); self.x, self.u, self.w = x, u, w; self.ne, self.nu, self.nn = ne, int(u.max()) + 1, len(self.nodeid)
        self.ux = np.empty((self.nu, 2)); self.ux[u] = x; last = np.zeros(ne, bool); last[at[1:] - 1] = True; self.sa = np.flatnonzero(~last); self.sb = self.sa + 1; self.slvl, self.sbr = lvl, br
        for i, (e, s0, k) in enumerate(zip(edges, at.tolist(), m.tolist())): e.s0, e.n, e.eid, e.u = s0, k - 1, i, u[s0:s0 + k]
        self.seid = self.eid[self.sa]; self.ecls = np.array([e.cls for e in edges]); self.eone = np.array([e.oneway for e in edges]); self.slen = np.hypot(*(x[self.sb] - x[self.sa]).T)
        self.nodeedges = defaultdict(list)                       # node unknown -> [(edge, at start?)]
        for i, e in enumerate(edges): self.nodeedges[int(e.u[0])].append((i, True)); self.nodeedges[int(e.u[-1])].append((i, False))

    def _tangents(self):
        t = np.zeros((self.ne, 2)); d = (self.x[self.sb] - self.x[self.sa]) / np.maximum(self.slen, 1e-6)[:, None]
        t[self.sa] += d; t[self.sb] += d; self.t = t / np.maximum(np.hypot(*t.T), 1e-9)[:, None]; edges = self.edges
        # tangents at through nodes follow the stroke, so strips meet without a notch
        for ch in self.strokes:
            for (i, f), (j, g) in zip(ch, ch[1:]):
                a = edges[i].s0 + (edges[i].n if f else 0); b = edges[j].s0 + (0 if g else edges[j].n)
                sa, sb_ = (1 if f else -1), (1 if g else -1); m = self.t[a] * sa + self.t[b] * sb_; m /= max(np.hypot(*m), 1e-9)
                self.t[a], self.t[b] = m * sa, m * sb_
        self.nrm = np.stack([-self.t[:, 1], self.t[:, 0]], 1)      # right-hand side when x east, z south

    def along(self):
        L = np.bincount(self.seid, self.slen, len(self.edges)).tolist()
        for ch in self.strokes:
            s = 0.0
            for i, _ in ch: self.edges[i].along = s; s += L[i]

    def h_at(self, e, f):
        """Road height at the share f of the way from edge-sample e to the next one."""
        h, u = self.h, self.u; return h[u[e]] * (1 - f) + h[u[e + 1]] * f if e + 1 < self.ne and self.eid[e + 1] == self.eid[e] else h[u[e]]

    def matrix(self, keep=None):
        """Driving distances between neighbouring unknowns, over the slices `keep`."""
        a, b, l = self.u[self.sa], self.u[self.sb], np.maximum(self.slen, 1e-6)
        if keep is not None: a, b, l = a[keep], b[keep], l[keep]
        a, b = np.minimum(a, b), np.maximum(a, b); o = np.lexsort((l, b, a)); a, b, l = a[o], b[o], l[o]; k = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])] if len(a) else np.zeros(0, bool)
        return csr_matrix((np.r_[l[k], l[k]], (np.r_[a[k], b[k]], np.r_[b[k], a[k]])), (self.nu, self.nu))       # of two edges between the same unknowns the shorter counts

    def distance(self, src, limit, keep=None):
        """Driving distance of every unknown from the nearest of a set of unknowns, 1e9 beyond the limit."""
        if len(src) == 0: return np.full(self.nu, 1e9)
        d = dijkstra(self.matrix(keep), True, np.asarray(src), limit=limit, min_only=True); return np.where(np.isfinite(d), d, 1e9)

    def geodesics(self, a, b, limit):
        """Driving distance between pairs of unknowns, inf beyond the limit."""
        return _geodesics(self.matrix(), self.ux, a, b, limit, (6000.0, 400.0))

    def segs_near(self, pts, r):
        """(point index, seg index, param, distance) for all segments within r of each point (r scalar or per point)."""
        if not hasattr(self, "tree"): self.tree = shapely.STRtree(shapely.linestrings(np.stack([self.x[self.sa], self.x[self.sb]], 1)))
        pi, si = self.tree.query(shapely.points(pts), predicate="dwithin", distance=r)
        a, b = self.x[self.sa[si]], self.x[self.sb[si]]; v = b - a
        l2 = np.maximum((v * v).sum(1), 1e-9); raw = ((pts[pi] - a) * v).sum(1) / l2; t = np.clip(raw, 0, 1)
        self.over = np.abs(raw - t) * np.sqrt(l2)                # metres the foot point lies beyond the segment's end
        return pi, si, t, np.hypot(*(pts[pi] - a - v * t[:, None]).T)


def _geodesics(M, X, a, b, limit, cells):
    """Square by square, in ever smaller squares: a way that short cannot leave the neighbourhood."""
    out = np.full(len(a), np.inf); g = np.floor(X[a] / cells[0]).astype(int); key = g[:, 0] * 100000 + g[:, 1]; o = np.argsort(key, kind="stable")
    for q in np.split(o, np.flatnonzero(np.diff(key[o])) + 1) if len(o) else []:
        (x0, z0), (x1, z1) = X[a[q]].min(0) - limit, X[a[q]].max(0) + limit; n = np.flatnonzero((X[:, 0] >= x0) & (X[:, 0] <= x1) & (X[:, 1] >= z0) & (X[:, 1] <= z1)); loc = np.full(len(X), -1); loc[n] = np.arange(len(n)); q = q[loc[b[q]] >= 0]; sub = M[n][:, n]
        if len(cells) > 1: out[q] = _geodesics(sub, X[n], loc[a[q]], loc[b[q]], limit, cells[1:]); continue
        src, inv = np.unique(a[q], return_inverse=True); out[q] = dijkstra(sub, True, loc[src], limit=limit)[inv, loc[b[q]]]
    return out


def find_crossings(net):
    """Centrelines that cross without sharing a node: [(upper seg, lower seg)], and those where the data does not say which is above."""
    ls = shapely.linestrings(np.stack([net.x[net.sa], net.x[net.sb]], 1)); tree = shapely.STRtree(ls)
    i, j = tree.query(ls, predicate="intersects"); m = i < j; i, j = i[m], j[m]
    ua, ub = net.u[net.sa], net.u[net.sb]
    share = (ua[i] == ua[j]) | (ua[i] == ub[j]) | (ub[i] == ua[j]) | (ub[i] == ub[j]); i, j = i[~share], j[~share]
    l = net.slvl + .5 * net.sbr; return [(a, b) if l[a] > l[b] else (b, a) for a, b in zip(i, j) if l[a] != l[b]], [(a, b) for a, b in zip(i, j) if l[a] == l[b]]
