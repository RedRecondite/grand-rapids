"""Markings and medians on the finished ground, and the landmarks."""
import numpy as np, shapely, shapely.ops
from buildings import top_at
from common import *
from county import controls
from ground import metres
from terrain import sample


# ── paint ─────────────────────────────────────────────

LINE, BARS = .5, 2.8     # depth of a stop line, length of the bars of a crosswalk


def across(net, h, con):
    """What is painted across the arms of junctions, `con` = controls.block of the same roads: a stop line where it has one, a row of teeth where one gives way, at traffic lights also a crosswalk before
    the line and on the ways out. The part that another road covers is left out. -> quads, their slices, and per edge how many metres at its start and at its end the markings along it leave free"""
    room = np.zeros((len(net.edges), 2)); lines, walks = [], []; w0 = lambda j, st: net.w[net.edges[j].s0 + (0 if st else net.edges[j].n)]; t0 = lambda j, st: net.t[net.edges[j].s0 + (0 if st else net.edges[j].n)]
    def at(i, st, s):
        """Point s metres from that end of edge i, direction away from the end, half width, slice."""
        e = net.edges[i]; cum = np.r_[0, np.cumsum(net.slen[e.s0 - i:e.s0 - i + e.n])]; k = np.arange(e.s0, e.s0 + e.n + 1); s = s if st else cum[-1] - s; q = int(np.clip(np.searchsorted(cum, s) - 1, 0, e.n - 1))
        return np.array([np.interp(s, cum, net.x[k, 0]), np.interp(s, cum, net.x[k, 1])]), net.t[e.s0 + q] * (1 if st else -1), np.interp(s, cum, net.w[k]), e.s0 - i + q
    box = lambda x, n, d, a, b, r: [x + n * a - d * r, x + n * a + d * r, x + n * b + d * r, x + n * b - d * r]          # from a to b across the road, r to either side along it
    lit = np.isin(con.node, con.signals); arms = [(k, int(con.edge[k]), bool(con.start[k]), float(con.line[k])) for k in np.flatnonzero(lit | np.isfinite(con.line)).tolist()]; arms = [a for a in arms if not net.edges[a[1]].gravel]
    for k, i, st, s in arms:
        if not np.isfinite(s): continue
        e = net.edges[i]; x, d, w, q = at(i, st, s); n = np.array([-d[1], d[0]]); a = -w + .3; b = w - .3 if e.oneway else w / e.lanes - .3 if e.cls < RES and e.lanes % 2 and e.lanes > 2 else -.3      # the lanes that arrive, a turning lane in the middle is one of them
        room[i, 0 if st else 1] = s + LINE / 2; m = max(int(round((b - a) / (.95 if con.kind[k] == controls.YIELD else .6))), 1); c = np.linspace(a, b, m + 1)
        lines.append((q, con.kind[k] == controls.YIELD, [[x + n * (u - .32) - d * .45, x + n * (u - .06) + d * .45, x + n * (u + .06) + d * .45, x + n * (u + .32) - d * .45] for u in (c[1:] + c[:-1]) / 2] if con.kind[k] == controls.YIELD else [box(x, n, d, u, v, LINE / 2) for u, v in zip(c, c[1:])]))
    for k, i, st, s in arms:
        e = net.edges[i]
        if not lit[k] or e.cls <= RAMP: continue
        if np.isfinite(s): s -= controls.CROSSWALK
        else:
            cross = [w0(j, sj) for j, sj in net.nodeedges[int(con.node[k])] if j != i and abs(t0(j, sj) @ t0(i, st)) < .8]
            if con.kind[k] == controls.SIGNAL or not cross: continue            # no room for a line, so there is none for this either
            s = max(cross) + 3
        L = net.slen[e.s0 - i:e.s0 - i + e.n].sum()
        if s + BARS / 2 + 1 > L - room[i, 1 if st else 0]: continue
        room[i, 0 if st else 1] = max(room[i, 0 if st else 1], s + BARS / 2 + .3); x, d, w, q = at(i, st, s); n = np.array([-d[1], d[0]]); walks.append((q, [box(x, n, d, o - .3, o + .3, BARS / 2) for o in np.arange(-w + .8, w - .5, 1.5)]))
    if not lines + walks: return np.zeros((0, 4, 2)), np.zeros(0, int), room
    parts = [l for *_, l in lines + walks]; own = np.repeat([p[0] for p in lines + walks], [len(l) for l in parts]); P = np.concatenate(parts).reshape(-1, 2); pi, si, t, dist = net.segs_near(P, net.w.max() + .1); f = lambda v, s, t: v[net.sa[s]] * (1 - t) + v[net.sb[s]] * t; y = h[net.u]
    m = (net.seid[si] != net.seid[own[pi // 4]]) & (net.over < .01) & (dist < f(net.w, si, t) - .05) & (np.abs(f(y, si, t) - f(y, own[pi // 4], .5)) < 1.5); ok = np.ones(len(own), bool); ok[pi[m] // 4] = False; ok = np.split(ok, np.cumsum([len(l) for l in parts])[:-1]); Q, S = [], []
    for (q, teeth, l), g in zip(lines, ok):
        if teeth: l = [p for p, k in zip(l, g) if k]
        else:                                                    # the longest piece that lies free
            c = np.flatnonzero(np.diff(np.r_[0, g, 0])); a, b = max(zip(c[::2], c[1::2]), key=lambda r: r[1] - r[0], default=(0, 0)); l = [[*l[a][:2], *l[b - 1][2:]]] if b - a > 2 else []
        Q += l; S += [q] * len(l)
    for (q, l), g in zip(walks, ok[len(lines):]):
        if g.mean() > .67: l = [p for p, k in zip(l, g) if k]; Q += l; S += [q] * len(l)
    return np.array(Q).reshape(-1, 4, 2), np.array(S, int), room


def paint(net, h, con, dense):
    """Quads (n,4,2), colour (0 white 1 yellow), slice id. `con` = controls.block, `dense` per slice: outside the city main roads also get edge lines."""
    Q, C, S = [], [], []; q2, s2, room = across(net, h, con)
    def strip(i, off, width, dash, col, only=None):
        """off(es indices) -> lateral offset. dash = (on, period) or None for solid."""
        e = net.edges[i]; k = np.arange(e.s0, e.s0 + e.n + 1); cum = np.r_[0, np.cumsum(net.slen[e.s0 - i:e.s0 - i + e.n])]; o = off(k)
        if dash:
            st = np.arange(dash[1] / 2, cum[-1] - dash[0], dash[1]); a, b = st, st + dash[0]
        else: a, b = cum[:-1], cum[1:]
        if only is not None: a, b = a[only], b[only]
        a, b = np.maximum(a, room[i, 0]), np.minimum(b, cum[-1] - room[i, 1]); m = b - a > (1 if dash else .05); a, b = a[m], b[m]          # they end at the stop line
        if not len(a): return
        f = lambda t, d: np.stack([np.interp(t, cum, net.x[k, 0] + net.nrm[k, 0] * (o + d)), np.interp(t, cum, net.x[k, 1] + net.nrm[k, 1] * (o + d))], 1)
        Q.append(np.stack([f(a, -width / 2), f(b, -width / 2), f(b, width / 2), f(a, width / 2)], 1)); C.append(np.full(len(a), col)); S.append(e.s0 - i + np.clip(np.searchsorted(cum, (a + b) / 2) - 1, 0, e.n - 1))
    for i, e in enumerate(net.edges):
        if e.cls == SVC and not e.foot or e.gravel: continue
        hw = e.cls <= RAMP; W = lambda k: net.w[k]
        if e.foot: strip(i, lambda k: 0 * W(k), .2, (2.5, 9), 1); continue
        if hw:
            strip(i, lambda k: W(k) - .6, .24, None, 0); strip(i, lambda k: -W(k) + .6, .24, None, 1)
            for q in range(1, e.lanes): strip(i, lambda k, q=q: (-1 + 2 * q / e.lanes) * (W(k) - .6), .24, (4, 13), 0)
            continue
        rural = ~dense[e.s0 - i:e.s0 - i + e.n]
        if e.cls < RES and rural.any() and (e.oneway or e.lanes <= 2):
            strip(i, lambda k: W(k) - .5, .2, None, 0, rural); strip(i, lambda k: -W(k) + .5, .2, None, int(e.oneway), rural)
        if e.oneway:
            for q in range(1, e.lanes): strip(i, lambda k, q=q: (-1 + 2 * q / e.lanes) * W(k), .2, (3, 11), 0)
        else:
            n = max(e.lanes, 2); odd = n % 2
            if e.cls >= RES: continue
            if odd and n > 2:                                    # centre turn lane
                for sg in (-1, 1): strip(i, lambda k, sg=sg: sg * W(k) / n, .2, None, 1)
            else:
                strip(i, lambda k: 0 * W(k), .4, (4, 12) if e.cls == TER else None, 1)                # double yellow, read as one at speed
            for q in range(1, n):
                f = -1 + 2 * q / n
                if abs(f) < .01 or odd and abs(abs(f) - 1 / n) < .01: continue
                strip(i, lambda k, f=f: f * W(k), .2, (3, 11), 0)
    if not Q: return q2, np.zeros(len(q2), int), s2
    Q, C, S = np.concatenate(Q), np.concatenate(C), np.concatenate(S)
    # drop paint that lies in another road at the same level (junctions, merges)
    m = Q.mean(1); pi, si, t, d = net.segs_near(m, net.w.max() + .5); hs = h[net.u[net.sa[si]]] * (1 - t) + h[net.u[net.sb[si]]] * t
    own = S[pi]; hm = (h[net.u[net.sa[own]]] + h[net.u[net.sb[own]]]) / 2; w = net.w[net.sa[si]] * (1 - t) + net.w[net.sb[si]] * t
    eo, es = net.seid[own], net.seid[si]; nxt = {(i, j) for ch in net.strokes for (i, _), (j, _) in zip(ch, ch[1:])}; nxt |= {(b, a) for a, b in nxt}
    cont = np.array([(a, b) in nxt for a, b in zip(eo.tolist(), es.tolist())]) if len(eo) else np.zeros(0, bool)
    hit = (eo != es) & ~cont & (net.over < .5) & (d < w + .4) & (np.abs(hs - hm) < 1.5); bad = np.zeros(len(Q), bool); bad[pi[hit]] = True
    return np.concatenate([Q[~bad], q2]), np.r_[C[~bad], np.zeros(len(q2), int)], np.r_[S[~bad], s2]


# ── medians ───────────────────────────────────────────

def medians(net, P, rel, h, T, high, near):
    """Barrier halfway between opposite highway carriageways that run side by side on the ground. near(a, b): too close to a road surface."""
    ci, cj = net.ecls[net.eid[P.i]], net.ecls[net.seid[P.j]]; g = P.gap()
    m = (ci <= RAMP) & (cj <= RAMP) & (P.dot < -.85) & (g > .8) & (g < 9) & (rel == 0) & (P.over < .3) & net.eone[net.eid[P.i]]
    xj = net.x[net.sa[P.j]] * (1 - P.t)[:, None] + net.x[net.sb[P.j]] * P.t[:, None]
    hj = h[net.u[net.sa[P.j]]] * (1 - P.t) + h[net.u[net.sb[P.j]]] * P.t; m &= np.abs(hj - h[net.u[P.i]]) < 3; k = np.nonzero(m)[0]
    if not len(k): return []
    # one side draws it: the later road only where the earlier one does not see it
    ne = len(net.edges); sees = np.unique(np.r_[P.i[k], P.i[k] + 1, P.i[k] - 1].astype(np.int64) * ne + np.tile(net.seid[P.j[k]], 3)); back = net.sa[P.j[k]].astype(np.int64) * ne + net.eid[P.i[k]]; k = k[(net.eid[P.i[k]] < net.seid[P.j[k]]) | ~np.isin(back, sees)]
    k = k[np.lexsort((P.d[k], P.i[k]))]; k = k[np.r_[True, P.i[k][1:] != P.i[k][:-1]]] if len(k) else k; i = P.i[k]; p = net.x[i] + (xj[k] - net.x[i]) / np.maximum(P.d[k], 1e-6)[:, None] * (net.w[i] + g[k] / 2)[:, None]
    q = np.nonzero((i[1:] == i[:-1] + 1) & (net.eid[i[1:]] == net.eid[i[:-1]]))[0] if len(i) else np.zeros(0, int); L = np.hypot(*(p[q + 1] - p[q]).T); q = q[(L >= .5) & (L <= 16) & ~(high[i[q]] & high[i[q + 1]])]; A, B = [], []
    for a, b in zip(p[q], p[q + 1]): c = a + (b - a) * np.linspace(0, 1, int(np.ceil(np.hypot(*(b - a)) / 4)) + 1)[:, None]; A.append(c[:-1]); B.append(c[1:])
    if not A: return []
    A, B = np.concatenate(A), np.concatenate(B); inn = lambda V: (V[:, 0] > FR.x0) & (V[:, 0] < FR.x1) & (V[:, 1] > FR.z0) & (V[:, 1] < FR.z1); k = inn(A) & inn(B); A, B = A[k], B[k]; k = ~near(A, B); A, B = A[k], B[k]
    t = np.stack([sample(T, A[:, 0], A[:, 1]), sample(T, B[:, 0], B[:, 1])]); return np.column_stack([A, B, t.min(0) - .5, t.max(0) + 1.0, np.full(len(A), WALL_BARRIER)])


def runways(osm):
    """Centre dashes and threshold bars of the runways, as quads."""
    out = []
    for w in osm.ways.values():
        if w["tags"].get("aeroway") != "runway" or len(w["nodes"]) < 2 or w["nodes"][0] == w["nodes"][-1] or w["tags"].get("surface") in ("grass", "dirt"): continue
        l = np.array(osm.line(w)); a, b = l[0], l[-1]; L = np.hypot(*(b - a)); d = (b - a) / L; n = np.array([-d[1], d[0]]); wd = metres(w["tags"].get("width"), 45) / 2; box = lambda s, t, o, r: [a + d * s + n * (o - r), a + d * t + n * (o - r), a + d * t + n * (o + r), a + d * s + n * (o + r)]
        out += [box(s, s + 36, 0, .45) for s in np.arange(90, L - 120, 60)] + [box(s, s + 40, o, .9) for s in (8, L - 48) for o in np.arange(-wd + 4, wd - 3, 3.6) if abs(o) > 2] + [box(20, L - 20, o, .45) for o in (-wd + 1.2, wd - 1.2)]
    return np.array(out).reshape(-1, 4, 2)


# ── buildings ─────────────────────────────────────────

LANDMARKS = [("Amway Grand", "Amway Grand Plaza"), ("Van Andel Arena", "Van Andel Arena"), ("Grand Rapids Public Museum", "Public Museum"), ("Gerald R. Ford Presidential Museum", "Gerald R. Ford Museum"),
             ("DeVos Place", "DeVos Place"), ("Corewell Health Butterworth", "Butterworth Hospital"), ("Trinity Health Grand Rapids Hospital", "St. Mary's Hospital"), ("John Ball Zoo", "John Ball Zoo"),
             ("Van Andel Institute", "Medical Mile"), ("Rosa Parks Circle", "Rosa Parks Circle"), ("Rapid Central Station", "Rapid Central Station"), ("Founder's Brewing", "Founders Brewing"),
             ("Grand Rapids Downtown Market", "Downtown Market"), ("Grand Valley State University Pew Campus", "GVSU Pew Campus"), ("Grand Rapids Art Museum", "Art Museum"), ("Calder Plaza", "Calder Plaza"),
             ("JW Marriott Grand Rapids", "JW Marriott"), ("Acrisure Amphitheater", "Acrisure Amphitheater"), ("Celebration Cinema Studio Park", "Studio Park"), ("The B.O.B.", "The B.O.B."), ("Meyer May House", "Meyer May House"),
             ("Cathedral of Saint Andrew", "Cathedral of St. Andrew"), ("Basilica of St. Adalbert", "Basilica of St. Adalbert"), ("Fish Ladder Park", "Fish Ladder"), ("Belknap Park", "Belknap Lookout"), ("Houseman Field", "Houseman Field"),
             ("Heritage Hill Park", "Heritage Hill"), ("Fulton Street Farmers Market", "Fulton St Farmers Market"), ("Mary Free Bed", "Mary Free Bed"), ("Vernon J. Ehlers Amtrak", "Amtrak Station"), ("Brewery Vivant", "Brewery Vivant"),
             ("Grand Rapids Community College", "GRCC"), ("Union High School", "Union High School"), ("Mines Golf Course", "The Mines Golf Course"), ("Wealthy Theat", "Wealthy Theatre"), ("Bridge Street Lofts", "Bridge Street"),
             # the rest of the county
             ("Gerald R. Ford International Airport", "Ford International Airport"), ("Frederik Meijer Gardens and Sculpture Park", "Meijer Gardens"), ("Millennium Park", "Millennium Park"), ("Woodland Mall", "Woodland Mall"),
             ("RiverTown Crossings", "RiverTown Crossings"), ("Rogers Plaza", "Rogers Plaza"), ("Tanger Outlet Mall", "Tanger Outlets"), ("Calvin University", "Calvin University"), ("Cornerstone University", "Cornerstone University"),
             ("Davenport University - W.A. Lettinga Main Campus", "Davenport University"), ("Aquinas College", "Aquinas College"), ("LMCU Ballpark", "LMCU Ballpark"), ("Cannonsburg Ski Area", "Cannonsburg Ski Area"),
             ("Fallasburg Covered Bridge", "Fallasburg Covered Bridge"), ("Ada Covered Bridge", "Ada Covered Bridge"), ("Rockford Dam", "Rockford Dam"), ("Lowell Dam", "Lowell Dam"), ("Ada Dam", "Ada Dam"), ("Cascade Dam", "Cascade Dam"),
             ("Walker City Hall", "Walker City Hall"), ("Kentwood City Hall", "Kentwood City Hall"), ("Wyoming City Hall", "Wyoming City Hall"), ("Grandville City Hall", "Grandville City Hall"), ("Cedar Spring City Hall", "Cedar Springs City Hall"),
             ("Sparta Civic Center", "Sparta Civic Center"), ("Amway World Headquarters", "Amway World Headquarters"), ("Switch SUPERNAP Pyramid", "The Pyramid"), ("Fred Meijer Corporate Office", "Meijer Headquarters"),
             ("Gordon Food Service Home Office", "Gordon Food Service"), ("Bissell Corporate Office", "Bissell Headquarters"), ("University of Michigan Health - West", "UM Health-West"), ("Grattan Raceway", "Grattan Raceway"),
             ("Boulder Ridge Wild Animal Park", "Boulder Ridge Animal Park"), ("Deer Tracks Junction Adventure Park", "Deer Tracks Junction"), ("Robinette's Orchard", "Robinette's Orchard"), ("Seidman Park", "Seidman Park"), ("Fallasburg Park", "Fallasburg Park"),
             ("Blythefield Country Club", "Blythefield Country Club"), ("Reeds Lake", "Reeds Lake"), ("Lowell City Airport", "Lowell City Airport"), ("Lamar Park", "Lamar Park"), ("Kent County Courthouse", "County Courthouse")]
HIGH = {"The Pyramid": 37, "Ford International Airport": 48, "LMCU Ballpark": 18, "Meijer Gardens": 16, "Woodland Mall": 14, "RiverTown Crossings": 16}       # marker heights outside downtown


def osm_areas(osm):
    """(tags, polygon) for every closed way and multipolygon. The tag "@id" is the OSM id, negative for relations."""
    tags, C, n = [], [], []
    for i, w in osm.ways.items():
        t, nd = w["tags"], w["nodes"]
        if not t or len(nd) < 4 or nd[0] != nd[-1]: continue
        l = [osm.xy[q] for q in nd if q in osm.xy]
        if len(l) == len(nd): tags.append(dict(t, **{"@id": i})); C += l; n.append(len(l))
    G = list(shapely.polygons(shapely.linearrings(np.array(C), indices=np.repeat(np.arange(len(n)), n)))) if n else []
    for i, r in osm.rels.items():
        if r["tags"].get("type") != "multipolygon": continue
        g = osm.multipolygon(r)
        if g is not None and not g.is_empty: tags.append(dict(r["tags"], **{"@id": -i})); G.append(g)
    G = np.array(G + [None], object)[:-1]; return list(zip(tags, shapely.make_valid(G)))


def landmarks(height):
    """Named places of the whole county as header rows. height(x, z) = ground there."""
    osm = Osm._raw; ids, xy = osm["ids"], osm["xy"]; at = lambda n: xy[np.searchsorted(ids, n)]; found = {}
    def offer(name, box, point, p):
        for q, label in LANDMARKS:
            if q in name:
                score = box + (1e9 if name == q else 0) + (1e8 if np.hypot(*p) < 4000 else 0)              # a branch office may be larger than the real thing downtown
                if label not in found or score > found[label][0]: found[label] = (score, name, point)
    for i, (t, n) in osm["ways"].items():
        if "name" in t and "highway" not in t and len(n) > 1: p = at(n); offer(t["name"], float(np.prod(np.ptp(p, 0))), ("way", i), p[0])
    for i, (t, m) in osm["rels"].items():
        l = [at(osm["ways"][q][1]) for q, _ in m if q in osm["ways"]]
        if "name" in t and l: offer(t["name"], float(np.prod(np.ptp(np.concatenate(l), 0))), ("rel", i), l[0][0])
    for i, t in osm["node_tags"].items():
        if "name" in t: offer(t["name"], 0.0, ("node", i), osm["tagged"][i])
    out = []; area = kent()
    for label, (_, name, (kind, i)) in found.items():
        if kind == "node": p = shapely.Point(*osm["tagged"][i])
        else:
            l = [at(osm["ways"][i][1])] if kind == "way" else [at(osm["ways"][q][1]) for q, r in osm["rels"][i][1] if q in osm["ways"] and r != "inner"]; g = shapely.union_all(list(shapely.ops.polygonize(shapely.union_all([shapely.LineString(q) for q in l]))))
            p = g.representative_point() if not g.is_empty else shapely.LineString(l[0]).interpolate(.5, normalized=True)
        h = max(HIGH.get(label, 0), round(top_at((p.x, p.y)))) or 12
        if area.contains(p): out.append(dict(name=label, x=round(p.x, 1), y=round(float(height(p.x, p.y)), 1), z=round(p.y, 1), h=h))
    log(f"{len(out)} landmarks; not found: {[l for _, l in LANDMARKS if l not in {o['name'] for o in out}]}"); return sorted(out, key=lambda o: o["name"])
