"""Everything that is not road surface: paint, medians, sidewalks, buildings, trees, lamps, signals, landmarks."""
import numpy as np, shapely
from common import *
from corridor import polys_of, tiles
from terrain import sample
from network import seg_len


# ── paint ─────────────────────────────────────────────

def paint(net, h, sigs, sig_nodes):
    """Quads (n,4,2), colour (0 white 1 yellow), slice id."""
    Q, C, S = [], [], []
    def strip(i, off, width, dash, col):
        """off(es indices) -> lateral offset. dash = (on, period) or None for solid."""
        e = net.edges[i]; k = np.arange(e.s0, e.s0 + e.n + 1); cum = np.r_[0, np.cumsum(net.slen[e.s0 - i:e.s0 - i + e.n])]; o = off(k)
        if dash:
            st = np.arange(dash[1] / 2, cum[-1] - dash[0], dash[1]); a, b = st, st + dash[0]
        else: a, b = cum[:-1], cum[1:]
        if not len(a): return
        f = lambda t, d: np.stack([np.interp(t, cum, net.x[k, 0] + net.nrm[k, 0] * (o + d)), np.interp(t, cum, net.x[k, 1] + net.nrm[k, 1] * (o + d))], 1)
        Q.append(np.stack([f(a, -width / 2), f(b, -width / 2), f(b, width / 2), f(a, width / 2)], 1)); C.append(np.full(len(a), col)); S.append(e.s0 - i + np.clip(np.searchsorted(cum, (a + b) / 2) - 1, 0, e.n - 1))
    for i, e in enumerate(net.edges):
        if e.cls == SVC and not e.foot: continue
        hw = e.cls <= RAMP; W = lambda k: net.w[k]
        if e.foot: strip(i, lambda k: 0 * W(k), .2, (2.5, 9), 1); continue
        if hw:
            strip(i, lambda k: W(k) - .6, .24, None, 0); strip(i, lambda k: -W(k) + .6, .24, None, 1)
            inner = 2 * .6
            for q in range(1, e.lanes): strip(i, lambda k, q=q: (-1 + 2 * q / e.lanes) * (W(k) - .6), .24, (4, 13), 0)
        elif e.oneway:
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
    Q, C, S = np.concatenate(Q), np.concatenate(C), np.concatenate(S)
    # drop paint that lies in another road at the same level (junctions, merges)
    m = Q.mean(1); pi, si, t, d = net.segs_near(m, net.w.max()); hs = h[net.u[net.sa[si]]] * (1 - t) + h[net.u[net.sb[si]]] * t
    own = S[pi]; hm = (h[net.u[net.sa[own]]] + h[net.u[net.sb[own]]]) / 2; w = net.w[net.sa[si]] * (1 - t) + net.w[net.sb[si]] * t
    eo, es = net.seid[own], net.seid[si]; nxt = {(i, j) for ch in net.strokes for (i, _), (j, _) in zip(ch, ch[1:])}; nxt |= {(b, a) for a, b in nxt}
    cont = np.array([(a, b) in nxt for a, b in zip(eo.tolist(), es.tolist())]) if len(eo) else np.zeros(0, bool)
    hit = (eo != es) & ~cont & (net.over < .5) & (d < w + .4) & (np.abs(hs - hm) < 1.5); bad = np.zeros(len(Q), bool); bad[pi[hit]] = True
    Q, C, S = Q[~bad], C[~bad], S[~bad]
    # stop bars and crosswalks at signals
    q2, c2, s2 = [], [], []
    for n in sig_nodes:
        inc = net.nodeedges[n]
        if len(inc) < 3: continue
        for i, st in inc:
            e = net.edges[i]
            if e.cls <= RAMP and not st and False: continue
            ta = net.t[e.s0 if st else e.s0 + e.n] * (1 if st else -1)
            cross = [net.w[net.edges[j].s0 if sj else net.edges[j].s0 + net.edges[j].n] for j, sj in inc if j != i and abs(net.t[net.edges[j].s0 if sj else net.edges[j].s0 + net.edges[j].n] @ ta) < .8]
            if not cross: continue
            r = max(cross) + 1.5; L = net.slen[e.s0 - i:e.s0 - i + e.n].sum()
            if L < r + 14: continue
            cum = np.r_[0, np.cumsum(net.slen[e.s0 - i:e.s0 - i + e.n])]; k = np.arange(e.s0, e.s0 + e.n + 1)
            def at(s):
                s = s if st else L - s; x = np.array([np.interp(s, cum, net.x[k, 0]), np.interp(s, cum, net.x[k, 1])]); q = min(np.searchsorted(cum, s) - 1, e.n - 1)
                return x, net.t[e.s0 + q] * (1 if st else -1), np.interp(s, cum, net.w[k]), e.s0 - i + q
            if e.cls > RAMP:
                x, d, w, sg = at(r + 1.5); nn = np.array([-d[1], d[0]])
                for o in np.arange(-w + .8, w - .5, 1.5):
                    c = x + nn * o; q2.append([c - d * 1.4 - nn * .3, c + d * 1.4 - nn * .3, c + d * 1.4 + nn * .3, c - d * 1.4 + nn * .3]); c2.append(0); s2.append(sg)
            if e.oneway and st: continue
            x, d, w, sg = at(r + 5); nn = np.array([-d[1], d[0]]); lo, hi = (-w + .3, w - .3) if e.oneway else (-w + .3, -.3)
            q2.append([x + nn * lo - d * .25, x + nn * lo + d * .25, x + nn * hi + d * .25, x + nn * hi - d * .25]); c2.append(0); s2.append(sg)
    if q2: Q, C, S = np.concatenate([Q, np.array(q2)]), np.r_[C, c2], np.r_[S, s2]
    return Q, C, S


# ── medians ───────────────────────────────────────────

def medians(net, P, rel, h, T, high, clear_test):
    """Barrier halfway between opposite highway carriageways that run side by side on the ground."""
    ci, cj = net.ecls[net.eid[P.i]], net.ecls[net.seid[P.j]]; g = P.gap()
    m = (ci <= RAMP) & (cj <= RAMP) & (P.dot < -.85) & (g < 9) & (rel == 0) & (P.over < .3) & net.eone[net.eid[P.i]]
    xj = net.x[net.sa[P.j]] * (1 - P.t)[:, None] + net.x[net.sb[P.j]] * P.t[:, None]; side = ((xj - net.x[P.i]) * net.nrm[P.i]).sum(1)
    hj = h[net.u[net.sa[P.j]]] * (1 - P.t) + h[net.u[net.sb[P.j]]] * P.t; m &= np.abs(hj - h[net.u[P.i]]) < 3
    m &= (net.eid[P.i] < net.seid[P.j]) | ~np.isin(net.eid[P.i], net.seid[P.j[m]])        # one side draws it
    best = {}
    for k in np.nonzero(m)[0]:
        i = int(P.i[k])
        if i not in best or P.d[k] < P.d[best[i]]: best[i] = k
    pt = {}
    for i, k in best.items():
        d = (xj[k] - net.x[i]) / max(P.d[k], 1e-6); pt[i] = (net.x[i] + d * (net.w[i] + g[k] / 2), g[k])
    out = []
    for i, (p, gp) in pt.items():
        if i + 1 not in pt or net.eid[i] != net.eid[i + 1]: continue
        q, gq = pt[i + 1]; L = np.hypot(*(q - p))
        if L > 16 or L < .5 or high[i] and high[i + 1]: continue
        n = int(np.ceil(L / 4)); c = p + (q - p) * np.linspace(0, 1, n + 1)[:, None]
        for a, b in zip(c, c[1:]):
            if not clear_test(a, b): continue
            t = sample(T, *np.array([a, b]).T); out.append((*a, *b, t.min() - .5, t.max() + 1.0, WALL_BARRIER))
    return out


# ── buildings ─────────────────────────────────────────

TALL = {"Amway Grand": 97, "River House": 123, "JW Marriott": 77, "Plaza Towers": 105, "McKay": 62, "Bridgewater": 60, "Van Andel Arena": 24, "DeVos Place": 24,
        "Van Andel Institute": 40, "Public Museum": 22, "Butterworth Hospital": 45, "Devos Children": 58, "Helen DeVos": 58, "Calder Plaza Building": 60, "Gerald R. Ford Presidential Museum": 14,
        "Trinity Health Grand Rapids Hospital": 38, "Lacks Cancer": 26, "Fifth Third Bank": 42, "Warner Building": 58, "Studio Park": 50, "Secchia Center": 28, "111 Lyon": 58, "Hyatt Place": 45,
        "Canopy": 40, "Residence Inn": 40, "Grand Rapids Art Museum": 18, "City Hall": 42, "Kent County Administration": 18, "Lemmen-Holton": 40, "Lehman-Holton": 40}

LANDMARKS = [("Amway Grand", "Amway Grand Plaza"), ("Van Andel Arena", "Van Andel Arena"), ("Grand Rapids Public Museum", "Public Museum"), ("Gerald R. Ford Presidential Museum", "Gerald R. Ford Museum"),
             ("DeVos Place", "DeVos Place"), ("Corewell Health Butterworth", "Butterworth Hospital"), ("Trinity Health Grand Rapids Hospital", "St. Mary's Hospital"), ("John Ball Zoo", "John Ball Zoo"),
             ("Van Andel Institute", "Medical Mile"), ("Rosa Parks Circle", "Rosa Parks Circle"), ("Rapid Central Station", "Rapid Central Station"), ("Founder's Brewing", "Founders Brewing"),
             ("Grand Rapids Downtown Market", "Downtown Market"), ("Grand Valley State University Pew Campus", "GVSU Pew Campus"), ("Grand Rapids Art Museum", "Art Museum"), ("Calder Plaza", "Calder Plaza"),
             ("JW Marriott Grand Rapids", "JW Marriott"), ("Acrisure Amphitheater", "Acrisure Amphitheater"), ("Celebration Cinema Studio Park", "Studio Park"), ("The B.O.B.", "The B.O.B."), ("Meyer May House", "Meyer May House"),
             ("Cathedral of Saint Andrew", "Cathedral of St. Andrew"), ("Basilica of St. Adalbert", "Basilica of St. Adalbert"), ("Fish Ladder Park", "Fish Ladder"), ("Belknap Park", "Belknap Lookout"), ("Houseman Field", "Houseman Field"),
             ("Heritage Hill Park", "Heritage Hill"), ("Fulton Street Farmers Market", "Fulton St Farmers Market"), ("Mary Free Bed", "Mary Free Bed"), ("Vernon J. Ehlers Amtrak", "Amtrak Station"), ("Brewery Vivant", "Brewery Vivant"),
             ("Grand Rapids Community College", "GRCC"), ("Union High School", "Union High School"), ("Mines Golf Course", "The Mines Golf Course"), ("Wealthy Theat", "Wealthy Theatre"), ("Bridge Street Lofts", "Bridge Street")]


def osm_areas(osm):
    """(tags, polygon) for every closed way and multipolygon."""
    out = []
    for w in osm.ways.values():
        t = w.get("tags")
        if not t or len(w["nodes"]) < 4 or w["nodes"][0] != w["nodes"][-1] or any(n not in osm.xy for n in w["nodes"]): continue
        out.append((t, shapely.Polygon(osm.line(w))))
    for r in osm.rels.values():
        t = r.get("tags", {})
        if t.get("type") != "multipolygon": continue
        g = osm.multipolygon(r)
        if g is not None and not g.is_empty: out.append((t, g))
    g = shapely.make_valid(np.array([p for _, p in out], object)); return [(t, p) for (t, _), p in zip(out, g)]


def buildings(areas, blocked, T, rng):
    """blocked: road + sidewalk union and decks, cut out of every footprint."""
    B = [(t, g) for t, g in areas if t.get("building", "no") not in ("no", "roof", "canopy", "carport") and g.area > 18]
    box = shapely.box(X0 + 2, Z0 + 2, X1 - 2, Z1 - 2); G = shapely.intersection(np.array([g for _, g in B], object), box)
    parts = np.array(tiles(blocked), object); tree = shapely.STRtree(parts); bi, pi = tree.query(G, predicate="intersects"); by = {}
    for b, p in zip(bi, pi): by.setdefault(int(b), []).append(p)
    out = []
    for k, (t, _) in enumerate(B):
        g = G[k]; full = g.area; hit = shapely.union_all(parts[by[k]]) if k in by else None
        if hit is not None: g = g.difference(hit)
        for p in polys_of(g):
            if p.area < max(14, .12 * full if k in by else 0) or p.buffer(-1.4).is_empty: continue
            p = shapely.simplify(shapely.Polygon(p.exterior), .35)
            if p.is_empty or p.geom_type != "Polygon" or not p.is_valid: continue
            if hit is not None and p.intersects(hit):              # simplifying or a filled courtyard touched the road again
                p = max(polys_of(p.difference(hit.buffer(.05))), key=lambda q: q.area, default=None)
                if p is None or p.area < 14: continue
                if len(p.interiors) and shapely.Polygon(p.exterior).intersects(hit.buffer(-.1)): continue
                p = shapely.Polygon(p.exterior)
            out.append((t, p, full))
    cut = len(by)
    rows, xz, n = [], [], 0
    for t, p, full in out:
        c = np.asarray(shapely.remove_repeated_points(p, .05).exterior.coords)[:-1]
        if len(c) < 3: continue
        x, z = c.T; s = (x * np.roll(z, -1) - np.roll(x, -1) * z).sum()
        if s > 0: c = c[::-1]                                     # CCW from above with z south
        name, ty = t.get("name", ""), t.get("building"); lv = t.get("building:levels"); r = rng.random()
        kind = 0 if ty in ("house", "residential", "detached", "garage", "shed", "duplex", "terrace", "semidetached_house") or ty == "yes" and full < 260 else 2 if ty in ("industrial", "warehouse", "manufacture") else 1
        try: hgt = float(lv) * 3.5 + 1.2
        except Exception: hgt = None
        if hgt is None:
            hgt = (3.2 if full < 60 else 5.6 + 2.6 * r) if kind == 0 else 7.5 + 3 * r if kind == 2 else 5 + 2 * r if full < 500 else 8 + 6 * r if full < 2500 else 9 + 5 * r
            if ty == "parking": hgt = 14
            if ty in ("apartments", "hotel", "hospital", "university") and full > 500: hgt = 13 + 9 * r
            cx, cz = c.mean(0)
            if kind == 1 and full > 400 and -150 < cx < 480 and -480 < cz < 700: hgt = 14 + 26 * r ** 2 + (8 if full > 1200 else 0)     # downtown core
        for q, v in TALL.items():
            if q in name and full > 300: hgt = v
        if hgt > 38: kind = 3
        if any(q in name for q, _ in LANDMARKS if name) and full > 250: kind = 4
        g = sample(T, c[:, 0], c[:, 1]); rows.append((n, len(c), g.min() - .5, hgt + .5 + (g.max() - g.min()) * .6, kind, r)); xz.append(c); n += len(c)
    log(f"buildings: {len(rows)} kept of {len(B)}, {cut} trimmed by roads"); return np.array(rows), np.concatenate(xz)


def landmarks(osm, areas, T):
    found = {}
    for t, g in areas:
        nm = t.get("name")
        if not nm: continue
        for q, label in LANDMARKS:
            if q in nm:
                sc = g.area + (1e6 if nm == q else 0)
                if label not in found or sc > found[label][0]: found[label] = (sc, g.representative_point(), next((v for k, v in TALL.items() if k in nm), 12))
    for n in osm.nodes.values():
        nm = n.get("tags", {}).get("name")
        if nm:
            for q, label in LANDMARKS:
                if q in nm and label not in found: found[label] = (0, shapely.Point(osm.xy[n["id"]]), 10)
    out = []
    for label, (_, p, hh) in found.items():
        if X0 < p.x < X1 and Z0 < p.y < Z1: out.append(dict(name=label, x=round(p.x, 1), y=round(float(sample(T, [p.x], [p.y])[0]), 1), z=round(p.y, 1), h=hh))
    log("landmarks:", ", ".join(sorted(l["name"] for l in out)), "| missing:", [l for _, l in LANDMARKS if l not in found]); return out


# ── props ─────────────────────────────────────────────

def lamps(net, h, sheet, clear):
    out = []; shapely.prepare(clear); last = {}
    for ch in net.strokes:
        s, side = 0.0, 1; first = True
        for i, f in ch:
            e = net.edges[i]
            if e.cls == SVC and not e.foot: continue
            hw = e.cls <= RAMP; gap = 60.0 if hw else 38.0 if e.cls <= TER else 72.0;      # wider on side streets to stay near 6000
            k = np.arange(e.s0, e.s0 + e.n + 1); cum = np.r_[0, np.cumsum(net.slen[e.s0 - i:e.s0 - i + e.n])]; L = cum[-1]; t = gap / 2 if first else s; first = False
            while t < L:
                u = t if f else L - t; x = np.array([np.interp(u, cum, net.x[k, 0]), np.interp(u, cum, net.x[k, 1])]); q = min(max(np.searchsorted(cum, u) - 1, 0), e.n - 1); n = net.nrm[e.s0 + q]; w = np.interp(u, cum, net.w[k]); sg = e.s0 - i + q
                on = sheet[sg] >= 0
                for sd in ((1, -1) if hw else (side, -side)):
                    p = x + n * sd * (w + (.35 if on else 1.3))
                    if X0 + 5 < p[0] < X1 - 5 and Z0 + 5 < p[1] < Z1 - 5 and clear_ok(clear, p, sg, on):
                        d = -n * sd; out.append((p[0], h[net.u[e.s0 + q]] if on else np.nan, p[1], np.arctan2(-d[0], -d[1]))); break
                side = -side; t += gap
            s = t - L
    return np.array(out)


def clear_ok(clear, p, sg, on): return on or not clear.dwithin(shapely.Point(*p), .6)


def signals(net, h, nodes, clear):
    out = []; shapely.prepare(clear)
    for n in nodes:
        inc = net.nodeedges[n]
        if len(inc) < 3: continue
        for i, st in inc:
            e = net.edges[i]
            if e.oneway and st: continue                            # traffic only arrives on edges that end here
            k = e.s0 if st else e.s0 + e.n; d = -net.t[k] * (1 if st else -1); r = np.array([-d[1], d[0]])     # d = travel direction into the junction, r = right
            cross = [net.w[net.edges[j].s0 if sj else net.edges[j].s0 + net.edges[j].n] for j, sj in inc if j != i] or [6]
            for m in np.arange(0, 9, 1.0):
                p = net.x[k] + d * (max(cross) + 1.5 + m) + r * (net.w[k] + 1.2 + m)
                if not clear.dwithin(shapely.Point(*p), .7): out.append((p[0], p[1], np.arctan2(r[0], r[1]))); break   # arm reaches left, over the road
    return out


def trees(osm, net, areas, forbidden, T, rng, cap=12000):
    pts = [osm.xy[i] for i, n in osm.nodes.items() if n.get("tags", {}).get("natural") == "tree"]; sc = [1.0] * len(pts)
    def scatter(g, spacing, limit):
        x0, z0, x1, z1 = g.bounds; n = int(min((x1 - x0) * (z1 - z0) / spacing ** 2, 40000))
        p = rng.random((n, 2)) * [x1 - x0, z1 - z0] + [x0, z0]; shapely.prepare(g); p = p[shapely.contains_xy(g, p[:, 0], p[:, 1])][:limit]; return p
    for t, g in areas:
        if t.get("natural") == "wood" or t.get("landuse") == "forest": p = scatter(g, 9, 2500)
        elif t.get("leisure") == "park" or t.get("landuse") in ("cemetery",): p = scatter(g, 24, 500)
        elif t.get("leisure") == "golf_course": p = scatter(g, 24, 900)
        else: continue
        pts += p.tolist(); sc += (.8 + .6 * rng.random(len(p))).tolist()
    street = []
    for i, e in enumerate(net.edges):
        if e.cls not in (RES, TER) : continue
        k = np.arange(e.s0, e.s0 + e.n + 1); cum = np.r_[0, np.cumsum(net.slen[e.s0 - i:e.s0 - i + e.n])]
        for sd in (1, -1):
            t = np.arange(10, cum[-1] - 8, 21.0); t = t + rng.uniform(-6, 6, len(t)); t = t[rng.random(len(t)) < (.8 if e.cls == RES else .45)]
            for u in t:
                q = min(max(np.searchsorted(cum, u) - 1, 0), e.n - 1); x = [np.interp(u, cum, net.x[k, 0]), np.interp(u, cum, net.x[k, 1])]; street.append(x + net.nrm[e.s0 + q] * sd * (net.w[e.s0 + q] + 3.6 + rng.random() * 1.6))
    street = np.array(street); room = cap - 700; base = np.array(pts); sc = np.array(sc)
    P = np.vstack([base, street]); S_ = np.r_[sc, .75 + .5 * rng.random(len(street))]
    m = (P[:, 0] > X0 + 6) & (P[:, 0] < X1 - 6) & (P[:, 1] > Z0 + 6) & (P[:, 1] < Z1 - 6); P, S_ = P[m], S_[m]
    parts = np.array([q for g in forbidden for q in polys_of(g)], object); tr = shapely.STRtree(parts); hit = np.unique(tr.query(shapely.points(P), predicate="dwithin", distance=1.3)[0]); m = np.ones(len(P), bool); m[hit] = False; P, S_ = P[m], S_[m]
    if len(P) > cap: k = np.sort(rng.permutation(len(P))[:cap]); P, S_ = P[k], S_[k]
    return np.column_stack([P[:, 0], sample(T, P[:, 0], P[:, 1]) - .1, P[:, 1], S_])
