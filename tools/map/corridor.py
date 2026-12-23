"""2D shapes of roads: slices, junction discs, rounded corners."""
import multiprocessing
import numpy as np, shapely
from common import *
from decks import quads

FILLET = 9.0            # corner radius where streets meet
RAMP_FILLET = 16.0      # and on the way into a highway ramp: taken at speed, without room to run wide
# Ramp mouths opened up further, as (x, z, extra half width, length of the taper): on the race route a car turns in here flat out
FLARES = [(3, 1042, 3.0, 48)]


def junction_shapes(net, mask, only_nodes=None):
    """As _junctions, spread over the cores when there are many nodes."""
    nodes = np.arange(net.nn) if only_nodes is None else np.asarray(only_nodes)
    if len(nodes) < 300: return _junctions(net, mask, nodes)
    global _job; _job = (net, mask)
    with multiprocessing.get_context("fork").Pool(4) as p: r = p.map(_work, np.array_split(nodes, 24))
    return np.concatenate([a for a, _ in r]).astype(int), [q for _, b in r for q in shapely.from_wkb(b)]


def _work(nodes): i, g = _junctions(*_job, nodes); return i, [shapely.to_wkb(q) for q in g]


def tiles(g, size=96.0):
    """Polygon parts cut into roughly tile-sized pieces, so later cuts only touch what is near."""
    out, todo = [], [q for q in polys_of(g)]
    while todo:
        p = todo.pop(); x0, z0, x1, z1 = p.bounds
        if max(x1 - x0, z1 - z0) <= size: out.append(p); continue
        a, b = (shapely.box(x0, z0, (x0 + x1) / 2, z1), shapely.box((x0 + x1) / 2, z0, x1, z1)) if x1 - x0 > z1 - z0 else (shapely.box(x0, z0, x1, (z0 + z1) / 2), shapely.box(x0, (z0 + z1) / 2, x1, z1))
        todo += polys_of(p.intersection(a)) + polys_of(p.intersection(b))
    return out


def _junctions(net, mask, only_nodes):
    """(node ids, polygons): discs plus corner fillets between neighbouring arms, using slices where mask is set."""
    ids, out = [], []
    linked = set()
    for ch in net.strokes:
        for (i, f), (j, g) in zip(ch, ch[1:]): linked.add(net.edges[i].b if f else net.edges[i].a)
    inv = {v: k for k, v in net.nodeid.items()}
    for n in only_nodes:
        arms = []
        for i, st in net.nodeedges[n]:
            e = net.edges[i]; s = e.s0 - i + (0 if st else e.n - 1)
            if mask[s]: arms.append((i, st, s))
        if not arms or len(net.nodeedges[n]) == 2 and inv[n] in linked: continue
        ends = [(net.edges[i].s0 + (0 if st else net.edges[i].n)) for i, st, _ in arms]; w = np.array([net.w[k] for k in ends]); x = net.x[ends[0]]
        if len(net.nodeedges[n]) == 1:
            if net.edges[arms[0][0]].cls > RAMP and min(x[0] - X0, X1 - x[0], x[1] - Z0, Z1 - x[1]) > 20: ids.append(n); out.append(shapely.Point(*x).buffer(w[0] * 1.12, 8))
            continue
        shp = [shapely.Point(*x).buffer(w.min() * .98 if len(w) > 1 else w[0] * .9, 8)]
        d = np.array([net.t[k] * (1 if st else -1) for k, (i, st, s) in zip(ends, arms)]); ang = np.arctan2(d[:, 1], d[:, 0]); o = np.argsort(ang)
        R = 42 + 2 * w.max(); poly = []
        for i, st, s in arms:
            e = net.edges[i]; k, L, q = 0, 0, []
            while k < e.n and L < R:
                c = s + k if st else s - k
                if not mask[c]: break
                q.append(c); L += net.slen[c]; k += 1
            poly.append(shapely.union_all(quads(net, np.array(q))))
            for fx, fz, extra, reach in FLARES:
                if e.cls == RAMP and np.hypot(x[0] - fx, x[1] - fz) < 12 and st:
                    m = np.arange(e.s0, e.s0 + k + 1); u = np.r_[0, np.cumsum(net.slen[s:s + k])]; hw = (net.w[m] + extra * np.clip(1 - u / reach, 0, 1))[:, None]
                    v = np.concatenate([net.x[m] + net.nrm[m] * hw, (net.x[m] - net.nrm[m] * hw)[::-1]]); poly[-1] = poly[-1].union(shapely.Polygon(v).buffer(0)); shp.append(poly[-1])
        clip = shapely.Point(*x).buffer(R * .8)
        if len(arms) > 1:
            for a, b in zip(o, np.roll(o, -1)):
                th = (ang[b] - ang[a]) % (2 * np.pi)
                if a == b or th > np.radians(155): continue
                ca, cb = net.edges[arms[a][0]].cls, net.edges[arms[b][0]].cls; hw = min(ca, cb) <= RAMP; entry = any(net.edges[arms[q][0]].cls == RAMP and arms[q][1] for q in (a, b)) and max(ca, cb) > RAMP
                r = (RAMP_FILLET if entry else FILLET) if th > np.radians(55) else 3.0 if not hw else 1.2
                g = shapely.union_all([poly[a], poly[b], shp[0]]); g2 = g.buffer(r, quad_segs=4).buffer(-r, quad_segs=4).intersection(clip)
                shp.append(g2.difference(g).buffer(.05))
        ids.append(n); out.append(shapely.union_all(shp))
    return np.array(ids, int), out


def polys_of(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    return [p for q in getattr(g, "geoms", []) for p in polys_of(q)]


def clean(g, eps=.04):
    """Drop slivers and pinholes left over from unions."""
    ps = []
    for p in polys_of(g):
        if p.area < 1: continue
        ps.append(shapely.Polygon(p.exterior, [r for r in p.interiors if shapely.Polygon(r).area > 2]))
    return shapely.make_valid(shapely.simplify(shapely.multipolygons(ps), eps)) if ps else shapely.Polygon()
