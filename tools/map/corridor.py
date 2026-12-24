"""2D shapes of roads, and polygons sorted into chunks: slices, junction discs, rounded corners.

Nothing here may depend on the block that is being built, because its neighbour draws the other half of the same street. So shapes are put together chunk by
chunk from the pieces near it, and where an outline crosses a chunk line it keeps that point through every later simplification."""
import numpy as np, shapely
from common import *
from decks import quads

FILLET = 9.0            # corner radius where streets meet
RAMP_FILLET = 16.0      # and on the way into a highway ramp: taken at speed, without room to run wide
# Ramp mouths opened up further, as (x, z, extra half width, length of the taper): on the race route a car turns in here flat out
FLARES = [(3, 1042, 3.0, 48)]
PAD = 6.0               # metres of surroundings looked at with a chunk, to tell a sliver from the tip of something bigger


def areas_of(f, A, B):
    """shapely.union, difference or intersection, element by element, keeping polygons only. The rare pair that the exact method cannot do is done on a 0.1 mm grid."""
    try: R = f(A, B)
    except shapely.errors.GEOSException:
        A, B = np.broadcast_arrays(np.asarray(A, object), np.asarray(B, object)); R = np.empty(len(A), object)
        for k, (a, b) in enumerate(zip(A, B)):
            try: R[k] = f(a, b)
            except shapely.errors.GEOSException: R[k] = f(shapely.make_valid(a), shapely.make_valid(b), grid_size=1e-4)
    for k in np.nonzero(~np.isin(shapely.get_type_id(R), (3, 6)))[0]: R[k] = shapely.multipolygons(polys_of(R[k])) if polys_of(R[k]) else shapely.Polygon()
    return R


class Chunks:
    """A rectangle of chunks, columns c0..c1-1 and rows r0..r1-1 counted from the corner of FR. Shapes are arrays with one geometry per chunk."""
    def __init__(s, c0, r0, c1, r1):
        cx, cz = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1)); s.cx, s.cz = cx.ravel(), cz.ravel(); s.n = len(s.cx); x, z = FR.x0 + s.cx * CHUNK, FR.z0 + s.cz * CHUNK
        s.x, s.z = x, z; s.box, s.pad = shapely.box(x, z, x + CHUNK, z + CHUNK), shapely.box(x - PAD, z - PAD, x + CHUNK + PAD, z + CHUNK + PAD); s.none = np.full(s.n, shapely.Polygon(), object)

    def gather(s, parts):
        """Union of all parts in and just around every chunk."""
        parts = np.asarray(list(parts), object); out = s.none.copy()
        if not len(parts): return out
        b = shapely.bounds(parts); big = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) > 5 * CHUNK
        if big.any():                                            # lakes and forests: first into larger squares
            q = 5 * CHUNK; near = shapely.box(s.x.min() - PAD, s.z.min() - PAD, s.x.max() + CHUNK + PAD, s.z.max() + CHUNK + PAD); g = areas_of(shapely.intersection, parts[big], near); g = g[~shapely.is_empty(g)]
            if len(g):
                gx, gz = np.meshgrid(np.unique((s.x - WX0) // q), np.unique((s.z - WZ0) // q)); sq = shapely.box(WX0 + gx.ravel() * q - PAD, WZ0 + gz.ravel() * q - PAD, WX0 + (gx.ravel() + 1) * q + PAD, WZ0 + (gz.ravel() + 1) * q + PAD)
                i, j = shapely.STRtree(g).query(sq, predicate="intersects"); g = areas_of(shapely.intersection, g[j], sq[i])
            parts = np.r_[parts[~big], g]
        ci, pi = shapely.STRtree(parts).query(s.pad, predicate="intersects")
        if not len(ci): return out
        g = areas_of(shapely.intersection, parts[pi], s.pad[ci]); u, at = np.unique(ci, return_index=True)
        for c, l in zip(u, np.split(g, at[1:])): out[c] = l[0] if len(l) == 1 else shapely.union_all(l)
        return out

    def tidy(s, G, least=1.0, hole=2.0):
        """Drop slivers and pinholes left over from unions, but only those that lie inside one chunk: its neighbour could judge the others differently."""
        G = G.copy()
        for c in np.nonzero(~shapely.is_empty(G))[0]:
            inside = s.box[c].buffer(-.01); ps = []; same = True
            for p in polys_of(G[c]):
                if p.area < least and inside.contains(p): same = False; continue
                rings = [r for r in p.interiors if shapely.Polygon(r).area > hole or not inside.contains(r)]
                if len(rings) < len(p.interiors): p = shapely.Polygon(p.exterior, rings); same = False
                ps.append(p)
            if not same or G[c].geom_type == "GeometryCollection": G[c] = shapely.multipolygons(ps) if ps else shapely.Polygon()
        return G

    def cut(s, G, eps):
        """Clipped to the chunks and simplified by at most eps, without moving a point on a chunk line."""
        G = areas_of(shapely.intersection, G, s.box)
        for c in np.nonzero(~shapely.is_empty(G))[0]: G[c] = pinned(G[c], s.x[c], s.z[c], eps)
        return G


def pinned(g, x, z, eps):
    out = []
    for p in polys_of(g):
        rings = [_ring(np.asarray(r.coords), x, z, eps) for r in (p.exterior, *p.interiors)]
        if rings[0] is not None: q = shapely.Polygon(rings[0], [r for r in rings[1:] if r is not None]); out.append(q if q.is_valid else shapely.make_valid(q))
    return shapely.Polygon() if not out else out[0] if len(out) == 1 else shapely.union_all(out)          # simplified parts may overlap


def _ring(c, x, z, eps):
    on = (np.abs(c[:-1, 0] - x) < 1e-6) | (np.abs(c[:-1, 0] - x - CHUNK) < 1e-6) | (np.abs(c[:-1, 1] - z) < 1e-6) | (np.abs(c[:-1, 1] - z - CHUNK) < 1e-6)
    if not on.any(): r = np.asarray(shapely.simplify(shapely.LinearRing(c), eps).coords); return r if len(r) > 3 else None
    k = np.argmax(on); c = np.roll(c[:-1], -k, 0); at = np.r_[np.nonzero(np.roll(on, -k))[0], len(c)]; c = np.vstack([c, c[:1]]); free = np.diff(at) > 1; out = []
    for a, b, f in zip(at, at[1:], free):
        q = np.asarray(shapely.simplify(shapely.LineString(c[a:b + 1]), eps, preserve_topology=False).coords) if f else c[a:b + 1]
        if f and len(q) == 2:                                    # a flat bump over a chunk line stays one: laid on the line it would be an edge that the neighbour does not have
            for k, l in ((0, x), (1, z)):
                if np.abs(c[[a, b], k] - (o := l if c[a, k] < l + 1 else l + CHUNK)).max() < 1e-6: q = c[[a, a + 1 + np.abs(c[a + 1:b, k] - o).argmax(), b]]
        out.append(q[:-1])
    r = np.concatenate(out); return r if len(r) > 2 else None


def side_quads(net, segs, side, extra):
    """The strip from the middle of a road to `extra` metres beyond its edge, on its right (side 1) or left (-1)."""
    a, b = net.sa[segs], net.sb[segs]; side = np.broadcast_to(side, len(segs)); f = lambda e: net.x[e] + net.nrm[e] * ((net.w[e] + extra) * side)[:, None]
    return shapely.convex_hull(shapely.multipoints(shapely.points(np.stack([net.x[a], net.x[b], f(b), f(a)], 1))))


def junction_shapes(net, mask, nodes=None):
    """(node ids, polygons): discs plus corner fillets between neighbouring arms, using slices where mask is set."""
    ids, out = [], []
    linked = set()
    for ch in net.strokes:
        for (i, f), (j, g) in zip(ch, ch[1:]): linked.add(net.edges[i].b if f else net.edges[i].a)
    inv = {v: k for k, v in net.nodeid.items()}
    for n in range(net.nn) if nodes is None else nodes:
        arms = []
        for i, st in net.nodeedges[n]:
            e = net.edges[i]; s = e.s0 - i + (0 if st else e.n - 1)
            if mask[s]: arms.append((i, st, s))
        if not arms or len(net.nodeedges[n]) == 2 and inv[n] in linked: continue
        ends = [(net.edges[i].s0 + (0 if st else net.edges[i].n)) for i, st, _ in arms]; w = np.array([net.w[k] for k in ends]); x = net.x[ends[0]]
        if len(net.nodeedges[n]) == 1:
            if net.edges[arms[0][0]].cls > RAMP and WX0 + 20 < x[0] < WX1 - 20 and WZ0 + 20 < x[1] < WZ1 - 20: ids.append(n); out.append(shapely.Point(*x).buffer(w[0] * 1.12, 8))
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


def tapers(net, mask, nodes, reach=28.0, least=.5):
    """Where a wide road runs into narrower ones (a bridge that splits into two ramps, lanes that end), its outline would jump at the node, across the outer lanes. Here it narrows
    over `reach` metres instead: the narrow roads start as wide as the wide one. Not at crossroads, whose corners do that. (node ids, polygons), along the slices of `mask` only."""
    ids, out = [], []
    for n in nodes:
        arms = [(net.edges[i], st, 1 if st else -1) for i, st in net.nodeedges[n] if mask[net.edges[i].s0 - i + (0 if st else net.edges[i].n - 1)]]
        if len(arms) < 2: continue
        at = [e.s0 + (0 if st else e.n) for e, st, _ in arms]; w = net.w[at]
        if np.ptp(w) < least: continue
        d = net.t[at] * np.array([f for *_, f in arms])[:, None]; dot = d @ d.T; on = dot < -.7               # on[a, b]: b goes on where a comes from
        if (np.abs(dot) < .7).any(): continue
        for a in range(len(arms)):
            if not on[a].any() or w[a] - w[on[a]].max() < least: continue
            for b in np.nonzero(on[a])[0]:
                e, st, f = arms[b]; k, u = [at[b]], [0.0]
                while u[-1] < reach and 0 <= k[-1] + f - e.s0 <= e.n and mask[(s := min(k[-1], k[-1] + f) - e.eid)]: k.append(k[-1] + f); u.append(u[-1] + net.slen[s])
                L = min(reach, max(u[-1] - 1, 1.0)); hw = (net.w[k] + (w[a] - w[b]) * np.clip(1 - np.array(u) / L, 0, 1))[:, None]; o = net.nrm[k] * hw; c = net.nrm[at[a]] * w[a]; o[0] = c if c @ o[0] > 0 else -c
                ids.append(n); out.append(shapely.Polygon(np.concatenate([net.x[k] + o, (net.x[k] - o)[::-1]])).buffer(0))
    return np.array(ids, int), out


def polys_of(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    return [p for q in getattr(g, "geoms", []) for p in polys_of(q)]
