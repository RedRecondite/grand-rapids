#!/usr/bin/env python3
"""A neighbourhood as it really is, measured from aerial photos and LiDAR. Writes detail/NAME.json.gz, which build.py puts in place of the
generated houses, trees and driveways. Method, sources and how to add an area: docs/DETAIL.md.

  python3 tools/map/detail.py [NAME]       4 to 7 minutes and 4.5 GB; needs raw/detail/NAME (fetch_detail.py) and the OpenStreetMap extract (extract.py)
"""
import base64, gzip, multiprocessing as mp, zlib
import shapely
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from common import *
from network import way_attrs

PX, GR = .25, .5                      # metres per cell of the photo and of the height grids


# ── the two sources ───────────────────────────────────

def lambert(E, N):
    """Michigan State Plane South (NAD83, international feet) to latitude and longitude: inverse Lambert conformal conic, ellipsoid GRS80."""
    a, f = 6378137.0, 1 / 298.257222101; e = math.sqrt(2 * f - f * f); p1, p2, p0, l0 = (math.radians(d) for d in (42.1, 43 + 2 / 3, 41.5, -(84 + 22 / 60)))
    m = lambda p: math.cos(p) / math.sqrt(1 - (e * math.sin(p)) ** 2); t = lambda p: math.tan(math.pi / 4 - p / 2) / ((1 - e * math.sin(p)) / (1 + e * math.sin(p))) ** (e / 2)
    n = math.log(m(p1) / m(p2)) / math.log(t(p1) / t(p2)); F = m(p1) / (n * t(p1) ** n); x, y = E * .3048 - 4e6, a * F * t(p0) ** n - N * .3048
    q = (np.hypot(x, y) / (a * F)) ** (1 / n); p = math.pi / 2 - 2 * np.arctan(q)
    for _ in range(5): p = math.pi / 2 - 2 * np.arctan(q * ((1 - e * np.sin(p)) / (1 + e * np.sin(p))) ** (e / 2))
    return np.degrees(p), np.degrees(np.arctan2(x, y) / n + l0)


def filled(a):
    """Every empty (nan) cell takes the value of the nearest one that is not."""
    return a[tuple(nd.distance_transform_edt(np.isnan(a), return_distances=False, return_indices=True))]


class Site:
    """Photo and points of one area. All positions are game metres."""
    def __init__(s, name):
        import laspy
        from PIL import Image
        s.name = name; s.cfg = AREAS[name]; d = RAW / "detail" / name; s.x0, s.z0, s.x1, s.z1 = s.cfg["rect"]; W, H = int((s.x1 - s.x0) / PX), int((s.z1 - s.z0) / PX); s.pic = np.zeros((H, W, 4), np.float32); s.lean = (0., 0.)
        for f in sorted(d.glob("naip_*.tif")):
            b = json.load(open(f.with_suffix(".json"))); a = np.array(Image.open(f)); n = int((b["x1"] - b["x0"]) / PX); r = np.stack([np.array(Image.fromarray(a[..., k]).resize((n, n), Image.BILINEAR)) for k in range(4)], -1); c, q = int((b["x0"] - s.x0) / PX), int((b["z0"] - s.z0) / PX); r = r[max(-q, 0):, max(-c, 0):]; v = s.pic[max(q, 0):max(q + n, 0), max(c, 0):max(c + n, 0)]; v[:] = r[:v.shape[0], :v.shape[1]]
        P = []
        for f in sorted(d.glob("*.laz")):
            l = laspy.read(f); x, z = proj(*lambert(np.asarray(l.x), np.asarray(l.y))); x += s.cfg["shift"][0]; z += s.cfg["shift"][1]; c = np.asarray(l.classification); m = (x > s.x0) & (x < s.x1) & (z > s.z0) & (z < s.z1) & ((c == 1) | (c == 2)); P.append(np.column_stack([x, z, np.asarray(l.z) * .3048, np.asarray(l.return_number), np.asarray(l.number_of_returns), c == 2])[m])
        P = np.concatenate(P); g = P[:, 5] > 0; s.shape = int((s.z1 - s.z0) / GR), int((s.x1 - s.x0) / GR); i = s.cell(P[g, 0], P[g, 1]); n = np.bincount(i, minlength=s.shape[0] * s.shape[1]); G = np.bincount(i, P[g, 2], len(n)) / np.where(n, n, np.nan)
        s.ground = nd.gaussian_filter(filled(G.reshape(s.shape)), 1.5); s.G = P[g, :3]; P = P[~g]; h = P[:, 2] - s.floor(P[:, 0], P[:, 1]); s.P = np.column_stack([P[:, :3], h, P[:, 3:5]])[(h > .3) & (h < 45)]
        s.floor_game = Dem(s.cfg["rect"])
        # a point belongs to a roof if its neighbours lie in one plane
        q = s.P[:, :3] * [1, 1, .7]; t = cKDTree(q); s.roofy = np.concatenate([s.planar(*t.query(b, k=13, workers=4)) for b in np.array_split(q, 16)]) & (s.P[:, 3] > 1.5)

    def planar(s, d, k):
        N = s.P[k][:, :, :3]; c = N - N.mean(1, keepdims=True); xx, zz, xz, xy, zy = ((c[..., a] * c[..., b]).mean(1) for a, b in ((0, 0), (1, 1), (0, 1), (0, 2), (1, 2))); xx += .01; zz += .01; D = xx * zz - xz * xz
        a, b = (xy * zz - zy * xz) / D, (zy * xx - xy * xz) / D; e = c[..., 2] - a[:, None] * c[..., 0] - b[:, None] * c[..., 1]; return (np.sqrt((e ** 2).mean(1)) < .13) & (np.hypot(a, b) < 1.5) & (d[:, -1] < 2.2)

    def cell(s, x, z): return ((np.asarray(z) - s.z0) / GR).astype(int) * s.shape[1] + ((np.asarray(x) - s.x0) / GR).astype(int)

    def floor(s, x, z): return nd.map_coordinates(s.ground, [(np.asarray(z) - s.z0) / GR - .5, (np.asarray(x) - s.x0) / GR - .5], order=1, mode="nearest")

    def photo(s, x, z, h=0., pic=None):
        """Red, green, blue, near infrared where a point `h` metres above the ground shows up in the photo: it leans away from the flight line."""
        x, z = np.asarray(x, float), np.asarray(z, float); u = x + (s.lean[0] + s.lean[1] * (x - (s.x0 + s.x1) / 2)) * h; pic = s.pic if pic is None else pic; c = [(z - s.z0) / PX - .5, (u - s.x0) / PX - .5]
        return np.stack([nd.map_coordinates(pic[..., k], c, order=1, mode="nearest") for k in range(pic.shape[2])], -1)


def ndvi(p): return (p[..., 3] - p[..., 0]) / (p[..., 3] + p[..., 0] + 1)


# ── roofs ─────────────────────────────────────────────

CAP = .6                               # metres: a point further from the model than this counts as not explained
FORMS = ["gable", "gable2", "hip", "hip2", "flat", "shed0", "shed1", "shed2", "shed3"]        # gable2, hip2: ridge along the other axis; shed: which side is low


def profile(R, form, u, v):
    """0 at the eaves to 1 at the ridge, for points inside the rectangle R = u0, u1, v0, v1."""
    a, b, c, d = R; hu, hv = (b - a) / 2, (d - c) / 2; du, dv = np.minimum(u - a, b - u), np.minimum(v - c, d - v)
    if form == "gable": return dv / hv
    if form == "gable2": return du / hu
    if form[:3] == "hip": return np.minimum(np.minimum(du, dv) / (hv if form == "hip" else hu), 1)
    if form == "flat": return np.zeros_like(u)
    return [(v - c) / (d - c), (d - v) / (d - c), (u - a) / (b - a), (b - u) / (b - a)][int(form[4])]


class Fit:
    """Explains the points around one building by a few overlapping rectangular wings with real roofs, in a frame turned by `th`.
    P = x, z, height, weight, on the ground?; `pen` = how much a wing must explain to be worth having."""
    def __init__(s, P, th, pen, most=5):
        c, k = math.cos(th), math.sin(th); s.R = np.array([[c, k], [-k, c]]); s.o = P[:, :2].mean(0); q = (P[:, :2] - s.o) @ s.R.T; s.u, s.v, s.h, s.w, s.g = q[:, 0], q[:, 1], P[:, 2], P[:, 3], P[:, 4] > 0
        s.pen, s.most, s.W, s.none = pen, most, [], np.where(s.g, 0, s.w)

    def loss(s, H):
        """H = height of the model, -inf where it has no roof."""
        on = np.isfinite(H); d = np.minimum(np.abs(s.h - np.where(on, H, 0)), CAP) / CAP; return np.where(on, np.where(s.g, 1.5 * s.w, d * s.w), s.none).sum()

    def heights(s, w):
        R, f, e, r = w; m = (s.u >= R[0]) & (s.u <= R[1]) & (s.v >= R[2]) & (s.v <= R[3]); H = np.full(len(s.u), -np.inf); H[m] = e + r * profile(R, f, s.u[m], s.v[m]); return H

    def rest(s, k=-1):
        """What all wings but k make together."""
        H = np.full(len(s.u), -np.inf)
        for i, w in enumerate(s.W):
            if i != k: H = np.maximum(H, s.heights(w))
        return H

    def level(s, R, f, rest, start=None):
        """Best eaves and rise by robust least squares, from the points where this wing would be on top."""
        m = (s.u >= R[0]) & (s.u <= R[1]) & (s.v >= R[2]) & (s.v <= R[3]) & ~s.g & (s.w > .3); m[m] = s.h[m] > rest[m] - .3
        if m.sum() < 6: return None
        p, h, w0 = profile(R, f, s.u[m], s.v[m]), s.h[m], s.w[m]; e, r = start or (np.median(h), 0); W = w0
        for it in range(8):
            if it or start: W = w0 / (1 + ((h - e - r * p) / .15) ** 2)
            n = W.sum()
            if f == "flat": e, r = (W * h).sum() / n, 0.; continue
            mp_, mh = (W * p).sum() / n, (W * h).sum() / n; r = (W * (p - mp_) * (h - mh)).sum() / max((W * (p - mp_) ** 2).sum(), 1e-6); e = mh - r * mp_
        lu, lv = R[1] - R[0], R[3] - R[2]; span = dict(gable=lv / 2, hip=lv / 2, gable2=lu / 2, hip2=lu / 2, shed0=lv, shed1=lv).get(f, lu); lo, hi = (0, 0) if f == "flat" else (.03 * span, .8 * span) if f[0] == "s" else (.12 * span, 1.35 * span)
        if not lo <= r <= hi: r = min(max(r, lo), hi); e = np.median(h - r * p)
        return (float(e), float(r)) if e > 1.3 else None

    def best(s, R, rest):
        out = None; lu, lv = R[1] - R[0], R[3] - R[2]
        if min(lu, lv) < 1.6: return None
        for f in FORMS:
            if f == "hip" and lu < lv or f == "hip2" and lu > lv: continue
            x = s.level(R, f, rest)
            if x is None: continue
            w = (R, f, *x); l = s.loss(np.maximum(rest, s.heights(w))) + dict(f=.2, s=1.5, h=.5).get(f[0], 0) * s.pen
            if out is None or l < out[0]: out = l, w
        return out

    def refine(s, steps=(.6, .3, .15)):
        """Moves every edge of every wing as long as that helps."""
        cur = s.loss(s.rest())
        for st in steps:
            for _ in range(6):
                moved = False
                for k in range(len(s.W)):
                    r = s.rest(k)
                    for side in range(4):
                        for sg in (-st, st):
                            while True:
                                Q = list(s.W[k][0]); Q[side] += sg; f = s.W[k][1]; lu, lv = Q[1] - Q[0], Q[3] - Q[2]
                                if min(lu, lv) < 1.8 or f == "hip" and lu < lv - .01 or f == "hip2" and lu > lv + .01: break
                                x = s.level(Q, f, r, s.W[k][2:])
                                if x is None: break
                                w = Q, f, *x; l = s.loss(np.maximum(r, s.heights(w)))
                                if l > cur - 1e-6: break
                                s.W[k] = w; cur = l; moved = True
                    b = s.best(s.W[k][0], r)
                    if b and b[1][1] != s.W[k][1] and b[0] < cur - .1 * s.pen: s.W[k] = b[1]; cur = s.loss(np.maximum(r, s.heights(b[1]))); moved = True
                if not moved: break
        return cur

    def run(s, cands):
        cur = s.first = s.loss(s.rest())
        for _ in range(s.most):
            r = s.rest(); left = ~s.g & (s.w > .5) & (np.abs(s.h - np.where(np.isfinite(r), r, -99)) > .5); ok = False
            for l, w in sorted((b for R in cands + clusters(s.u[left], s.v[left]) if (b := s.best(R, r))), key=lambda b: b[0])[:3]:
                keep = list(s.W); s.W.append(w); n = s.refine((.6, .3))
                if n < cur - s.pen: cur = n; ok = True; break
                s.W = keep
            if not ok: break
        cur = s.refine()
        for k in reversed(range(len(s.W))):                                  # a wing that no longer earns its keep
            if len(s.W) < 2: break
            keep = list(s.W); s.W.pop(k); n = s.refine((.3,))
            if n < cur + .8 * s.pen: cur = n
            else: s.W = keep
        for k in range(len(s.W)):                                            # a wing need not reach far under a higher one
            H, r = s.heights(s.W[k]), s.rest(k); top = (H > r) & ~s.g; R = s.W[k][0]
            if len(s.W) < 2 or top.sum() < 6: continue
            a, b = np.percentile(s.u[top], [1, 99]), np.percentile(s.v[top], [1, 99]); t = s.best([max(R[0], a[0] - 1), min(R[1], a[1] + 1), max(R[2], b[0] - 1), min(R[3], b[1] + 1)], r)
            if t and t[1][1][:4] != "shed":
                keep = list(s.W); s.W[k] = t[1]; n = s.refine((.3, .15))
                if n < cur + .3 * s.pen: cur = n
                else: s.W = keep
        for a, b in [(a, b) for a in range(len(s.W)) for b in range(a)]:     # two that one would do for, such as the halves of a gable
            if a >= len(s.W): continue
            p, q = s.W[a][0], s.W[b][0]; keep = list(s.W); s.W = [w for k, w in enumerate(s.W) if k not in (a, b)]; t = s.best([min(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), max(p[3], q[3])], s.rest())
            if t: s.W.append(t[1]); n = s.refine((.3, .15))
            if t and n < cur + .9 * s.pen: cur = n
            else: s.W = keep
        for ax in (0, 2):                                                    # edges that nearly line up are one wall
            g = []
            for e in sorted((w[0][ax + q], k, ax + q) for k, w in enumerate(s.W) for q in (0, 1)):
                if g and e[0] - g[-1][0][0] < .45: g[-1].append(e)
                else: g.append([e])
            for l in g:
                for _, k, q in l: R = list(s.W[k][0]); R[q] = sum(e[0] for e in l) / len(l); s.W[k] = (R, *s.W[k][1:])
        s.W = [(w[0], w[1], *(s.level(w[0], w[1], s.rest(k), w[2:]) or w[2:])) for k, w in enumerate(s.W)]; return s

    def wings(s):
        """[(ring, roof, eaves, rise)], corners so that the ridge runs along the first edge and a shed falls towards it."""
        out = []
        for (a, b, c, d), f, e, r in s.W:
            q = [[a, c], [b, c], [b, d], [a, d]]; q = q if f in ("gable", "hip", "flat", "shed0") else [[b, d], [a, d], [a, c], [b, c]] if f == "shed1" else [[a, d], [a, c], [b, c], [b, d]] if f == "shed2" else [[b, c], [b, d], [a, d], [a, c]]
            out.append((np.array(q) @ s.R + s.o, dict(g="gable", h="hip", f="flat", s="shed")[f[0]], e, r))
        return out


def clusters(u, v, s=.8):
    """Rectangles around groups of points."""
    if len(u) < 8: return []
    i, j = ((u - u.min()) / s).astype(int), ((v - v.min()) / s).astype(int); g = np.zeros((i.max() + 1, j.max() + 1), bool); g[i, j] = True; L, n = nd.label(g, np.ones((3, 3))); l = L[i, j]
    return [[*np.percentile(u[m], [4, 96]), *np.percentile(v[m], [4, 96])] for k in range(1, n + 1) if (m := l == k).sum() >= 8]


def direction(g):
    """Which way the walls run, modulo a quarter turn."""
    d = np.diff(np.asarray(g.exterior.coords), axis=0); return float(np.angle((np.hypot(*d.T) * np.exp(4j * np.arctan2(d[:, 1], d[:, 0]))).sum()) / 4)


def rectangles(g, f):
    """The largest rectangles inside a polygon whose sides lie on its corners, in the frame of a Fit."""
    q = (np.asarray(g.exterior.coords) - f.o) @ f.R.T; G = shapely.Polygon(q)
    def lines(a):
        r = []
        for x in np.sort(a):
            if not r or x - r[-1] > .5: r.append(x)
        return r
    U, V = lines(q[:, 0]), lines(q[:, 1]); b = G.bounds
    if len(U) > 12 or len(V) > 12: return [[b[0], b[2], b[1], b[3]]]
    R = [(a, b, c, d) for i, a in enumerate(U) for b in U[i + 1:] for j, c in enumerate(V) for d in V[j + 1:] if min(b - a, d - c) > 1.8]; n = np.array(R).reshape(-1, 4).T
    return [list(r) for r in sorted((r for r, k in zip(R, shapely.covers(G.buffer(.45), shapely.box(n[0], n[2], n[1], n[3]))) if k), key=lambda r: -(r[1] - r[0]) * (r[3] - r[2]))[:40]] or [[b[0], b[2], b[1], b[3]]]


def roof(g):
    """Wings of the building with outline g: (wings with absolute eaves, how well they fit) or (None, share of the outline with roof points)."""
    b = g.buffer(1.6); c, r = shapely.centroid(b), shapely.hausdorff_distance(b, shapely.centroid(b)) + .1; k = np.array(ROOF[0].query_ball_point([c.x, c.y], r + 3), int); near = p = ROOF[1][k]; p = p[shapely.contains_xy(b, p[:, 0], p[:, 1])].copy()
    y = float(SITE.floor(*np.asarray(g.exterior.coords).T).min()); p[:, 2] -= y; p = p[p[:, 2] < 25]
    if len(p) > 4000: p = p[np.random.default_rng(1).permutation(len(p))[:4000]]
    dens = len(p) / b.area; n = ((p[:, 4] == 0) & (p[:, 3] == 1) & shapely.contains_xy(g, p[:, 0], p[:, 1])).sum() / max(g.area * dens, 1)
    if n < .1: return None, n
    a = shapely.minimum_rotated_rectangle(g).buffer(2.5); q = np.mgrid[a.bounds[0]:a.bounds[2]:.7, a.bounds[1]:a.bounds[3]:.7].reshape(2, -1).T; q = q[shapely.contains_xy(a, q[:, 0], q[:, 1]) & ~shapely.contains_xy(g.buffer(1), q[:, 0], q[:, 1])]; near = near[(near[:, 3] == 1) & (near[:, 4] == 0) & (near[:, 2] > y + 2)]; q = q[cKDTree(near[:, :2]).query(q)[0] > 1] if len(near) else q; p = np.concatenate([p, np.column_stack([q, np.zeros(len(q)), np.full(len(q), .3 * dens), np.ones(len(q))])])        # no roof where neither the map nor the laser has one, or wings would grow beyond the walls for free
    f = Fit(p, direction(g), (2.5 if g.area < 400 else 8) * dens); f.run(rectangles(g, f))
    if not f.W: return None, n
    H = f.rest(); m = np.isfinite(H); t = ~f.g & (f.w > .5); e = np.abs(f.h - H)[m & t]
    return [(q, k, e + y, r) for q, k, e, r in f.wings()], dict(rms=float(np.sqrt((e[e < CAP] ** 2).mean())) if (e < CAP).any() else 9., off=float((e >= CAP).mean()), covered=float((m & t).sum() / max(t.sum(), 1)), cost=f.loss(H) / f.first, n=int(t.sum()))


def outlines(s):
    """[(OpenStreetMap id or 0, outline)]: mapped buildings, then groups of roof points nobody has mapped (sheds, garages)."""
    o = Osm(s.cfg["rect"]); B = [(i, shapely.Polygon(o.line(w))) for i, w in o.ways.items() if w["tags"].get("building", "no") != "no" and len(w["nodes"]) > 3]; B = [(i, g) for i, g in B if g.is_valid and g.area > 4]
    q = s.P[s.roofy]; q = q[q[:, 3] < 14]; m = np.zeros(s.shape, bool); m.ravel()[s.cell(q[:, 0], q[:, 1])] = True; known = shapely.union_all([g.buffer(1.5) for _, g in B]); shapely.prepare(known); L, n = nd.label(nd.binary_closing(np.pad(m, 2), np.ones((3, 3)))[2:-2, 2:-2]); at = L.ravel()[s.cell(q[:, 0], q[:, 1])]
    tree = cKDTree(s.P[:, :2]); size = np.bincount(at, minlength=n + 1); out = []
    for k in np.nonzero(size >= 14)[0]:
        if not k: continue
        p = q[at == k]; g = shapely.minimum_rotated_rectangle(shapely.MultiPoint(p[:, :2]))
        if g.geom_type != "Polygon" or not 5 < g.area < 900: continue
        w = min(shapely.length(shapely.linestrings(np.asarray(g.exterior.coords)[[0, 1]])), shapely.length(shapely.linestrings(np.asarray(g.exterior.coords)[[1, 2]]))); c = g.centroid; r = 1 + g.area ** .5
        if w < 1.7 or shapely.intersects_xy(known, c.x, c.y) or g.intersection(known).area > .3 * g.area: continue
        near = s.P[tree.query_ball_point([c.x, c.y], r)]; near = near[shapely.contains_xy(g, near[:, 0], near[:, 1])]; full = np.unique((p[:, :2] // 1), axis=0).shape[0] / g.area; veg = np.median(ndvi(s.photo(p[:, 0], p[:, 1], p[:, 3])))
        if len(p) > .75 * len(near) and full > .6 and veg < .12 and np.percentile(p[:, 3], 90) < 11: out.append((0, g))
    return B + out


def lean(s, R):
    """How far (metres per metre of height) things lean in the photo: k = a + b (x - middle). Found by laying all roof outlines over the brightness edges."""
    L = nd.gaussian_filter(s.pic[..., :3].mean(-1), 1.); gx = np.minimum(np.abs(nd.sobel(L, 1)), 100); ks = np.arange(-.9, .91, .05); T, X = [], []
    for g, W, _ in R:
        S = 0
        for ring, _, e, _ in W:
            e = e - s.floor(*ring.T).min()
            for a, b in zip(ring, np.roll(ring, -1, 0)):
                d = b - a; l = np.hypot(*d)
                if l < 3 or abs(d[1]) < .7 * l: continue
                p = a + (np.arange(.5, l - .5, .25) / l)[:, None] * d; S = S + nd.map_coordinates(gx, [np.repeat((p[:, 1:] - s.z0) / PX - .5, len(ks), 1), (p[:, :1] + ks * e - s.x0) / PX - .5], order=1).sum(0)
        if np.ndim(S): T.append((S - S.mean()) / S.std()); X.append(g.centroid.x - (s.x0 + s.x1) / 2)
    T, X = np.array(T), np.array(X); n = np.arange(len(T)); f = lambda a, b: nd.map_coordinates(T, [n, (a + b * X - ks[0]) / .05], order=1, mode="nearest").sum()
    return max(((f(a, b), a, b) for a in np.arange(-.7, .71, .02) for b in np.arange(-5e-4, 5.1e-4, 4e-5)), key=lambda q: q[0])[1:]


# ── trees ─────────────────────────────────────────────

def grid(s, step=GR):
    """Cell centres of the whole area."""
    return np.meshgrid(np.arange(s.x0, s.x1, step) + step / 2, np.arange(s.z0, s.z1, step) + step / 2)


def inside(s, g, step=GR):
    """Which cells of the grid lie in a shape. Drawn rather than tested, which is what makes millions of cells affordable."""
    from PIL import Image, ImageDraw
    im = Image.new("1", (int((s.x1 - s.x0) / step), int((s.z1 - s.z0) / step))); d = ImageDraw.Draw(im); at = lambda r: [tuple(q) for q in (np.asarray(r.coords) - (s.x0, s.z0)) / step - .5]
    for q in sorted((q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area), key=lambda q: -q.area):
        d.polygon(at(q.exterior), fill=1)
        for i in q.interiors: d.polygon(at(i), fill=0)
    return np.array(im)


def features(s):
    """What a cell of the photo looks like: colours, vegetation index, brightness and roughness around it."""
    p = s.pic.reshape(s.shape[0], 2, s.shape[1], 2, 4).mean((1, 3)); l = p[..., :3].mean(-1); q = p / 128 - 1; F = [q[..., k] for k in range(4)] + [ndvi(p) * 2]
    for g in (1.5, 4): m = nd.gaussian_filter(l, g); F += [m / 128 - 1, np.sqrt(np.maximum(nd.gaussian_filter(l * l, g) - m * m, 0)) / 20 - 1, nd.gaussian_filter(F[4], g)]
    return np.stack(F, -1).astype(np.float32)


def learn(F, yes, no, what, n=60000):
    """How much every cell looks like the cells in the mask `yes` rather than `no`, 0..1. Logistic regression on the features and their products by Newton steps;
    the ridge keeps it tame. The products of all cells at once would take gigabytes, hence the blocks."""
    more = lambda A: np.concatenate([A, *(A[:, k:k + 1] * A[:, k:] for k in range(A.shape[1])), np.ones((len(A), 1), A.dtype)], 1); A = F.reshape(-1, F.shape[-1])
    r = np.random.default_rng(2); i = np.concatenate([r.choice(np.nonzero(m.ravel())[0], n) for m in (yes, no)]); X, Y = more(A[i].astype(float)), np.r_[np.ones(n), np.zeros(n)]; w = np.zeros(X.shape[1])
    for _ in range(12): o = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); w -= np.linalg.solve((X * (o * (1 - o))[:, None]).T @ X + 5 * np.eye(len(w)), X.T @ (o - Y) + 5 * w)
    log(f"{what} in the photo: {np.mean((X @ w > 0) == (Y > 0)):.1%} of the cells it learnt from come out right"); w = w.astype(np.float32); out = np.concatenate([more(b) @ w for b in np.array_split(A, 40)]); return (1 / (1 + np.exp(-np.clip(out, -30, 30)))).reshape(F.shape[:-1])


def leaning(s, H):
    """Where tall things show in the photo, given their heights on the map."""
    x, z = grid(s); t = H > 3; m = np.zeros(s.shape, bool)
    for q in (1, .7, .4): m.ravel()[s.cell(np.clip(x[t] + (s.lean[0] + s.lean[1] * (x[t] - (s.x0 + s.x1) / 2)) * H[t] * q, s.x0, s.x1 - .01), z[t])] = True
    return nd.binary_closing(m, np.ones((3, 3)))


def crowns(s, H, V, wires, clear):
    """n x 6: x, z, height, radius, kind, tint. H = heights of the vegetation, V = where the photo shows crowns; learnt from H, so V also tells what was cut or grew between the
    two surveys. `clear` = roofs and masts, where nothing may stand."""
    H = np.where(inside(s, wires) & (H > 9), 0, H); T = nd.maximum_filter(H, 3); S = np.where(T > 11, nd.gaussian_filter(T, 2.2), nd.gaussian_filter(T, 1.1)); peak = np.zeros(s.shape, bool)
    for lo, hi, r in ((1.6, 5, 3), (5, 9, 4), (9, 14, 5), (14, 20, 6), (20, 99, 8)):                                # a tall tree has a wide crown: smaller bumps on it are branches
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; peak |= (S >= lo) & (S < hi) & (S == nd.maximum_filter(S, footprint=xx ** 2 + yy ** 2 <= r * r))
    M, n = nd.label(peak); L = nd.watershed_ift((65535 - np.clip(S, 0, 60) * 1000).astype(np.uint16), M.astype(np.int32)); k = np.arange(1, n + 1); top = nd.maximum(S, M, k); L = np.where(S > np.maximum(1.2, .4 * np.r_[0, top][L]), L, 0)
    x, z = grid(s); area = nd.sum(L > 0, L, k) * GR * GR; cx, cz = ((nd.mean(q, L, k) + nd.mean(q, M, k)) / 2 for q in (x, z)); t = np.column_stack([cx, cz, nd.maximum(H, L, k), np.sqrt(area / np.pi)]); t = t[(area > 1.2) & np.isfinite(t).all(1)]
    t = t[~shapely.contains_xy(clear, t[:, 0], t[:, 1])]; P = cKDTree(s.P[s.P[:, 4] == 1][:, :2]); G = cKDTree(s.G[:, :2]); r = np.maximum(t[:, 3] * .8, 1.); g, p = (q.query_ball_point(t[:, :2], r, return_length=True) for q in (G, P)); t = np.column_stack([t, g / np.maximum(g + p, 1)])
    # what the photo, taken years later, says: gone, or wider than it was
    lean = s.lean[0] + s.lean[1] * (t[:, 0] - (s.x0 + s.x1) / 2); a = np.linspace(0, 2 * np.pi, 12, endpoint=False); at = lambda r, h: nd.map_coordinates(V, [(t[:, 1:2] + r[:, None] * np.sin(a) - s.z0) / GR - .5, ((t[:, 0] + lean * h)[:, None] + r[:, None] * np.cos(a) - s.x0) / GR - .5], order=1).mean(1)
    best = np.max([(at(t[:, 3] * .3, t[:, 2] * q) + at(t[:, 3] * .7, t[:, 2] * q)) / 2 for q in (.6, .85)], 0); sun = s.cfg["sun"]; l = nd.gaussian_filter(s.pic[..., :3].mean(-1), 2)[..., None]
    shade = np.min([s.photo(t[:, 0] + sun[0] * t[:, 2] * q, t[:, 1] + sun[1] * t[:, 2] * q, pic=l)[:, 0] for q in (.4, .55, .7)], 0) / np.median([s.photo(t[:, 0] + 14 * np.cos(q), t[:, 1] + 14 * np.sin(q), pic=l)[:, 0] for q in a], 0)
    keep = (best > np.where(t[:, 2] > 12, .12, .3)) | (t[:, 2] < 2.5) | (shade < .66); log(f"trees: {len(t)} in the LiDAR, {np.sum(~keep)} of them gone in the photo"); grown = t[:, 3].copy(); on = np.ones(len(t), bool)
    for f in np.arange(1.15, 2.3, .15): on &= at(t[:, 3] * f, t[:, 2] * .75) > .55; grown[on] = t[on, 3] * f
    keep &= (t[:, 3] < 3.5) | (t[:, 2] > 3.5) & (t[:, 3] < 1.2 * t[:, 2])         # a field of corn is not a tree
    d = cKDTree(t[:, :2]).query(t[:, :2], k=2)[0][:, 1]; near = np.maximum(t[:, 3], .8 * d); f = np.clip(np.minimum(grown, near) / t[:, 3], 1, 2.2); t[:, 3] = np.minimum(t[:, 3] * f, 12); t[:, 2] = np.minimum(t[:, 2] * np.where(t[:, 2] < 14, 1 + .45 * (f - 1), 1), 36)
    C = np.array([s.photo(t[:, 0] + t[:, 3] * r * np.cos(b), t[:, 1] + t[:, 3] * r * np.sin(b), t[:, 2] * q) for q in (.6, .75, .9) for r in (0, .35, .7) for b in a[::2]]); l = C[..., :3].mean(-1); w = (l >= np.percentile(l, 60, axis=0))[..., None]; c = (C * w).sum(0) / w.sum(0)
    keep &= (t[:, 2] > 3.2) | (ndvi(c) > .12)                                # parked cars and fences are not shrubs
    # leafless broadleaf trees let far more of the laser light reach the ground than conifers do, and those are bluer
    blue = c[:, 2] / c[:, 1]; con = (t[:, 4] < .13) & (blue > .74) | (t[:, 4] < .3) & (blue > .86); con &= t[:, 2] > 2.2; kind = np.where(con, 1, np.where(t[:, 2] < 3.2, 2, 0)); y = (c[:, 1] - c[:, 2]) + .4 * c[:, :3].mean(1); red = (c[:, 0] > .96 * c[:, 1]) & (ndvi(c) > .33) & (kind != 1) & (t[:, 2] < 16)
    o = np.zeros(len(t)); o[np.argsort(y)] = np.linspace(0, 1, len(t)); tint = np.where(red, 250 + 5 * o, np.round(249 * o ** 1.3)); wood = nd.map_coordinates(nd.gaussian_filter((V > .5).astype(np.float32), 20), [(t[:, 1] - s.z0) / GR - .5, (t[:, 0] - s.x0) / GR - .5], order=1); t[:, 3] *= 1 + .22 * np.clip((wood - .6) / .25, 0, 1) * (t[:, 2] > 5); t[:, 3] = np.where((kind == 0) & (t[:, 2] > 8), np.maximum(t[:, 3], .17 * t[:, 2]), t[:, 3]); return np.column_stack([t[:, :4], kind, tint])[keep]


# ── ground ────────────────────────────────────────────

REAL = dict(motorway=11.5, motorway_link=6, primary=14, secondary=17, tertiary=8, residential=8.6, unclassified=9)       # about how wide the pavement is, kerb to kerb (m); kerbs() measures it


def polygons(M, step, x0, z0, smooth=.3, least=4., hole=6.):
    """Outlines of the true cells of a mask."""
    d = np.diff(np.pad(M, ((0, 0), (1, 1))).astype(np.int8), axis=1); r, a = np.nonzero(d == 1); b = np.nonzero(d == -1)[1]
    g = shapely.union_all(shapely.box(x0 + a * step, z0 + r * step, x0 + b * step, z0 + (r + 1) * step)); out = []
    for p in shapely.get_parts(g):
        if p.area < least: continue
        p = shapely.simplify(shapely.Polygon(p.exterior, [i for i in p.interiors if shapely.Polygon(i).area > hole]).buffer(1.2 * step).buffer(-2.4 * step).buffer(1.2 * step), smooth)
        out += [q for q in shapely.get_parts(shapely.make_valid(p)) if q.geom_type == "Polygon" and q.area > least]
    return out


def kerbs(s, V, hide, line, w):
    """The street as wide as the photo shows it, `w` = about how wide it is. Driveways and trees at the kerb are outvoted by what is around them."""
    n = max(int(line.length / 3), 2); at = np.linspace(0, line.length, n); p, q = (shapely.get_coordinates(shapely.line_interpolate_point(line, a)) for a in (np.maximum(at - 1, 0), np.minimum(at + 1, line.length))); c, d = (p + q) / 2, q - p; d /= np.hypot(*d.T)[:, None] + 1e-9; right = np.column_stack([-d[:, 1], d[:, 0]]); o = np.arange(2.5, 8.6, .25); sides = []
    for sg in (-1, 1):
        P = c[:, None] + sg * right[:, None] * o[:, None]; cell = [(P[..., 1] - s.z0) / GR - .5, (P[..., 0] - s.x0) / GR - .5]; off = nd.map_coordinates(V, cell, order=1) < .5; hidden = nd.map_coordinates(hide.astype(np.float32), cell, order=1) > .3; k = np.where(off.any(1), off.argmax(1), len(o) - 1); r = np.where(hidden[np.arange(n), k], np.nan, o[k])
        r = [np.nanmedian(v) if np.sum(~np.isnan(v := r[max(i - 12, 0):i + 13])) > 5 else w / 2 for i in range(n)]; sides.append(c + sg * right * np.clip(r, w / 2 - .5, w / 2 + 2)[:, None])
    a, b = sides; return shapely.union_all([*shapely.make_valid(shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1))), line.buffer(w / 2 - .6)])


def pavement(s, F, H, osm, built, seen):
    """What is paved apart from the roads. `built` = roofs on the map, `seen` = roofs where the photo shows them. Returns {layer: polygon}, and the mask of everything paved."""
    hw = lambda w: w["tags"].get("highway"); lines = lambda f: [shapely.LineString(osm.line(w)) for w in osm.ways.values() if f(w["tags"])]; on = lambda g: inside(s, g)
    known = shapely.union_all([l.buffer(3 if t in REAL else 1.2) for w in osm.ways.values() if (t := hw(w)) in REAL or t == "service" for l in [shapely.LineString(osm.line(w))]]); far = shapely.buffer(known, 9); hide = leaning(s, H); wide = nd.binary_dilation(hide, np.ones((3, 3)))
    A = learn(F, on(known) & ~wide & ~on(seen), ~on(far) & (H < .5) & (F[..., 4] > .24) & ~on(seen) | hide, "pavement"); B, S = on(built), on(seen) & ~on(built); V = np.where(S, np.nan, np.where(B, 0, A)); V[S] = filled(V)[S]        # beside a leaning roof: what lies next to it
    P = V > .5; P |= nd.binary_closing(np.pad(P, 8), disc(5))[8:-8, 8:-8] & hide & ~B                                       # under crowns: carry on what comes out on both sides
    drives = shapely.union_all([g.buffer(1.6) for g in lines(lambda t: t.get("service") == "driveway")]); P |= on(drives) & hide & ~B
    for poly, yes in s.cfg.get("paint", ()): P[on(shapely.Polygon(poly))] = yes
    streets = [(w["tags"], shapely.LineString(osm.line(w))) for w in osm.ways.values() if hw(w) in REAL]; ends = [shapely.Point(osm.xy[i]) for i, n in osm.nodes.items() if n["tags"].get("highway") == "turning_circle"]; clip = shapely.box(*s.cfg["rect"])
    road = shapely.union_all([kerbs(s, V, hide, g, REAL[t["highway"]]) for t, g in streets] + [g.buffer(12) for g in ends]).buffer(.6); wider = shapely.union_all([g.buffer(way_attrs(t, 1.5)["width"] / 2 + .1) for t, g in streets]); hand = shapely.union_all([shapely.Polygon(p) for _, p in s.cfg["zones"]])
    walk = shapely.union_all([shapely.LineString(osm.line(w)).buffer(1.25 if "bicycle" in w["tags"] else .8) for w in osm.ways.values() if w["tags"].get("footway") == "sidewalk"] + [shapely.LineString(l).buffer(1.1) for l in s.cfg.get("walks", ())]).difference(hand); walk = walk.difference(road); beside = walk.intersection(wider).buffer(-.3).buffer(5).intersection(wider.buffer(1.9).difference(wider)).difference(shapely.union(walk, built).buffer(.3)); walk = shapely.union_all([walk.difference(wider), *(g for g in shapely.get_parts(beside) if g.area > 20)])        # where the game's road covers a walk, it runs beside the road
    trail = shapely.union_all([g.buffer(.8) for g in lines(lambda t: t.get("highway") == "path")]).difference(hand); P &= ~on(road)
    q = nd.gaussian_filter(s.pic, (1, 1, 0)); w = nd.binary_opening((q[..., 2] - q[..., 0] > .46 * (q[..., 2] + q[..., 0])) & (q[..., 2] > 100) & (q[..., 1] > 1.6 * q[..., 0]), disc(3)); w &= ~inside(s, shapely.union_all([built, seen]), PX)
    pools = [shapely.simplify(g.buffer(.5), .12) for g in polygons(nd.binary_closing(w, disc(3)), PX, s.x0, s.z0, .15, 9, 99) if g.area < 130 and g.area > .55 * shapely.minimum_rotated_rectangle(g).area] + [shapely.Point(x, z).buffer(r, 6) for x, z, r in s.cfg.get("pools", ())]; P[on(shapely.union_all(pools))] = False
    P = nd.binary_opening(P, disc(1)); out = dict(pool=pools, sand=[]); L = nd.gaussian_filter(s.pic, (4, 4, 0))[1::2, 1::2]; paved = P | on(road) | on(walk) | on(trail)
    for layer, poly in s.cfg["zones"]:
        m = on(shapely.Polygon(poly)); out.setdefault(layer, []).extend(polygons(P & m, GR, s.x0, s.z0, .35)); P &= ~m
    lots = shapely.union_all([shapely.Polygon(osm.line(w)).buffer(2) for w in osm.ways.values() if w["tags"].get("amenity") == "parking" and len(w["nodes"]) > 3] + [shapely.LineString(osm.line(w)).buffer(4) for w in osm.ways.values() if hw(w) == "service" and w["tags"].get("service") != "driveway" and w["tags"].get("surface") != "dirt"])
    C, n = nd.label(nd.binary_opening(P & ~on(shapely.buffer(shapely.union_all([walk, trail]), .7)), disc(1))); d, (j, i) = nd.distance_transform_edt(C == 0, return_indices=True); grown = np.where(P & (d < 4), C[j, i], 0); k = np.arange(1, n + 1); sun = L[..., 0] > 92; share = lambda m: nd.mean(m, C, k); size = np.bincount(C.ravel())[1:] * GR * GR
    lit = share(sun); r, b = (nd.sum(L[..., c] * sun, C, k) / np.maximum(nd.sum(sun, C, k), 1) for c in (0, 2)); lot = share(on(lots)) > .3; sandy = ~lot & (lit > .5) & (r - b > 27.5); dry = sandy & (r < 185) & (share(on(drives.buffer(2))) < .2); near = nd.sum(on(wider.buffer(4)), C, k) > 3; lot |= (lit > .5) & (r < 150) & (size > 30) & near & ~sandy
    touch = shapely.union_all([wider, built, walk]).buffer(2.5); keep = (nd.sum(on(touch), C, k) > 3) | (lit > .6) & (size > 9); keep &= (share(on(wider)) < .95) & ~dry; paved &= ~np.r_[False, dry][C]                     # dark blobs in the woods are shadows; what lies under the game's wider road does not show
    for layer, sel in (("parking", lot), ("sand", sandy), ("drive", ~lot & ~sandy)): out.setdefault(layer, []).extend(polygons(np.r_[False, sel & keep][grown], GR, s.x0, s.z0, .35, 6))
    out.setdefault("sidewalk", []).append(walk); out.setdefault("path", []).append(trail); out["sand"] += [shapely.Polygon(osm.line(w)) for w in osm.ways.values() if w["tags"].get("leisure") == "playground"]; done = built; res = {}
    for layer in ("pool", "sidewalk", "path", "drive", "parking", "sand"): g = shapely.make_valid(shapely.union_all(out.get(layer, []))).intersection(clip).difference(done); res[layer] = g; done = shapely.union_all([done, g])
    return res, paved | on(res["pool"].buffer(1.5))


def disc(r): y, x = np.mgrid[-r:r + 1, -r:r + 1]; return x * x + y * y <= r * r + .5


def rings(g):
    """[[ring, hole, ...], ...] as the file wants it."""
    f = lambda r: np.round(np.asarray(r.coords)[:-1], 2).tolist(); return [[f(p.exterior), *(f(i) for i in p.interiors)] for p in shapely.get_parts(shapely.set_precision(g, .01)) if p.geom_type == "Polygon" and p.area > 1]


def tint(s, H, built, paved):
    """Colour of the ground on the terrain vertices: the lawns of the photo without what stands or is paved on them, on the scale of the game's grass."""
    ax, az = (np.arange(math.ceil((a - w) / CELL), int((b - w) / CELL) + 1) * CELL + w for a, b, w in ((s.x0, s.x1, WX0), (s.z0, s.z1, WZ0))); L = nd.gaussian_filter(s.pic[..., :3], (1.5, 1.5, 0))[1::2, 1::2]; hide = leaning(s, H); l = L.mean(-1)
    ok = ~nd.binary_dilation(hide | paved | inside(s, built.buffer(1.5)), disc(3)); lawn = np.median(L[ok & (l > 85)], 0); ok &= l > .72 * lawn.mean(); at = [np.repeat((az - s.z0) / GR - .5, len(ax)), np.tile((ax - s.x0) / GR - .5, len(az))]; out = np.zeros((len(at[0]), 3)); sure = np.zeros(len(out))
    for g in (5, 14, 40, 120):
        w = nd.map_coordinates(nd.gaussian_filter(ok.astype(np.float32), g), at, order=1); v = np.stack([nd.map_coordinates(nd.gaussian_filter(L[..., c] * ok, g), at, order=1) for c in range(3)], -1) / np.maximum(w, 1e-6)[:, None]; take = (1 - sure) * np.clip(w / .15, 0, 1); out += take[:, None] * v; sure += take
    out = GRASS * np.clip(out / np.maximum(sure, 1e-6)[:, None] / lawn, .5, 2.2) ** .8; shade = np.clip(nd.map_coordinates(nd.gaussian_filter((H > 5).astype(np.float32), 12), at, order=1) * 1.6 - .5, 0, 1)[:, None]; out += (FLOOR - out) * shade * .8
    return dict(x0=int(ax[0]), z0=int(az[0]), nx=len(ax), nz=len(az), rgb=base64.b64encode(np.clip(np.round(out), 0, 255).astype(np.uint8).tobytes()).decode())


# ── colours of houses ─────────────────────────────────

GRASS, FLOOR = np.array([104, 128, 72.]), np.array([74, 96, 54.])                                     # what the build gives plain lawn and woods (build.py)
BLACK, WHITE = np.array([25, 33, 55.]), np.array([231, 234, 231.])                                    # haze and a white wall in the photo
SIDING = [0xe6e3da, 0xddd6c6, 0xd2cab8, 0xc4c8c8, 0xaab2b5, 0xcbbfa8, 0xebe9e3, 0xb9b3a4, 0x9d6b57, 0xa97d68, 0x97a08f, 0xd8d8d4]                     # where no wall shows: siding, a few of brick
SHINGLES = [0x77736d, 0x6b6a6a, 0x7d7468, 0x5f6063, 0x84796c]


def natural(p, f=.9):
    """Photo colour to the colour a thing has in the game's light: haze off, contrast back, not all of the colour."""
    c = np.clip((np.asarray(p, float)[..., :3] - BLACK) / (WHITE - BLACK), 0, 1) ** 1.25 * f * 255; l = c.mean(-1, keepdims=True); return l + .72 * (c - l)


def hexed(c): r, g, b = np.clip(np.round(np.asarray(c) / 4) * 4, 0, 255).astype(int); return int(r << 16 | g << 8 | b)


def pick(l, x, z, n): return l[zlib.crc32(f"{round(x / 2)},{round(z / 2)},{n}".encode()) % len(l)]


def painted(s, W):
    """(roof colours, one per wing; wall colour; was the wall seen?) of a building with wings W = (ring, roof, absolute eaves, rise)."""
    def cover(ring, form, e, r):
        d, w = ring[1] - ring[0], ring[2] - ring[1]; n, m = max(int(np.hypot(*d) / .5), 2), max(int(np.hypot(*w) / .5), 2); u, v = (q.ravel() for q in np.meshgrid((np.arange(n) + .5) / n, (np.arange(m) + .5) / m)); p = ring[0] + u[:, None] * d + v[:, None] * w
        c = s.photo(p[:, 0], p[:, 1], e - s.floor(p[:, 0], p[:, 1]) + r * (1 - np.abs(2 * v - 1)) * (form != "flat")); return c[(ndvi(c) < .1) & (c[:, :3].mean(1) > 55)]
    def middle(c): l = c[:, :3].mean(1); m = natural(np.median(c[(l >= np.percentile(l, 45)) & (l <= np.percentile(l, 92))], 0)); return m + max(54 - m.mean(), 0)     # darker is shade, not shingles
    C = [cover(*w) for w in W]; A = np.concatenate(C); c0 = W[0][0].mean(0); whole = middle(A) if len(A) > 25 else None; roofs = []
    for c in C: m = middle(c) if len(c) > 60 else whole; roofs.append(hexed(m if whole is not None and np.abs(m - whole).max() > 26 else whole) if whole is not None else pick(SHINGLES, *c0, 1))
    walls = []
    for ring, _, e, _ in W:                                                      # the photo sees walls that face the flight line, and the morning sun lights the same side
        for a, b in zip(ring, np.roll(ring, -1, 0)):
            d = b - a; l = np.hypot(*d); n = np.array([-d[1], d[0]]) / l; n = n if (n @ (a - ring.mean(0))) > 0 else -n
            if n[0] < .5 or l < 3: continue
            p = a + (np.arange(.6, l - .5, .3) / l)[:, None] * d + n * .1; out = ~np.any([shapely.contains_xy(shapely.Polygon(q).buffer(.3), p[:, 0] + .6, p[:, 1]) for q, *_ in W], 0); h = e - s.floor(p[:, 0], p[:, 1])
            for q in (.45, .65): c = s.photo(p[:, 0], p[:, 1], h * q)[out]; walls.append(c[(ndvi(c) < .04) & (c[:, :3].mean(1) > 105)])
    walls = np.concatenate(walls) if walls else np.zeros((0, 4)); seen = len(walls) > 14
    return roofs, hexed(natural(np.percentile(walls, 65, axis=0), .97)) if seen else pick(SIDING, *c0, 2), seen


def guess(s, g):
    """Wings for a building the LiDAR does not know: its largest rectangles under gables."""
    c = np.asarray(g.exterior.coords)[:-1]; f = Fit(np.column_stack([c, np.zeros((len(c), 3))]), direction(g), 1); y = float(s.floor(*c.T).min()); R = sorted(rectangles(g, f), key=lambda r: -(r[1] - r[0]) * (r[3] - r[2])); left = shapely.Polygon((c - f.o) @ f.R.T)
    for a, b, p, q in R[:12]:
        box = shapely.box(a, p, b, q)
        if left.intersection(box).area < max(.12 * g.area, 6): continue
        left = left.difference(box); f.W.append(([a, b, p, q], "gable" if b - a >= q - p else "gable2", (5.2 if g.area > 90 and not len(f.W) else 2.8) + y, .28 * min(b - a, q - p)))
    return f.wings()


# ── things ────────────────────────────────────────────

class Things:
    """Simple bodies; heights count from the ground."""
    def __init__(s, site): s.site, s.rows, s.walls = site, [], []
    def y(s, x, z): return float(s.site.floor_game([x], [z])[0])
    def put(s, shape, x, dy, z, yaw, sx, sy, sz, c): s.rows.append([shape, *(round(float(v), 2) for v in (x, dy, z, yaw, sx, sy, sz)), c])
    def beam(s, a, b, thick, c): s.rows.append([3, *(round(float(v), 2) for v in (*a, thick, *b)), c])
    def fence(s, l, h, c, solid=True, step=2.4):
        """Along a line: boards, or posts with two rails."""
        for a, b in zip(np.array(l, float), np.array(l, float)[1:]):
            d = b - a; L = np.hypot(*d); n = max(round(L / step / (2 if solid else 1)), 1); yaw = -math.atan2(d[1], d[0])
            for k in range(n):
                p, q = a + d * k / n, a + d * (k + 1) / n; m = (p + q) / 2
                if solid: s.put(0, m[0], -.1, m[1], yaw, L / n, h + .1, .08, c)
                else: s.put(0, *(p[0], -.1, p[1]), yaw, .1, h + .1, .1, c); s.beam((p[0], h - .1, p[1]), (q[0], h - .1, q[1]), .08, c); s.beam((p[0], h * .5, p[1]), (q[0], h * .5, q[1]), .08, c)
    def wire(s, a, b, sag, c=0x3a3d40, n=8):
        """a, b = x, absolute height, z."""
        a, b = np.array(a, float), np.array(b, float); t = np.linspace(0, 1, n + 1); p = a + t[:, None] * (b - a); p[:, 1] -= 4 * sag * t * (1 - t); p[:, 1] -= s.site.floor_game(p[:, 0], p[:, 2])
        for u, v in zip(p, p[1:]): s.beam(u, v, .06, c)
    def line(s, poles, arms, thick, c, sag):
        """Poles (x, z, height) in a row; arms = (metres below the top, metres to the side, width of the arm). Wires hang from the arms and the top."""
        P = np.array(poles, float); hang = []
        for k, (x, z, h) in enumerate(P):
            d = P[min(k + 1, len(P) - 1), :2] - P[max(k - 1, 0), :2]; d /= np.hypot(*d); n = np.array([-d[1], d[0]]); s.put(1, x, -.3, z, 0, thick, h + .3, thick, c); y = s.y(x, z); hang.append([])
            for down, side, up in arms:
                q = np.array([x, z]) + n * side; hang[-1].append((q[0], y + h - down, q[1]))
                if side: s.beam((x, h - down + up, z), (q[0], h - down + up, q[1]), thick * .35, c)
        for a, b in zip(hang, hang[1:]):
            for u, v in zip(a, b): s.wire(u, v, sag * (math.dist(u, v) / 100) ** 2)
    def car(s, x, z, yaw, L, W, c):
        s.put(0, x, .25, z, yaw, L, .62, W, c); s.put(0, x - .15 * math.cos(yaw), .87, z + .15 * math.sin(yaw), yaw, L * .55, .55, W * .86, 0x2b3036); s.put(0, x - .15 * math.cos(yaw), 1.4, z + .15 * math.sin(yaw), yaw, L * .48, .07, W * .82, c)
        for u in (-.31, .31):
            for v in (-.42, .42): s.put(2, x + math.cos(yaw) * u * L + math.sin(yaw) * v * W, 0, z - math.sin(yaw) * u * L + math.cos(yaw) * v * W, yaw, .66, .66, .3, 0x1d1f22)
    def stop(s, l, h):
        for a, b in zip(l, l[1:]): s.walls.append([round(float(v), 2) for v in (*a, *b, h)])


def shaded(s, H, houses):
    """Where the ground lies in the shadow of trees and houses."""
    T = H.copy(); x, z = grid(s)
    for *_, W, _, _ in houses:
        for r, _, e, h in W: a, b = ((r.min(0) - (s.x0, s.z0)) / GR).astype(int), ((r.max(0) - (s.x0, s.z0)) / GR).astype(int) + 1; q = np.s_[max(a[1], 0):b[1], max(a[0], 0):b[0]]; m = shapely.contains_xy(shapely.Polygon(r), x[q], z[q]); T[q][m] = np.maximum(T[q][m], e + .7 * h - s.floor(*r.T).min())
    out = np.zeros(s.shape, bool); dx, dz = np.array(s.cfg["sun"]) / GR
    for t in np.arange(.4, 26, .35):
        i, j = round(dx * t), round(dz * t); a, b = np.s_[max(-j, 0):s.shape[0] - max(j, 0), max(-i, 0):s.shape[1] - max(i, 0)], np.s_[max(j, 0):s.shape[0] + min(j, 0), max(i, 0):s.shape[1] + min(i, 0)]; out[b] |= T[a] > t
    return nd.binary_dilation(out, disc(1))


def cars(s, lots, dark_ground):
    """Parked cars in the photo: spots of the size of a car on `lots`, unlike the pavement around and not in the shade. (x, z, yaw, length, width, colour)"""
    L = nd.gaussian_filter(s.pic[..., :3], (.8, .8, 0)); big = lambda m: np.kron(m, np.ones((2, 2), bool)); base = np.stack([nd.zoom(nd.median_filter(L[::4, ::4, c], 13), 4, order=1)[:L.shape[0], :L.shape[1]] for c in range(3)], -1); D = L - base; l = D.mean(-1); sat = np.ptp(D, axis=-1); ok = big(nd.binary_erosion(nd.binary_closing(inside(s, lots), disc(2)) & ~dark_ground, disc(1)))
    light, dark = (l > 24) & (D[..., 0] - D[..., 2] < 12) | (sat > 26) & (l > -45), l < -38; out = []
    for m, isdark in ((light, False), (dark, True)):
        C, n = nd.label(nd.binary_opening(m & ok, disc(2)))
        for k, (a, b) in enumerate(nd.find_objects(C), 1):
            j, i = np.nonzero(C[a, b] == k)
            if not 55 <= len(j) <= 1400: continue
            r = shapely.minimum_rotated_rectangle(shapely.MultiPoint(np.column_stack([s.x0 + (i + b.start + .5) * PX, s.z0 + (j + a.start + .5) * PX])))
            if r.geom_type != "Polygon": continue
            q = np.asarray(r.exterior.coords); e = q[1] - q[0], q[2] - q[1]; e = sorted(e, key=lambda v: np.hypot(*v)); W, l1 = np.hypot(*e[0]) + .2, np.hypot(*e[1]) + .2; row = 1
            if W > 3.6 and W < 6.6 and l1 < 30: e = e[::-1]; W, l1 = l1, W; row = max(round(W / 2.75), 1); W /= row               # cars side by side
            if not (3.4 < l1 < 6.8 and 1.4 < W < 3.6 and (l1 > 1.35 * W or row > 1) and len(j) * PX * PX > .6 * r.area): continue
            shift = .5 if isdark and abs(e[1][1]) > abs(e[1][0]) else 0.; way = e[1] / np.hypot(*e[1]); side = e[0] / np.hypot(*e[0]); m_ = C[a, b] == k; xy = np.column_stack([s.x0 + (i + b.start + .5) * PX, s.z0 + (j + a.start + .5) * PX]); pix = s.pic[a, b][m_][:, :3]; c0 = np.array([r.centroid.x, r.centroid.y])
            for u in (np.arange(row) - (row - 1) / 2) * W:
                own = np.abs((xy - c0) @ side - u) < W / 2 + .1
                if own.sum() < 20: continue
                rgb = np.percentile(pix[own], 55, axis=0)
                if np.ptp(rgb) < 45 and rgb[0] - rgb[2] > 9 and rgb.mean() > 110: continue                              # concrete
                c = c0 + side * u; out.append((c[0] + shift, c[1], -math.atan2(way[1], way[0]), min(l1, 4.9), min(W, 1.9), hexed(natural(rgb, 1.))))
    kept = []
    for c in sorted(out, key=lambda c: -c[3] * c[4]):
        if all(math.hypot(c[0] - d[0], c[1] - d[1]) > 2.3 for d in kept): kept.append(c)
    return kept


def mailboxes(osm, drives):
    """One where each driveway meets a residential street, just outside the game's wider road. The spot beside the driveway is a guess."""
    out = []
    for w in osm.ways.values():
        if w["tags"].get("highway") != "residential": continue
        l = shapely.LineString(osm.line(w)); edge = way_attrs(w["tags"], 1.5)["width"] / 2 + .8
        for side in (-1, 1):
            o = shapely.offset_curve(l, side * edge)
            for p in shapely.get_parts(o.intersection(drives)):
                if p.geom_type != "LineString" or not 2 < p.length < 11: continue
                q = shapely.line_interpolate_point(o, max(shapely.line_locate_point(o, shapely.Point(p.coords[0])), shapely.line_locate_point(o, shapely.Point(p.coords[-1]))) + 1.3); n = shapely.line_interpolate_point(l, shapely.line_locate_point(l, q)); out.append((q.x, q.y, math.atan2(-(n.y - q.y), n.x - q.x)))
    kept = []
    for c in out:
        if all(math.hypot(c[0] - d[0], c[1] - d[1]) > 6 for d in kept) and drives.distance(shapely.Point(c[:2])) > .4: kept.append(c)
    return kept


# ── areas ─────────────────────────────────────────────

STEEL, WOOD, LINK, WHITE_, BROWN = 0xb4b8ba, 0x6f5f4e, 0x8d9396, 0xe9e8e2, 0x8a7158


def alpine_estates(t):
    """What no rule finds, measured by hand in the points and the photo."""
    arms = ((4.8, 2.5, 1.9), (6.7, -2, 1.9), (8.4, 2.5, 1.9), (0, 0, 0)); cross = ((1, 1.5, 0), (1, -1.5, 0), (0, 0, 0)); mast = [(-2788.6, -4843.2, 24.6), (-2792.1, -4997.8, 21.4), (-2795.7, -5146.1, 21.6), (-2798.5, -5297.9, 23.2), (-2802.7, -5464.7, 27.6), (-2813, -5581.3, 24), (-2817.4, -5696, 23), (-2821.1, -5811.4, 24.4), (-2817.4, -5956.3, 23)]
    t.line(mast, arms, .8, STEEL, 1.8)
    for x, z, _ in mast: t.stop([(x - .5, z - .5), (x + .5, z - .5), (x + .5, z + .5), (x - .5, z + .5), (x - .5, z - .5)], 4)
    t.line([(-2806, -4776, 17), (-2808, -4868, 17), (-2810, -4968, 17), (-2811.5, -5069.6, 17), (-2813.4, -5171, 17), (-2815.5, -5271.7, 17), (-2819, -5371, 17), (-2820, -5473.4, 17), (-2830, -5580, 14), (-2835, -5696, 17), (-2841, -5811, 17), (-2838, -5911, 17), (-2836, -5990, 17)], cross, .36, WOOD, 1.2)
    t.line([(-2828, -5474, 17), (-2838, -5580, 14), (-2842, -5657, 15), (-2846, -5734, 15), (-2850, -5811, 15), (-2847, -5910, 15), (-2846, -5989, 15)], cross, .36, WOOD, 1.2)
    t.line([(-3603, -5451, 14), (-3550, -5483, 16.5), (-3489, -5484, 16.5), (-3405, -5483, 16.5), (-3331, -5484, 16.5), (-3244, -5484, 16.5), (-3164, -5485, 16.5), (-3075, -5485, 16.5), (-3007, -5482, 16.5), (-2951, -5479, 14), (-2890, -5477, 14), (-2828, -5474, 17)], ((1, 1.2, 0), (1, -1.2, 0), (7, 0, 0)), .34, WOOD, 1.2)
    t.line([(-2946, -5015.8, 9), (-2886, -5028.8, 9), (-2824, -5030, 10)], ((.3, 0, 0), (2, 0, 0)), .28, WOOD, 1.5); t.put(1, -2902, -.3, -5751, 0, 1.1, 40, 1.1, STEEL)                                        # small poles on Bryanwood Drive; mobile phone mast
    for h in (34, 37): t.put(1, -2902, h, -5751, 0, 3.2, 1.8, 3.2, 0xd8dadb)
    # Alpine Estates Park: basketball court, ball field, shelter, playground, car park
    for z, d in ((-5305, 1), (-5282, -1)):
        x = -2539.5; t.put(1, x, -.2, z - .9 * d, 0, .16, 3.1, .16, 0x4c5054); t.beam((x, 2.8, z - .9 * d), (x, 3.1, z), .12, 0x4c5054); t.put(0, x, 2.75, z, 0, 1.8, 1.1, .06, 0xf2f2ee); t.put(1, x, 3.02, z + .3 * d, 0, .46, .05, .46, 0xe4572e)
    fence = [(-2431.4, -5243), (-2431.4, -5232), (-2431.8, -5228), (-2433.6, -5225), (-2437.5, -5223.2), (-2446, -5223)]; t.stop(fence, 5)
    for (a, b), (c, d) in zip(fence, fence[1:]):
        for h in (.1, 1.2, 2.4, 3.6, 4.9): t.beam((a, h, b), (c, h, d), .06, LINK)
        n = max(round(math.hypot(c - a, d - b) / 1.2), 1)
        for k in range(n + 1): t.beam((a + (c - a) * k / n, -.2, b + (d - b) * k / n), (a + (c - a) * k / n, 4.9, b + (d - b) * k / n), .1 if k % 2 == 0 else .05, LINK)
    t.put(0, -2429.3, .35, -5248, 0, .35, .1, 5, STEEL); t.put(0, -2449.5, .35, -5220.6, 0, 5, .1, .35, STEEL)
    for x, z, w, l in ((-2428, -5234.5, 1.3, 4), (-2444.3, -5218.8, 4, 1.3)):                                        # blue stands
        for k in range(3): o = .45 * k - .45; t.put(0, x + o * (w < l), 0, z + o * (w > l), 0, w / 3 if w < l else w, .35 + .3 * k, l / 3 if l < w else l, 0x3f6f9e)
    x, z = -2594.5, -5269.5; roof = 0x8f989d
    for a in np.arange(6) * np.pi / 3: t.put(1, x + 3.7 * math.cos(a), -.2, z + 3.7 * math.sin(a), 0, .2, 2.9, .2, 0x7a5f48)
    for k in range(6): t.put(1, x, 2.6 + .28 * k, z, 0, 9.4 - 1.5 * k, .3, 9.4 - 1.5 * k, roof)
    for a, b in ((-1.3, -1), (1.3, 1)): t.put(0, x + a, .7, z + b, 0, 1.8, .08, .8, BROWN); t.put(0, x + a, 0, z + b, 0, .5, .7, .5, 0x55585b); [t.put(0, x + a, .4, z + b + q, 0, 1.8, .06, .3, BROWN) for q in (-.7, .7)]
    green, tan = 0x2f7d57, 0xc9a56b
    for x, z, h in ((-2510, -5201, 2.9), (-2510, -5196, 3.6), (-2510, -5191, 2.9), (-2501.5, -5191, 1.8)):
        for a in (-1, 1): [t.put(1, x + a, -.2, z + b, 0, .13, h + .2, .13, tan) for b in (-1, 1)]
        t.put(0, x, 1.3, z, 0, 2.1, .12, 2.1, green)
        if h > 2.5: t.put(0, x, h, z, 0, 2.5, .15, 2.5, 0xc7402f)
    for z in (-5198.5, -5193.5): t.beam((-2510, 1.4, z - 1.5), (-2510, 1.4, z + 1.5), .5, tan)
    for x, z, d in ((-2512.8, -5196, -1), (-2507.2, -5191, 1)): t.beam((x - 1.7 * d, 1.45, z), (x + 1.1 * d, .25, z), .5, 0xe0b52f)
    for u in (-3, 0, 3): [t.beam((-2495 + u, -.1, -5197 + b), (-2495 + u, 2.5, -5197), .1, 0x3b6ea5) for b in (-1.1, 1.1)]
    t.beam((-2498, 2.5, -5197), (-2492, 2.5, -5197), .12, 0x3b6ea5)
    for u in (-2.2, -.9, .9, 2.2): t.beam((-2495 + u, .5, -5197), (-2495 + u, 2.5, -5197), .03, 0x33363a); t.put(0, -2495 + u, .45, -5197, 0, .45, .06, .25, 0x24272a)
    for z in (-5314.3, -5311.3, -5308.3, -5305.3, -5302.2): t.put(0, -2600, .005, z, 0, 5, .02, .12, WHITE_)
    for z in (-5311.9, -5308.9, -5306, -5303.2): t.put(0, -2574, .005, z, 0, 5, .02, .12, WHITE_); t.put(0, -2562.8, .005, z, 0, 5, .02, .12, WHITE_)
    for a in np.radians(np.arange(25, 156, 11)): t.put(0, -2581.5 + 17.5 * math.cos(a), .005, -5302 + 14 * math.sin(a), -a, 4.6, .02, .12, WHITE_)
    for x, z in ((-2579.8, -5337.6), (-2573, -5336.6), (-2567.4, -5337), (-2566.8, -5334.2), (-2577.3, -5333.6)): t.put(1, x, 0, z, 0, 1.7, 1.2, 1.7, 0xe8662a)
    # signs, fences
    t.put(0, -2746.8, 0, -5508, 0, .9, 1, 5.4, 0xa07a68); t.put(0, -2746.8, 1, -5508, 0, .5, 2.4, 5, 0x5c7488); t.put(0, -2746.8, 1.3, -5508, 0, .56, 1.7, 4.4, 0xe6e8e8)
    t.fence([(-3000.9, -5319), (-3000.9, -5302.3), (-2966.5, -5302.3), (-2966.5, -5313)], 1.7, WHITE_); t.fence([(-2914.3, -5078), (-2914.3, -5057.5)], 1.7, WHITE_); t.fence([(-2905.6, -5398), (-2905.6, -5383)], 1.7, 0xa9a59b)
    t.fence([(-2780, -5152.2), (-2811.4, -5152.2), (-2811.4, -5125.6), (-2786, -5125.6)], 1.3, BROWN, False); t.fence([(-2780, -5209), (-2808.4, -5209), (-2808.4, -5181)], 1.2, BROWN, False)


# dome = the octagon of the church; heights of `built` are above sea level
DOME = [(-2742.8 + 16.2 * math.cos(a), -5574.5 - 16.2 * math.sin(a)) for a in np.radians(np.arange(8) * 45 + 22.5)]
AREAS = dict(alpine_estates=dict(rect=(-3650, -6050, -2200, -4750), things=alpine_estates,
    shift=(.3, -1.25),                 # LiDAR (NAD83) to the photo and OpenStreetMap (WGS84), found by laying the intensity of the ground returns over the photo
    sun=(-1.4, -.3),                   # where the shadow of a point one metre up falls
    drop=[(-2594.5, -5269.5)],         # mapped as buildings but not: the open picnic shelter
    built=[                            # the church by hand: outline, roof, eaves, rise, walls, roof colour. It takes the place of what is mapped there
        ([(-2776.5, -5606.5), (-2744.5, -5570), (-2693.5, -5614), (-2725.5, -5650.5)], "flat", 247.5, 0, 0xe2e0d8, 0x41454c),
        ([(-2768.7, -5589), (-2768.9, -5577.3), (-2778.6, -5577.5), (-2778.8, -5568.3), (-2765, -5567.8), (-2752, -5550), (-2736.5, -5550), (-2724, -5565), (-2708.6, -5564.6), (-2708.2, -5573.8), (-2716.8, -5574.3), (-2717.3, -5588), (-2720, -5591.5), (-2729, -5600), (-2756, -5600)], "flat", 248.6, 0, 0xe2e0d8, 0xc9cbc6),
        ([(-2769, -5622), (-2763, -5616), (-2756.5, -5622.5), (-2762, -5629)], "flat", 244.3, 0, 0xe2e0d8, 0x5b8aa0),
        (DOME, "cone", 252., 8., 0xdfe3e0, 0x4fa7b2),
        # 2nd house on the south side of Bryanwood Drive, whose five parts the fit does not find
        ([(-2953.3, -5327.0), (-2944.2, -5327.5), (-2943.6, -5317.6), (-2952.8, -5317.1)], "gable", 237.4, 2.2, 0xd5d8d5, 0x5c6166), ([(-2959.2, -5325.1), (-2952.7, -5325.4), (-2952.3, -5318.3), (-2958.9, -5317.9)], "gable", 234.5, 1.6, 0xd5d8d5, 0x5c6166), ([(-2948.8, -5320.5), (-2949.4, -5331.6), (-2941.9, -5332.0), (-2941.3, -5320.9)], "gable", 234.8, 2.2, 0xd5d8d5, 0x5c6166), ([(-2956.9, -5329.2), (-2948.9, -5329.6), (-2948.7, -5327.0), (-2956.7, -5326.6)], "shed", 234.5, 1.0, 0xd5d8d5, 0x5c6166), ([(-2952.7, -5317.2), (-2947.2, -5317.5), (-2947.1, -5314.5), (-2952.6, -5314.2)], "flat", 232.2, 0, 0xd5d8d5, 0x5c6166),
        # the school, too large for the wing fit; read off the LiDAR, colours from the photo
        ([(-3615, -5650), (-3615, -5594), (-3592.5, -5594), (-3592.5, -5650)], "gable", 229.1, 3.4, None, None), ([(-3585.5, -5659), (-3585.5, -5594), (-3559.7, -5594), (-3559.7, -5659)], "gable", 229.0, 3.5, None, None),
        ([(-3604, -5680.5), (-3571.5, -5680.5), (-3571.5, -5657.5), (-3604, -5657.5)], "gable", 233.0, 3.3, None, None), ([(-3572, -5681), (-3499, -5681), (-3499, -5658.7), (-3572, -5658.7)], "gable", 229.0, 3.1, None, None),
        ([(-3593, -5622.5), (-3585, -5622.5), (-3585, -5611), (-3593, -5611)], "flat", 230.0, 0, None, None), ([(-3560, -5622.5), (-3552, -5622.5), (-3552, -5607.5), (-3560, -5607.5)], "gable", 228.8, 1.6, None, None)],
    kinds=[((-2949, -5322), "house"), ((-3571, -5643), "commercial"), ((-3595, -5375), "industrial")],
    paint=[(p, True) for p in (        # driveways on Bryanwood Drive that run under trees, seen in part, and the south edge of the ball field
        [(-2780, -5231.3), (-2762, -5231.5), (-2762, -5226), (-2780, -5226)], [(-2779, -5204.5), (-2762, -5204.5), (-2762, -5200), (-2779, -5200)], [(-2752, -5181.5), (-2737, -5183), (-2737, -5178.5), (-2752, -5177.5)],
        [(-2778.5, -5149), (-2760, -5149), (-2760, -5144), (-2778.5, -5144)], [(-2912, -5050), (-2907.6, -5050), (-2907.6, -5026), (-2912, -5026)], [(-2526, -5225.6), (-2456, -5225.6), (-2456, -5222.3), (-2526, -5222.3)], [(-2970.2, -5016.5), (-2961.7, -5016.5), (-2961.7, -5001), (-2970.2, -5001)])]
        + [(p, False) for p in (       # planted islands in the park's car park
        [(-2586, -5316), (-2578.5, -5316), (-2578.5, -5301.5), (-2573, -5301.5), (-2574.5, -5296.5), (-2578, -5294.8), (-2586, -5294.8), (-2590.5, -5301), (-2586, -5301.5)], [(-2590, -5315.5), (-2587, -5320), (-2575, -5320), (-2572.5, -5315)], [(-2604, -5298), (-2597, -5298), (-2600, -5293.5), (-2604, -5293.5)])],
    walks=[[(-3640, -5486), (-3450, -5486.2), (-3270, -5487), (-3210, -5486.2), (-3090, -5482.8), (-3032, -5483.5)], [(-3004, -5483.5), (-2950, -5480.8), (-2850, -5478.2), (-2750, -5474.5), (-2700, -5471.7), (-2550, -5463.5), (-2450, -5458.2)]],        # the walk south of 3 Mile Road is not in OpenStreetMap
    pools=[(-2916, -5315.4, 2.4)],     # half hidden by a tree
    brush=[[(-2833, -5288), (-2810, -5288), (-2811, -5180), (-2812.5, -5030), (-2834, -5030)]],                                                            # below the power lines
    zones=[                            # paved ground inside these outlines belongs to that layer
        ("drive", [(-2970.2, -5017), (-2961.7, -5017), (-2961.7, -5001), (-2970.2, -5001)]),                                                              # a driveway beside dry lawn of nearly its colour
        ("drive", [(-2549, -5307.8), (-2530.6, -5307.8), (-2530.6, -5279.4), (-2549, -5279.4)]),                                                          # basketball court
        ("parking", [(-2602.6, -5318.5), (-2560.7, -5318.5), (-2560.7, -5296), (-2567, -5288), (-2575, -5284.7), (-2588, -5284.7), (-2596, -5290), (-2602.6, -5299)]),      # the park's car park
        ("sand", [(-2472, -5263), (-2429.6, -5263), (-2429.6, -5222.2), (-2460, -5222.2), (-2466, -5226), (-2472, -5226)]),                               # infield
        ("sand", [(-2531, -5222.2), (-2531, -5245), (-2524, -5272), (-2508, -5296), (-2484, -5312.5), (-2455, -5319.6), (-2432, -5320), (-2430.4, -5262), (-2472, -5262), (-2472, -5222.2)]),   # warning track
        ("drive", [(-2460, -5222.2), (-2429, -5222.2), (-2424, -5216), (-2460, -5213)]),                                                                  # behind the backstop
        ("path", [(-2560.7, -5317.6), (-2556, -5317.6), (-2555.6, -5300), (-2553.8, -5280), (-2531, -5226), (-2531, -5222), (-2537, -5222), (-2561.5, -5280), (-2560.7, -5296)]),
        ("sand", [(-2733, -5683), (-2685, -5683), (-2685, -5650), (-2733, -5650)])]))
SITE = ROOF = None


# ── putting it together ───────────────────────────────

CODE = dict(auto=0, flat=1, gable=2, hip=3, shed=4, cone=5); KIND = dict(house=0, commercial=1, industrial=2, tower=3, landmark=4)


def boot(s):
    """Shares the points with the workers. A point is worth less for a roof if its surroundings are not flat, or if the light went on below it."""
    global SITE, ROOF
    SITE = s; P = s.P[s.P[:, 3] > 1.2]; w = np.where(s.roofy, 1, np.where(s.P[:, 5] == 1, .4, .1))[s.P[:, 3] > 1.2]; g = np.concatenate([np.column_stack([P[:, :3], w, 0 * w]), np.column_stack([s.G, np.ones((len(s.G), 2))])]); ROOF = cKDTree(g[:, :2]), g


def measure(s):
    """[(OpenStreetMap id, outline, wings, how well they fit)]"""
    boot(s); B = sorted(outlines(s), key=lambda b: -b[1].area)
    with mp.get_context("fork").Pool(4) as p: R = [(*b, *r) for b, r in zip(B, p.map(roof, [g for _, g in B], chunksize=1))]
    log(f"roofs of {len(R)} buildings"); return R


def crossing(rect, B, inset=12):
    """The area: the rectangle without the buildings its edge would cut."""
    a = shapely.box(rect[0] + inset, rect[1] + inset, rect[2] - inset, rect[3] - inset); a = a.difference(shapely.union_all([shapely.box(*g.bounds).buffer(2, join_style="mitre") for _, g, *_ in B if g.intersects(a.exterior)])); return shapely.simplify(max(shapely.get_parts(a), key=lambda p: p.area), .1)


def compose(s, R):
    """The content of the file."""
    osm = Osm(s.cfg["rect"]); made = [(shapely.Polygon(r), [(np.array(r, float), f, e, h)], c, w) for r, f, e, h, w, c in s.cfg.get("built", ())]; own = shapely.union_all([g for g, *_ in made]); pts = shapely.points(s.cfg.get("drop", [(0, 0)]))
    R = [r for r in R if not shapely.contains(r[1], pts).any() and r[1].intersection(own).area < .4 * r[1].area]; s.lean = lean(s, [r[1:] for r in R if r[2] and r[3]["cost"] < .4]); log("the photo leans %.2f %+.5f x" % s.lean); area = crossing(s.cfg["rect"], R)
    houses = []; seen = guessed = 0
    for i, g, W, q in R:
        if not area.contains(g.centroid): continue
        if not W: W = guess(s, g); guessed += 1
        C, w, ok = painted(s, W); seen += ok; houses.append((i, g, W, C, w))
    houses += [(-1, g, W, *((([c], w) if c is not None else painted(s, W)[:2]))) for g, W, c, w in made]; out = []; shapes = [shapely.Polygon(w[0]) for h in houses for w in h[2]]; built = shapely.union_all(shapes)
    for i, g, W, C, w in houses:
        t = osm.ways[i]["tags"] if i > 0 else {}; big = sum(shapely.Polygon(q[0]).area for q in W); kind = next((k for p, k in s.cfg.get("kinds", ()) if g.distance(shapely.Point(p)) < 25), "landmark" if i < 0 else "commercial" if t.get("building") == "office" or t.get("amenity") or big > 700 else "house")
        for (r, f, e, h), c in zip(W, C):
            if (d := np.diff(np.vstack([r, r[:1]]), axis=0))[:, 0] @ (r[:, 1] + d[:, 1] / 2) < 0: r = r[[1, 0, *range(len(r) - 1, 1, -1)]]                                       # counter-clockwise from above, first edge kept
            out.append(dict(ring=r.round(2).tolist(), eave=round(max(float(e - s.floor_game(*r.T).min()), 1.3), 2), rise=round(float(h), 2), roof=CODE[f], kind=KIND[kind], wall=w, cover=c))
    log(f"{len(houses)} buildings with {len(out)} wings, {guessed} without LiDAR; walls of {seen} seen in the photo")
    # trees
    wires = shapely.union_all([shapely.LineString(osm.line(w)) for w in osm.ways.values() if w["tags"].get("power") == "line"]).buffer(8); near = built.buffer(.7); [shapely.prepare(g) for g in (wires, near)]; q = s.P[s.P[:, 4] == 1]; q = q[~shapely.contains_xy(near, q[:, 0], q[:, 1])]; H = np.zeros(s.shape); np.maximum.at(H.reshape(-1), s.cell(q[:, 0], q[:, 1]), q[:, 3])
    F = features(s); m = leaning(s, H); V = nd.gaussian_filter(learn(F, nd.binary_erosion(m, np.ones((3, 3))), ~nd.binary_dilation(m, np.ones((5, 5))), "tree crowns"), 1.); clear = shapely.union_all([built.buffer(.2)] + [shapely.Point(osm.xy[i]).buffer(3) for i, n in osm.nodes.items() if n["tags"].get("power")]); shapely.prepare(clear); T = crowns(s, H, V, wires, clear)
    bend = lambda x: s.lean[0] + s.lean[1] * (x - (s.x0 + s.x1) / 2); show = shapely.union_all([shapely.MultiPoint(np.vstack([r, r + [bend(r[:, 0].mean()) * (e - s.floor(*r.T).min() + 1), 0]])).convex_hull for h in houses for r, _, e, _ in h[2]])
    surf, paved = pavement(s, F, H, osm, built, show); del F; log("pavement: " + ", ".join(f"{k} {g.area:.0f} m2" for k, g in surf.items())); T = brush(s, np.concatenate([T, later(s, V, T, built, show, paved), under(s, T, near)]), V, paved); T = settle(s, T, paved, built, surf["pool"]); T = T[shapely.contains_xy(area, T[:, 0], T[:, 1])]
    # bodies
    t = Things(s); s.cfg["things"](t); C = [c for c in cars(s, shapely.union_all([surf["parking"], surf["drive"]]).difference(shapely.union_all([shapely.Polygon(p) for l, p in s.cfg["zones"] if l == "drive"])), leaning(s, H) | shaded(s, H, houses)) if area.contains(shapely.Point(c[:2]))]; [t.car(*c) for c in C]; M = [m for m in mailboxes(osm, shapely.union_all([surf["drive"], surf["parking"]])) if area.contains(shapely.Point(m[:2]))]
    for x, z, a in M: t.put(0, x, -.1, z, a, .1, 1.1, .1, 0xd9d6cd); t.put(0, x, 1., z, a, .5, .24, .2, pick([0x2b2d30, 0xe6e4de, 0x4a4d50, 0x5f4636], x, z, 3))
    above = [g for g in shapely.get_parts(surf["pool"]) if g.area < 45 and 4 * math.pi * g.area / g.length ** 2 > .88]
    for g in above: c, d = g.centroid, 2 * math.sqrt(g.area / math.pi); t.put(1, c.x, -.2, c.y, 0, d + .3, 1.4, d + .3, 0xdfe3e4); t.put(1, c.x, 1.2, c.y, 0, d, .04, d, 0x35a3cf)
    log(f"{len(T)} trees {np.bincount(T[:, 4].astype(int)).tolist()} (broadleaf, conifer, shrub), {len(C)} parked cars, {len(M)} mailboxes, {len(shapely.get_parts(surf['pool']))} pools, {len(t.rows)} solids")
    return dict(name=s.name, area=rings(area)[0][0], buildings=out, trees=[[round(float(a), 1), round(float(b), 1), round(float(h), 1), round(float(r), 1), int(k), int(c)] for a, b, h, r, k, c in T], surfaces={k: rings(g.intersection(area)) for k, g in surf.items()}, solids=t.rows, walls=t.walls, tint=tint(s, H, built, paved))


def later(s, V, T, built, show, paved):
    """Crowns the photo shows where the older LiDAR has none."""
    x, z = grid(s); m = V > .75; near = cKDTree(T[:, :2]); q = np.column_stack([x[m], z[m]]); d, k = near.query(q, k=9); u = T[k]; bend = (s.lean[0] + s.lean[1] * (u[..., 0] - (s.x0 + s.x1) / 2)) * u[..., 2] * .75; m[m] = (np.hypot(u[..., 0] + bend - q[:, None, 0], u[..., 1] - q[:, None, 1]) > u[..., 3] + 1.5).all(1)
    m &= ~paved & ~inside(s, shapely.union(built, show).buffer(1)); m = nd.binary_opening(m, disc(2)); D = nd.distance_transform_edt(m) * GR; peak = (D == nd.maximum_filter(D, 7)) & (D > 1.1); C, n = nd.label(peak); r = np.minimum(nd.maximum(D, C, np.arange(1, n + 1)) * 1.15, 3.5); c = np.array(nd.center_of_mass(peak, C, np.arange(1, n + 1))).reshape(-1, 2); c = (c + .5) * GR
    p = s.photo(c[:, 1] + s.x0, c[:, 0] + s.z0); keep = ndvi(p) > .15; log(f"{keep.sum()} young trees and shrubs only in the photo"); return np.column_stack([c[:, 1] + s.x0, c[:, 0] + s.z0, np.where(r < 1.4, 1 + r, 1.8 * r + 1), r, np.where(r < 1.4, 2, 0), np.full(len(r), 125.)])[keep]


def brush(s, T, V, paved):
    """Where the photo shows low scrub that the older LiDAR knew as trees (under power lines), bushes take their place."""
    r = np.random.default_rng(4)
    for p in s.cfg.get("brush", ()):
        g = shapely.Polygon(p); x0, z0, x1, z1 = g.bounds; T = T[~shapely.contains_xy(g, T[:, 0], T[:, 1])]; x, z = (q.ravel() for q in np.meshgrid(np.arange(x0, x1, 2.7), np.arange(z0, z1, 2.7))); x, z = x + r.uniform(-1.2, 1.2, len(x)), z + r.uniform(-1.2, 1.2, len(x)); k = s.cell(x, z); m = shapely.contains_xy(g, x, z) & (V.ravel()[k] > .35) & ~paved.ravel()[k]; c = s.photo(x, z); m &= ndvi(c) > .2; n = m.sum(); u = r.random((n, 3)); T = np.concatenate([T, np.column_stack([x[m], z[m], 1.3 + 2.2 * u[:, 0] ** 2, 1.1 + .9 * u[:, 1], np.full(n, 2), 90 + 140 * u[:, 2]])])
    return T


def under(s, T, near, step=6.):
    """Undergrowth: where the laser met much between knee and head height below tall crowns, one shrub per cell."""
    P = s.P[(s.P[:, 3] > .6) & (s.P[:, 3] < 4)]; P = P[~shapely.contains_xy(near, P[:, 0], P[:, 1])]; i, j = ((P[:, 0] - s.x0) / step).astype(int), ((P[:, 1] - s.z0) / step).astype(int); w = int((s.x1 - s.x0) / step) + 1; k = j * w + i; n = np.bincount(k); c = np.nonzero(n > 14)[0]; a, b, h = ((np.bincount(k, P[:, q]) / np.maximum(n, 1))[c] for q in (0, 1, 3))
    d, _ = cKDTree(T[:, :2]).query(np.column_stack([a, b]), k=3); high = T[cKDTree(T[:, :2]).query(np.column_stack([a, b]))[1], 2] > 8; m = high & (d[:, 0] > 1.4) & (d[:, 2] < 12); r = np.random.default_rng(3).random(len(a)); return np.column_stack([a, b, 1.1 + h, 1.2 + .9 * r, np.full(len(a), 2), 60 + 90 * r])[m]


def settle(s, T, paved, built, pool):
    """No trunk on pavement: street trees move to the nearest ground beside it, bushes go."""
    x, z = grid(s); bad = paved | inside(s, shapely.union(built.buffer(.6), pool.buffer(.5))); d, (j, i) = nd.distance_transform_edt(bad, return_indices=True); k = s.cell(T[:, 0], T[:, 1]); d = d.ravel()[k] * GR; keep = (d == 0) | (T[:, 2] > 5) & (d < 3.2); move = (d > 0) & keep
    T = T.copy(); T[move, 0], T[move, 1] = x[0][i.ravel()[k[move]]], z[:, 0][j.ravel()[k[move]]]; log(f"{move.sum()} trees moved off the pavement, {np.sum(~keep)} dropped"); return T[keep]


def tidy(d):
    """Last corrections to the trees. Small ones in a playground or a sand pit are swings and slides seen by the laser. A conifer is no wider than a third of its height; what is far wider is a broadleaf tree."""
    pits = [g for g in (shapely.make_valid(shapely.Polygon(p[0], p[1:])) for p in d["surfaces"].get("sand", [])) if g.area < 1500]; T = np.array(d["trees"], float); low = np.nonzero(T[:, 2] < 6)[0]
    gone = low[shapely.contains_xy(shapely.union_all(pits), T[low, 0], T[low, 1])]; con = T[:, 4] == 1; wide = T[:, 3] / T[:, 2]; out = []
    for k, t in enumerate(d["trees"]):
        if con[k]: t = [*t[:3], t[3], 0, t[5]] if wide[k] > .42 else [*t[:3], round(min(t[3], .3 * t[2]), 1), 1, t[5]]
        out.append(t)
    d["trees"] = [t for k, t in enumerate(out) if k not in set(gone.tolist())]; log(f"{len(gone)} plants in sand dropped, {(con & (wide > .42)).sum()} wide conifers made broadleaf, {(con & (wide > .3) & (wide <= .42)).sum()} made slimmer")


def report(s, d, R):
    """How well the result covers what the laser saw."""
    a = shapely.Polygon(d["area"]); w = shapely.union_all([shapely.Polygon(b["ring"]) for b in d["buildings"]]); P = s.P[s.roofy & (s.P[:, 3] > 2) & (s.P[:, 5] == 1)]; P = P[shapely.contains_xy(a, P[:, 0], P[:, 1])]; m = shapely.union_all([g for i, g, *_ in R]); on = shapely.contains_xy(m.buffer(1), P[:, 0], P[:, 1]); hit = shapely.contains_xy(w.buffer(.3), P[:, 0], P[:, 1])
    ok = [r for r in R if r[2] and a.contains(r[1].centroid)]; mapped = [r for r in ok if r[0]]; iou = [(u := shapely.union_all([shapely.Polygon(q[0]) for q in r[2]])).intersection(r[1]).area / u.union(r[1]).area for r in mapped]; rms = [r[3]["rms"] for r in ok]
    log(f"roof points inside the outlines {hit[on].mean():.1%}; {len(mapped)} mapped and {len(ok) - len(mapped)} unmapped buildings measured, overlap with the map {np.median(iou):.0%} (median), {np.mean(np.array(iou) > .7):.0%} of them above 70%; height error {np.median(rms):.2f} m rms (median), {np.percentile(rms, 90):.2f} (90%)")


def main(name):
    s = Site(name); log(f"{len(s.P) + len(s.G)} points"); R = measure(s); d = compose(s, R); tidy(d); report(s, d, R); f = HERE / "detail" / f"{name}.json.gz"; f.parent.mkdir(exist_ok=True)
    f.write_bytes(gzip.compress(json.dumps(d, separators=(",", ":")).encode(), 9, mtime=0)); log(f"{f.name}: {f.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["alpine_estates"]))
