"""Terrain grid that conforms to the at-grade roads and stays clear of the decks."""
import numpy as np, shapely
from scipy.ndimage import binary_dilation, gaussian_filter, minimum_filter
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from common import *
from decks import Blend, SEAT

NX, NZ = WNX * TILE // CELL + 1, WNZ * TILE // CELL + 1        # terrain vertices of the whole county
FAR, STEP_NEAR, STEP_FAR = 20.0, .01, .04                      # beyond FAR metres from roads and buildings heights are stored in coarser steps, which pack much better


class Store:
    """The finished ground of the whole county in one file, so that all blocks see the same heights: once before and once after the decks pushed it down
    (deck ends are fitted to the first, everything else stands on the second)."""
    def __init__(s, path, mode="r+"):
        path.parent.mkdir(parents=True, exist_ok=True)
        if mode == "w+": np.lib.format.open_memmap(path, "w+", np.float32, (2, NZ, NX)).flush(); mode = "r+"
        s.a = np.load(path, mmap_mode=mode)
    @staticmethod
    def _at(): return (FR.x0 - WX0) // CELL, (FR.z0 - WZ0) // CELL
    def read(s):
        """Both states on the grid of FR; outside the county the rim is repeated."""
        a, b = s._at(); c, d = max(a, 0), max(b, 0); part = np.asarray(s.a[:, d:b + FR.nz, c:a + FR.nx], float)
        return np.pad(part, ((0, 0), (d - b, FR.nz - (d - b) - part.shape[1]), (c - a, FR.nx - (c - a) - part.shape[2])), mode="edge")
    def write(s, T, i, j):
        """The vertices that tile (i,j) owns: its north and west side, and the far sides at the end of the county."""
        k = TILE // CELL; a, b = s._at(); x, z = i * k, j * k; w, h = k + (i == WNX - 1), k + (j == WNZ - 1); s.a[:, z:z + h, x:x + w] = T[:, z - b:z - b + h, x - a:x - a + w]


def grid():
    gx, gz = np.meshgrid(FR.x0 + np.arange(FR.nx) * CELL, FR.z0 + np.arange(FR.nz) * CELL); return gx, gz


def tri_weights(x, z):
    """Vertex indices and barycentric weights of the terrain triangle under each point (diagonal (i,j)-(i+1,j+1))."""
    fx, fz = (np.asarray(x) - FR.x0) / CELL, (np.asarray(z) - FR.z0) / CELL
    i = np.clip(np.floor(fx).astype(int), 0, FR.nx - 2); j = np.clip(np.floor(fz).astype(int), 0, FR.nz - 2); u, v = fx - i, fz - j
    b = j * FR.nx + i; up = u >= v                               # upper-right triangle (i,j),(i+1,j+1),(i+1,j)
    idx = np.stack([b, b + FR.nx + 1, np.where(up, b + 1, b + FR.nx)], 1)
    w = np.where(up[:, None], np.stack([1 - u, v, u - v], 1), np.stack([1 - v, u, v - u], 1))
    return idx, w


def sample(T, x, z):
    i, w = tri_weights(x, z); return (T.ravel()[i] * w).sum(1)


def raster(shapes, cell=CELL, at=0.0, box=None):
    """Which points of a grid lie inside any of the polygons: every `cell` metres from the corner of FR (or of box = (x0, z0, columns, rows)), `at` cells into it."""
    x0, z0, w, h = box or (FR.x0, FR.z0, (FR.x1 - FR.x0) // cell + (at == 0), (FR.z1 - FR.z0) // cell + (at == 0)); g = np.asarray(shapes, object).ravel(); n = np.zeros((h, w + 1), np.int32)
    g = shapely.get_parts(g[~shapely.is_empty(g)]) if len(g) else g; g = shapely.get_parts(g) if len(g) else g; g = g[shapely.get_type_id(g) == 3] if len(g) else g
    if not len(g): return np.zeros((h, w), bool)
    r = shapely.get_rings(shapely.orient_polygons(g)); c, own = shapely.get_coordinates(r, return_index=True); k = own[1:] == own[:-1]; a, b = (c[:-1][k] - [x0, z0]) / cell - at, (c[1:][k] - [x0, z0]) / cell - at
    up = b[:, 1] > a[:, 1]; lo, hi = np.where(up[:, None], a, b), np.where(up[:, None], b, a); r0, r1 = np.clip(np.ceil(lo[:, 1]), 0, h).astype(int), np.clip(np.ceil(hi[:, 1]), 0, h).astype(int); m = np.maximum(r1 - r0, 0)
    e = np.repeat(np.arange(len(m)), m); row = r0[e] + np.arange(len(e)) - np.repeat(np.cumsum(m) - m, m); x = lo[e, 0] + (hi[e, 0] - lo[e, 0]) * (row - lo[e, 1]) / (hi[e, 1] - lo[e, 1])
    np.add.at(n, (row, np.clip(np.ceil(x), 0, w).astype(int)), np.where(up[e], 1, -1)); return np.cumsum(n, 1)[:, :-1] != 0


# ── water ─────────────────────────────────────────────

def is_water(t): return t.get("natural") == "water" and t.get("water") != "wastewater" or t.get("waterway") == "riverbank" or t.get("golf") in ("water_hazard", "lateral_water_hazard") or t.get("landuse") == "reservoir"


def water_level(bodies, dem):
    """Height of the water surface at grid vertices in or next to open water (nan elsewhere), and which vertices are in it.
    bodies [(tags, polygon)], whole outlines. A lake or pond has one level, found from all of it, so it is the same for every block that sees a part. A river falls
    along its course: there the lowest ground within 18 m counts, because the elevation model only knows the banks roughly and can still climb the river wall
    inside the outline, which water must not."""
    river = np.array([t.get("water") in ("river", "stream", "canal", "fish_pass") or t.get("waterway") == "riverbank" or "water" not in t and t.get("name", "").endswith("River") for t, _ in bodies], bool); G = np.array([g for _, g in bodies], object); m = raster(G[river] if len(G) else G); L = np.full((FR.nz, FR.nx), np.nan)
    if m.any():
        gx, gz = grid(); D = dem.blurred(4.5)(gx.ravel(), gz.ravel()).reshape(FR.nz, FR.nx); q = minimum_filter(np.where(m, D, 1e6), 7); ok = q < 1e5; f = lambda a: gaussian_filter(a, 1.5)
        L = np.where(ok, f(np.where(ok, q, 0)) / np.maximum(f(ok.astype(float)), 1e-6), np.nan)
    for g in G[~river] if len(G) else []:
        x0, z0, x1, z1 = g.bounds; a, b, c, d = int((x0 - FR.x0) // CELL) - 1, int((z0 - FR.z0) // CELL) - 1, int((x1 - FR.x0) // CELL) + 3, int((z1 - FR.z0) // CELL) + 3
        if c <= 0 or d <= 0 or a >= FR.nx or b >= FR.nz: continue
        A, B, C, D_ = max(a, 0), max(b, 0), min(c, FR.nx), min(d, FR.nz); inn = raster([g], box=(box := (FR.x0 + A * CELL, FR.z0 + B * CELL, C - A, D_ - B)))
        near = binary_dilation(inn, iterations=2) | raster([g.buffer(1.5 * CELL, 2)], box=box) if inn.any() else np.ones_like(inn)      # all corners of every cell the outline touches, or shore() leaves that cell out
        w = L[B:D_, A:C]; w[near & (inn | np.isnan(w))] = _still(g); m[B:D_, A:C] |= inn
    return L, m


def _still(g):
    """Level of a lake: a low percentile of the ground inside its outline."""
    x0, z0, x1, z1 = g.bounds; s = max(3.0, ((x1 - x0) * (z1 - z0) / 20000) ** .5); x, z = np.meshgrid(np.arange(x0 + s / 2, x1, s), np.arange(z0 + s / 2, z1, s)); k = shapely.contains_xy(g, x.ravel(), z.ravel()); x, z = x.ravel()[k], z.ravel()[k]
    if not len(x): p = g.representative_point(); x, z = np.array([p.x]), np.array([p.y])
    return round(float(np.percentile(Dem((x0, z0, x1, z1), 30)(x, z), 15)), 2)


def shore(T, level, water, depth=.3):
    """Pieces of the water outline where the finished ground stands above the water. `water` are its polygons. With both heights negated: where it falls below, so that no water hangs down a slope."""
    L = T - np.where(np.isnan(level), 1e6, level) - depth; q = np.stack([L[:-1, :-1], L[1:, :-1], L[1:, 1:], L[:-1, 1:]]); j, i = np.nonzero((q.max(0) > 0) & (q.min(0) > -1e5)); cut = []
    if not len(j) or not len(water): return cut
    x, z = FR.x0 + i * CELL, FR.z0 + j * CELL; hit = np.unique(shapely.STRtree(shapely.box(x, z, x + CELL, z + CELL)).query(np.asarray(water, object), predicate="intersects")[1])
    P = lambda j, i: np.array([FR.x0 + i * CELL, FR.z0 + j * CELL], float)
    for j, i in zip(j[hit].tolist(), i[hit].tolist()):
        for tri in (((j, i), (j + 1, i), (j + 1, i + 1)), ((j, i), (j + 1, i + 1), (j, i + 1))):
            h = [L[a] for a in tri]; p = [P(*a) for a in tri]; out = []
            for k in range(3):
                a, b = h[k], h[(k + 1) % 3]
                if a > 0: out.append(p[k])
                if (a > 0) != (b > 0): out.append(p[k] + (p[(k + 1) % 3] - p[k]) * a / (a - b))
            if len(out) > 2: cut.append(shapely.Polygon(out).buffer(.02))
    return cut


# ── ground ────────────────────────────────────────────

def _spread(bl, V, reach, beyond=1e9, part=60000):
    """A Blend in parts, to save memory."""
    r = [bl(V[a:a + part], reach, beyond) for a in range(0, len(V), part)]; return np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])


def _nearest(bl, V, reach, part=60000):
    """Height of the nearest roads, also beyond the end of one. A Blend forgets a dead end as soon as it is passed, so at the brink of a bluff it would answer with the
    street at the foot."""
    out = np.full(len(V), np.nan)
    for a in range(0, len(V), part):
        p = V[a:a + part]; pi, si = bl.tree.query(shapely.points(p), predicate="dwithin", distance=bl.wmax + reach); r = p[pi] - bl.a[si]; t = np.clip((r * bl.v[si]).sum(1) / bl.l2[si], 0, 1); g = np.hypot(*(r - bl.v[si] * t[:, None]).T) - bl.wa[si] * (1 - t) - bl.wb[si] * t
        w = (np.maximum(g, 0) + 1.0) ** -5; s = np.bincount(pi, w, len(p)); k = s > 0; out[a:a + part][k] = np.bincount(pi, w * (bl.ha[si] * (1 - t) + bl.hb[si] * t), len(p))[k] / s[k]
    return out


def build(net, h, deck, dend, sheet, dem, level):
    """-> ground height, and the distance of every vertex to the nearest road edge (inf beyond 45 m)."""
    gx, gz = grid(); V = np.stack([gx.ravel(), gz.ravel()], 1); L, wet = level
    D = np.where(wet.ravel(), L.ravel(), dem.blurred(4.5)(V[:, 0], V[:, 1])); ua, ub = net.u[net.sa], net.u[net.sb]
    seat = seated(net, deck, dend); ground = ~deck | seat; gs = np.nonzero(ground)[0]
    if not len(gs): return D.reshape(FR.nz, FR.nx), np.full((FR.nz, FR.nx), np.inf)
    bl = Blend(net, gs, h); H, G = _spread(bl, V, 45.0); c = np.clip((G - 20) / 25, 0, 1) * ~binary_dilation(wet, iterations=4).ravel(); D = D * (1 - c) + c * dem.blurred(9.0)(V[:, 0], V[:, 1]); near = np.isfinite(H); q = np.nonzero(near & (G > 1))[0]; k = np.clip((G[q] - 1) / 3, 0, 1); H[q] = H[q] * (1 - k) + _nearest(bl, V[q], 45.0) * k; H = np.where(near, H, D)
    # A bank beside a road is 1 : 2.2. Ahead of a deck end it is three times as steep, like the wall that carries a real one, or the banks from both sides would fill up the opening.
    # It starts 4 m further on: right behind the seat it would tilt the corner of the road.
    B, i = G.copy(), np.zeros(net.nu + 1, bool); q = deck & ~seat; i[ua[q]] = i[ub[q]] = True; ahead = np.stack([i[ua[gs]], i[ub[gs]]], 1); e = np.unique(np.r_[ua[gs][ahead[:, 0]], ub[gs][ahead[:, 1]]])
    if len(e): q = np.nonzero(np.isfinite(cKDTree(net.ux[e]).query(V, distance_upper_bound=45.0 + bl.wmax)[0]))[0]; B[q] = np.concatenate([bl(V[c], 45.0, ahead=1 + 2 * ahead)[1] for c in np.array_split(q, len(q) // 60000 + 1)])
    W_ = np.clip(2.2 * np.abs(H - D), 9, 40); f = np.clip(1 - (B - 6.0) / W_, 0, 1); f[~near] = 0; f = f * f * (3 - 2 * f)
    T0 = D + f * (H - D)
    # a pond that lies higher than the road beside it keeps its bank, or the water would run down towards the road. Only corners of cells that do not touch the road
    l = L.ravel(); q = np.nonzero(binary_dilation(wet, np.ones((3, 3))).ravel() & ~wet.ravel() & near & (G > 1.42 * CELL) & (D > l))[0]; T0[q] = np.maximum(T0[q], np.minimum(np.minimum(D[q], l[q] + .3), H[q] + .6 * (G[q] - CELL)))
    # ceiling under decks, everywhere except where the deck is seated on the ground
    top = np.full(len(V), np.inf)
    for s in np.unique(sheet[(sheet >= 0) & ~seat]):
        segs = np.nonzero((sheet == s) & ~seat)[0]; x = net.x[np.r_[net.sa[segs], net.sb[segs]]]; m = net.w.max() + 12
        c = np.nonzero((V[:, 0] > x[:, 0].min() - m) & (V[:, 0] < x[:, 0].max() + m) & (V[:, 1] > x[:, 1].min() - m) & (V[:, 1] < x[:, 1].max() + m))[0]
        if not len(c): continue
        hh, g = _spread(Blend(net, segs, h), V[c], 8.6, 1.0); k = np.isfinite(hh) & (g < 8.6); np.minimum.at(top, c[k], hh[k] - .05)
    # rows: road samples must interpolate to the road height
    P_, Y, W = [], [], []
    a, b = net.sa[gs], net.sb[gs]
    for t in (.0, .25, .5, .75, 1.0):
        c = net.x[a] * (1 - t) + net.x[b] * t; n = net.nrm[a] * (1 - t) + net.nrm[b] * t; w = net.w[a] * (1 - t) + net.w[b] * t; y = h[ua[gs]] * (1 - t) + h[ub[gs]] * t
        P_.append(c); Y.append(y); W.append(np.full(len(c), 2.0))
        for o in (-1., -.8, -.45, .45, .8, 1.):
            p = c + n * (w * o)[:, None]; P_.append(p); Y.append(np.full(len(p), np.nan)); W.append(np.full(len(p), .7))
    # junction and dead-end aprons, including the outside of sharp bends
    na, nr = [], []
    for n, l in net.nodeedges.items():
        k = [net.edges[i].s0 + (0 if st else net.edges[i].n) for i, st in l]; sg = [net.edges[i].s0 - i + (0 if st else net.edges[i].n - 1) for i, st in l]
        if ground[sg].all() and (len(k) != 2 or abs(net.t[k[0]] @ net.t[k[1]]) < .95): na.append(net.ux[n]); nr.append(max(net.w[q] for q in k))
    na, nr = np.array(na).reshape(-1, 2), np.array(nr)
    for th in np.arange(0, 2 * np.pi, np.pi / 6):
        for f_ in (.55, 1.0): p = na + np.array([np.cos(th), np.sin(th)]) * (nr * f_)[:, None]; P_.append(p); Y.append(np.full(len(p), np.nan)); W.append(np.full(len(p), .7))
    P_, Y, W = np.concatenate(P_), np.concatenate(Y), np.concatenate(W); ok = (P_[:, 0] > FR.x0) & (P_[:, 0] < FR.x1) & (P_[:, 1] > FR.z0) & (P_[:, 1] < FR.z1); P_, Y, W = P_[ok], Y[ok], W[ok]
    m = np.isnan(Y); y, g = _spread(bl, P_[m], 13.0); q = np.nonzero(g > 0)[0]; k = np.clip(g[q], 0, 1); y[q] = y[q] * (1 - k) + _nearest(bl, P_[m][q], 13.0) * k; Y[m] = y      # past a dead end the road that ends there counts, not the next one at the foot of the bank
    ok = np.isfinite(Y); P_, Y, W = P_[ok], Y[ok], W[ok]
    T0 = np.minimum(T0, top)
    if len(Y):
        i, bw = tri_weights(P_[:, 0], P_[:, 1]); on, i = np.unique(i, return_inverse=True); r = np.repeat(np.arange(len(Y)), 3)      # only vertices of triangles under a road
        A = coo_matrix(((bw * W[:, None]).ravel(), (r, i.ravel())), (len(Y), len(on))).tocsr(); At = A.T.tocsr()
        # preconditioned conjugate gradients on the correction from T0
        reg = .015; rhs = At @ (Y * W - A @ T0[on]); Mi = 1 / (np.asarray(A.multiply(A).sum(0)).ravel() + reg)
        x = np.zeros(len(on)); r_ = rhs.copy(); zz = Mi * r_; p = zz.copy(); rz = r_ @ zz
        for _ in range(200):
            q = At @ (A @ p) + reg * p; al = rz / (p @ q); x += al * p; r_ -= al * q
            if np.abs(r_).max() < 1e-4: break
            zz = Mi * r_; rn = r_ @ zz; p = zz + rn / rz * p; rz = rn
        T0[on] += x
    return np.minimum(T0, top).reshape(FR.nz, FR.nx), G.reshape(FR.nz, FR.nx)


def seated(net, deck, dend):
    """Slices of a deck end that lie on the ground."""
    return deck & (np.minimum(dend[net.u[net.sa]], dend[net.u[net.sb]]) < SEAT - 1)


def rounded(T, gap, houses):
    """In the steps the tile files store: fine near roads and buildings, coarse elsewhere. `houses` = vertices in buildings."""
    s = np.where((gap < FAR) | binary_dilation(houses, iterations=int(FAR // CELL)), STEP_NEAR, STEP_FAR); return np.round(T / s) * s
