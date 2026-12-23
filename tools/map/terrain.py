"""Terrain grid that conforms to the at-grade roads and stays clear of the decks."""
import numpy as np, shapely
from scipy.sparse import coo_matrix, diags
from common import *
from decks import Blend, SEAT


def tri_weights(x, z):
    """Vertex indices and barycentric weights of the terrain triangle under each point (diagonal (i,j)-(i+1,j+1))."""
    fx, fz = (np.asarray(x) - X0) / CELL, (np.asarray(z) - Z0) / CELL
    i = np.clip(np.floor(fx).astype(int), 0, NX - 2); j = np.clip(np.floor(fz).astype(int), 0, NZ - 2); u, v = fx - i, fz - j
    b = j * NX + i; up = u >= v                               # upper-right triangle (i,j),(i+1,j+1),(i+1,j)
    idx = np.stack([b, b + NX + 1, np.where(up, b + 1, b + NX)], 1)
    w = np.where(up[:, None], np.stack([1 - u, v, u - v], 1), np.stack([1 - v, u, v - u], 1))
    return idx, w


def sample(T, x, z):
    i, w = tri_weights(x, z); return (T.ravel()[i] * w).sum(1)


def water_level(water, dem, raster):
    """Height of the water surface at grid vertices in or next to open water (nan elsewhere). The elevation model only knows the banks roughly:
    inside the outline of the river it can still climb the river wall, and water must not."""
    from scipy.ndimage import minimum_filter, gaussian_filter
    gx, gz = np.meshgrid(X0 + np.arange(NX) * CELL, Z0 + np.arange(NZ) * CELL); D = dem.blurred(4.5)(gx.ravel(), gz.ravel()).reshape(NZ, NX); m = raster(water)
    L = minimum_filter(np.where(m, D, 1e6), 7); ok = L < 1e5; f = lambda a: gaussian_filter(a, 1.5)
    return np.where(ok, f(np.where(ok, L, 0)) / np.maximum(f(ok.astype(float)), 1e-6), np.nan), m


def shore(T, level, water, depth=.3):
    """The water outline without the parts where the finished ground stands above the water."""
    L = T - np.where(np.isnan(level[0]), 1e6, level[0]) - depth; j, i = np.nonzero(np.isfinite(level[0][:-1, :-1])); cut = []; shapely.prepare(water)
    P = lambda j, i: np.array([X0 + i * CELL, Z0 + j * CELL], float)
    for (j, i) in zip(j, i):
        q = L[j:j + 2, i:i + 2]
        if q.max() <= 0 or q.min() < -1e5: continue
        if not water.intersects(shapely.box(*P(j, i), *P(j + 1, i + 1))): continue
        for tri in (((j, i), (j + 1, i), (j + 1, i + 1)), ((j, i), (j + 1, i + 1), (j, i + 1))):
            h = [L[a] for a in tri]; p = [P(*a) for a in tri]; out = []
            for k in range(3):
                a, b = h[k], h[(k + 1) % 3]
                if a > 0: out.append(p[k])
                if (a > 0) != (b > 0): out.append(p[k] + (p[(k + 1) % 3] - p[k]) * a / (a - b))
            if len(out) > 2: cut.append(shapely.Polygon(out).buffer(.02))
    g = water.difference(shapely.union_all(cut)); log(f"water: {water.area - g.area:.0f} m2 of {water.area:.0f} were bank"); return g


def build(net, h, deck, dend, sheet, nsheet, dem, level):
    gx, gz = np.meshgrid(X0 + np.arange(NX) * CELL, Z0 + np.arange(NZ) * CELL); V = np.stack([gx.ravel(), gz.ravel()], 1)
    D = dem.blurred(4.5)(V[:, 0], V[:, 1]); wl = np.where(level[1], level[0], np.inf).ravel(); D = np.where(D > wl + .1, wl, D); ua, ub = net.u[net.sa], net.u[net.sb]
    seat = deck & (np.minimum(dend[ua], dend[ub]) < SEAT - 1)
    ground = ~deck | seat; gs = np.nonzero(ground)[0]; bl = Blend(net, gs, h)
    H, G = bl(V, 45.0); near = np.isfinite(H); H = np.where(near, H, D)
    L = np.clip(2.2 * np.abs(H - D), 9, 40); f = np.clip(1 - (G - 6.0) / L, 0, 1); f[~near] = 0; f = f * f * (3 - 2 * f)
    T0 = D + f * (H - D)
    # ceiling under decks, everywhere except where the deck is seated on the ground
    ub_ = np.full(len(V), np.inf)
    for s in range(nsheet):
        segs = np.nonzero((sheet == s) & ~seat)[0]
        if not len(segs): continue
        x = net.x[np.r_[net.sa[segs], net.sb[segs]]]; m = net.w.max() + 12
        c = np.nonzero((V[:, 0] > x[:, 0].min() - m) & (V[:, 0] < x[:, 0].max() + m) & (V[:, 1] > x[:, 1].min() - m) & (V[:, 1] < x[:, 1].max() + m))[0]
        hh, g = Blend(net, segs, h)(V[c], 8.6, 1.0); k = np.isfinite(hh) & (g < 8.6)
        np.minimum.at(ub_, c[k], hh[k] - .05)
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
    na, nr = np.array(na), np.array(nr)
    for th in np.arange(0, 2 * np.pi, np.pi / 6):
        for f_ in (.55, 1.0): p = na + np.array([np.cos(th), np.sin(th)]) * (nr * f_)[:, None]; P_.append(p); Y.append(np.full(len(p), np.nan)); W.append(np.full(len(p), .7))
    P_, Y, W = np.concatenate(P_), np.concatenate(Y), np.concatenate(W); m = np.isnan(Y); Y[m] = bl(P_[m], 13.0)[0]
    ok = np.isfinite(Y) & (P_[:, 0] > X0) & (P_[:, 0] < X1) & (P_[:, 1] > Z0) & (P_[:, 1] < Z1); P_, Y, W = P_[ok], Y[ok], W[ok]
    i, bw = tri_weights(P_[:, 0], P_[:, 1]); r = np.repeat(np.arange(len(Y)), 3)
    A = coo_matrix(((bw * W[:, None]).ravel(), (r, i.ravel())), (len(Y), len(V))).tocsr()
    T0 = np.minimum(T0, ub_)
    # preconditioned conjugate gradients on the correction from T0
    reg = .015; rhs = A.T @ (Y * W - A @ T0); Mi = 1 / (np.asarray(A.multiply(A).sum(0)).ravel() + reg)
    x = np.zeros(len(V)); r_ = rhs.copy(); zz = Mi * r_; p = zz.copy(); rz = r_ @ zz
    for it in range(200):
        q = A.T @ (A @ p) + reg * p; al = rz / (p @ q); x += al * p; r_ -= al * q
        if np.abs(r_).max() < 1e-4: break
        zz = Mi * r_; rn = r_ @ zz; p = zz + rn / rz * p; rz = rn
    T = np.minimum(T0 + x, ub_); T = T.reshape(NZ, NX)
    e = np.abs(sample(T, P_[:, 0], P_[:, 1]) - Y); c = W == 2.0
    log(f"terrain: road centre error p99 {np.percentile(e[c], 99):.3f} max {e[c].max():.3f}; full width p99 {np.percentile(e, 99):.3f} max {e.max():.3f}")
    ybase = np.floor(T.min() - 1); T = ybase + np.round((T - ybase) * 100) / 100
    return T, ybase, D.reshape(NZ, NX), seat
