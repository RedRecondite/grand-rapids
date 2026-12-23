#!/usr/bin/env python3
"""Numeric checks of the built map. Reads only the finished file, uses the same ground query as the game.
  python3 tools/map/verify.py [assets/map.bin.gz]        exit code 1 if a hard check fails"""
import gzip, json, struct, sys, pathlib
import numpy as np

STEP_UP = 1.2                       # as in WorldSim.groundAt callers


class Map:
    def __init__(s, path):
        b = gzip.decompress(pathlib.Path(path).read_bytes()); n = struct.unpack("<I", b[:4])[0]; s.h = h = json.loads(b[4:4 + n]); base = 4 + n; s.base = base
        dt = dict(u8="u1", u16="<u2", i16="<i2", u32="<u4", f32="<f4")
        for k, q in h["sections"].items(): setattr(s, k, np.frombuffer(b, dt[q["dtype"]], q["count"], base + q["offset"]))
        g = h["grid"]; s.g = g
        if h["version"] >= 2:                                   # packed sections, see docs/MAP_FORMAT.md
            un = lambda a: (lambda b, n: (b[:n].astype(np.int64) | b[n:].astype(np.int64) << 8))(np.frombuffer(a.tobytes(), "u1"), len(a)); s.terrainH, X, I = un(s.terrainH), un(s.drapeXZ), un(s.drapeIdx)
            s.terrainH = np.cumsum(np.cumsum(s.terrainH.reshape(g["nz"], g["nx"]), 0).ravel()) & 0xffff; s.drapeXZ = (np.cumsum(X.reshape(-1, 2), 0).ravel() & 0xffff) * 15
            for d in h["drapes"]: q = I[d["i0"]:d["i0"] + d["ni"]]; nx = np.cumsum(q == 0); q[:] = np.where(q == 0, nx - 1, nx - q)
            s.drapeIdx = I; I = s.deckIdx.astype(np.int64); nx = np.cumsum(I == 0); s.deckIdx = np.where(I == 0, nx - 1, nx - I)
        s.T = g["yBase"] + s.terrainH.reshape(g["nz"], g["nx"]) * .01
        P = s.deckPos.reshape(-1, 3).astype(float); I = s.deckIdx.reshape(-1, 3); s.dp, s.di = P, I; A, B, C = P[I[:, 0]], P[I[:, 1]], P[I[:, 2]]
        s.A, s.B, s.C = A, B, C; s.den = (B[:, 0] - A[:, 0]) * (C[:, 2] - A[:, 2]) - (C[:, 0] - A[:, 0]) * (B[:, 2] - A[:, 2])
        # triangles hashed into 6 m cells
        c = 6.0; s.dc = c; s.dnx = int((g["nx"] - 1) * g["cell"] / c) + 1; X = np.stack([A, B, C]); lo = np.floor((X.min(0)[:, [0, 2]] - [g["x0"], g["z0"]]) / c - 1e-6).astype(int); hi = np.floor((X.max(0)[:, [0, 2]] - [g["x0"], g["z0"]]) / c + 1e-6).astype(int)
        ks, ts = [], []
        for dx in range(3):
            for dz in range(3):
                q = lo + [dx, dz]; m = (q <= hi).all(1); ks.append(q[m, 1] * s.dnx + q[m, 0]); ts.append(np.nonzero(m)[0])
        k, t = np.concatenate(ks), np.concatenate(ts); o = np.argsort(k, kind="stable"); s.ck, s.ct = k[o], t[o]

    def terrain(s, x, z):
        g = s.g; fx, fz = (x - g["x0"]) / g["cell"], (z - g["z0"]) / g["cell"]; i = np.clip(np.floor(fx).astype(int), 0, g["nx"] - 2); j = np.clip(np.floor(fz).astype(int), 0, g["nz"] - 2); u, v = fx - i, fz - j; T = s.T
        a, d = T[j, i], T[j + 1, i + 1]; return np.where(v >= u, a + v * (T[j + 1, i] - a) + u * (d - T[j + 1, i]), a + u * (T[j, i + 1] - a) + v * (d - T[j, i + 1]))

    def deck_hits(s, x, z):
        """(point index, height) for every deck triangle over every point"""
        g = s.g; k = np.floor((z - g["z0"]) / s.dc).astype(int) * s.dnx + np.floor((x - g["x0"]) / s.dc).astype(int); a, b = np.searchsorted(s.ck, k), np.searchsorted(s.ck, k, "right"); n = b - a
        p = np.repeat(np.arange(len(x)), n); t = s.ct[np.repeat(a, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))]
        A, B, C, D = s.A[t], s.B[t], s.C[t], s.den[t]; px, pz = x[p] - A[:, 0], z[p] - A[:, 2]
        u = (px * (C[:, 2] - A[:, 2]) - (C[:, 0] - A[:, 0]) * pz) / D; v = ((B[:, 0] - A[:, 0]) * pz - px * (B[:, 2] - A[:, 2])) / D; m = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0001)
        return p[m], A[m, 1] + u[m] * (B[m, 1] - A[m, 1]) + v[m] * (C[m, 1] - A[m, 1])

    def ground(s, x, z, yref):
        y = s.terrain(x, z); on = np.zeros(len(x), bool); top = np.where(y <= yref, y - .005, -np.inf); p, h = s.deck_hits(x, z); m = h <= yref[p]; best = np.full(len(x), -np.inf); np.maximum.at(best, p[m], h[m]); on = best > top
        return np.where(on, best, y), on


def main(path):
    M = Map(path); h = M.h; G = h["graph"]; N = np.array(G["nodes"], float); E = G["edges"]; pts = M.graphPts.reshape(-1, 3).astype(float); cls = G["classes"]; fails = []; b = h["bounds"]
    def rep(ok, name, msg, worst=(), soft=False):
        print(("PASS " if ok else "OVER " if soft else "FAIL ") + f"{name}: {msg}")
        if not ok:
            if not soft: fails.append(name)
        for w in worst if not ok else (): print("       " + w)
    ename = lambda i: f"{cls[E[i][5]]} {G['names'][E[i][6]] or '-'} #{i}"
    # indices
    bad = 0
    for d in h["drapes"]:
        q = M.drapeIdx[d["i0"]:d["i0"] + d["ni"]]; bad += q.max() >= d["nv"] or d["v0"] + d["nv"] > len(M.drapeXZ) // 2
    bad += M.drapeXZ.max() > 65535; bad += M.deckIdx.max() >= len(M.dp); bad += M.deckPaintIdx.size and M.deckPaintIdx.max() >= M.deckPaintPos.size // 3; bi = M.bldInfo.reshape(-1, 6); bad += (bi[:, 0] + bi[:, 1]).max() > M.bldXZ.size // 2
    bad += any(e[9] + e[10] > len(pts) or max(e[0], e[1]) >= len(N) for e in E) + sum(q["offset"] % 4 for q in h["sections"].values()) + (M.base % 4) + any(not np.isfinite(getattr(M, k)).all() for k in h["sections"])
    rep(bad == 0, "indices, alignment, finite values", f"{bad} bad")
    # pinholes: open deck mesh edges that close into a small loop
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    u, inv = np.unique(np.round(M.dp * 256).astype(np.int64), axis=0, return_inverse=True); F_ = inv.ravel()[M.di]; ed = np.sort(np.concatenate([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]]), 1)
    ed, cnt = np.unique(ed, axis=0, return_counts=True); ed = ed[cnt == 1]; _, lab = connected_components(coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), (len(u), len(u))), False); per = np.bincount(lab[ed[:, 0]], np.hypot(*(u[ed[:, 0]] - u[ed[:, 1]])[:, [0, 2]].T) / 256)
    pin = np.nonzero((per > 0) & (per < 10))[0]; rep(len(pin) == 0, "no pinholes in decks", f"{len(pin)} small open loops", [f"loop {per[q]:.2f} m long at {(u[lab == q][0] / 256).round(1)}" for q in pin[:8]])
    # facing
    dn = 0
    for d in h["drapes"]:
        v = M.drapeXZ[d["v0"] * 2:(d["v0"] + d["nv"]) * 2].reshape(-1, 2).astype(np.int64); f = M.drapeIdx[d["i0"]:d["i0"] + d["ni"]].reshape(-1, 3); p, q, r = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; dn += (((q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])) >= 0).sum()
    Pp = M.deckPaintPos.reshape(-1, 3)[M.deckPaintIdx.reshape(-1, 3)]; s = lambda A, B, C: (B[:, 0] - A[:, 0]) * (C[:, 2] - A[:, 2]) - (B[:, 2] - A[:, 2]) * (C[:, 0] - A[:, 0])
    dn += (M.den >= 0).sum() + (s(Pp[:, 0], Pp[:, 1], Pp[:, 2]) >= 0).sum(); rep(dn == 0, "all triangles face up", f"{dn} wrong")
    # connected
    par = list(range(len(N)))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for e in E: par[f(e[0])] = f(e[1])
    r = {f(e[0]) for e in E}; rep(len(r) == 1, "graph connected", f"{len(r)} component(s), {len(N)} nodes, {len(E)} edges, {sum(np.hypot(*np.diff(pts[e[9]:e[9] + e[10]][:, [0, 2]], axis=0).T).sum() for e in E) / 1000:.0f} km")
    en = max(max(np.abs(pts[e[9]] - N[e[0], :3]).max(), np.abs(pts[e[9] + e[10] - 1] - N[e[1], :3]).max()) for e in E); rep(en < .05, "edge ends meet nodes", f"worst {en:.3f} m")
    # profiles
    print("     class        max grade   crest@60m/s takeoff samples (v^2*k > 21)   sharpest crest 1/m")
    tot = {}
    for i, e in enumerate(E):
        p = pts[e[9]:e[9] + e[10]]; l = np.hypot(*np.diff(p[:, [0, 2]], axis=0).T); g = np.diff(p[:, 1]) / np.maximum(l, .5); c = -np.diff(g) / np.maximum((l[1:] + l[:-1]) / 2, 1) if len(g) > 1 else np.zeros(0)
        t = tot.setdefault(e[5], [0, 0, 0, 0, None, None]); t[2] += len(c); t[1] += (c * 3600 > 21).sum()
        if np.abs(g).max() > t[0]: t[0] = np.abs(g).max(); t[4] = (i, p[np.argmax(np.abs(g))])
        if len(c) and c.max() > t[3]: t[3] = c.max(); t[5] = (i, p[np.argmax(c) + 1])
    lim = dict(motorway=.0605, ramp=.0905, primary=.12, secondary=.12, tertiary=.12, residential=.15, service=.18); bad = []
    for k in sorted(tot):
        t = tot[k]; print(f"     {cls[k]:12s} {t[0] * 100:5.1f}%      {t[1]:5d} of {t[2]:6d}          {t[3]:.4f}"); 
        if t[0] > lim[cls[k]]: bad.append(f"{ename(t[4][0])} grade {t[0] * 100:.1f}% at {t[4][1].round(1)}")
    rep(not bad, "grades", "limits " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in lim.items()), bad); rep(tot[0][1] == 0, "motorway crests keep the car down at 60 m/s", f"{tot[0][1]} take-off samples")
    # drive every edge: centre and +-40 % of the width, every 2 m, following the level
    X, Y, I, O, DK, SG, NR, TX = [], [], [], [], [], [], [], []
    for i, e in enumerate(E):
        p = pts[e[9]:e[9] + e[10]]; l = np.hypot(*np.diff(p[:, [0, 2]], axis=0).T); cum = np.r_[0, np.cumsum(l)]; t = np.linspace(0, cum[-1], max(2, int(cum[-1] / 2) + 1)); q = np.stack([np.interp(t, cum, p[:, k]) for k in range(3)], 1)
        d = np.gradient(q[:, [0, 2]], axis=0); d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        for o in (0, -.4, .4): X.append(np.column_stack([q[:, 0] - d[:, 1] * o * e[2], q[:, 2] + d[:, 0] * o * e[2]])); Y.append(q[:, 1]); I.append(np.full(len(t), i)); O.append(np.full(len(t), o)); DK.append(np.full(len(t), e[8])); SG.append(t); NR.append(np.minimum(t, cum[-1] - t)); TX.append(d)
    X, Y, I, O, DK, SG, NR = map(np.concatenate, (X, Y, I, O, DK, SG, NR)); inb = (X[:, 0] > b["minX"] + 8) & (X[:, 0] < b["maxX"] - 8) & (X[:, 1] > b["minZ"] + 8) & (X[:, 1] < b["maxZ"] - 8); W = np.array([e[2] for e in E])
    y, on = M.ground(X[:, 0], X[:, 1], Y + STEP_UP); er = y - Y
    deg = np.bincount(np.array([[e[0], e[1]] for e in E]).ravel(), minlength=len(N)); rad = np.zeros(len(N)); first = {}; bend = deg > 2
    for e in E:                                                 # a sharp bend at a two-way node behaves like a junction
        p = pts[e[9]:e[9] + e[10]][:, [0, 2]]
        for n, v in ((e[0], p[1] - p[0]), (e[1], p[-2] - p[-1])):
            v = v / max(np.hypot(*v), 1e-9)
            if n in first and v @ first[n] > -.9: bend[n] = True
            first.setdefault(n, v)
    for e in E:
        for n in e[:2]: rad[n] = max(rad[n], e[2] / 2)
    # near a junction the ground must follow both roads, so the sides are judged against the cross street, not this one
    ends = np.array([[e[0], e[1]] for e in E]); L = np.zeros(len(E)); np.maximum.at(L, I, SG); a0, a1 = ends[I, 0], ends[I, 1]
    nearj = (bend[a0] & (SG < rad[a0] * 1.6 + 6)) | (bend[a1] & (L[I] - SG < rad[a1] * 1.6 + 6))
    def worst(m, v, n=8):
        k = np.nonzero(m)[0]; k = k[np.argsort(-np.abs(v[k]))]; seen, out = set(), []
        for q in k:
            if I[q] in seen: continue
            seen.add(I[q]); out.append(f"{ename(I[q])} at x={X[q, 0]:.0f} z={X[q, 1]:.0f} side {O[q]:+.1f}: {v[q]:+.2f} m (graph y {Y[q]:.1f}, deck={int(DK[q])}, near junction={bool(nearj[q])})")
            if len(out) >= n: break
        return out
    inb &= ~((deg[a0] == 1) & (SG < 1.5) | (deg[a1] == 1) & (L[I] - SG < 1.5))                 # the very lip of a dead end
    air = (DK == 1) & on & (M.terrain(X[:, 0], X[:, 1]) < y - .07); DK2 = air                      # the first metres of a deck lie on the ground and count as ground
    for nm, m, tol in (("deck centreline within 5 cm", DK2 & (O == 0), .05), ("deck sides +-40% within 5 cm", DK2 & (O != 0) & ~nearj, .05), ("ground and seated deck centreline within 10 cm", ~DK2 & (O == 0), .10), ("ground and seated deck sides +-40% within 10 cm", ~DK2 & (O != 0) & ~nearj, .10),
                       ("sides inside junctions within 60 cm", (O != 0) & nearj, .60)):
        m &= inb; q = m & (np.abs(er) > tol); few = q.sum() < .01 * m.sum() and np.abs(er[m]).max() < 4 * tol      # OVER = outside the tolerance, but under 1% of samples and 4x the tolerance: reported, not fatal
        rep(not q.any(), nm, f"{q.sum()} of {m.sum()} samples out, p99.9 {np.percentile(np.abs(er[m]), 99.9):.3f}, max {np.abs(er[m]).max():.3f}", worst(q, er, 4 if few else 8), soft=few)
    # smoothness of the driven surface: height jump between samples 25 cm apart, beyond what the grade explains
    SX, SY, SI, OF = [], [], [], []
    for i, e in enumerate(E):
        p = pts[e[9]:e[9] + e[10]]; l = np.hypot(*np.diff(p[:, [0, 2]], axis=0).T); cum = np.r_[0, np.cumsum(l)]; t = np.arange(0, cum[-1], .25); q = np.stack([np.interp(t, cum, p[:, k]) for k in range(3)], 1); d = np.stack([np.interp(t, (cum[1:] + cum[:-1]) / 2, np.diff(p[:, k]) / np.maximum(l, 1e-6)) for k in (0, 2)], 1)
        for o in (0, -.35, .35): SX.append(np.column_stack([q[:, 0] - d[:, 1] * o * e[2], q[:, 2] + d[:, 0] * o * e[2]])); SY.append(q[:, 1]); SI.append(np.full(len(t), i)); OF.append(np.full(len(t), o))
    SX, SY, SI, OF = map(np.concatenate, (SX, SY, SI, OF)); k = (SX[:, 0] > b["minX"] + 8) & (SX[:, 0] < b["maxX"] - 8) & (SX[:, 1] > b["minZ"] + 8) & (SX[:, 1] < b["maxZ"] - 8); lip = np.array([s0 for s0 in N[deg == 1][:, [0, 2]]]).reshape(-1, 2); k &= np.min([np.hypot(SX[:, 0] - q[0], SX[:, 1] - q[1]) > 8 for q in lip] or [k], 0).astype(bool); SX, SY, SI, OF = SX[k], SY[k], SI[k], OF[k]
    y2, on2 = M.ground(SX[:, 0], SX[:, 1], SY + STEP_UP); same = (SI[1:] == SI[:-1]) & (OF[1:] == OF[:-1]) & (np.hypot(*np.diff(SX, axis=0).T) < .6); j = np.abs(np.diff(y2)); sw = same & (on2[1:] != on2[:-1]); jj = np.where(sw, np.abs(np.diff(y2) - np.diff(SY)), 0)      # beyond the slope the road has there anyway
    q = np.argsort(-jj)[:6]; rep(jj.max() < .03, "step where a deck meets the ground under 3 cm", f"{sw.sum()} transitions, {(jj >= .03).sum()} over, worst {jj.max():.3f} m, slope removed", [f"{ename(SI[a])} at {SX[a].round()} {jj[a]:.3f}" for a in q if jj[a] >= .03])
    j2 = np.where(same & ~sw, j, 0); q = np.argsort(-j2)[:6]; rep(j2.max() < .08, "no steps anywhere on the way", f"worst rise in 25 cm {j2.max():.3f} m", [f"{ename(SI[a])} at {SX[a].round()} side {OF[a]} {j2[a]:.3f}" for a in q if j2[a] >= .08])
    # clearance: anything drivable above a road
    p, hh = M.deck_hits(SX[:, 0], SX[:, 1]); up = hh - y2[p] - 1.0; m = (up + 1 > .35); clr = np.full(len(SX), np.inf); np.minimum.at(clr, p[m], up[m]); k = np.isfinite(clr); q = np.nonzero(clr < 5)[0]; q = q[np.argsort(clr[q])]; seen, w = set(), []
    for a in q:
        if SI[a] not in seen and len(w) < 14: seen.add(SI[a]); w.append(f"{ename(SI[a])} at {SX[a].round()} side {OF[a]}: {clr[a]:.2f} m")
    rep(not len(q), "clear height under decks >= 5 m (1 m slab)", f"{k.sum()} road samples under a deck, min {clr.min():.2f} m, {len(q)} too low", w)
    # terrain through decks
    c = np.concatenate([(M.A + M.B + M.C) / 3, (M.A + M.B) / 2, M.dp]); po = M.terrain(c[:, 0], c[:, 2]) - c[:, 1]; q = np.argsort(-po)[:5]; rep(po.max() <= .001, "terrain never above a deck", f"worst {po.max():+.3f} m at {c[q[0]].round(1)}", [f"{c[a].round(1)} {po[a]:.2f}" for a in q])
    # walls across lanes
    WL = M.walls.reshape(-1, 7).astype(float); BX = M.bldXZ.reshape(-1, 2).astype(float); bs = []
    for v0, n, y0, hg, *_ in bi:
        r = BX[int(v0):int(v0 + n)]; r2 = np.roll(r, -1, 0); bs.append(np.column_stack([r, r2, np.full(len(r), y0), np.full(len(r), y0 + hg), np.zeros(len(r))]))
    A = np.vstack([WL] + bs); import shapely
    ls = shapely.linestrings(np.stack([A[:, :2], A[:, 2:4]], 1)); tree = shapely.STRtree(ls); quad, qi, qy = [], [], []
    for i, e in enumerate(E):
        p = pts[e[9]:e[9] + e[10]]; c = p[:, [0, 2]]; d = np.gradient(c, axis=0); d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]; n = np.stack([-d[:, 1], d[:, 0]], 1) * .35 * e[2]
        quad.append(np.stack([c[:-1] + n[:-1], c[1:] + n[1:], c[1:] - n[1:], c[:-1] - n[:-1]], 1)); qi += [i] * (len(p) - 1); qy.append((p[1:, 1] + p[:-1, 1]) / 2)
    quad, qi, qy = np.concatenate(quad), np.array(qi), np.concatenate(qy); a_, b_ = tree.query(shapely.convex_hull(shapely.multipoints(shapely.points(quad))), predicate="intersects")
    m = (A[b_, 4] < qy[a_] + 1.6) & (A[b_, 5] > qy[a_] + .25); a_, b_ = a_[m], b_[m]; w, seen = [], set()
    for u, v in zip(a_, b_):
        if (qi[u], int(A[v, 6]), v < len(WL)) not in seen: seen.add((qi[u], int(A[v, 6]), v < len(WL))); w.append(f"{ename(qi[u])} at {quad[u].mean(0).round()} y {qy[u]:.1f}: {'building' if v >= len(WL) else ['pier/abutment', 'barrier', 'boundary', 'ramp'][int(A[v, 6])]} y {A[v, 4]:.1f}..{A[v, 5]:.1f}")
    rep(not len(a_), "no wall inside a driving lane", f"{len(A)} walls, {len(set(qi[a_]))} edges blocked", w[:25])
    # props
    PR = {k: getattr(M, k).reshape(-1, 4).astype(float) for k in ("trees", "lamps", "signals")}; s2 = h["surfaceGrid"]; msg = []; nb = 0
    c = shapely.linestrings(np.stack([(quad[:, 0] + quad[:, 3]) / 2, (quad[:, 1] + quad[:, 2]) / 2], 1)); ct = shapely.STRtree(c); hw = W[qi] / 2
    for k, v in PR.items():
        pi, si = ct.query(shapely.points(v[:, [0, 2]]), predicate="dwithin", distance=13); d = shapely.distance(shapely.points(v[pi][:, [0, 2]]), c[si]); m = (d < hw[si] * .97) & (np.abs(v[pi, 1] - qy[si]) < 3); nb += len(set(pi[m])); msg.append(f"{len(v)} {k} ({len(set(pi[m]))} on roads)")
    rep(nb == 0, "props off the roads", ", ".join(msg), soft=True)
    su = M.surface; print("     surface share:", {n: f"{(su == i).mean() * 100:.1f}%" for i, n in enumerate(["grass", "road", "sidewalk", "parking", "water"]) }); size = pathlib.Path(path).stat().st_size / 1e6; rep(size < 6, "file size", f"{size:.2f} MB")
    print(f"\n{'ALL HARD CHECKS PASS' if not fails else 'FAILED: ' + ', '.join(fails)}"); return bool(fails)


if __name__ == "__main__": sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path(__file__).parent.parent.parent / "assets/map.bin.gz")))
