"""Trees: those the LiDAR survey saw, every one of them (survey/crowns.py), those the map knows besides, and made-up ones where nobody measured. And the ground of the woods they form.

The survey was flown in 2017 and 2018 before the leaves came, over streets as wide as they really are. So crowns are a little wider here, young trees a little higher, and stems that stand where the game's
wide roads, its sidewalks or a newer house need the room step aside. Nothing depends on the block of tiles that happens to be built: every rule looks at most REACH metres around a tree, and every choice left
to chance comes from `rnd` of its place."""
import sys
import numpy as np, shapely
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from common import *
from ground import WALK, at_grid, metres
from props import Taken, noise, place, rnd, spot_key, stations
from terrain import raster
sys.path.append(str(HERE / "survey"))
import crowns

INPUTS = [HERE / "survey" / "crowns.py", HERE / "survey" / "grid.py", crowns.grid.OUT / "covered.npy"] + [crowns.OUT / f"{n}.npy" for n in ("trees", "at", "cover", "canopy")]          # what is read here, for the hash of the build
BROAD, CONIFER, SHRUB = range(3)
FREE, WOOD, ROWS = range(3)
ALL = 10 ** 9                               # most trees a tile may have: no limit. The densest has 27,000
SPOT = 8                                    # where nobody measured: one possible tree per square of SPOT metres
GAP, ASIDE, REACH = 1.0, 9.0, 40            # metres from a stem to a road, a wall or water; how far it may step aside for that; how far away something may matter to a tree
FADE = 250                                  # so far from the last measured trees the made-up ones beside them are as high and as wide as those
HEAD = 4.5                                  # a crown over a road leaves this much room: the camera follows 3 m above the road
RED = 252                                   # tint of a maple with dark red leaves. Tint 0 = the game picks a green
GRASS, URBAN, PARK, FOREST, FARM, WET = 0, 1, 2, 4, 5, 6


def trees(owned, osm, net, areas, S, lc, dens, houses, taken, decks, details=()):
    """n x 6: x, z, height, radius, kind, tint. `houses` n x 3: centre and floor area; `taken` = where no tree may stand; `decks` = shapes of the bridges."""
    own = np.array(owned); lo, hi = [WX0, WZ0] + own.min(0) * TILE - REACH, [WX0, WZ0] + (own.max(0) + 1) * TILE + REACH; near = lambda A: A[((A[:, :2] >= lo) & (A[:, :2] < hi)).all(1)]
    A, wood = surveyed(*lo, *hi); A = np.concatenate([A, near(mapped(osm, A, lo, hi))] + ([] if seen(lo, hi) else [near(strewn(lo, hi, osm, net, areas, S, lc, dens, houses))])); wood = np.r_[wood, np.zeros(len(A) - len(wood), bool)]
    for d in details: k = ~shapely.contains_xy(d["poly"], A[:, 0], A[:, 1]); q = near(np.array(d["trees"], float).reshape(-1, 6)); q[:, 5] = np.maximum(q[:, 5], 1); A, wood = np.concatenate([A[k], q]), np.r_[wood[k], np.zeros(len(q), bool)]
    A = A[settle(A, wood, net, taken, houses)]; slim(A, net, decks)
    A[:, :2] = np.round(A[:, :2] * 4) / 4; A[:, 2:4] = np.maximum(np.round(A[:, 2:4] / [.5, .2]) * [.5, .2], [1, .4])           # in steps nobody sees: a quarter less to download
    t = ((A[:, :2] - [WX0, WZ0]) // TILE).astype(int); return A[np.isin(t[:, 0] * 1000 + t[:, 1], own[:, 0] * 1000 + own[:, 1])]


def seen(lo, hi):
    """Whether the survey covers a whole rectangle."""
    x, z = np.meshgrid(np.append(np.arange(lo[0], hi[0], 8), hi[0]), np.append(np.arange(lo[1], hi[1], 8), hi[1])); return bool(crowns.covered(np.clip(x, WX0, WX1 - 1), np.clip(z, WZ0, WZ1 - 1)).all())


def surveyed(x0, z0, x1, z1):
    """The measured trees of a rectangle as trees() returns them, and which stand in a wood."""
    T = crowns.block((x0, z0, x1, z1), ALL)
    if not T or not len(T["x"]): return np.zeros((0, 6)), np.zeros(0, bool)
    P = np.column_stack([T["x"], T["z"]]); h, r, kind, stand = T["height"].copy(), T["radius"], T["kind"].astype(int), T["stand"]; all_, at, _ = crowns.product(); c = ((P - [WX0, WZ0]) // TILE).astype(int); s = all_["needle"][at[c[:, 1] * WNX + c[:, 0]] + T["rank"]] / 10.
    # Broadleaf trees that keep their dead leaves in winter, young ones and oaks above all, look like conifers. So outside evergreen woods a conifer has to be clear, together with the ones beside it, and a small one clearer: spruces are planted in rows
    unsure = np.nonzero(kind == CONIFER)[0]
    if len(unsure): d, j = cKDTree(P).query(P[unsure], 5, distance_upper_bound=12); n = np.isfinite(d[:, 1:]).sum(1); m = np.r_[s, 0][j[:, 1:]].sum(1) / np.maximum(n, 1); kind[unsure[~np.isin(nlcd_at(*P[unsure].T), (42, 43)) & (np.where(n > 0, np.maximum(.7 * s[unsure] + .3 * m, s[unsure] - 1), s[unsure]) < np.interp(h[unsure], (4, 7, 9), (4, 3.5, 2)))]] = BROAD
    kind[stand == ROWS] = BROAD; free = stand == FREE; h += np.where(free & (kind != SHRUB), 1.6 * np.maximum(1 - h / 12, 0), 0); r = np.where(stand == WOOD, np.minimum(1.25 * r, r + 1.5), 1.1 * r)
    r = np.minimum(r, np.choose(kind, [.6 * h + .3, .32 * h + .5, .9 * h])); r = np.minimum(r, 11 + .3 * np.maximum(r - 11, 0)); red = free & (kind == BROAD) & (h > 5) & (h < 13) & (rnd(spot_key(P), 11) > .98); return np.column_stack([P, h, r, kind, np.where(red, RED, 0)]), stand == WOOD


def mapped(osm, A, lo, hi):
    """Single trees and rows that somebody drew and the survey does not have, because they were planted since or nobody measured there."""
    tree, R = cKDTree(np.r_[A[:, :2], [[1e9, 1e9]]]), np.r_[A[:, 3], 0, 0]; out = []; inside = lambda q: ((q > lo - 20) & (q < hi + 20)).all(1)
    def bare(q, d0): d, j = tree.query(q, 6, distance_upper_bound=12); return ~(d < np.maximum(R[np.minimum(j, len(R) - 1)], d0)).any(1)
    def add(q, height, slim, kind): out.append(np.column_stack([q, height, height * slim, np.broadcast_to(kind, len(q)), np.zeros(len(q))]))
    known = [(osm.xy[i], n["tags"]) for i, n in osm.nodes.items() if n["tags"].get("natural") in ("tree", "shrub")]
    if known:
        q = np.array([p for p, _ in known]); leaf = np.array([dict(needleleaved=1, broadleaved=0).get(t.get("leaf_type"), -1) for _, t in known]); bush = np.array([t["natural"] == "shrub" for _, t in known]); tall = np.array([metres(t.get("height"), 0) for _, t in known]); on = inside(q); q, leaf, bush, tall = q[on], leaf[on], bush[on], tall[on]
        d, j = tree.query(q); k = (d < 3) & (leaf >= 0); k[k] = A[j[k], 4] != SHRUB; A[j[k], 4] = leaf[k]; n = j[k][leaf[k] == 1]; A[n, 3] = np.minimum(A[n, 3], .32 * A[n, 2] + .5); k = bare(q, np.where(bush, 2, 4)[:, None]); q, leaf, bush, tall = q[k], leaf[k], bush[k], tall[k]; u = rnd(spot_key(q), 1); young = crowns.covered(*q.T)
        add(q, np.where(tall > 0, tall, np.where(bush, 1.5, np.where(young, 4.5 + 2.5 * u, 7 + 9 * u))), np.where(leaf == 1, .22, .3), np.where(bush, SHRUB, np.where(leaf == 1, CONIFER, BROAD)))
    drawn = [np.array(osm.line(w)) for w in osm.ways.values() if w["tags"].get("natural") == "tree_row"]; field = [(np.array(l)[[s, s + 1]], i * 64 + s) for i, w in osm.ways.items() if w["tags"].get("landuse") == "farmland" for l in [osm.line(w)] for s in range(len(l) - 1)]
    for l, guess in [(l, False) for l in drawn] + [(l, True) for l, k in field if rnd([k])[0] < .4]:
        if len(l) < 2 or (l.max(0) < lo).any() or (l.min(0) > hi).any() or (g := shapely.LineString(l)).length < 25: continue
        q = shapely.get_coordinates(shapely.line_interpolate_point(g, np.arange(3, g.length, 9.0))); young = crowns.covered(*q.T); k = bare(q, 7)
        if guess: q = q[~young]                                  # hedgerows between fields
        elif k[young].mean() > .65 if young.any() else False: q = q[k]          # the row is newer than the survey. Gaps in an old one are real
        else: q = q[~young]
        k = spot_key(q); u = rnd(k, 3); add(q + 2.4 * np.column_stack([rnd(k, 1), rnd(k, 2)]) - 1.2, np.where(crowns.covered(*q.T), 5 + 3 * u, 8 + 9 * u), .26, np.where(rnd(k, 4) < .2, CONIFER, BROAD))
    return np.concatenate(out + [np.zeros((0, 6))])


def beyond(B, lo, hi, far=7):
    """Orchards do not end where the survey does: their trees B once more, mirrored at its edge, up to `far` squares of 16 m on."""
    for ax in (0, 1):
        for sign in (-1, 1):
            c, o = np.floor((B[:, ax] - WX0 if ax == 0 else B[:, ax] - WZ0) / 16), (WX0, WZ0)[ax]; edge = np.full(len(B), np.nan)
            for n in range(1, far + 1): q = B[:, :2].copy(); q[:, ax] = o + (c + sign * n) * 16 + 8; new = np.isnan(edge) & ~crowns.covered(*q.T); edge[new] = (o + (c + sign * n + (sign < 0)) * 16)[new]
            q = B.copy(); q[:, ax] = 2 * edge - B[:, ax]; q = q[(np.abs(q[:, ax] - edge) < far * 16) & ((q[:, :2] >= lo) & (q[:, :2] < hi)).all(1)]          # NaN: no edge near
            for side in (-40, 0, 40): p = q[:, :2].copy(); p[:, 1 - ax] += side; q = q[~crowns.covered(*p.T)]          # not at the small steps of a slanting edge
            yield q


def strewn(lo, hi, osm, net, areas, S, lc, dens, houses):
    """Trees made up from the land cover, for the places the survey did not reach: as many and as high as it found elsewhere on the same kind of ground."""
    road = distance_transform_edt(~raster(shapely.intersection(S.all, S.K.box))) * CELL; mown = raster([g for t, g in areas if t.get("golf") in ("fairway", "green", "tee", "bunker", "driving_range") or t.get("leisure") in ("pitch", "track", "stadium") or t.get("aeroway") in ("aerodrome", "runway")])
    orchard = [(t, g) for t, g in areas if t.get("landuse") in ("orchard", "vineyard", "plant_nursery")]; rows = raster([g for _, g in orchard]); needles = raster([g for t, g in areas if t.get("leaf_type") == "needleleaved"]); out = []
    def add(P, height, slim, kind): out.append(np.column_stack([P, np.broadcast_to(height, len(P)), np.broadcast_to(height, len(P)) * slim, np.broadcast_to(kind, len(P)), np.zeros(len(P))]))
    # one candidate per square, kept with the chance its surroundings give
    a0, b0 = np.floor((lo - [WX0, WZ0]) / SPOT).astype(int); a1, b1 = np.ceil((hi - [WX0, WZ0]) / SPOT).astype(int); i, j = np.meshgrid(np.arange(a0, a1), np.arange(b0, b1)); key = (i.astype(np.int64) * 100003 + j).ravel()
    P = np.column_stack([WX0 + (i.ravel() + .1 + .8 * rnd(key, 1)) * SPOT, WZ0 + (j.ravel() + .1 + .8 * rnd(key, 2)) * SPOT]); k = ~crowns.covered(*P.T); P, key = P[k], key[k]; a = lambda g, q=None: at_grid(g, *(P if q is None else q)[:, :2].T); c, r, city = a(lc), a(road), a(dens) > .1; free = ~a(mown) & ~a(rows); clump = noise(P[:, 0], P[:, 1], 90, 5)
    nl = nlcd_at(P[:, 0], P[:, 1]); open_ = np.isin(c, (GRASS, FARM)) & ~city; p = np.zeros(len(P)); p[c == FOREST] = .46; p[c == PARK] = .02 + .12 * (clump[c == PARK] > .62); p[c == WET] = .14; p[open_] = np.where(c[open_] == FARM, .002, .02); p[(nl == 52) & (c == GRASS)] = .15
    side = open_ & (r > 4) & (r < 14); p[side] = np.where(clump[side] > .6, .42, .03); k = rnd(key, 3) < p * free; P, key, c, nl = P[k], key[k], c[k], nl[k]; share = np.select([a(needles), nl == 42, nl == 43], [.95, .7, .35], .06); con = rnd(key, 6) < share; bush = ((c == WET) & (nl != 90) | (nl == 52)) & (rnd(key, 7) < .7) | (c != FOREST) & (rnd(key, 7) < .12)
    u, v = rnd(key, 8), rnd(key, 9); wood = c == FOREST; high = np.where(wood, np.interp(u, (0, .1, .25, .5, .75, .95, 1), (3.5, 7, 12, 18.5, 24, 29, 34)), np.interp(u, (0, .1, .5, .9, 1), (3.5, 5, 9, 17, 24))); wide = np.interp(v, (0, .05, .25, .5, .75, .95, 1), (.12, .17, .25, .34, .43, .55, .6))
    box = (*lo - FADE, *hi + FADE); B, W = surveyed(*box)
    if len(B): out += [q[np.isin(a(lc, q), (GRASS, FARM)) & ~a(mown, q) & ~a(rows, q) & (a(dens, q) < .1)] for q in beyond(B[crowns.block(box, ALL)["stand"] == ROWS], lo, hi)]
    B = B[W & (B[:, 4] != SHRUB)]
    if len(B) > 8 and len(P): d, n = cKDTree(B[:, :2]).query(P, 8, distance_upper_bound=FADE); like = wood & ~bush & np.isfinite(d[:, 7]) & (rnd(key, 12) > (d[:, 0] - 80) / (FADE - 80)); q = B[n[like, np.minimum(rnd(key[like], 13) * 8, 7).astype(int)]]; high[like], wide[like], con[like] = q[:, 2], q[:, 3] / q[:, 2], q[:, 4] == CONIFER
    add(P, np.where(bush, 1.6 + 2.2 * u, high), np.where(bush, .5, np.where(con, np.minimum(wide, .35), wide)), np.where(bush, SHRUB, np.where(con, CONIFER, BROAD)))
    for t, g in orchard:                                         # fruit trees in rows
        x0, z0, x1, z1 = g.bounds; x0, z0, x1, z1 = max(x0, lo[0]), max(z0, lo[1]), min(x1, hi[0]), min(z1, hi[1])
        if x1 <= x0 or z1 <= z0: continue
        X, Z = np.meshgrid(np.arange(np.ceil(x0 / 7) * 7, x1, 7), np.arange(np.ceil(z0 / 5) * 5, z1, 5)); q = np.column_stack([X.ravel(), Z.ravel()]).astype(float); q = q[shapely.contains_xy(g, q[:, 0], q[:, 1])]
        if len(q): k = spot_key(q); add(q + np.column_stack([rnd(k, 1), rnd(k, 2)]) - .5, 3.0 + 1.4 * rnd(k, 3), .6, BROAD)
    if len(houses):                                              # gardens
        for q in range(3):
            k = spot_key(houses) * 4 + q; ang = 2 * np.pi * rnd(k, 1); d = np.sqrt(houses[:, 2]) * .6 + 3 + 11 * rnd(k, 2); yes = (rnd(k, 3) < .5) & (houses[:, 2] > 60); P = houses[yes, :2] + np.column_stack([np.cos(ang), np.sin(ang)])[yes] * d[yes, None]; k = k[yes]
            con = rnd(k, 4) < .2; bush = rnd(k, 5) < .22; add(P, np.where(bush, 1.4 + 1.6 * rnd(k, 6), 7 + 10 * rnd(k, 6)), np.where(bush, .55, np.where(con, .2, .32)), np.where(bush, SHRUB, np.where(con, CONIFER, BROAD)))
    E, U, _ = stations(net, 21.0, (net.ecls == RES) | (net.ecls == TER))          # along the streets
    if len(E):
        x, n, w, q, _ = place(net, E, U)
        for sd in (1, -1): k = spot_key(x) * 2 + (sd > 0); yes = (S.dense[q] | S.sides[q].any(1)) & (rnd(k, 1) < np.where(net.ecls[E] == RES, .7, .4)); t = place(net, E[yes], np.maximum(U[yes] + 12 * rnd(k[yes], 2) - 6, 0))[0]; k = k[yes]; add(t + n[yes] * (sd * (w[yes] + WALK + 1 + 1.6 * rnd(k, 3)))[:, None], 6 + 9 * rnd(k, 4), .33, BROAD)
    A = np.concatenate(out); return A[~crowns.covered(A[:, 0], A[:, 1])]


# ── where they stand ──────────────────────────────────

def beside(net, P, far=16.0):
    """Metres from points to the edge of the nearest road (at most `far`, below 0 on it) and the direction away from it."""
    d, out = np.full(len(P), far), np.tile([1., 0.], (len(P), 1)); pi, si, t, e = net.segs_near(P, net.w.max() + far); a, b = net.sa[si], net.sb[si]; e = e - net.w[a] * (1 - t) - net.w[b] * t; k = e < far; pi, si, t, e, a, b = (v[k] for v in (pi, si, t, e, a, b)); o = np.lexsort((si, e, pi)); o = o[np.r_[True, pi[o][1:] != pi[o][:-1]]] if len(o) else o
    i, a, b, t = pi[o], a[o], b[o], t[o]; v = P[i] - net.x[a] * (1 - t)[:, None] - net.x[b] * t[:, None]; l = np.hypot(*v.T); n = net.nrm[a]; d[i] = e[o]; out[i] = np.where((l > .3)[:, None], v / np.maximum(l, 1e-6)[:, None], n); return d, out


def settle(A, wood, net, taken, houses):
    """Moves the stems of A that stand in the way, and says which trees can stay. A stem steps straight away from the road if there is room, else past whatever is in its way, but never across a road, and not into
    the crown of another tree."""
    P = A[:, :2].copy(); road, out = beside(net, P); bad = (road < GAP) | taken.near(P, GAP); left = np.nonzero(bad)[0]; start = np.maximum(GAP - road, 0); ok = ~bad
    for d in (0, 1, 2, WALK, 4, 5.5, 7.5):
        for turn in (0, .6, -.6, 1.2, -1.2, 1.9, -1.9, 2.6, -2.6, np.pi)[:1 if d == 0 else 10]:
            k = left[(start[left] + d <= ASIDE) & ((abs(turn) < 1.5) | (road[left] > d + GAP))]
            if not len(k): continue
            c, s = np.cos(turn), np.sin(turn); u = out[k]; q = P[k] + u * start[k, None] + np.column_stack([u[:, 0] * c - u[:, 1] * s, u[:, 0] * s + u[:, 1] * c]) * d; free = ~taken.near(q, GAP); A[k[free], :2] = q[free]; ok[k[free]] = True; left = left[~ok[left]]
    # of two trees that now stand in one place the one that stood there first stays, then the higher one
    k = np.nonzero(ok)[0]; B = A[k]; i, j = cKDTree(B[:, :2]).query_pairs(4.0, output_type="ndarray").T; moved = bad[k]; far = np.hypot(*(B[i, :2] - B[j, :2]).T); tight = far < np.clip(.3 * (B[i, 3] + B[j, 3]), 1.5, 4) * np.where(wood[k[i]] | wood[k[j]], 1.3, 1); m = tight & (moved[i] | moved[j]); i, j = i[m], j[m]
    first = lambda i: np.column_stack([~moved[i], B[i, 2], -P[k[i], 0], -P[k[i], 1]]); a, b = first(i), first(j); n = (a != b).argmax(1); r = np.arange(len(i)); less = a[r, n] < b[r, n]; ok[k[np.where(less, i, j)]] = False
    # what the survey saw below 2.6 m beside a house is as often a car or a crumb of the roof as a bush
    s = np.nonzero(ok & (A[:, 4] == SHRUB) & (A[:, 2] < 2.6) & (A[:, 5] == 0))[0]
    if len(s) and len(houses): d, h = cKDTree(houses[:, :2]).query(A[s, :2]); ok[s[d < .65 * np.sqrt(houses[h, 2]) + 3]] = False
    return ok


def slim(A, net, decks):
    """Crowns over a road leave room for the car and the camera; beside a bridge, whose road runs through the tree tops, they end at its edge."""
    road, _ = beside(net, A[:, :2], 9.0); k = np.nonzero(road < 9)[0]; h, r, kind = A[k, 2], A[k, 3], A[k, 4]; d = np.maximum(road[k], .3) + .8
    s = np.clip((.625 * h - HEAD) / (.375 * h), 0, .98); most = np.where(kind == BROAD, d / np.sqrt(1 - s * s), d - .3); A[k, 3] = np.minimum(r, most)          # conifers and shrubs are widest near the ground
    if len(decks): near = k[road[k] < 9]; e = Taken([decks]).away(A[near, :2]); A[near, 3] = np.minimum(A[near, 3], np.maximum(e + .3, .6))


# ── the ground under them ─────────────────────────────

def floor(lc, dens):
    """The land cover with woods exactly where the survey found them: the satellite classes know them only in squares of 30 m, and miss the small ones."""
    i, j = round((FR.x0 - WX0) / CELL), round((FR.z0 - WZ0) / CELL); H, W = lc.shape; J, I = np.arange(j, j + H), np.arange(i, i + W); y, x = np.clip(J, 0, WNZ * TILE // CELL), np.clip(I, 0, WNX * TILE // CELL)
    C, T = (np.load(crowns.OUT / f"{n}.npy", mmap_mode="r")[y[0]:y[-1] + 1, x[0]:x[-1] + 1][np.ix_(y - y[0], x - x[0])].astype(np.int64) for n in ("cover", "canopy")); known = crowns.covered(*np.meshgrid(WX0 + x * CELL - 1e-3 * (x > 0), WZ0 + y * CELL - 1e-3 * (y > 0)))
    def around(a, k): p = np.pad(a.astype(np.int64), k, mode="edge"); s = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0))); n = 2 * k + 1; return s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]          # whole numbers: the same in every block
    c = around(C, 2); wood = around((c > 25 * 255 * .45) & (around(C * T, 2) > 4 * 5 * c) | (lc == FOREST) & (c > 25 * 255 * .2), 2) > 12; known = around(known, 2) == 25; out = lc.copy(); lost = known & (lc == FOREST) & ~wood; out[lost] = np.where(around(lc == FARM, 10)[lost] > 60, FARM, GRASS)
    out[known & wood & np.isin(lc, (GRASS, PARK, FARM, WET)) & (dens < .06)] = FOREST; return out          # gardens under old trees stay lawn
