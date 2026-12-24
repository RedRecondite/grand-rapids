#!/usr/bin/env python3
"""Every tree of the county, measured from the 1 m LiDAR grids of grid.py, and the canopy they form. The survey was flown leaf-off in November 2017 and April and May 2018.

  python tools/map/survey/crowns.py [--jobs 7]      everything (three quarters of an hour on a busy machine; run again to resume, delete raw/cache/survey/crowns/ to start over)
  python tools/map/survey/crowns.py rank            only the second half, a few minutes: after a new solve of the road network or new houses (raw/cache/survey/houses.npz of houses.py)
  crowns.block(rect, budget_per_tile)               the trees a tile build should plant

  raw/cache/survey/crowns/trees.npy     records of TREE, tile by tile, within a tile the ones that matter most first
  raw/cache/survey/crowns/at.npy        int64, WNX*WNZ+1: the trees of tile (i, j) are trees[at[j*WNX+i]:at[j*WNX+i+1]]
  raw/cache/survey/crowns/cover.npy     uint8, one per terrain vertex, row by z, column by x: vertex (i, j) = [j, i] at WX0 + 6i, WZ0 + 6j: share of the 6 x 6 m around it that is under trees, 255 = all
  raw/cache/survey/crowns/canopy.npy    uint8, the same vertices: mean height of those trees in steps of 0.25 m
  raw/cache/survey/crowns/report.json   what was found and what was left out, and why
  raw/cache/survey/crowns/parts/        one file per finished tile

How a tree is found. A pulse that meets branches comes back in several pieces from different heights, one that meets a roof does not, and a roof is flat: that tells crowns from houses, trucks and bins
without any outline. The heights of what is left are smoothed, more where trees are tall. Every bump is a summit, every cell belongs to the summit it climbs to, and neighbouring summits are one
tree if the dip between them is shallow for how far apart they are. What stands in the shoulder of a taller tree is looked for a second time in what is left over.
What is no plant after all (trailers, trains, silos, swings) goes by its shape and by the map. Trees go where a road or a house was built since the survey, and stems move off roads and out of houses.
Positions are moved by SHIFT from the survey's place to the map's (OSM, elevation, road network)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, functools, gc, gzip, multiprocessing as mp, pathlib, sys, time
import numpy as np, shapely
from scipy import ndimage as nd
from scipy.spatial import cKDTree
HERE_ = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE_.parent), str(HERE_)]
from common import *
import grid

OUT, COUNTY = CACHE / "survey" / "crowns", CACHE / "county"
SHIFT = np.array([.5, .8])              # the survey lies this far east and south of the map (NAD83 against WGS84)
MARGIN = 48                             # metres around a tile that shape the trees at its edge
BROAD, CONIFER, SHRUB = range(3)
FREE, WOOD, ROWS = range(3)
TREE = np.dtype([("x", "f4"), ("z", "f4"), ("height", "u2"), ("radius", "u2"), ("road", "i2"), ("gap", "u2"), ("want", "u2"), ("needle", "i1"), ("kind", "u1"), ("wood", "u1"), ("stand", "u1"), ("away", "u1")])         # cm; road, gap, want in dm; see rank()
S3 = np.ones((3, 3), bool)
LAYERS = "top", "low", "n", "above", "several", "bright"


def rnd(k):
    """A fixed number 0..1 for every integer key (the same as in props.py)."""
    v = np.asarray(k, np.int64).astype(np.uint64) + np.uint64(0x5851F42D4C957F2D)
    for s, m in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)): v = (v ^ v >> np.uint64(s)) * np.uint64(m)
    return ((v ^ v >> np.uint64(31)) >> np.uint64(11)).astype(float) / (1 << 53)


# ---- crowns in the height grid

def mean(a, k): return nd.uniform_filter(a.astype(np.float32), k, mode="nearest")


def plane(h, on, r=2):
    """How far (rms, m) the cells `on` in the square of 2r+1 cells around each cell are from the plane that fits them best, and how many they are."""
    o = np.arange(-r, r + 1.0); one = np.ones(2 * r + 1); c = lambda a, p, q: nd.correlate1d(nd.correlate1d(a, p, 0, mode="constant"), q, 1, mode="constant"); w = on.astype(np.float64); v = np.where(on, h, 0).astype(np.float64)
    n = c(w, one, one); N = np.maximum(n, 1); mx, my, m = c(w, one, o) / N, c(w, o, one) / N, c(v, one, one) / N; xx, yy, xy = c(w, one, o * o) / N - mx * mx + 1e-3, c(w, o * o, one) / N - my * my + 1e-3, c(w, o, o) / N - mx * my
    p, q = c(v, one, o) / N - mx * m, c(v, o, one) / N - my * m; D = xx * yy - xy * xy; a, b = (p * yy - q * xy) / D, (q * xx - p * xy) / D; return np.sqrt(np.maximum(c(v * v, one, one) / N - m * m - a * p - b * q, 0)), n


def vegetation(L):
    """Heights (m) without holes, which cells above 2 m are branches, and which are roofs."""
    top = L["top"]; none = top == grid.NONE; h = np.where(none, np.nan, top / 100.).astype(np.float32); on = top > grid.HIGH
    near = np.stack([np.roll(h, (a, b), (0, 1))[none] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]); near = np.sort(near, 0); k = np.isfinite(near).sum(0); h[none] = np.where(k > 0, near[np.maximum(k - 1, 0) // 2, np.arange(near.shape[1])], 0); h = np.maximum(h, 0)
    loose = (L["several"] > 0) | (top.astype(np.int32) - L["low"] > 150); share = lambda k: mean(on & loose, k) / np.maximum(mean(on, k), 1e-3); rms, n = plane(h, on); flat = nd.minimum_filter(np.where(n >= 8, rms, 9), 3)
    core = nd.binary_opening(on & (np.minimum(share(3), share(5)) < .3) & (flat < .35), np.ones((2, 2), bool)); patch = lambda k: k & (np.r_[0, np.bincount(nd.label(k, S3)[0].ravel())[1:]] >= 9)[nd.label(k, S3)[0]]
    roof = patch(core) | patch((on | none & (h > 2)) & (n >= 8) & (rms < np.clip(h / 10 - .2, .1, .2)))          # the second: trailers, trains, planes and roofs full of holes are nearly all edge, but no crown is that flat; brush cut off at 2 m looks flatter than it is
    for _ in range(3): c = mean(roof, 3); roof = roof | (c > .1) & (h > 1.5) & (np.abs(h - mean(np.where(roof, h, 0), 3) / np.maximum(c, 1e-3)) < .7) & (on | none)          # to the eaves, over tiles that gave no return
    beside = nd.maximum_filter(np.where(roof, h, 0), 5); veg = (h > 2) & ~roof & ~((beside > 0) & (h < beside + .8)); low = (h > 1.2) & (h < 4.5) & ~roof; return h, veg & ~wires(veg & (h > 4.5)) & ~wires(low & (mean(low, 15) < .12)), roof


def wires(high):
    """Cells of overhead wires in the open, or of fences, most of which the map does not have: lines one or two cells wide that fill half of 25 m in some direction."""
    e = 13; H, W = high.shape; on = nd.binary_closing(np.pad(high, e), S3); solid = nd.binary_opening(on, S3); thin = np.pad((on & ~solid & (mean(solid, 7) < .12))[e:-e, e:-e], e).astype(np.uint8); best = np.zeros((H, W), np.uint8); o = np.arange(-12, 13)
    for a in np.arange(16) * math.pi / 16:
        two = thin | np.roll(thin, 1, int(abs(math.cos(a)) <= .7)); n = np.zeros((H, W), np.uint8)
        for y, x in zip(np.round(math.sin(a) * o).astype(int) + e, np.round(math.cos(a) * o).astype(int) + e): n += two[y:y + H, x:x + W]
        best = np.maximum(best, n)
    return (thin[e:-e, e:-e] > 0) & (best >= 12)


def smooth(V):
    """Heights with the pits filled, smoothed more the taller the trees are."""
    T = nd.grey_closing(V, (3, 3)); steps = .6, 1.0, 1.5, 2.0, 2.5; G = [nd.gaussian_filter(T, s) for s in steps]; want = np.clip(.6 + .05 * nd.gaussian_filter(T, 3), steps[0], steps[-1]); S = np.zeros_like(T)
    for s, t, g, f in zip(steps, steps[1:], G, G[1:]): k = (want >= s) & (want <= t); u = (want - s) / (t - s); S = np.where(k, g * (1 - u) + f * u, S)
    return S


def summits(S):
    """The number of the summit (from 1) every cell climbs to by its highest neighbours, and the cells of the summits."""
    H, W = S.shape; P = np.pad(S, 1, constant_values=-1); me = np.arange(H * W).reshape(H, W); best = S.copy(); to = me.copy()
    for a, b in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)): q = P[1 + a:H + 1 + a, 1 + b:W + 1 + b]; k = q > best; best[k] = q[k]; to[k] = me[k] + a * W + b
    to = to.ravel()
    while not ((up := to[to]) == to).all(): to = up
    s = np.nonzero((to == me.ravel()) & (S.ravel() > .5))[0]; num = np.zeros(H * W, np.int32); num[s] = np.arange(1, len(s) + 1); return num[to].reshape(H, W), s


def join(S, L, s, on):
    """Which summit each summit belongs to. Neighbours are looked at from the highest saddle down; the lower of two joins the higher if the dip between them is shallow for how far apart they are,
    and the two together are not wider than a tree of that height gets."""
    W = S.shape[1]; top = S.ravel()[s]; y, x = np.divmod(s, W); I, J, Q = [], [], []; reach = lambda h: .5 + .3 * h
    for a, b, p, q in ((L[:-1], L[1:], S[:-1], S[1:]), (L[:, :-1], L[:, 1:], S[:, :-1], S[:, 1:]), (L[:-1, :-1], L[1:, 1:], S[:-1, :-1], S[1:, 1:]), (L[1:, :-1], L[:-1, 1:], S[1:, :-1], S[:-1, 1:])):
        k = (a != b) & (a > 0) & (b > 0); I.append(np.minimum(a[k], b[k])); J.append(np.maximum(a[k], b[k])); Q.append(np.minimum(p[k], q[k]))
    I, J, Q = (np.concatenate(v) for v in (I, J, Q)); key = I.astype(np.int64) * (len(s) + 1) + J; o = np.lexsort((-Q, key)); o = o[np.r_[True, key[o][1:] != key[o][:-1]]] if len(o) else o; I, J, Q = I[o] - 1, J[o] - 1, Q[o]
    o = np.nonzero(np.hypot(x[I] - x[J], y[I] - y[J]) < 2 * reach(np.maximum(top[I], top[J])))[0]; o = o[np.argsort(-Q[o], kind="stable")]; root, size, T, X, Y = list(range(len(s))), np.bincount(L[on], minlength=len(s) + 1)[1:].tolist(), top.tolist(), x.tolist(), y.tolist()
    def find(a):
        while root[a] != a: root[a] = root[root[a]]; a = root[a]
        return a
    for a, b, q in zip(I[o].tolist(), J[o].tolist(), Q[o].tolist()):
        a, b = find(a), find(b)
        if a == b: continue
        if T[a] < T[b]: a, b = b, a
        d = math.hypot(X[a] - X[b], Y[a] - Y[b]); r = reach(T[a])
        if d < r and T[b] - q < .1 * T[b] * (r - d) / d and size[a] + size[b] < math.pi * r * r: root[b] = a; size[a] += size[b]
    return np.array([find(a) for a in range(len(s))], int)


def lawn(L, k=96):
    """How bright the open ground is, per square of 96 m: flight lines and days differ."""
    H, W = (-(-v // k) for v in L["n"].shape); B = np.full((H * k, W * k), np.nan, np.float32); h, w = L["n"].shape; B[:h, :w] = np.where((L["n"] > 0) & (L["top"] < 30), L["bright"], np.nan); B = B.reshape(H, k, W, k).swapaxes(1, 2).reshape(H * W, -1)
    few = np.isfinite(B).sum(1) < 300; B[few] = 0; m = np.nanmedian(B, 1); m[few] = np.median(m[~few]) if (~few).any() else 130; return m.reshape(H, W)


def segment(V, block):
    """Trees in a height grid: number of the tree per cell of its crown (0 outside), and the cell of each top. A crown reaches down to 0.6 of the height; none closes over `block`."""
    S = smooth(V); lab, s = summits(S); ids, new = np.unique(join(S, lab, s, V > 0), return_inverse=True); ids = ids.astype(int); lab = np.r_[0, new + 1][lab]; tall = np.r_[0, S.ravel()[s[ids]]]
    return np.where(nd.binary_closing(V > np.maximum(1.5, .6 * tall[lab]), S3) & (lab > 0) & ~block, lab, 0), s[ids]


def needle(t):
    """Above 0: more likely a conifer. Leafless broadleaf trees let far more pulses through and shine less. Logistic fit of about 50,000 crowns deep inside the evergreen and the deciduous forest of the national land cover, shifted
    because conifers are few here."""
    return (np.column_stack([t["through"], t["bright"], t["bare"], t["several"], t["deep"], t["full"], np.minimum(t["height"], 30), np.minimum(t["above"] / np.maximum(t["area"], 1), 8)]) @ NEEDLE[:-1] + NEEDLE[-1])


NEEDLE = np.array([-7.6049, .0545, -.0275, -2.7395, -4.9238, 8.0173, -.0648, .1417, 3.979 - 2])


def built(t):
    """Above 0: more likely the work of people (roofs, trailers, planes, walls) than a plant. `rough` = metres from the best plane through the tops, `level` = share of the tops within .4 m of the highest, `half` = cells where the
    laser stopped half way down, `solid` = cells where it only met the top. Logistic fit of crowns on roofs, tracks and aprons against trees of the map and crowns far from every building."""
    r, a, s = np.minimum(t["rough"], 1.5), t["several"], t["solid"]; return np.column_stack([np.sqrt(np.minimum(t["rough"], 3)), r, t["level"], t["level"] ** 2, t["half"], s, s * s, a, a * a, t["through"], t["deep"], t["full"], np.log(t["cells"]), 1 / t["cells"], np.log(np.clip(t["height"], 1, 30)),
                                                                                                       np.minimum(np.abs(t["height"] - 4.1), 2), s * t["level"], a * s, r * s, (t["bright"] - t["bare"]) / 100, t["slim"]]) @ BUILT[:-1] + BUILT[-1]


BUILT = np.array([-5.437, 0.5098, 8.223, -6.596, 5.259, 12.45, -0.9364, 0.2048, -6.029, -2.078, 14.62, -6.164, 0.8347, -11.94, 2.251, 0.04545, -0.3227, 2.079, 0.2173, 0.791, -1.708, -9.447])


def part(V, t, lab, at):
    """Crowns far wider than their height allows are several trees whose tops the survey does not tell apart, as in a dense plantation: stand them on the bumps of the hardly smoothed heights, about as far apart as such trees grow."""
    con = needle(t) > 0; wide = np.flatnonzero(t["radius"] > np.where(con, .22, .4) * t["height"] + 1)
    if not len(wide): return lab, at
    S = nd.gaussian_filter(nd.grey_closing(V, (3, 3)), 1.); new = np.r_[False, np.isin(np.arange(len(at)), wide)][lab]; tops = np.flatnonzero((new & (S == nd.maximum_filter(S, 3))).ravel()); own = lab.ravel()[tops]; o = np.lexsort((-S.ravel()[tops], own)); tops, own = tops[o], own[o]; W = lab.shape[1]; lab = lab.copy(); at = at.tolist(); boxes = nd.find_objects(lab)
    for g, a, b in zip(*(lambda u, i, n: (u.tolist(), i.tolist(), (i + n).tolist()))(*np.unique(own, return_index=True, return_counts=True))):
        apart = 1.5 * ((.13 if con[g - 1] else .24) * t["height"][g - 1] + 1); q = np.column_stack(np.divmod(tops[a:b], W)).astype(float); pick = []
        for k in range(len(q)):
            if all((q[k, 0] - q[m, 0]) ** 2 + (q[k, 1] - q[m, 1]) ** 2 > apart * apart for m in pick): pick.append(k)
        if len(pick) < 2: continue
        y, x = np.nonzero(lab[boxes[g - 1]] == g); y += boxes[g - 1][0].start; x += boxes[g - 1][1].start; k = cKDTree(q[pick]).query(np.column_stack([y, x]))[1]; lab[y, x] = np.r_[g, np.arange(len(at) + 1, len(at) + len(pick))][k]; at[g - 1] = int(tops[a + pick[0]]); at += [int(tops[a + m]) for m in pick[1:]]
    return lab, np.array(at)


def measure(L, seen=None, house=None):
    """All crowns in the layers of a rectangle, as arrays with positions in cells (centre of the first = .5), the number of the crown per cell (from 1), and the roofs."""
    h, veg, roof = seen or vegetation(L); V = np.where(veg, h, 0); lab, at = segment(V, roof)
    rest = veg & (lab == 0); part_, n = nd.label(rest, S3); touch = np.bincount(part_.ravel(), nd.binary_dilation(lab > 0, S3).ravel(), n + 1) / np.maximum(np.bincount(part_.ravel(), minlength=n + 1), 1); rest = rest & (touch[part_] < .35) | nd.binary_opening(rest, S3)
    l2, a2 = segment(np.where(rest, h, 0), roof | (lab > 0)); a = np.bincount(l2.ravel(), minlength=len(a2) + 1); ok = a >= 5; ok[0] = False; l2 = np.where(ok, np.cumsum(ok) + len(at), 0)[l2]; lab = np.where(lab > 0, lab, l2); at = np.r_[at, a2[ok[1:]]]
    lab, at = part(V, look(L, V, lab, at, house), lab, at); return look(L, V, lab, at, house), lab, roof


def look(L, V, lab, at, house=None):
    """What each crown is like. How much gets through it is not asked where it hangs over a house (`house`, cells): the roof stops everything."""
    W = lab.shape[1]; N = len(at) + 1; c = np.nonzero(lab.ravel())[0]; g = lab.ravel()[c]; count = lambda w=None: np.bincount(g, w, N)[1:]; get = lambda k: L[k].ravel()[c].astype(np.float64); area = count(); A = np.maximum(area, 1); top = np.zeros(N, np.float32); np.maximum.at(top, g, V.ravel()[c]); top = top[1:]
    pz, px = np.divmod(at, W); n, above, T = get("n"), count(get("above")), np.maximum(top, 1); has = n > 0; open_ = np.ones(len(c)) if house is None else 1. - house.ravel()[c]; free = count(open_); hit = np.maximum(count(has * open_), 1); some = free >= np.maximum(.25 * area, 4)
    t = dict(x=(count(c % W) / A + px) / 2 + .5, z=(count(c // W) / A + pz) / 2 + .5, height=top, radius=np.sqrt(area / np.pi), area=area, above=above, roofed=1 - free / A, several=count(get("several")) / np.maximum(above, 1), bright=count(get("bright") * has) / np.maximum(count(has), 1),
             through=np.where(some, 1 - count(get("above") * open_) / np.maximum(count(n * open_), 1), .45), deep=np.where(some, count(np.where(has, get("top") - np.maximum(get("low"), 0), 0) * open_) / 100 / hit / T, .64), full=count(V.ravel()[c]) / A / T)
    mx, my, xx, yy, xy = (count(v) / A for v in (c % W, c // W, (c % W) ** 2., (c // W) ** 2., (c % W) * (c // W + 0.))); xx, yy, xy = xx - mx * mx, yy - my * my, xy - mx * my; d = np.sqrt((xx - yy) ** 2 + 4 * xy * xy); t["slim"] = np.sqrt(np.maximum(xx + yy - d, 0) / np.maximum(xx + yy + d, 1e-6)); t["around"] = mean(V > 0, 15).ravel()[at]
    v, low, on = V.ravel()[c].astype(float), get("low") / 100, V.ravel()[c] > 0; m, hit = np.maximum(count(on * 1.), 1), np.maximum(count((on & has) * 1.), 1); q = np.where(on, v - (count(v * on) / m)[g - 1], 0); X, Y = (c % W - (count((c % W) * on) / m)[g - 1]) * on, (c // W - (count((c // W) * on) / m)[g - 1]) * on
    xx, yy, xy, p, r = count(X * X) / m + .01, count(Y * Y) / m + .01, count(X * Y) / m, count(X * q) / m, count(Y * q) / m; D = xx * yy - xy * xy; t["rough"] = np.sqrt(np.maximum(count((q - ((p * yy - r * xy) / D)[g - 1] * X - ((r * xx - p * xy) / D)[g - 1] * Y) ** 2) / m, 0))
    t["level"], t["half"], t["solid"] = count(on & (np.abs(v - top[g - 1]) < .4)) / m, count(on & has & (low > 1) & (low < v - .7)) / hit, count(on & has & (low > v - .4)) / hit; t["cells"] = m; t["bare"] = lawn(L)[(t["z"] / 96).astype(int), (t["x"] / 96).astype(int)]; return t


def post(t):
    """Poles, lamps, signs and bits of wire rather than trees: tall for how little they cover, or thin all the way down, or a short line, and not among trees. The limits come from
    the poles, lamps and trees of the map; in a wood a slender crown is a tree."""
    h, a, open_ = t["height"], t["area"], t["around"] < .35; return (h > np.select([a <= 3, a <= 5, a <= 9, a <= 14, a <= 20], [5.5, 8, 9, 12, 15], 99)) & (open_ | (a <= 3)) | (t["slim"] < .35) & (h > 4.5) & (a <= 20) & open_ | (a > 14) & (a <= 80) & (h > np.maximum(5 * t["radius"], 9)) & (t["through"] > .6) & (t["above"] < 1.5 * a) & (t["around"] < .25)


# ---- what is known about the place

def fema():
    """Outlines of FEMA USA Structures in game metres, moved to where their roofs are: those of source ORNL lie some metres off, by an amount that varies (grid.py's author measured 1 to 5 m)."""
    seen, out = set(), []
    for f in sorted((RAW / "fema").glob("b_*.json.gz")):
        for q in json.loads(gzip.decompress(f.read_bytes())):
            if q["a"]["BUILD_ID"] in seen: continue
            seen.add(q["a"]["BUILD_ID"]); r = np.array(q["r"][0], float); x, z = proj(r[:, 1], r[:, 0]); d = (3, 2.5) if q["a"]["SOURCE"] == "ORNL" else (0, 0); out.append(np.column_stack([x + d[0], z + d[1]]))
    return out


YOUNG = 540_000_000                     # OSM numbers its ways as they are drawn, and passed this number when the survey was flown: a road with a lower one is older


@functools.cache
def place():
    """The map's outlines, wires, tracks, fences and bridges; loaded once, before the workers start."""
    osm = Osm(); line = {i: np.array(osm.line(w)) for i, w in osm.ways.items() if any(k in w["tags"] for k in ("building", "power", "bridge", "railway", "barrier", "aeroway", "leisure", "man_made")) or i > YOUNG and "highway" in w["tags"]}; tag = lambda i, k: osm.ways[i]["tags"].get(k)
    mapped = [l for i, l in line.items() if tag(i, "building") not in (None, "no") and len(l) > 3]; tree = shapely.STRtree(shapely.polygons([shapely.linearrings(l) for l in mapped])); more = fema(); hit = tree.query(shapely.make_valid(shapely.polygons([shapely.linearrings(l) for l in more])), predicate="intersects")[0]
    more = [l for l, k in zip(more, np.isin(np.arange(len(more)), hit)) if not k]
    volts = lambda i: max((int(v) for v in (tag(i, "voltage") or "0").split(";") if v.isdigit()), default=0); dots = lambda ids, step: np.concatenate([shapely.get_coordinates(shapely.segmentize(shapely.LineString(line[i]), step)) for i in ids if len(line[i]) > 1])
    wires = [i for i in line if tag(i, "power") in ("line", "minor_line")]; nodes = lambda k, v: np.array([osm.xy[i] for i, n in osm.nodes.items() if n["tags"].get(k) in v]).reshape(-1, 2)
    box = lambda ls: np.array([(*l.min(0), *l.max(0)) for l in ls]); ring = lambda test: [l for i, l in line.items() if len(l) > 3 and (l[0] == l[-1]).all() and test(osm.ways[i]["tags"])]
    yard = ring(lambda t: t.get("power") == "substation" or t.get("aeroway") == "apron" or t.get("man_made") in ("silo", "storage_tank", "water_tower") or t.get("power") in ("plant", "generator") and "solar" in (t.get("plant:source"), t.get("generator:source"))); play = ring(lambda t: t.get("leisure") in ("playground", "pitch"))
    return dict(map=mapped, fema=more, yard=yard, play=play, map_box=box(mapped), fema_box=box(more), yard_box=box(yard), play_box=box(play), young=cKDTree(dots([i for i in line if i > YOUNG and tag(i, "highway")], 1)), rails=cKDTree(dots([i for i in line if tag(i, "railway") == "rail"], 1)), fences=cKDTree(dots([i for i in line if tag(i, "barrier") in ("fence", "wall")], .5)), high=cKDTree(dots([i for i in wires if volts(i) >= 100000], 3)), low=cKDTree(dots([i for i in wires if volts(i) < 100000], 1.5)), pylons=cKDTree(nodes("power", ("tower", "portal"))),
                poles=cKDTree(np.concatenate([nodes("power", ("pole",)), nodes("man_made", ("mast", "utility_pole", "flagpole", "tower")), nodes("highway", ("street_lamp", "traffic_signals"))])), bridges=cKDTree(dots([i for i in line if tag(i, "bridge") not in (None, "no", "boardwalk") and not (tag(i, "highway") or "").startswith(("motor", "trunk", "prim", "sec", "tert", "resid"))], 1)))


def roads(x0, z0, x1, z1, reach):
    """Points at most a metre apart along the county's roads around a rectangle: x, z, half the width the game gives the road, whether on a deck; and the width factor."""
    S = lambda k: np.load(COUNTY / f"{k}.npy", mmap_mode="r"); b, at = S("e_box"), S("e_at"); q = np.flatnonzero((b[:, 0] < x1 + reach) & (b[:, 2] > x0 - reach) & (b[:, 1] < z1 + reach) & (b[:, 3] > z0 - reach)); scale = json.loads((COUNTY / "meta.json").read_text())["width_scale"]
    if not len(q): return np.zeros((0, 4)), scale
    a = np.concatenate([np.arange(at[e], at[e + 1] - 1) for e in q]); own = np.concatenate([np.full(at[e + 1] - at[e] - 1, e) for e in q]); X, w, deck = S("x"), S("w"), S("s_deck"); p, r = np.asarray(X[a]), np.asarray(X[a + 1]); u, v = np.asarray(w[a]), np.asarray(w[a + 1]); d = np.asarray(deck[a - own])
    n = np.maximum(np.ceil(np.hypot(*(r - p).T)).astype(int), 1); k = np.repeat(np.arange(len(a)), n); f = ((np.arange(n.sum()) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)) / n[k]); out = np.column_stack([p[k] + (r - p)[k] * f[:, None], u[k] + (v - u)[k] * f, d[k]])
    return out[(out[:, 0] > x0 - reach) & (out[:, 0] < x1 + reach) & (out[:, 1] > z0 - reach) & (out[:, 1] < z1 + reach)], scale


def nearest_road(P, R, reach):
    """For points: metres to the edge of the nearest road (negative on it), the direction away from its middle, and half its width. Roads of one width at a time, because the nearest middle need not be the nearest edge."""
    d, way, wide = np.full(len(P), float(reach)), np.zeros((len(P), 2)), np.zeros(len(P))
    for w in np.unique(np.round(R[:, 2] * 2)):
        r = R[np.round(R[:, 2] * 2) == w]; e, j = cKDTree(r[:, :2]).query(P, distance_upper_bound=reach); k = np.flatnonzero(np.isfinite(e)); k = k[e[k] - r[j[k], 2] < d[k]]; d[k] = e[k] - r[j[k], 2]; way[k] = (P[k] - r[j[k], :2]) / np.maximum(e[k], 1e-3)[:, None]; wide[k] = r[j[k], 2]
    return d, way, wide


def painted(rings, x0, z0, shape):
    """Number (from 1) of the ring that covers each cell, 0 for none. Rings in cells, the corner of the first cell is 0, 0."""
    from PIL import Image, ImageDraw
    im = Image.new("I", shape[::-1]); d = ImageDraw.Draw(im)
    for k, r in enumerate(rings): d.polygon([(float(a - x0 - .5), float(b - z0 - .5)) for a, b in r], fill=k + 1)
    return np.asarray(im)


# ---- one tile

def tile(ij):
    """The trees of one tile and the canopy on its terrain vertices, saved as a file."""
    i, j = ij; x0, z0 = WX0 + i * TILE - MARGIN, WZ0 + j * TILE - MARGIN; x1, z1 = x0 + TILE + 2 * MARGIN, z0 + TILE + 2 * MARGIN; L = {}
    for k in LAYERS:                                             # the grid ends with the lattice: nothing beyond
        a, gx, gz = grid.window(k, x0, z0, x1, z1); L[k] = np.full((z1 - z0, x1 - x0), grid.NONE if k in ("top", "low") else 0, a.dtype); L[k][gz - z0:gz - z0 + a.shape[0], gx - x0:gx - x0 + a.shape[1]] = a
    W = place(); shape = L["n"].shape; m, near = {}, {}
    for k in ("map", "fema", "yard", "play"): b = W[k + "_box"]; near[k] = np.flatnonzero((b[:, 0] < x1) & (b[:, 2] > x0) & (b[:, 1] < z1) & (b[:, 3] > z0)); m[k] = painted([W[k][n] + SHIFT for n in near[k]], x0, z0, shape)
    seen = vegetation(L); t, lab, roof = measure(L, seen, (m["map"] > 0) | (m["fema"] > 0)); P = np.column_stack([t["x"] + x0, t["z"] + z0]) - SHIFT; out = np.zeros(len(P), np.uint8); say = lambda k, why: np.where((out == 0) & k, WHY.index(why), out).astype(np.uint8); h, r, area = t["height"], t["radius"], t["area"]
    out = say((area < 2) | (h < 2.5) & (area < 4) | (h < 2), "speck"); out = say(post(t), "pole"); out = say((W["poles"].query(P)[0] < 2) & (r < 1.6), "pole")
    out = say(W["pylons"].query(P)[0] < 7, "wire"); out = say((W["high"].query(P)[0] < 10) & (h > 9) | (W["low"].query(P)[0] < 2.5) & (h > 7) & ((area < 10) | (t["above"] < 1.3 * area)), "wire"); out = say(W["bridges"].query(P)[0] < 2.5, "bridge")
    # what people built, by its shape and by the map: roofs without an outline, silos (as high at the edge as in the middle), trailers, trains on their tracks, planes, fences, switchgear, swings and backstops
    qx, qz = np.clip((P + SHIFT - (x0, z0)).astype(int), 0, shape[0] - 1).T; inside = lambda k: nd.maximum_filter(m[k] > 0, 3)[qz, qx]; out = say((built(t) > np.where(inside("map") | inside("fema"), -1, 0)) & (t["cells"] >= 4) | (h > 9) & (r > 1.4) & (r < 5.5) & (t["full"] > .9) & (t["several"] < .3) & (t["around"] < .3) & (t["slim"] > .7), "built")
    out = say((W["rails"].query(P)[0] < 2.2) & (h < 7.5) | (W["fences"].query(P)[0] < 1) & (h < 4.5) & (area <= 12) | (m["yard"][qz, qx] > 0) | (m["play"][qz, qx] > 0) & (h < 5) & (area <= 20), "built")
    # roads: a crown may hang over the pavement, a stem cannot stand on it. Where the whole width is under trees, they stand on it as close as beside it, and the map drew it later, the road came after the survey
    R, scale = roads(x0, z0, x1, z1, 60)
    if len(R):
        d, way, wide = nearest_road(P, R, 60); real = d + wide - wide / scale; deck = R[R[:, 3] > 0]; c = np.round(R[:, :2] + SHIFT - (x0, z0)).astype(int); ok = ((c >= 0) & (c < shape[::-1])).all(1); far = np.full(shape, 99.); far[c[ok, 1], c[ok, 0]] = 0; far, at = nd.distance_transform_edt(far > 0, return_indices=True); half = np.zeros(shape); half[c[ok, 1], c[ok, 0]] = R[ok, 2] / scale; half = half[tuple(at)]; pave = far < half
        around = lambda a, k: mean(a, k)[qz, qx]; stems = lambda k: np.bincount(qz[k] * shape[1] + qx[k], minlength=shape[0] * shape[1]).reshape(shape); under = around(pave & (lab > 0), 21) > .7 * around(pave, 21)
        dense = around(stems(real < -1), 61) * around((lab > 0) & ~pave, 61) > .5 * around(stems(real > 0), 61) * around(far < half - 1, 61)
        if len(deck): out = say(cKDTree(deck[:, :2]).query(P)[0] < deck[:, 2].max() / scale + 1, "bridge")
        out = say((real < -1) & under & dense & (W["young"].query(P)[0] < wide / scale + 1), "road"); out = say(real < -r - .3, "built"); k = (real < .5) & (out == 0); P[k] += way[k] * (.7 - real[k])[:, None]; moved = k
    else: moved = np.zeros(len(P), bool)
    # houses of the map: a crown over a roof has its stem beside the house. Where most pulses reached the ground inside the outline there was no house yet, and rank() decides with the houses the game draws
    q = np.clip((P + SHIFT - (x0, z0)).astype(int), 0, shape[0] - 1); out = say((area <= 9) & (h < 6) & nd.maximum_filter(roof, 5)[q[:, 1], q[:, 0]], "roof")          # crumbs of the roof, and bushes at its wall, where nothing can stand anyway
    M = m["map"]; many = len(near["map"]) + 1
    if many > 1:
        core = np.where(nd.minimum_filter(M, 3) == nd.maximum_filter(M, 3), M, 0).ravel(); hit = np.bincount(core, L["n"].ravel() > 0, many); new = (hit > 5) & (np.bincount(core, (L["n"].ravel() > 0) & (L["low"].ravel() < 100), many) > .8 * hit); new[0] = False
        deep, at = nd.distance_transform_edt((M > 0) & ~new[M], return_indices=True); u = deep[q[:, 1], q[:, 0]]; out = say((u > 4) | (u > 0) & (t["roofed"] > .5) & (area < 20), "roof"); k = (u > 0) & (out == 0); P[k] = np.column_stack([at[1][q[k, 1], q[k, 0]], at[0][q[k, 1], q[k, 0]]]) + .5 - SHIFT + (x0, z0); moved |= k
    nl = nlcd_at(P[:, 0], P[:, 1]); out = say((h < 3) & np.isin(nl, (82, 95)) & (area > 60), "crop")
    # small broadleaf trees that keep their dead leaves in November look like conifers, so those have to be clearer; low and dense on a field are fruit trees
    good = out == 0; keep = np.r_[False, good][lab]; own = ((P >= (x0 + MARGIN, z0 + MARGIN)) & (P < (x1 - MARGIN, z1 - MARGIN))).all(1); s = needle(t); kind = np.where((s > np.interp(h, (5, 8, 12), (2, 1, 0))) & (h >= 3.2) & ~((nl == 82) & (h < 6)), CONIFER, np.where(h < 3.2, SHRUB, BROAD)); g = good & own; lost = np.bincount(out[own], minlength=len(WHY)).tolist()
    # canopy: the branches and the gaps between them that leaves close in summer. Whole cells, so the map's place is met to half a metre
    e = CELL // 2; a = MARGIN - e + 1; b = a + TILE + CELL; six = lambda v: v[a:b, a:b].reshape(TILE // CELL + 1, CELL, TILE // CELL + 1, CELL).sum((1, 3)); on = seen[1] & ((lab == 0) | keep); c = six((nd.binary_closing(on, np.hypot(*np.mgrid[-2:3, -2:3]) < 2.3) & ~roof).astype(np.int32)); hh = six(np.where(on, seen[0], 0)) / np.maximum(six(on.astype(np.int32)), 1)
    np.savez(OUT / "parts" / f"{i}_{j}.part.npz", x=P[g, 0], z=P[g, 1], height=h[g], radius=r[g], needle=s[g], kind=kind[g].astype(np.uint8), area=area[g], above=t["above"][g], several=t["several"][g], through=t["through"][g], nlcd=nl[g], moved=moved[g], out=np.column_stack([P, h, r, out])[own & ~good].astype(np.float32), lost=lost,
             cover=np.round(c / 36 * 255).astype(np.uint8), canopy=np.minimum(np.round(hh * 4), 255).astype(np.uint8))
    (OUT / "parts" / f"{i}_{j}.part.npz").replace(OUT / "parts" / f"{i}_{j}.npz"); return ij, int(g.sum())


WHY = ["kept", "speck", "pole", "wire", "bridge", "road", "roof", "crop", "built"]           # road: newer than the survey; built: no plant, by its shape or by the map


# ---- which trees matter

def canopy():
    """The canopy of all tiles as one grid each for the county, and metres from every vertex to the edge of the wood it lies in, 0 outside. A wood is a third of a hectare or more
    where trees above 5 m cover over half of the ground 15 m around; a road through it is no edge."""
    n = TILE // CELL; C, H = (np.zeros((WNZ * n + 1, WNX * n + 1), np.uint8) for _ in range(2))
    for j in range(WNZ):
        for i in range(WNX):
            with np.load(OUT / "parts" / f"{i}_{j}.npz") as d: at = slice(j * n, j * n + n + 1), slice(i * n, i * n + n + 1); C[at], H[at] = d["cover"], d["canopy"]
    np.save(OUT / "cover.npy", C); np.save(OUT / "canopy.npy", H); m = mean(C, 5) / 255; w = (m > .5) & (mean(C / np.float32(255) * H / 4, 5) > 5 * m); lab, _ = nd.label(w); w &= np.bincount(lab.ravel())[lab] * CELL ** 2 > 3000
    return np.minimum(nd.distance_transform_edt(w) * CELL, 255).astype(np.uint8)


@functools.cache
def homes():
    """The houses the game draws (houses.py): a tree of their shapes, for each the height of its roof above the ground and whether the survey saw open ground there, so that it is newer; and how many are, of OSM and only of FEMA."""
    f = CACHE / "survey" / "houses.npz"
    if not f.exists(): print("no houses.npz: trees stay where houses were built since"); return None
    with np.load(f) as d:
        at, first, new = d["at"], d["first"], d["flags"] & 2 > 0; g = shapely.polygons(shapely.linearrings(d["ring"].astype(float), indices=np.repeat(np.arange(len(at) - 1), np.diff(at)))); one = np.diff(first) == 1; whole = g[first[:-1]]; top = np.maximum.reduceat(d["eave"] + d["rise"], first[:-1])
        for b in np.flatnonzero(~one): whole[b] = shapely.union_all(shapely.make_valid(g[first[b]:first[b + 1]]))
        return shapely.STRtree(whole), top, new, [int((new & (d["osm"] != 0)).sum()), int((new & (d["osm"] == 0)).sum())]


def load(i, j):
    """x, z, height, radius, conifer score, kind and land cover of the trees found in a tile, a row each, and how many went or were moved because of a house: a building site is cleared to CLEARED metres around the new
    house; under a roof stands nothing; the stem of a crown over a roof stands beside the wall."""
    if not (0 <= i < WNX and 0 <= j < WNZ): return np.zeros((0, 7)), np.zeros(3, int)
    with np.load(OUT / "parts" / f"{i}_{j}.npz") as d: A = np.column_stack([d[k] for k in ("x", "z", "height", "radius", "needle", "kind", "nlcd")]).astype(np.float64)
    if homes() is None or not len(A): return A, np.zeros(3, int)
    tree, top, new, _ = homes(); p = shapely.points(A[:, :2]); q, b = tree.query(p, predicate="dwithin", distance=CLEARED); gone = np.zeros(len(A), bool); gone[q[new[b]]] = True; q, b = tree.query(p, predicate="within"); k = ~new[b]; q, b = q[k], b[k]; q, k = np.unique(q, return_index=True); b = b[k]
    line = shapely.boundary(tree.geometries[b]); deep = shapely.distance(p[q], line); under = np.zeros(len(A), bool); under[q] = (deep > 4) | (deep > 1) & (A[q, 2] < top[b] + 1); k = ~under[q]; q, line, deep = q[k], line[k], deep[k]
    if len(q): w = shapely.get_coordinates(shapely.shortest_line(p[q], line))[1::2]; A[q, :2] = np.clip(w + (w - A[q, :2]) / np.maximum(deep, 1e-6)[:, None] * .5, (WX0 + i * TILE, WZ0 + j * TILE), (WX0 + (i + 1) * TILE - .01, WZ0 + (j + 1) * TILE - .01))
    return A[~gone & ~under], np.array([gone.sum(), (under & ~gone).sum(), (~gone[q]).sum()])


CLEARED = 4


def gaps(P, v, own, reach):
    """Metres from the first `own` points to the nearest one of a higher value, at most `reach`."""
    g = np.full(own, float(reach)); todo = np.arange(own); tree = cKDTree(P)
    for k in (8, 64, 512):
        if not len(todo): break
        k = min(k, len(P)); d, n = tree.query(P[todo], np.arange(1, k + 1), distance_upper_bound=reach); up = np.r_[v, np.inf][n] > v[todo][:, None]; f = up.argmax(1); some = up.any(1); near = d[np.arange(len(todo)), f]; g[todo[some]] = np.minimum(near[some], reach); todo = todo[~some]
    return g


def branches(P, h, r):
    """Small crowns that touch one twice as wide and taller are its lower branches: of 19 such in places where the map has every tree, 2 were trees."""
    d, j = cKDTree(P).query(P, np.arange(1, min(16, len(P)) + 1), distance_upper_bound=20); R = np.r_[r, 0][j]; return ((r[:, None] < .5 * R) & (h[:, None] < np.r_[h, 0][j]) & (d - r[:, None] < R)).any(1)


def towers(P, h, r):
    """Silos, stacks, masts and water tanks: slim or higher than trees grow here, and far above everything within 40 m."""
    tower = h > 42; q = np.flatnonzero(~tower & ((h > 36) | (h > 12) & (r < h / 6)))
    for i, near in zip(q, cKDTree(P).query_ball_point(P[q], 40) if len(q) else ()): over = h[i] - max((h[j] for j in near if j != i and r[j] > 1), default=0); tower[i] = over > (10 if r[i] < h[i] / 6 else 15)
    return tower


def stands(P, h, s, kind):
    """The kinds once more, with the neighbours. Crowns that touch hide the flanks that give a conifer away, so in a plantation each scores low, but whole stands lie far apart: the mean score of the trees
    above 8 m within some 20 m is around -4 in woods that the land cover calls deciduous and around 0 in evergreen ones. Among conifers less is asked of a tree."""
    c = ((P - np.floor((P.min(0) - (WX0, WZ0)) / 4) * 4 - (WX0, WZ0)) // 4).astype(int); shape = c.max(0) + 1; k = h > 8; total = lambda w: mean(np.bincount(c[k, 0] * shape[1] + c[k, 1], w, shape.prod()).reshape(shape), 9)[c[:, 0], c[:, 1]] * 81
    n = total(None); m = np.where(n > 7.5, total(s[k]) / np.maximum(n, 1), -9); return np.where((kind == BROAD) & (h > 5) & (s > np.interp(h, (5, 8, 12), (2, 1, 0)) - 2.5 * np.clip((m + 3) / 1.5, 0, 1)), CONIFER, kind)


def rank(ij):
    """The TREE records of a tile, the ones that matter most first. Taking them from the front thins the trees evenly, as if each kept a circle clear of lesser ones: a small circle near a road,
    in a garden or at the edge of a wood, a wide one deep inside. The big ones win, with some chance so that a wood keeps young trees."""
    i, j = ij; A, tally = load(i, j); A = [A] + [load(i + a, j + b)[0] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]; own = np.arange(sum(map(len, A))) < len(A[0]); x0, z0 = WX0 + i * TILE, WZ0 + j * TILE; A = np.concatenate(A); found = int(own.sum())
    if not found: return ij, np.zeros(0, TREE), np.r_[0, 0, tally]
    k = own | (A[:, 0] > x0 - 60) & (A[:, 0] < x0 + TILE + 60) & (A[:, 1] > z0 - 60) & (A[:, 1] < z0 + TILE + 60); A, own = A[k], own[k]; high = towers(A[:, :2], A[:, 2], A[:, 3]); k = ~high & ~branches(A[:, :2], A[:, 2], A[:, 3]); A = A[k]; n = int(own[k].sum()); P, (h, r, s, kind, nl) = A[:, :2], A[:, 2:].T; kind = stands(P, h, s, kind); T = np.zeros(n, TREE); key = np.floor((P - (WX0, WZ0)) * 8).astype(np.int64)
    gap = gaps(P, h * (.75 + .5 * rnd(key[:, 0] << 24 | key[:, 1])) * np.where(kind == SHRUB, .6, 1), n, 60); c = np.round((P[:n] - (WX0, WZ0)) / CELL).astype(int); deep = WOODS[c[:, 1], c[:, 0]].astype(float)
    # fruit trees stand in rows, low and close, on what the land cover calls fields, or where the map has an orchard
    field = (h < 7) & (np.isin(nl, (81, 82)) | shapely.intersects_xy(orchards(), *P.T)); q = P[field]; row = np.zeros(len(P), bool); row[field] = cKDTree(q).query_ball_point(q, 15, return_length=True) > 10 if len(q) else False; row = row[:n] & (deep == 0)
    R, _ = roads(x0, z0, x0 + TILE, z0 + TILE, 300); d, way, _ = nearest_road(P[:n], R, 300) if len(R) else (np.full(n, 300.), np.tile([1., 0], (n, 1)), 0); far = np.maximum(d, 0); e = np.clip(1 - (deep - 8) / 15, 0, 1); k = kind[:n]
    edge = np.minimum(4 + far / 15, 20); inner = np.minimum((5 + far / 6) * (1 + np.clip((far - 30) / 40, 0, 1) * np.minimum(deep, 60) / 40), 32)
    want = np.where(row, 2.5 + 8 * np.clip((far - 30) / 40, 0, 1) + far / 25, np.where(deep == 0, 3 + far / 25, e * edge + (1 - e) * inner)) * np.where(k == SHRUB, 1.6, 1)
    for name, v in dict(x=np.minimum(P[:n, 0], np.nextafter(np.float32(x0 + TILE), np.float32(x0))), z=np.minimum(P[:n, 1], np.nextafter(np.float32(z0 + TILE), np.float32(z0))), height=np.round(h[:n] * 100), radius=np.round(r[:n] * 100), road=np.round(d * 10), gap=np.round(gap * 10), want=np.round(want * 10), needle=np.clip(np.round(s[:n] * 10), -127, 127), kind=k, wood=deep, stand=np.where(row, ROWS, np.where(deep > 0, WOOD, FREE)), away=np.round(np.arctan2(way[:, 1], way[:, 0]) * 128 / math.pi) % 256).items(): T[name] = v
    return ij, T[np.lexsort((T["z"], T["x"], -(T["gap"] / T["want"])))], np.r_[found - n - (high & own).sum(), (high & own).sum(), tally]


@functools.cache
def orchards():
    osm = Osm(); g = shapely.union_all([shapely.make_valid(shapely.Polygon(osm.line(w))) for w in osm.ways.values() if w["tags"].get("landuse") in ("orchard", "plant_nursery") and len(w["nodes"]) > 3]); shapely.prepare(g); return g


def rank_all(jobs):
    """Everything after the tiles."""
    global WOODS
    WOODS = canopy(); orchards(); homes(); T = {ij: (t, n) for ij, t, n in every(rank, [(i, j) for j in range(WNZ) for i in range(WNX)], jobs)}; T, small = zip(*(T[i, j] for j in range(WNZ) for i in range(WNX))); at = np.r_[0, np.cumsum([len(t) for t in T])]; T = np.concatenate(T); np.save(OUT / "trees.npy", T); np.save(OUT / "at.npy", at)
    lost, moved = np.zeros(len(WHY), int), 0; branch, tower, newer, under, beside = map(int, sum(small))
    for j in range(WNZ):
        for i in range(WNX):
            with np.load(OUT / "parts" / f"{i}_{j}.npz") as d: lost += d["lost"]; moved += int(d["moved"].sum())
    out = dict(trees=len(T), kinds=dict(zip(("broadleaf", "conifer", "shrub"), np.bincount(T["kind"], minlength=3).tolist())), stands=dict(zip(("free", "wood", "rows"), np.bincount(T["stand"], minlength=3).tolist())), left_out=dict(zip(WHY[1:], lost[1:].tolist()), house=newer, roof=int(lost[WHY.index("roof")]) + under, branch=branch, tower=tower), stems_moved_off_roads_and_roofs=moved + beside,
               houses_built_since=dict(zip(("osm", "fema"), homes()[3])) if homes() else None, most_in_a_tile=int(np.diff(at).max()), tiles_above_2500=int((np.diff(at) > 2500).sum()), width_scale=json.loads((COUNTY / "meta.json").read_text())["width_scale"])
    (OUT / "report.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


# ---- for the tile build

@functools.cache
def product(): return tuple(np.load(OUT / f"{k}.npy", mmap_mode="r") for k in ("trees", "at")) + (np.load(grid.OUT / "covered.npy"),)


def covered(x, z):
    """Whether the survey saw a place. Where it did not, nothing is known here and trees must be made up."""
    c = product()[2]; i, j = (np.floor((np.asarray(v, float) - o) / 16).astype(int) for v, o in ((x, WX0), (z, WZ0))); ok = (i >= 0) & (j >= 0) & (i < c.shape[1]) & (j < c.shape[0]); return ok & (c[np.clip(j, 0, c.shape[0] - 1), np.clip(i, 0, c.shape[1] - 1)] > 0)


def block(rect, budget_per_tile=2500):
    """The trees inside a rectangle (x0, z0, x1, z1) when every tile may have so many. Which ones a tile gets does not depend on the rectangle. A dict of arrays:
    x, z, height, radius (m; crowns in a wood grow into the places of the ones left out), kind (0 broadleaf, 1 conifer, 2 shrub), stand (0 free, 1 wood, 2 orchard rows), wood (m to its edge),
    road (m to the edge of the nearest road as wide as the game makes it, below 0 on it, at most 300), ax, az (unit vector away from that road), rank (place in the tile's order, 0 first)."""
    x0, z0, x1, z1 = rect; trees, at, _ = product(); out = []
    for j in range(max(int((z0 - WZ0) // TILE), 0), min(int((z1 - WZ0) // TILE), WNZ - 1) + 1):
        for i in range(max(int((x0 - WX0) // TILE), 0), min(int((x1 - WX0) // TILE), WNX - 1) + 1):
            a, b = at[j * WNX + i:j * WNX + i + 2]; T = np.array(trees[a:min(a + budget_per_tile, b)]); cut = T["gap"][-1] / T["want"][-1] if b - a > budget_per_tile > 0 else 0; k = (T["x"] >= x0) & (T["x"] < x1) & (T["z"] >= z0) & (T["z"] < z1); n = np.flatnonzero(k); T = T[k]
            r = T["radius"] / 100; turn = T["away"] * (math.pi / 128); r = np.where(T["stand"] == WOOD, np.maximum(r, np.minimum(np.minimum(.055 * cut * T["want"], 1.5 * r + 1), 7.5)), r)
            out.append(dict(x=T["x"].astype(float), z=T["z"].astype(float), height=T["height"] / 100, radius=r, kind=T["kind"], stand=T["stand"], wood=T["wood"], road=T["road"] / 10, ax=np.cos(turn), az=np.sin(turn), rank=n))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]} if out else {}


def aside(T, need):
    """Trees of block() moved straight away from the road so far that `need` metres (a number or one per tree) lie between its edge and the stem: the game's roads are wider than the real ones and swallow the row of street trees."""
    d = np.maximum(need - T["road"], 0); return dict(T, x=T["x"] + d * T["ax"], z=T["z"] + d * T["az"], road=T["road"] + d)


def every(do, jobs, count):
    """Run `do` for tiles in worker processes that share what is loaded, and say how far it is."""
    t = time.time(); gc.collect(); gc.freeze()
    with mp.get_context("fork").Pool(count, maxtasksperchild=60) as pool:
        for n, r in enumerate(pool.imap_unordered(do, jobs), 1):
            if n % 50 == 0 or n == len(jobs): print(f"  {n}/{len(jobs)}  {time.time() - t:.0f} s", flush=True)
            yield r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("what", nargs="?", default="all", choices=("all", "rank")); ap.add_argument("--jobs", type=int, default=7); a = ap.parse_args(); (OUT / "parts").mkdir(parents=True, exist_ok=True)
    if a.what == "all":
        todo = [(i, j) for j in range(WNZ) for i in range(WNX) if not (OUT / "parts" / f"{i}_{j}.npz").exists()]; print(len(todo), "tiles to look at", flush=True)
        if todo: place(); list(every(tile, todo, a.jobs)); gc.unfreeze(); place.cache_clear()
    rank_all(a.jobs)


if __name__ == "__main__": main()
