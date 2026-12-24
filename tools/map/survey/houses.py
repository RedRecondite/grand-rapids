#!/usr/bin/env python3
"""All buildings of the county, each once: outline, height of the eaves, roof. raw/cache/survey/houses.npz

  python3 tools/map/survey/houses.py          measures what is missing, then writes the list (hours; carries on where it stopped)
  python3 tools/map/survey/houses.py check    goes from the list back to the survey, to tags and to heights by FEMA

Outlines come from OpenStreetMap and, where that has none, from FEMA USA Structures (drawn by neural networks: partly displaced, partly invented).
Heights and roofs come from the 1 m grids of the LiDAR survey of November 2017 to May 2018 (grid.py).

1. merge(): one outline per building, by common area. FEMA outlines are first moved onto the roofs of the survey, by what their neighbours agree on.
2. roof(): a few overlapping rectangles with gable, hip or shed roofs that explain the survey's cells best, or the straightened outline with a flat roof
   and higher parts on it, whichever fits better. What the rectangles leave free of a large outline gets flat roofs of its own. A silo, a tank or a water
   tower becomes a round body whatever shape the outline has. Trees over a roof count little: a roof is smooth and gives one echo, a crown is rough and lets
   the laser through. Where a crown covers all of it, the lowest returns show the roof.
3. finish(): which outlines the survey does not confirm are believed all the same, heights for those from their neighbours, the kind of building, the file.

After a change to roof() delete raw/cache/survey/houses/parts/, after a change to merge() also outlines.pkl next to it.
For readers: block(rect), saved()."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import copy, functools, gzip, json, math, pathlib, pickle, sys
from collections import Counter
from types import SimpleNamespace
from multiprocessing import get_context
import numpy as np, shapely, shapely.affinity
from scipy import ndimage as nd
from scipy.spatial import cKDTree
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent.parent), str(pathlib.Path(__file__).resolve().parent)]
from common import *
import grid

WORK = CACHE / "survey" / "houses"; PARTS = WORK / "parts"
SHIFT = np.array([.5, .8])              # the survey lies this far east and south of the map (NAD83 against WGS84)
FLAT, GABLE, HIP, SHED, CONE = 1, 2, 3, 4, 5     # roof codes of the map file
REACH, CLOSE = 6., 2.                   # metres around an outline in which its roof may lie; within CLOSE every cell is looked at
OVER = .35                              # the game draws a pitched roof this far beyond the walls, so walls stand this far inside the measured edge
CAP = .6                                # metres: a cell further from the model than this counts as not explained
TALL, LOW = 1.8, 1.2                    # metres above ground: a cell over TALL is a roof or a tree, under LOW it is open ground
BIG = 300.                              # m2: over this a building is first tried as a flat roof with its real outline
STEEP = .1                              # slope over which a large roof is worth a ridge
PITCH = .16                             # rise to half width under which a roof looks flat from the street


# ---- the two lists of outlines

def polygons(lon, lat, n):
    """Polygons from corners laid end to end, n corners each."""
    return shapely.polygons(shapely.linearrings(np.column_stack(proj(lat, lon)), indices=np.repeat(np.arange(len(n)), n)))


def single(G):
    """The largest part of each shape, without courtyards; None where nothing is left."""
    G = shapely.make_valid(G); out = np.empty(len(G), object); ok = shapely.get_type_id(G) == 3; holes = shapely.get_num_interior_rings(G) > 0
    out[ok & ~holes] = G[ok & ~holes]; out[ok & holes] = shapely.polygons(shapely.get_exterior_ring(G[ok & holes]))
    for i in np.flatnonzero(~ok): p = [q for q in shapely.get_parts(G[i]) if q.geom_type == "Polygon"]; out[i] = shapely.Polygon(max(p, key=lambda q: q.area).exterior) if p else None
    return out


def fema():
    """Outlines of FEMA USA Structures over the lattice, each once, where they were drawn: (outlines, attributes)"""
    got = {}
    for f in sorted((RAW / "fema").glob("b_*.json.gz")):
        for q in json.loads(gzip.decompress(f.read_bytes())): got.setdefault(q["a"]["BUILD_ID"], q)
    L = [got[k] for k in sorted(got)]; r = [np.array(q["r"][0]) for q in L]; c = np.concatenate(r); return polygons(c[:, 0], c[:, 1], np.array([len(q) for q in r])), [q["a"] for q in L]


def overlaps(A, B):
    """Pairs (index in A, index in B, common area)."""
    i, j = shapely.STRtree(B).query(A, predicate="intersects"); a = shapely.area(shapely.intersection(A[i], B[j])); k = a > .5; return i[k], j[k], a[k]


def offsets(jobs):
    """Best shift (east, south) of each outline onto the roofs of the survey, in whole metres, and how clear it is (1 = every cell inside is roof, none around)."""
    d = np.arange(-9, 10); D = np.stack(np.meshgrid(d, d, indexing="ij"), -1).reshape(-1, 2); (x0, z0, x1, z1), idx, G = jobs; n = grid.window("n", x0, z0, x1, z1)[0]; top, ox, oz = grid.window("top", x0, z0, x1, z1); many = grid.window("several", x0, z0, x1, z1)[0].astype(np.int16) * 2 > np.maximum(grid.window("above", x0, z0, x1, z1)[0], 1)
    f = np.pad(np.where(n == 0, 0, np.where(top < LOW * 100, -1, np.where((top > TALL * 100) & ~many, 1, 0))).astype(np.int8), 12); w = f.shape[1]; f = f.ravel(); o = D[:, 0] * w + D[:, 1]; out = []
    for i, g in zip(idx, G):
        b = g.bounds; X, Z = np.meshgrid(np.arange(math.floor(b[0]) + .5, b[2]), np.arange(math.floor(b[1]) + .5, b[3])); s = shapely.contains_xy(g, X, Z); p = np.column_stack([X[s], Z[s]]); r = single(np.array([g.buffer(1.5, quad_segs=1)]))[0].exterior; m = max(int(r.length), 8); e = shapely.get_coordinates(shapely.line_interpolate_point(r, np.arange(m) * r.length / m))
        if len(p) > 200: p = p[:: len(p) // 200 + 1]
        a, c = (((np.floor(q[:, 1]) - oz + 12) * w + np.floor(q[:, 0]) - ox + 12).astype(int) for q in (p, e)); lo, hi = 9 * w + 9, len(f) - 9 * w - 9; a, c = a[(a >= lo) & (a < hi)], c[(c >= lo) & (c < hi)]
        if len(a) < 20 or not len(c): continue
        S = f[a + o[:, None]].mean(1) - np.maximum(f[c + o[:, None]], 0).mean(1) - .01 * np.hypot(*D.T); k = int(S.argmax()); out.append((i, D[k, 1], D[k, 0], S[k]))
    return out


def blocks(P, size=2):
    """(rectangle, indices of the points P inside it) for each square of `size` tiles that has any."""
    k = np.floor((P - (WX0, WZ0)) / (size * TILE)).astype(int); key = k[:, 1] * 1000 + k[:, 0]; o = np.argsort(key, kind="stable"); o = o[(k[o] >= 0).all(1) & (k[o, 0] * size < WNX) & (k[o, 1] * size < WNZ)]
    for q in np.split(o, np.flatnonzero(np.diff(key[o])) + 1): i, j = k[q[0]]; yield (WX0 + i * size * TILE, WZ0 + j * size * TILE, WX0 + (i + 1) * size * TILE, WZ0 + (j + 1) * size * TILE), q


def place(G, group, pool):
    """Moves FEMA outlines onto the map. Those by ORNL lie up to 7 m off, neighbours by the same amount: each takes the mean of the 25 clearest around it."""
    C, A, G = shapely.get_coordinates(shapely.centroid(G)), shapely.area(G), G.copy(); pick = np.flatnonzero(A > 60)[::2]; J = [((*r[:2], r[2] + 20, r[3] + 20), pick[q], G[pick[q]]) for r, q in blocks(C[pick])]
    r = np.array([q for l in pool.imap_unordered(offsets, J) for q in l]); move = np.zeros((len(G), 2)); at = r[:, 0].astype(int)
    for s in np.unique(group):
        m, k = np.flatnonzero(group == s), (group[at] == s) & (r[:, 3] > .4); v = r[k, 1:3][cKDTree(C[at[k]]).query(C[m], k=25)[1]]; mid = np.median(v, 1, keepdims=True); w = (np.abs(v - mid) <= 1.6).all(-1); move[m] = np.where(w.sum(1)[:, None] > 4, (v * w[..., None]).sum(1) / np.maximum(w.sum(1), 1)[:, None], mid[:, 0]); log(f"  {s}: {len(m)} outlines, moved east {np.percentile(move[m, 0], [5, 50, 95]).round(1)}, south {np.percentile(move[m, 1], [5, 50, 95]).round(1)}, {w.mean():.0%} of their neighbours agree")
    move -= SHIFT; n = shapely.get_num_coordinates(G); return shapely.set_coordinates(G, shapely.get_coordinates(G) + np.repeat(move, n, 0)), move


def mapped(osm):
    """(tags, outline) of every closed way and multipolygon with a building tag; "@id" is the OSM id, negative for relations."""
    T, C, n = [], [], []
    for i, w in osm.ways.items():
        t, nd_ = w["tags"], w["nodes"]
        if t.get("building", "no") != "no" and len(nd_) > 3 and nd_[0] == nd_[-1] and all(q in osm.xy for q in nd_): T.append({**t, "@id": i}); C += [osm.xy[q] for q in nd_]; n.append(len(nd_))
    G = list(shapely.polygons(shapely.linearrings(np.array(C), indices=np.repeat(np.arange(len(n)), n))))
    for i, r in osm.rels.items():
        if r["tags"].get("type") == "multipolygon" and r["tags"].get("building", "no") != "no":
            g = osm.multipolygon(r)
            if g is not None and not g.is_empty: T.append({**r["tags"], "@id": -i}); G.append(g)
    return T, np.array(G + [None], object)[:-1]


def water(osm):
    """Lakes, ponds and rivers."""
    ok = lambda t: t.get("natural") == "water" and t.get("water") != "wastewater"
    out = [shapely.Polygon(osm.line(w)) for w in osm.ways.values() if ok(w["tags"]) and len(w["nodes"]) > 3 and w["nodes"][0] == w["nodes"][-1] and all(n in osm.xy for n in w["nodes"])]
    return shapely.make_valid(np.array(out + [g for g in (osm.multipolygon(r) for r in osm.rels.values() if ok(r["tags"])) if g is not None and not g.is_empty] + [None], object)[:-1])


def on_road(G):
    """Share of each outline that lies on the real pavement of a road of the network (the game widens roads by half)."""
    x, w, at = (np.load(CACHE / "county" / f"{k}.npy") for k in ("x", "w", "e_at")); first = np.ones(len(x), bool); first[at[1:] - 1] = False; s = np.flatnonzero(first); wide = json.load(open(CACHE / "county" / "meta.json"))["width_scale"]
    L = shapely.linestrings(np.stack([x[s], x[s + 1]], 1)); i, j = shapely.STRtree(L).query(G, predicate="dwithin", distance=2.); out = np.zeros(len(G)); o = np.argsort(i, kind="stable"); i, j = i[o], j[o]
    for q in np.split(np.arange(len(i)), np.flatnonzero(np.diff(i)) + 1):
        if len(q): g = G[i[q[0]]]; out[i[q[0]]] = shapely.union_all(shapely.buffer(L[j[q]], w[s[j[q]]] / wide)).intersection(g).area / g.area
    return out


def width(G):
    """Short and long side of the smallest rectangle around each outline."""
    c = shapely.get_coordinates(shapely.get_exterior_ring(shapely.minimum_rotated_rectangle(G))).reshape(-1, 5, 2); l = np.hypot(*np.moveaxis(np.diff(c, axis=1), -1, 0))[:, :2]; return l.min(1), l.max(1)


OPEN = {"roof", "canopy", "carport"}                            # no walls: the game draws none of these as a building
SMALLEST = 18.                                                  # m2, as in dress.py


def merge(pool):
    """Every outline that may be a building, once: OpenStreetMap where it has one, otherwise FEMA. Returns (outlines, records, what was left out: [(why, source, x, z, area)])."""
    osm = Osm(); T, M = mapped(osm); wet = water(osm); M = single(M); ok = np.array([g is not None for g in M]); T, M = [t for t, k in zip(T, ok) if k], M[ok]; roof_only = np.array([t["building"] in OPEN for t in T])
    F, A = fema(); F = single(F); source = np.array([a["SOURCE"] for a in A]); log(f"{len(M)} outlines in OpenStreetMap, {len(F)} by FEMA"); F, move = place(F, source, pool)
    lost = []
    def drop(G, keep, m, why, of): m = m & keep; keep &= ~m; lost.extend((why, of, *g.centroid.coords[0], g.area) for g in G[m])
    aM, aF = shapely.area(M), shapely.area(F); keepM, keepF = np.ones(len(M), bool), np.ones(len(F), bool)
    drop(M, keepM, roof_only, "roof without walls", "OSM"); drop(M, keepM, aM < SMALLEST, "too small", "OSM"); drop(F, keepF, aF < SMALLEST, "too small", "FEMA")
    i, j, a = overlaps(M, M); k = (i != j) & keepM[i] & keepM[j] & (a > .6 * np.minimum(aM[i], aM[j])); m = np.zeros(len(M), bool); m[np.where((aM[i] < aM[j]) | (aM[i] == aM[j]) & (i > j), i, j)[k]] = True; drop(M, keepM, m, "inside another one", "OSM")
    i, j, a = overlaps(F, F); k = (i != j) & keepF[i] & keepF[j] & (a > .35 * np.minimum(aF[i], aF[j])); worse = np.where((source[i] == source[j]) & ((aF[i] < aF[j]) | (aF[i] == aF[j]) & (i > j)) | (source[i] == "ORNL") & (source[j] == "NGA"), i, j)[k]; m = np.zeros(len(F), bool); m[worse] = True; drop(F, keepF, m, "drawn twice", "FEMA")
    # which FEMA outline shows which mapped building
    i, j, a = overlaps(F, M); k = keepF[i]; i, j, a = i[k], j[k], a[k]; walls = ~roof_only[j]; share = np.bincount(i, a * walls, len(F)) / aF; drop(F, keepF, np.bincount(i, a * ~walls, len(F)) / aF > .5, "roof without walls", "FEMA"); drop(F, keepF, share >= .3, "in OSM too", "FEMA")
    o = np.argsort(a, kind="stable"); twin = np.full(len(M), -1); twin[j[o]] = i[o]; big = a[o] < .3 * np.minimum(aM[j[o]], aF[i[o]]); twin[j[o][big & (twin[j[o]] == i[o])]] = -1
    # what a FEMA outline shows beside the mapped building, such as a garage that was built on
    more = {}; whole = np.flatnonzero((share >= .3) & ((1 - share) * aF > 24)); by = {}
    for p, q in zip(i.tolist(), j.tolist()): by.setdefault(p, []).append(q)
    tree = shapely.STRtree(M)
    for f in whole.tolist():
        near = tree.query(F[f], predicate="dwithin", distance=1.5); r = F[f].difference(shapely.union_all(shapely.buffer(M[near], .8, join_style="mitre"))).buffer(-1.2).buffer(1.2, join_style="mitre")
        for p in shapely.get_parts(r):
            if p.geom_type == "Polygon" and p.area > 24: more.setdefault(max(by[f], key=lambda q: aM[q]), []).append((f, shapely.Polygon(p.exterior)))
    G = np.concatenate([M[keepM], F[keepF]]); rec = [dict(osm=T[q]["@id"], tags=T[q], fema=A[twin[q]]["BUILD_ID"] if twin[q] >= 0 else 0, use=A[twin[q]] if twin[q] >= 0 else {}, source=0, more=[p for _, p in more.get(q, [])]) for q in np.flatnonzero(keepM).tolist()]
    rec += [dict(osm=0, tags={}, fema=A[q]["BUILD_ID"], use=A[q], source=1 if source[q] == "ORNL" else 2, more=[]) for q in np.flatnonzero(keepF).tolist()]
    # things that are no buildings
    keep = np.ones(len(G), bool); of = np.array(["FEMA" if r["source"] else "OSM" for r in rec]); a = shapely.area(G); short, long = width(G); road = on_road(G); i, j, b = overlaps(G, wet); wetness = np.bincount(i, b, len(G)) / a; vehicle = (short < 3.5) & (long > 7) & (long < 30) & np.array([r["tags"].get("building", "yes") == "yes" for r in rec])
    for s in ("OSM", "FEMA"): drop(G, keep, (of == s) & (road > .5), "on a road", s); drop(G, keep, (of == s) & (wetness > .6), "on water", s); drop(G, keep, (of == s) & vehicle, "as narrow as a trailer", s)
    k = np.flatnonzero(keep); log(f"{len(k)} outlines left, {(of[k] == 'OSM').sum()} from OpenStreetMap, {sum(len(rec[q]['more']) > 0 for q in k)} of them with parts only FEMA has"); return G[k], [dict(rec[q], road=round(float(road[q]), 2)) for q in k], lost


# ---- the survey around one building

class Block:
    """The grids of a rectangle, in memory. Positions are game metres; the shift of the survey is taken care of here."""
    def __init__(s, x0, z0, x1, z1):
        for k in ("ground", "top", "low", "n", "above", "several"): a, s.x0, s.z0 = grid.window(k, x0, z0, x1 + 1, z1 + 1); setattr(s, k, np.array(a))
        s.shape = s.top.shape

    def cells(s, g, others):
        """What matters for the building with outline g: every cell in and close around it, and further out the roof that hangs together with it, because outlines are often drawn too small. Cells of `others` do not count.
        x, z, height above sea level of highest and lowest return, weight as a roof, open ground?, inside g?, ground, the same two heights above it, slope (nan at an edge), weight of the lowest return alone, smooth like a roof?"""
        a = g.bounds; dx, dz = SHIFT - (s.x0, s.z0); c0, r0 = max(int(a[0] + dx - REACH) - 2, 0), max(int(a[1] + dz - REACH) - 2, 0); c1, r1 = min(int(a[2] + dx + REACH) + 3, s.shape[1]), min(int(a[3] + dz + REACH) + 3, s.shape[0]); w = (slice(r0, r1), slice(c0, c1))
        n = s.n[w]
        if n.size < 9 or not n.any(): return None
        base = s.ground[w] * .01; top, low = s.top[w] * .01, s.low[w] * .01; full = n > 0
        t = near_top = top[tuple(nd.distance_transform_edt(~full, return_distances=False, return_indices=True))] if not full.all() else top
        # share of returns from pulses that went on (branches), and how far the surface is from a plane over 3 x 3 cells
        many = box3(s.several[w].astype(np.float32)) / np.maximum(box3(s.above[w].astype(np.float32)), .1); m = box3(t); gx, gz = nd.correlate(t, SLOPE), nd.correlate(t, SLOPE.T); rough = np.sqrt(np.maximum(box3(t * t) - m * m - (gx * gx + gz * gz) * (2 / 3), 0))
        r, c = np.nonzero(full); x, z = c + c0 - dx + .5, r + r0 - dz + .5; inside = shapely.contains_xy(g, x, z); far = ~inside & ~shapely.contains_xy(g.buffer(CLOSE), x, z); taken = ~inside & shapely.contains_xy(shapely.union_all(others), x, z) if len(others) else np.zeros(len(x), bool)
        I = np.zeros(n.shape, np.int8); I[r, c] = np.where(inside, 1, np.where(taken, 2, 0)); smooth = (t > TALL) & (many < .6) & (np.where(full, low, t) > 1) & (I != 2); L, _ = nd.label(smooth); size = np.bincount(L[(I == 1) & smooth], minlength=L.max() + 1) if L.any() else np.zeros(1, int); size[0] = 0; mine = nd.binary_opening((size >= 6)[L] | (I == 1), np.ones((3, 3))); near = nd.binary_dilation(mine, np.ones((3, 3)))
        k = (inside | ~far | near[r, c]) & ~taken; r, c, x, z, inside = r[k], c[k], x[k], z[k], inside[k]; own = inside | mine[r, c]
        t, l, b, many, rough = top[r, c], low[r, c], base[r, c], many[r, c], rough[r, c]; open_ = t < LOW
        w = np.where((rough < .22) & (many < .45), 1., np.where((rough < .5) & (many < .7), .5, .2)); w = np.where((l < 1) & (many > .5) & (t > TALL), np.minimum(w, .25), w); calm = w > .4; w = np.where(own, w, w * .2)
        inner = nd.binary_erosion((I != 2) & (near_top > TALL), np.ones((3, 3)))[r, c]; slope = np.where(inner, np.hypot(gx, gz)[r, c], np.nan); mid = (t + l) / 2; one = t - l < 1.2; hi = np.where(one, mid, t); lo = np.where(one, mid, np.where(l > TALL, l, t))
        d = np.abs(low - nd.median_filter(np.where(full, low, near_top), 3))[r, c]; under = np.where(own, 1, .2) * np.where(l < TALL, 0, np.where(d < .3, 1., np.where(d < .6, .5, .15)))
        return Cells(x, z, hi + b, lo + b, w * ~open_, open_, inside, b, t, l, slope, under, calm)

    def floor(s, ring):
        """The lowest ground under a ring, metres above sea level."""
        p = shapely.get_coordinates(shapely.segmentize(shapely.LinearRing(ring), 2.)) + SHIFT - (s.x0, s.z0); return float(s.ground[np.clip(p[:, 1], 0, s.shape[0] - 1).astype(int), np.clip(p[:, 0], 0, s.shape[1] - 1).astype(int)].min()) * .01


SLOPE = np.tile(np.arange(-1, 2, dtype=np.float64), (3, 1)) / 6
def box3(a): return nd.uniform_filter(a, 3)


class Cells:
    def __init__(s, *a): s.x, s.z, s.hi, s.lo, s.w, s.open, s.inside, s.base, s.top, s.bottom, s.slope, s.under, s.calm = a
    def take(s, k): return Cells(*(getattr(s, n)[k] for n in ("x", "z", "hi", "lo", "w", "open", "inside", "base", "top", "bottom", "slope", "under", "calm")))
    def __len__(s): return len(s.x)


# ---- roofs from a few overlapping rectangles

G1, G2, H1, H2, F0, S0, S1, S2, S3 = range(9)      # gable, hip: ridge along u or v; flat; shed: low along v0, v1, u0, u1
LIMITS = np.array([[.15, .15, .15, .15, 0, .08, .08, .08, .08], [1.6, 1.6, 1.6, 1.6, 0, .4, .4, .4, .4]], np.float32)     # rise to metres between wall and ridge
STRICT = np.array([.5, .5, .5, .5, 0, 1.5, 1.5, 1.5, 1.5])      # a form that is seldom built has to explain more


def profile(F, a, b, c, d):
    """0 at the walls to 1 at the ridge for rows of cells, each row under its form F; a, b, c, d = metres inside the four walls (u0, u1, v0, v1), negative over the eaves. Then: metres from the walls to the ridge, metres inside the nearest wall."""
    x, y = np.minimum(a, b), np.minimum(c, d); lu, lv = (a + b)[:, :1], (c + d)[:, :1]; p = np.zeros_like(x); span = np.ones((len(x), 1), np.float32)
    for f in set(F.tolist()):
        m = F == f if (F != f).any() else slice(None)
        if f == G1: span[m] = lv[m] / 2; p[m] = y[m] / span[m]
        elif f == G2: span[m] = lu[m] / 2; p[m] = x[m] / span[m]
        elif f == H1: span[m] = lv[m] / 2; p[m] = np.minimum(np.minimum(x[m], y[m]) / span[m], 1)
        elif f == H2: span[m] = lu[m] / 2; p[m] = np.minimum(np.minimum(x[m], y[m]) / span[m], 1)
        elif f >= S0: q = (c, d, a, b)[f - S0]; span[m] = (lv if f < S2 else lu)[m]; p[m] = q[m] / span[m]
    return p, span, np.minimum(x, y)


class Fit:
    """Explains the cells of one building by a few rectangles with real roofs, in a frame turned by `th`. A wing is (rectangle u0, u1, v0, v1, form, eaves, rise)."""
    def __init__(s, cells, th, pen, share=1.):
        s.q = cells; s.pen = pen; s.thin = 1 / share; s.mid = np.array([cells.x.mean(), cells.z.mean()]); s.W = []; s.turn(th)
        s.hi, s.lo = cells.hi.astype(np.float32), cells.lo.astype(np.float32); s.w = cells.w.astype(np.float32); s.g = cells.open; s.cost = np.where(s.g, 1.5 * share, 0).astype(np.float32); s.nothing = np.full(len(s.w), -1e4, np.float32); s.least = float(cells.base.min()) + 1.4

    def turn(s, th):
        s.th = th; c, k = math.cos(th), math.sin(th); s.R = np.array([[c, k], [-k, c]]); q = (np.column_stack([s.q.x, s.q.z]) - s.mid) @ s.R.T; s.u, s.v = q[:, 0].astype(np.float32), q[:, 1].astype(np.float32)

    def trial(s, R, F, rest, uv=None, start=None):
        """For rectangles R (k, 4) under the forms F on top of the surface `rest`: eaves, rise and what stays unexplained, by robust least squares, all k at once.
        `start` = eaves and rise of a wing that is nearly the same."""
        R = np.asarray(R, np.float32); F = np.broadcast_to(F, len(R)); u, v = uv or (s.u, s.v); p, span, deep = profile(F, u - R[:, :1], R[:, 1:2] - u, v - R[:, 2:3], R[:, 3:] - v); on = deep > np.where(F == F0, 0, -OVER)[:, None].astype(np.float32); least, most = LIMITS[:, F, None] * span
        W0 = s.w * (on & (s.hi > rest - .3)); W, h = W0, s.hi
        if start: e, r = (np.full((len(R), 1), q, np.float32) for q in start)
        for scale in (.25, .2) if start else (0, .8, .4, .2):
            if scale: H = e + r * p; x, y = np.abs(s.hi - H), np.abs(s.lo - H); low = y < x; h = np.where(low, s.lo, s.hi); x = np.where(low, y, x); W = W0 / (1 + x * x * (1 / scale ** 2))
            n = W.sum(1, keepdims=True) + 1e-6; Wp = W * p; mh = (W * h).sum(1, keepdims=True) / n; mp = Wp.sum(1, keepdims=True) / n; r = (Wp * (h - mh)).sum(1, keepdims=True) / ((Wp * (p - mp)).sum(1, keepdims=True) + 1e-3); r = np.minimum(np.maximum(r, least), most); e = mh - r * mp
        loss = s.left(np.maximum(np.where(on, e + r * p, -1e4), rest)) + STRICT[F] * s.pen * .3; return e[:, 0], r[:, 0], np.where((e[:, 0] > s.least) & (W0.sum(1) > 5), loss, 1e9)

    def left(s, H):
        x = np.minimum(np.abs(s.hi - H), np.abs(s.lo - H)); return np.where(H > -5e3, np.minimum(x * (1 / CAP), 1) * s.w + s.cost, s.w).sum(-1)

    def hope(s, H):
        """The most that another wing could still explain."""
        x = np.minimum(np.abs(s.hi - H), np.abs(s.lo - H)); return float(((np.where(H > -5e3, np.minimum(x / CAP, 1), 1) - .15) * s.w)[H < s.hi + .3].clip(0).sum())

    def surface(s, w):
        (a, b, c, d), f, e, r = w; p, _, deep = profile(np.array([f]), *(q[None] for q in (s.u - a, b - s.u, s.v - c, d - s.v))); return np.where(deep[0] > (-OVER if f != F0 else 0), e + r * p[0], -1e4).astype(np.float32)

    def rest(s, k=-1):
        H = s.nothing
        for i, w in enumerate(s.W):
            if i != k: H = np.maximum(H, s.surface(w))
        return H

    def best(s, R, rest, keep=1, forms=range(9)):
        """The best forms over rectangles R: [(loss, wing)]."""
        R = np.asarray(R, np.float32).reshape(-1, 4); lu, lv = R[:, 1] - R[:, 0], R[:, 3] - R[:, 2]; ok = np.minimum(lu, lv) > 1.8; k, f = np.array([(k, f) for f in forms for k in np.flatnonzero(ok & (lu >= lv) if f == H1 else ok & (lu < lv) if f == H2 else ok)], int).reshape(-1, 2).T
        if not len(k): return []
        if len(k) > 30:                                         # sort out the hopeless ones with a third of the cells
            few = copy.copy(s); few.u, few.v, few.hi, few.lo, few.w, few.cost = (q[::3] for q in (s.u, s.v, s.hi, s.lo, s.w, s.cost)); q = np.argsort(few.trial(R[k], f, rest[::3])[2])[:14]; k, f = k[q], f[q]
        e, r, l = s.trial(R[k], f, rest); return [(l[q], (tuple(R[k[q]].tolist()), int(f[q]), float(e[q]), float(r[q]))) for q in np.argsort(l)[:keep] if l[q] < 1e8]

    def move(s, k, steps):
        """Shifts the walls of wing k as long as that explains more."""
        rest = s.rest(k); R, f, e, r = s.W[k]; cur = float(s.left(np.maximum(rest, s.surface(s.W[k])))) + STRICT[f] * s.pen * .3
        for st in steps:
            for _ in range(8):
                Q = np.asarray(R) + MOVES * st; Q = Q[np.minimum(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 2]) > 1.8]
                if f in (H1, H2): m = (Q[:, 1] - Q[:, 0] >= Q[:, 3] - Q[:, 2]) == (f == H1); Q = Q[m]
                if not len(Q): break
                e2, r2, l = s.trial(Q, f, rest, None, s.W[k][2:]); b = int(l.argmin())
                if l[b] > cur - .02: break
                cur = float(l[b]); R = tuple(Q[b].tolist()); s.W[k] = (R, f, float(e2[b]), float(r2[b]))
        return cur

    def explained(s):
        """Share of the roof cells inside the outline that lie within CAP of the model."""
        H = s.rest(); m = s.q.inside & ~s.g & (s.w > .4 * s.w.max()); return float((np.minimum(np.abs(s.hi - H), np.abs(s.lo - H)) < CAP)[m].mean()) if m.any() else 0.

    def total(s): return float(s.left(s.rest())) + sum(STRICT[w[1]] for w in s.W) * s.pen * .3

    def refine(s, steps=(1., .5, .25)):
        for turn in range(2 if len(s.W) > 1 else 1):
            before = s.total()
            for k in range(len(s.W)):
                s.move(k, steps); b = s.best([s.W[k][0]], s.rest(k))
                if b and b[0][1][1] != s.W[k][1]:
                    keep, was = s.W[k], s.total(); s.W[k] = b[0][1]; s.move(k, steps[1:])
                    if s.total() > was - .1 * s.pen: s.W[k] = keep
            if s.total() > before - .3 * s.pen: break
        return s.total()

    def swing(s):
        """Turns the frame if the roof lies askew in the outline."""
        w = s.W[0]; R, f = w[0], w[1]; c = np.array([R[0] + R[1], R[2] + R[3]]) / 2; D = np.radians([-9, -6, -4, -2, -1, 0, 1, 2, 4, 6, 9]); m = c @ s.R + s.mid; x, z = s.q.x - m[0], s.q.z - m[1]; T = s.th + D
        u, v = (np.cos(T)[:, None] * x + np.sin(T)[:, None] * z).astype(np.float32) + np.float32(c[0]), (-np.sin(T)[:, None] * x + np.cos(T)[:, None] * z).astype(np.float32) + np.float32(c[1])
        e, r, l = s.trial(np.tile(R, (len(D), 1)), f, s.nothing, (u, v)); k = int((l + np.abs(D) * 8).argmin())
        if D[k] and l[k] < l[5] - .5: s.mid = m - s.at(c, T[k]); s.turn(T[k]); s.W = [(R, f, float(e[k]), float(r[k]))]; return True
        return False

    @staticmethod
    def at(c, th): co, si = math.cos(th), math.sin(th); return np.array([c[0] * co - c[1] * si, c[0] * si + c[1] * co])

    def run(s, cands, most=3):
        cur = s.first = s.total()
        for n in range(most):
            rest = s.rest()
            if n and s.hope(rest) < s.pen: break
            more = s.clusters(rest) if n else []; found = False
            for _, w in s.best(list(cands) + more, rest, 3 if n else 2):
                keep = list(s.W); s.W = keep + [w]; c = s.refine() if n else s.refine((1., .5))
                if c < cur - s.pen: cur = c; found = True; break
                s.W = keep
            if not found: break
            if n == 0 and s.W[0][1] != F0 and s.swing(): cur = s.refine()
        for k in reversed(range(len(s.W))):                     # a wing that the later ones made needless
            if len(s.W) < 2: break
            keep = list(s.W); s.W.pop(k); c = s.refine((.5, .25)) if s.total() < cur + 3 * s.pen else 1e9
            if c < cur + .8 * s.pen: cur = c
            else: s.W = keep
        for a, b in [(a, b) for a in range(len(s.W)) for b in range(a)]:     # two that one would do for, such as the halves of a gable
            if a >= len(s.W): continue
            p, q = s.W[a][0], s.W[b][0]; keep = list(s.W); t = s.W = [w for k, w in enumerate(s.W) if k not in (a, b)]; t = s.best([[min(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), max(p[3], q[3])]], s.rest())
            if t: s.W.append(t[0][1]); c = s.refine((.5, .25)) if s.total() < cur + 3 * s.pen else 1e9
            if t and c < cur + .9 * s.pen: cur = c
            else: s.W = keep
        s.join(); return s

    def ridge(s, cands):
        """The best single body with a ridge, for a roof so complicated that a flat one would explain as much."""
        s.W = [w for _, w in sorted((b for f in (G1, G2, H1, H2) for b in s.best(cands, s.nothing, 1, (f,))), key=lambda b: b[0])[:1]]
        if s.W: s.move(0, (1., .5, .25))
        return s.W

    def upright(s, cands):
        """A main body that came out flat although its roof is steep, or as one slope where two do nearly as well, gets a ridge: a box in a street of houses looks wrong. A flat one with a low slope, such as a mobile home, gets one if that explains the survey as well."""
        f = s.W[0][1]; v = s.q.slope[s.q.inside & (s.w > .4 * s.w.max())]; v = v[~np.isnan(v)]
        if f < F0 or f == F0 and (len(v) < 5 or np.median(v) < .08): return
        low = f == F0 and np.median(v) < .2
        if low and (len(s.W) > 1 or (s.W[0][0][1] - s.W[0][0][0]) * (s.W[0][0][3] - s.W[0][0][2]) > 260): return
        keep = list(s.W); cur = s.total(); t = s.best([s.W[0][0], *cands], s.rest(0), 1, (G1, G2) if low else (G1, G2, H1, H2))
        if not t: return
        s.W[0] = t[0][1]
        for k in range(len(s.W)): s.move(k, (.5, .25))
        if s.total() > cur + s.pen * (.4 if low else 3 if f == F0 else 1): s.W = keep

    def missing(s, most=3):
        """Adds a wing where a good part of the building still has no body: its roof is too rough or too small for run(), but a gap in the house looks worse than a rough guess."""
        while 0 < len(s.W) < most:
            H = s.rest(); bare = H < -5e3; m = s.q.inside & ~s.g & bare & (s.q.bottom > 1); i, j = np.floor(s.u - s.u.min()).astype(int) + 1, np.floor(s.v - s.v.min()).astype(int) + 1; g = np.zeros((i.max() + 2, j.max() + 2), bool); g[i, j] = m
            L, n = nd.label(nd.binary_opening(nd.binary_closing(g, np.ones((2, 2))), np.ones((3, 3)))); l = L[i, j] * m; size = np.bincount(l, minlength=2); size[0] = 0; k = l == size.argmax()
            if size.max() < 14 * s.thin: return
            keep, w = list(s.W), s.w; s.w = np.where(k, np.maximum(w, .6 * w.max()), w); b = s.best([[*np.percentile(s.u[k], [2, 98]), *np.percentile(s.v[k], [2, 98])]], H); good = False
            if b: s.W.append(b[0][1]); s.move(len(keep), (.5, .25)); S = s.surface(s.W[-1]); new = (S > -5e3) & bare; good = (np.minimum(np.abs(s.hi - S), np.abs(s.lo - S)) < CAP)[k].mean() > .5 and new.sum() >= 14 * s.thin and s.g[new].mean() < .25 and s.q.inside[new].mean() > .6
            s.w = w
            if not good: s.W = keep; return

    def join(s):
        """Walls that nearly line up become one, and a wing that ends just short of a larger one is drawn out into it."""
        for ax in (0, 2):
            E = []
            for e in sorted((w[0][ax + q], k, ax + q) for k, w in enumerate(s.W) for q in (0, 1)):
                if E and e[0] - E[-1][0][0] < .45: E[-1].append(e)
                else: E.append([e])
            for l in E:
                for _, k, q in l if len(l) > 1 else (): R = list(s.W[k][0]); R[q] = sum(e[0] for e in l) / len(l); s.W[k] = (tuple(R), *s.W[k][1:])
        s.W.sort(key=lambda w: -(w[0][1] - w[0][0]) * (w[0][3] - w[0][2]))
        for k in range(1, len(s.W)):
            for (Q, *_), side in [(w, d) for w in s.W[:k] for d in range(4)]:
                R = list(s.W[k][0]); ax, o = side // 2 * 2, 2 - side // 2 * 2
                if min(R[o + 1], Q[o + 1]) - max(R[o], Q[o]) > .5 * (R[o + 1] - R[o]) and -.3 < (gap := (Q[ax] - R[side]) if side % 2 else (R[side] - Q[ax + 1])) < 1.2: R[side] += (gap + .3) * (1 if side % 2 else -1); s.W[k] = (tuple(R), *s.W[k][1:])
        for k, (R, f, e, r) in enumerate(s.W):
            e2, r2, l = s.trial([R], f, s.rest(k), None, (e, r))
            if l[0] < 1e8: s.W[k] = (R, f, float(e2[0]), float(r2[0]))

    def clusters(s, rest):
        """Rectangles around cells that are roof but not explained yet."""
        m = (s.w > .4) & (np.minimum(np.abs(s.hi - rest), np.abs(s.lo - rest)) > .5)
        if m.sum() < 6: return []
        i, j = (s.u[m] - s.u[m].min()).astype(int), (s.v[m] - s.v[m].min()).astype(int); g = np.zeros((i.max() + 1, j.max() + 1), bool); g[i, j] = True; L, n = nd.label(g); l = L[i, j]; u, v = s.u[m], s.v[m]
        return [[*np.percentile(u[k], [3, 97]), *np.percentile(v[k], [3, 97])] for q in range(1, n + 1) if (k := l == q).sum() >= 6]

    def across(s, w):
        """Metres from the eaves to the ridge."""
        (a, b, c, d), f = w[:2]; return (d - c) / (1 if f in (S0, S1) else 2) if f in (G1, H1, S0, S1) else (b - a) / (1 if f in (S2, S3) else 2)

    def rings(s):
        """[(ring, roof, eaves, rise)], the largest first, corners so that the ridge runs along the first edge and a shed is low there."""
        out = []
        for (a, b, c, d), f, e, r in sorted(s.W, key=lambda w: -(w[0][1] - w[0][0]) * (w[0][3] - w[0][2])):
            q = [[a, c], [b, c], [b, d], [a, d]]; k = {G1: 0, H1: 0, F0: 0, S0: 0, S1: 2, S2: 3, S3: 1, G2: 1, H2: 1}[f]; q = q[k:] + q[:k]
            out.append((ordered(np.array(q) @ s.R + s.mid), (GABLE, GABLE, HIP, HIP, FLAT, SHED, SHED, SHED, SHED)[f], e, r))
        return out


MOVES = np.array([[-1, 0, 0, 0], [1, 0, 0, 0], [0, -1, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 1, 0], [0, 0, 0, -1], [0, 0, 0, 1], [1, 1, 0, 0], [-1, -1, 0, 0], [0, 0, 1, 1], [0, 0, -1, -1], [-1, 1, 0, 0], [0, 0, -1, 1], [1, -1, 0, 0], [0, 0, 1, -1]], np.float32)


def direction(g):
    """Which way the walls run, modulo a quarter turn."""
    d = np.diff(np.asarray(g.exterior.coords), axis=0); return float(np.angle((np.hypot(*d.T) * np.exp(4j * np.arctan2(d[:, 1], d[:, 0]))).sum()) / 4)


def rectangles(g, th, mid, most=24):
    """The largest rectangles inside an outline whose sides lie on its corners, in the frame of a Fit."""
    c, k = math.cos(th), math.sin(th); q = (np.asarray(g.exterior.coords) - mid) @ np.array([[c, -k], [k, c]]); G = shapely.Polygon(q); b = G.bounds
    def lines(a, step=.8):
        r = []
        for x in np.sort(a):
            if not r or x - r[-1] > step: r.append(x)
        return r if len(r) <= 10 else lines(a, 1.5 * step)
    U, V = lines(q[:, 0]), lines(q[:, 1]); whole = [b[0], b[2], b[1], b[3]]
    if min(len(U), len(V)) < 2: return [whole]
    i, j = np.triu_indices(len(U), 1); k, l = np.triu_indices(len(V), 1); U, V = np.array(U), np.array(V); R = np.column_stack([np.repeat(U[i], len(k)), np.repeat(U[j], len(k)), np.tile(V[k], len(i)), np.tile(V[l], len(i))])
    R = R[np.minimum(R[:, 1] - R[:, 0], R[:, 3] - R[:, 2]) > 2]
    if len(R) > 1: H = G.buffer(.6); shapely.prepare(H); R = R[shapely.covers(H, shapely.box(R[:, 0], R[:, 2], R[:, 1], R[:, 3]))]
    R = R[np.argsort(-(R[:, 1] - R[:, 0]) * (R[:, 3] - R[:, 2]))[:most]].tolist(); return R + [whole] if whole not in R else R


def ordered(q):
    """The ring counter-clockwise from above (z points south), its first edge kept where there are four corners."""
    x, z = q.T; return q if (x * np.roll(z, -1) - np.roll(x, -1) * z).sum() < 0 else q[[1, 0, 3, 2]] if len(q) == 4 else q[::-1]


# ---- outlines

def straight(g, th, tol, limit=None):
    """An outline with right angles: short steps and wobbles under `tol` metres go, walls run along `th` or across it. The outline itself, simplified, if it is not that kind of building. At most `limit` corners, 24 unless the building is very large."""
    limit = limit or (24 if g.area < 3000 else 40); c, k = math.cos(th), math.sin(th); R = np.array([[c, k], [-k, c]]); plain = shapely.simplify(shapely.Polygon(g.exterior), tol * .4); more = tol
    while len(plain.exterior.coords) - 1 > limit: more *= 1.3; plain = shapely.simplify(shapely.Polygon(g.exterior), more * .4)
    if plain.geom_type != "Polygon" or not plain.is_valid or plain.area < .8 * g.area: plain = shapely.convex_hull(g)
    q = np.asarray(shapely.simplify(shapely.Polygon(g.exterior), tol * .3).exterior.coords) @ R.T; d = np.diff(q, axis=0); L = np.hypot(*d.T); flat = np.abs(d[:, 1]) < np.abs(d[:, 0])       # walls along u: their v matters
    if (L * (np.minimum(*np.abs(d.T)) > .42 * np.maximum(*np.abs(d.T)))).sum() > .2 * L.sum(): return plain
    m = (q[1:] + q[:-1]) / 2; E = [[bool(f), float(p[1] if f else p[0]), float(l)] for f, p, l in zip(flat, m, L) if l > 1e-6]      # [along u?, where, how long]
    def merge(E):
        out = []
        for e in E:
            if out and out[-1][0] == e[0]: o = out[-1]; n = o[2] + e[2]; o[1] = (o[1] * o[2] + e[1] * e[2]) / n; o[2] = n
            else: out.append(list(e))
        while len(out) > 1 and out[0][0] == out[-1][0]: o = out.pop(); f = out[0]; n = o[2] + f[2]; f[1] = (o[1] * o[2] + f[1] * f[2]) / n; f[2] = n
        return out
    E = merge(E)
    while len(E) > 4:                                           # length of a wall = distance of the two it stands between
        n = len(E); l = [abs(E[(i + 1) % n][1] - E[i - 1][1]) for i in range(n)]; i = int(np.argmin(l))
        if l[i] >= tol and n <= limit: break
        E.pop(i); E = merge(E)
    if len(E) < 4 or len(E) % 2: return plain
    P = np.array([(E[i - 1][1], E[i][1]) if E[i][0] else (E[i][1], E[i - 1][1]) for i in range(len(E))]) @ R; p = shapely.Polygon(P)
    return p if p.is_valid and p.intersection(g).area > .86 * p.union(g).area else plain


def mode(x):
    """The height that most of the cells have."""
    b = np.arange(x.min() - 1, x.max() + 1.25, .25); n = np.convolve(np.histogram(x, b)[0], np.ones(6), "same"); c = b[n.argmax()] + .125; return float(np.median(x[np.abs(x - c) < .9]))


def levels(block, g, th, most):
    """A flat building as [(outline, height above sea level)]: the whole of it at its lower level, and on top of that the parts that are higher: towers, gyms, stages. Then: share of the roof that lies within CAP of it, and how steep the roof is in truth."""
    c, k = math.cos(th), math.sin(th); R = np.array([[c, k], [-k, c]]); q = np.asarray(g.exterior.coords) @ R.T; (u0, v0), (u1, v1) = np.floor(q.min(0)), np.ceil(q.max(0)); V, U = np.mgrid[v0 + .5:v1, u0 + .5:u1]; p = np.column_stack([U.ravel(), V.ravel()]) @ R; inn = shapely.contains_xy(g, p[:, 0], p[:, 1]).reshape(U.shape)
    r, w = np.clip((p[:, 1] + SHIFT[1] - block.z0).astype(int), 0, block.shape[0] - 1), np.clip((p[:, 0] + SHIFT[0] - block.x0).astype(int), 0, block.shape[1] - 1); t = block.top[r, w].reshape(U.shape); h = (t + block.ground[r, w].reshape(U.shape).astype(np.float64)) * .01
    many = box3(block.several[r, w].reshape(U.shape).astype(np.float32)) / np.maximum(box3(block.above[r, w].reshape(U.shape).astype(np.float32)), .1); good = inn & (t > TALL * 100) & (many < .6)
    if good.sum() < 12: return None, 0., 0.
    near = nd.distance_transform_edt(~good, return_distances=False, return_indices=True); h = nd.median_filter(h[tuple(near)], 3); m = box3(h); rough = np.sqrt(np.maximum(box3(h * h) - m * m - (nd.correlate(h, SLOPE) ** 2 + nd.correlate(h, SLOPE.T) ** 2) * (2 / 3), 0)); A = inn.sum(); tall = inn & good
    def parts(m, least):
        """Connected pieces of one height, seen by the survey and not only filled in from beside: no crane, no steam, no crown of a tree."""
        L, n = nd.label(nd.binary_opening(m, np.ones((3, 3)))); size = np.bincount(L.ravel()); P = [L == i for i in range(1, n + 1) if size[i] >= least]; return [p for p in P if good[p].mean() > .55 and ((np.abs(h[p] - mode(h[p])) < 1.5).mean() > .5 or np.median(rough[p]) < .3)]
    def split(m, e, deep=0):
        """Areas of one height each: what differs by more than 2 m from most of m comes off and is split in turn, what stays may fall apart."""
        off = [p for s in (m & (h < e - 2), m & (h > e + 2)) for p in parts(s, least)] if deep < 6 else []
        if not off: return [(m, e)]
        L, n = nd.label(nd.binary_opening(m & ~np.any(off, 0), np.ones((3, 3)))); return [(p, mode(h[p])) for i in range(1, n + 1) if (p := L == i).sum() >= least] + [q for p in off for q in split(p, mode(h[p]), deep + 1)]
    least = max(40, min(.04 * A, 500)); main = mode(h[tall]); P = split(inn, main); base = min(e for _, e in P); H = np.where(inn, base, -1e4); B = [(None, base)]
    for m, e in sorted((p for p in P if p[1] > base + 1.5), key=lambda p: -p[0].sum() * (p[1] - base))[:most - 1]:
        s = max(shapely.get_parts(shapely.union_all(shapely.box(u0 + (j := np.nonzero(m))[1], v0 + j[0], u0 + j[1] + 1, v0 + j[0] + 1))), key=lambda p: p.area); box = shapely.box(*s.bounds); m = nd.binary_fill_holes(m)
        if m.sum() < .8 * box.area: box = straight(shapely.Polygon(s.exterior), 0., 2.5, 12 if m.sum() < 600 else 20 if m.sum() < 3000 else 40)
        on = shapely.contains_xy(box, U.ravel(), V.ravel()).reshape(U.shape)
        if box.area < 30 or (on & m).sum() < .7 * (on | m).sum(): continue                  # no plain shape: rows of glass houses, for instance
        H = np.where(on, np.maximum(H, e), H); B.append((shapely.Polygon(np.asarray(box.exterior.coords) @ R), e))
    B[1:] = sorted(B[1:], key=lambda b: -b[0].area)
    k = np.abs(h - H) < 1.5; k = nd.binary_erosion(k & tall, np.ones((3, 3))); gz, gx = np.gradient(nd.uniform_filter(h, 5)); share, plain = (float((np.abs(h - q) < CAP)[tall].mean()) for q in (H, main))
    if plain > share: B, share = [(None, main)], plain          # a large part had no plain shape
    return B, share, float(np.median(np.hypot(gx, gz)[k])) if k.sum() > 20 else 0.


def nudge(block, g, th=None):
    """How far (east, south) an outline has to move so that it lies on its roof, up to 3 m."""
    d = np.arange(-3, 4); D = np.stack(np.meshgrid(d, d, indexing="ij"), -1).reshape(-1, 2); b = g.bounds; X, Z = np.meshgrid(np.arange(b[0] + .5, b[2]), np.arange(b[1] + .5, b[3])); s = shapely.contains_xy(g, X, Z); p = np.column_stack([X[s], Z[s]]); p = p[::len(p) // 400 + 1]
    r = shapely.get_exterior_ring(g.buffer(1, quad_segs=1)); m = max(min(int(r.length), 400), 8); e = shapely.get_coordinates(shapely.line_interpolate_point(r, np.arange(m) * r.length / m))
    def tall(p): q = p[None] + D[:, None] + SHIFT - (block.x0, block.z0); return (block.top[np.clip(q[..., 1], 0, block.shape[0] - 1).astype(int), np.clip(q[..., 0], 0, block.shape[1] - 1).astype(int)] > TALL * 100).mean(1)
    S = tall(p) - tall(e) - .012 * np.hypot(*D.T); k = int(S.argmax()); return D[k] if S[k] > S[24] + .04 else D[24]


def cone(q, g, most=1e9):
    """A round building or a pyramid: eaves and rise (`most` metres) if everything goes up to the middle of the ring, and the share of roof cells this explains."""
    c = np.asarray(g.exterior.coords); c = c if shapely.is_ccw(g.exterior) else c[::-1]; m = c[:-1].mean(0); d = np.diff(c, axis=0); n = np.column_stack([d[:, 1], -d[:, 0]]) / np.hypot(*d.T)[:, None]; k = q.inside & (q.w > .1); h = q.hi[k]
    if k.sum() < 12: return 0., 0., 0.
    p = 1 - ((np.column_stack([q.x[k], q.z[k]]) - m) @ n.T / np.maximum(((c[:-1] - m) * n).sum(1), .3)).max(1); W = np.ones(len(h))
    for _ in range(6): n = W.sum(); mp, mh = (W * p).sum() / n, (W * h).sum() / n; r = (W * (p - mp) * (h - mh)).sum() / ((W * (p - mp) ** 2).sum() + 1e-3); e = mh - r * mp; W = 1 / (1 + ((h - e - r * p) / .3) ** 2)
    if r > most: r = most; e = np.median(h - r * p)
    return float(e), float(r), float((np.abs(h - e - r * p) < CAP).mean())


def tank(q):
    """(ring, radius, height over which it was seen) if something round and high stands there: a silo, a tank, a water tower. The neural networks drew mostly squares around these. None otherwise; a square house reaches further out at its corners than a circle of its size."""
    k = q.inside & ~q.open; high = .7 * np.percentile(q.top[k], 80); k = q.top > high; n = k.sum()          # not the trees and sheds beside it
    if high < 6.3 or not 40 <= n <= 6000: return None
    x, z = q.x[k], q.z[k]; r = math.sqrt(n / math.pi); m = np.array([x.mean(), z.mean()])
    for _ in range(3):
        i = np.hypot(x - m[0], z - m[1]) < r * 1.15
        if i.sum() < 40: return None
        m = np.array([x[i].mean(), z[i].mean()]); r = math.sqrt(i.sum() / math.pi)
    d = np.hypot(x - m[0], z - m[1]); i = d < r; near = (np.hypot(q.x - m[0], q.z - m[1]) < r).sum(); same = i.sum() / (n + near - i.sum()); t = np.linspace(0, 2 * math.pi, 13)[:-1]
    return (ordered(m + r * 1.02 * np.column_stack([np.cos(t), np.sin(t)])), r, high) if same > (.86 if high > 11 else .93) and np.percentile(d, 97) < 1.13 * r and q.calm[k][i].mean() > .45 else None


def model(bodies, x, z):
    """Height above sea level of the roofs at points, nan beside them."""
    H = np.full(len(x), np.nan)
    for ring, f, e, r in bodies:
        a, u, v = ring[0], ring[1] - ring[0], ring[-1] - ring[0]; L, w = math.hypot(*u), math.hypot(*v); s, t = ((x - a[0]) * u[0] + (z - a[1]) * u[1]) / L, ((x - a[0]) * v[0] + (z - a[1]) * v[1]) / w
        if f in (GABLE, HIP, SHED): on = np.minimum(np.minimum(s, L - s), np.minimum(t, w - t)) > -OVER; p = t / w if f == SHED else np.minimum(t, w - t) * 2 / w; p = np.minimum(np.minimum(p, np.minimum(s, L - s) * 2 / w), 1) if f == HIP else p
        else: on = shapely.contains_xy(shapely.Polygon(ring), x, z); p = 0. if f == FLAT else 1 - np.hypot(x - ring[:, 0].mean(), z - ring[:, 1].mean()) / np.hypot(*(ring - ring.mean(0)).T).mean()
        H = np.fmax(H, np.where(on, e + r * p, np.nan))
    return H


def residual(q, bodies):
    """How well the bodies agree with the survey over the roof cells of the outline: median distance (m), share within CAP, share that no body covers, and mean difference of the rest (survey minus model)."""
    k = q.inside & (q.w > .4)
    if k.sum() < 5: return None
    H = model(bodies, q.x[k], q.z[k]); a, b = q.hi[k] - H, q.lo[k] - H; d = np.where(np.abs(b) < np.abs(a), b, a); on = ~np.isnan(d); return (float(np.median(np.abs(d[on]))), float((np.abs(d[on]) < CAP).sum() / k.sum()), float(1 - on.mean()), float(np.clip(d[on], -3, 3).mean())) if on.any() else None


def calm(q, ring):
    """Share of the cells in a ring that are smooth like a roof."""
    k = shapely.contains_xy(shapely.Polygon(ring), q.x, q.z) & ~q.open; return float(q.calm[k].mean()) if k.any() else 0.


def roof(block, g, others=(), more=()):
    """How the building with outline g looks in the survey: dict(bodies = [(ring, roof, eaves above sea level, rise)], ...) or a word that says why there is none. `others` = its neighbours, `more` = parts that may belong to it."""
    q = every = block.cells(shapely.union_all([g, *more]) if more else g, others); done = lambda bodies, fit: dict(out, bodies=bodies, fit=fit, off=residual(every, bodies), calm=[calm(every, b[0]) for b in bodies])
    if q is None or q.inside.sum() < 6: return "no survey"
    if more:                                                    # a part counts if there is a roof on most of it
        more = [p for p in more if (k := shapely.contains_xy(p, q.x, q.z)).any() and (q.w[k] > .4).mean() > .6]
        if more: g = single(np.array([shapely.union_all([g, *more]).buffer(1, join_style="mitre").buffer(-1, join_style="mitre")]))[0]
        q.inside = shapely.contains_xy(g, q.x, q.z)
    i = q.inside; up = i & ~q.open; tall = up.sum() / i.sum()                                          # what stands inside the outline, how much of it is smooth like a roof, and through how much of it the laser saw the ground
    if tall < .3: return "nothing"
    out = dict(outline=g, tall=float(tall), like=float((q.w[up] > .9).mean()), through=float((q.bottom[up] < 1).mean()))
    if out["like"] < .06 and out["through"] > .45: return "trees"
    if disc := tank(q):
        ring, r, high = disc; u = q.take(q.top > high); u.inside[:] = True; e, r, s = cone(u, shapely.Polygon(ring), .5 * r); return done([(ring, CONE, e, max(r, 0.))], s)      # the domes of water towers become flat cones
    th = direction(g); large = g.area > BIG; n = len(q); flat, share, steep = None, 0., 0.; wings = 5 if large else 3
    if large or len(g.exterior.coords) != 5:
        if large and not any(o.distance(g) < 1 for o in others): g = shapely.affinity.translate(g, *nudge(block, g))
        g = straight(g, th, 1.) if len(g.exterior.coords) > 5 else g; B, share, steep = levels(block, g, th, 7 if g.area > 10000 else 5 if g.area > 1500 else 3)
        if B: flat = [(ordered(np.asarray((p or g).exterior.coords)[:-1]), FLAT, e, 0.) for p, e in B]
    if len(g.exterior.coords) > 6 and g.area > .95 * shapely.convex_hull(g).area:
        e, r, s = cone(q, g)
        if s > max(.7, share + .1) and r > 1: return done([(ordered(np.asarray(g.exterior.coords)[:-1]), CONE, e, r)], s)
    if large and share > .8 and steep < STEEP: return done(flat, share)
    most = 500 if large else 450; k = max(n / most, 1)
    if n > most: q = q.take(np.sort(np.random.default_rng(1).permutation(n)[:most])); q.w = q.w * k
    f = Fit(q, th, 6 + .02 * g.area, k); f.run(rectangles(g, f.th, f.mid) + [r for p in more for r in rectangles(p, f.th, f.mid, 3)], wings)
    if large and f.total() > .35 * f.first:                     # one roof over everything explains little of wings around a yard: start from the edges
        s = Fit(q, th, 6 + .006 * g.area, k); s.run([r for a, b, c, d in rectangles(g, s.th, s.mid, 3) for w in (8, 11, 14, 19, 25) for r in ((a, b, c, c + w), (a, b, d - w, d), (a, a + w, c, d), (b - w, b, c, d))], wings); s.missing(wings)
        if s.W and s.total() < min(.8 * f.total(), f.total() - f.pen): f = s
    fit = f.explained(); pitched = any(w[1] != F0 and w[3] > PITCH * f.across(w) for w in f.W)
    if flat:
        if large: use = not f.W or share > fit + (-.1 if not pitched else .02 if steep < STEEP else .15) or not pitched and share > .5 and max(e for _, e in B) > q.base.min() + 25
        else: H = np.max([np.where(shapely.contains_xy(p or g, f.q.x, f.q.z), e, -1e4) for p, e in B], 0); use = not f.W or f.left(H) + f.pen * (len(B) + .15 * (len(flat[0][0]) - 4)) < f.total() + f.pen * len(f.W)
        if use and (share > .5 and steep < 2 * STEEP or share > .7 or g.area > 2 * BIG or not f.ridge(rectangles(g, f.th, f.mid))): return done(flat, share)
    if f.W: f.upright(rectangles(g, f.th, f.mid)); f.missing(wings)
    fit = f.explained()
    if fit < .5 and out["through"] < .35 and not large:         # a crown hides the roof, but the laser did not reach the ground, and its lowest returns show what stopped it
        u = q.take(slice(None)); u.hi, u.w, u.slope = u.lo, u.under * k, np.full(len(u), np.nan); s = Fit(u, th, 4 + .02 * g.area, k); R = rectangles(g, s.th, s.mid); s.run(R)
        if s.W or s.ridge(R): s.missing()
        if (low := s.explained()) > max(.4, fit + .1): f, fit = s, low
    if not f.W or out["like"] < .2 and out["through"] > .5 and fit < .7: return "trees"
    B = f.rings()
    if large:                                                   # nobody looked further out than REACH: a flat rectangle ends where the outline does
        edge = g.buffer(1., join_style="mitre")
        for i, (r, form, e, _) in enumerate(B):
            p = max((q for q in shapely.get_parts(shapely.Polygon(r).intersection(edge)) if q.geom_type == "Polygon"), key=lambda q: q.area, default=None)
            if form == FLAT and p and 30 < p.area < .93 * shapely.Polygon(r).area: B[i] = (ordered(np.asarray(straight(p, f.th, 1., 16).exterior.coords)[:-1]), FLAT, e, 0.)
    U = shapely.union_all([shapely.Polygon(b[0]) for b in B])
    bare = f.g[shapely.contains_xy(U, f.q.x, f.q.z)].mean()
    if large and flat and (U.difference(g.buffer(2.5)).area > .35 * g.area and bare > .1 or share > fit - .05 and bare > .25): return done(flat, share)      # a roof over the yard of an angled building
    if large:                                                   # what the wings leave free gets flat roofs, each as high as the survey has it there
        for p in sorted(shapely.get_parts(g.difference(U).buffer(-1.5, join_style="mitre").buffer(1.5, join_style="mitre")), key=lambda p: -p.area)[:4]:
            m = shapely.contains_xy(p, f.q.x, f.q.z); there = m & ~f.g; up = there & (f.w > .4 * f.w.max())
            if p.area < max(30, .05 * g.area) or there.sum() < max(.6 * m.sum(), 6): continue
            if up.sum() > .3 * there.sum(): e = mode(f.hi[up])
            elif (low := there & (f.q.bottom > TALL)).sum() > 5: e = min(np.percentile(f.lo[low], 40), max(b[2] + b[3] for b in B))      # under a crown: the lowest returns, no higher than the wings
            else: continue
            B.append((ordered(np.asarray(straight(p, f.th, 1., 16).exterior.coords)[:-1]), FLAT, float(e), 0.))
    return done(B, fit)


def around(i, tree, G, reach=REACH): return [G[k] for k in tree.query(G[i], predicate="dwithin", distance=reach) if k != i]


def guess(g):
    """Bodies for a building the survey does not know: the largest rectangles of its outline, ridge along the long side. Heights come later, from the neighbours."""
    if g.area > 2 * BIG: return [(ordered(np.asarray(straight(g, direction(g), 1.).exterior.coords)[:-1]), FLAT)]
    th, m = direction(g), np.array(g.centroid.coords[0]); g = straight(g, th, 1.5, 12) if len(g.exterior.coords) > 7 else g; R = sorted(rectangles(g, th, m), key=lambda r: -(r[1] - r[0]) * (r[3] - r[2])); c, k = math.cos(th), math.sin(th); T = np.array([[c, k], [-k, c]]); left = shapely.Polygon((np.asarray(g.exterior.coords) - m) @ T.T).buffer(0); out = []; full = left.area
    good = [r for r in R if left.intersection(box := shapely.box(r[0], r[2], r[1], r[3])).area > .8 * box.area]     # not the whole extent of an angled house
    for a, b, p, q in good or R:
        box = shapely.box(a, p, b, q); x = left.intersection(box).area
        if out and x < max(.12 * full, 10) or x < .6 * box.area and out: continue
        left = left.difference(box); s = OVER; a, b, p, q = a + s, b - s, p + s, q - s; z = [[a, p], [b, p], [b, q], [a, q]] if b - a >= q - p else [[b, p], [b, q], [a, q], [a, p]]; out.append((ordered(np.array(z) @ T + m), GABLE))
        if len(out) == 3: break
    return out


# ---- the whole county

def job(a):
    """Every building of one square of tiles: (index, outcome) with the ground under each body."""
    rect, idx = a; B = Block(rect[0] - 80, rect[1] - 80, rect[2] + 80, rect[3] + 80); f = PARTS / f"{int(rect[0])}_{int(rect[1])}.pkl"; out = []
    for i in idx.tolist():
        g = G[i]; r = roof(B, g, around(i, TREE, G), REC[i]["more"]); r = r if isinstance(r, dict) else dict(why=r)
        out.append((i, dict(r, floor=[B.floor(b[0]) for b in r.get("bodies", ())])))
    tmp = f.with_suffix(".part"); pickle.dump(out, open(tmp, "wb")); tmp.replace(f); return len(out)


def boot(g, rec):
    global G, REC, TREE
    G, REC, TREE = g, rec, shapely.STRtree(g)


# ---- the finished list

OUT = CACHE / "survey" / "houses.npz"
FIRST = 12_000_000                      # BUILD_IDs below this are the first batch that Oak Ridge drew: in photos none of 52 without a roof in the survey was a building. Later batches come from newer pictures than the survey: 49 of 51 were
BEFORE = 545_000_000                    # ways of OpenStreetMap below this id were drawn before December 2017: if the survey has nothing there, the building was gone by then
MEASURED, OPEN_GROUND, UNDER_TREES, NO_SURVEY, BOTH, POOR, LARGER, ON_ROAD, TAGGED = (1 << k for k in range(9))      # bits of `flags`, explained in saved()
WHY = {"nothing": OPEN_GROUND, "trees": UNDER_TREES, "no survey": NO_SURVEY, "crown": UNDER_TREES}      # crown: a small part of the roof was seen beside the tree, so there is a building
CELL = 120.                             # metres: squares by which the list is sorted
SMALL = {"garage", "shed", "garages", "hut", "greenhouse", "toilets"}; HOMES = {"house", "residential", "detached", "duplex", "terrace", "semidetached_house", "static_caravan", "cabin", "farm", "bungalow"} | SMALL
BARNS = {"barn", "farm_auxiliary", "cowshed", "stable", "outbuilding"}; WORKS = {"industrial", "warehouse", "manufacture", "hangar", "service"} | BARNS


LATER = {"Warner Building": 58, "Hyatt Place": 45, "Canopy by Hilton": 40, "Residence Inn": 40, "Celebration Cinema": 18, "Studio Park(ing)": 20}      # downtown buildings younger than the survey: height in metres as in dress.py; the last two are estimates


def number(s):
    """Metres, or storeys, from a tag; 0 if it says nothing useful."""
    try: s = str(s).strip().lower().replace("'", "ft"); return float(s[:-2].strip()) * .3048 if s.endswith("ft") else float(s[:-1].strip() if s.endswith("m") else s)
    except ValueError: return 0.


def grounded(o, tags, area):
    """The outcome of roof() without bodies that sit on the crown of a tree beside or over a small house: high up and rough, or higher than anything so narrow is built and well above the other parts."""
    if "why" in o or area > 400 or tags.get("name") or tags.get("height") or tags.get("building", "yes") not in {"yes", *HOMES}: return o
    wide = lambda q: min(math.hypot(*(q[1] - q[0])), math.hypot(*(q[2] - q[1]))) if len(q) == 4 else min(math.sqrt((p := shapely.Polygon(q)).area), 4 * p.area / p.length)
    B = [(e - z, r, wide(q), c, f == CONE) for (q, f, e, r), z, c in zip(o["bodies"], o["floor"], o["calm"])]; rough = [h > 8 and c < .3 or h > 6 and c < .12 and o["fit"] < .5 for h, _, _, c, _ in B]
    slim = [not disc and h > max(8.5, 1.3 * w + 2.5) for h, _, w, _, disc in B]; rest = max((h + r for (h, r, *_), s, t in zip(B, slim, rough) if not (s or t)), default=0)
    k = [i for i, (h, _, w, _, _) in enumerate(B) if not (rough[i] or slim[i] and (h > rest + 2 if rest else h > 1.6 * w + 3 and area < 200))]
    if len(k) == len(B): return o
    a = [shapely.Polygon(b[0]).area for b in o["bodies"]]; return dict(why="trees") if not k else dict(why="crown") if sum(a[i] for i in k) < .5 * sum(a) else dict(o, bodies=[o["bodies"][i] for i in k], floor=[o["floor"][i] for i in k])


def exists(rec, why, area, C):
    """Why each outline is left out, or "" if it stays."""
    n = len(rec); source, id_, both = (np.array([r[k] if k != "both" else r["source"] == 0 and r["fema"] > 0 for r in rec]) for k in ("source", "fema", "both")); un = np.isin(why, ("nothing", "trees", "no survey")); out = np.full(n, "", object)
    out[why == ""] = "outside the map"; first = (source == 1) & (id_ < FIRST)
    out[first & (why == "nothing")] = "FEMA's first batch, open ground"; out[first & (why == "trees")] = "FEMA's first batch, only trees"; out[first & (why == "no survey")] = "FEMA's first batch, beyond the survey"
    old = np.array([0 < r["osm"] < BEFORE for r in rec]); out[old & ~both & (why == "nothing")] = "mapped before the survey, which has open ground there"
    out[(source == 0) & ~both & (why == "trees") & (area < 70)] = "small, only in OSM, the laser saw the ground through the trees"
    changed = np.flatnonzero(un & (out == "") & (source < 2)); nga = np.flatnonzero(un & (source == 2) & (why != "no survey")); near = cKDTree(C[changed]).query_ball_point(C[nga], 60, return_length=True) if len(changed) and len(nga) else np.zeros(len(nga)); out[nga[near < 2]] = "NGA, no roof in the survey and nothing new around it"
    return out


def trailer(b, tags):
    """A flat box as wide, long and high (4.1 m) as the law allows a semi-trailer to be; mobile homes are lower or wider."""
    q, f, e = b[0][:3]
    if len(b) > 1 or f != FLAT or len(q) != 4 or tags.get("building", "yes") != "yes" or not 4.07 < e < 4.45: return False
    w, l = sorted(math.hypot(*(q[k + 1] - q[k])) for k in (0, 1)); return w < 3.7 and 6 < l < 17.5


def doubles(B, seen):
    """Takes away bodies that lie for more than half under one of another building: two outlines have found the same roof. The measured and the larger building keep theirs, and so does a house that stands out by 2 m over the flat roof next door whose outline runs through it."""
    L = [(i, k) for i, b in enumerate(B) for k in range(len(b))]; i = np.array([q[0] for q in L]); P = np.array([shapely.Polygon(B[i][k][0]) for i, k in L], object); a = shapely.area(P); rank = seen * 1e6 + np.bincount(i, a); p, q, x = overlaps(P, P); top = np.array([B[i][k][4] + B[i][k][2] + B[i][k][3] for i, k in L]); k = (i[p] != i[q]) & (x > .5 * a[p]) & ~(top[p] > top[q] + 2); gone = np.zeros(len(L), bool)
    for u, v, both in sorted(zip(p[k].tolist(), q[k].tolist(), (x > .5 * a[q])[k].tolist()), key=lambda s: a[s[0]]):
        if not gone[v] and (not both or (rank[i[u]], i[u]) < (rank[i[v]], i[v])): gone[u] = True
    for u in sorted(np.flatnonzero(gone).tolist(), reverse=True): B[L[u][0]].pop(L[u][1])
    log(f"{gone.sum()} bodies lay under those of another building")


def borrow(want, have, C, area, eave, pitch, hip):
    """Eaves, pitch (rise to half width, 0 = flat) and hipped? of buildings as the nine measured ones have it that are most alike in place and size."""
    F = np.column_stack([C / 400, np.log(area) * 2.5]); j = have[cKDTree(F[have]).query(F[want], 9)[1]]; up = pitch[j] > 0; p = np.where(up, pitch[j], np.nan); some = up.any(1); mid = np.zeros(len(want)); mid[some] = np.nanmedian(p[some], 1)
    return np.median(eave[j], 1), np.where(up.mean(1) > .5, mid, 0), hip[j].sum(1) > up.sum(1) / 2


def metal(g, grids):
    """Median brightness of a roof in the survey's laser light, and how much it varies: sheet metal is bright and streaky."""
    top, n, bright = grids; b = g.bounds; q = g.buffer(-1); X, Z = np.meshgrid(np.arange(math.floor(b[0]) + .5, b[2]), np.arange(math.floor(b[1]) + .5, b[3])); s = shapely.contains_xy(g if q.is_empty else q, X, Z)
    r, c = (np.clip((v[s] + d - o).astype(int), 0, m - 1) for v, d, o, m in ((Z, SHIFT[1], WZ0, top.shape[0]), (X, SHIFT[0], WX0, top.shape[1]))); v = bright[r, c][(n[r, c] > 0) & (top[r, c] > TALL * 100)]; return (float(np.median(v)), float(v.std())) if len(v) > 8 else (0., 0.)


def kinds(G, rec, area, C, eave, pitch, top, single, round_):
    """0 house, 1 commercial, 2 industrial or barn, 3 tower. A barn without a tag is a large building among fields for which four of eight signs speak: far from the road, a plain rectangle, one body, a low pitch, large, a farmer's lot, a bright roof, a streaky one. Round and untagged is a silo or a tank; a low box up to 6 m wide and 9 to 26 m long is a mobile home."""
    d = np.array([-150., 0, 150]); d = np.stack(np.meshgrid(d, d), -1).reshape(-1, 2); q = C[:, None] + d; farm = np.isin(nlcd_at(q[..., 0], q[..., 1]), (81, 82)).mean(1); out = np.zeros(len(rec), np.uint8)
    x, at = (np.load(CACHE / "county" / f"{k}.npy") for k in ("x", "e_at")); s = np.ones(len(x), bool); s[at[1:] - 1] = False; s = np.flatnonzero(s); roads = shapely.STRtree(shapely.linestrings(np.stack([x[s], x[s + 1]], 1))); far = np.zeros(len(rec)); i, l = roads.query_nearest(shapely.points(C), return_distance=True, all_matches=False); far[i[0]] = l
    grids = [np.load(grid.OUT / f"{k}.npy", mmap_mode="r") for k in ("top", "n", "bright")]; short, long = width(G); slim = (short < 6.2) & (long > 9) & (long < 26) & (top < 5.2)
    for i, r in enumerate(rec):
        t, use, a = r["tags"].get("building", "yes"), r["use"].get("OCC_CLS"), area[i]; plain = t == "yes"; home = use in ("Residential", None, "Agriculture", "Unclassified")
        if t in HOMES: k = 0
        elif t in WORKS: k = 2
        elif t == "apartments": k = 0 if pitch[i] and eave[i] < 10 else 1
        elif not plain: k = 1
        elif use == "Industrial": k = 2 if a > 150 else 0
        elif home: k = 1 if a > 600 and not pitch[i] else 0
        else: k = 0 if a < 260 and (pitch[i] or slim[i]) else 1   # FEMA calls flats and mobile homes "Commercial" too
        if plain and home and farm[i] > .2 and a > 100 and not r["tags"].get("name"):
            signs = (far[i] > 55) + (shapely.get_num_coordinates(G[i]) == 5) + bool(single[i]) + (pitch[i] < .37) + (a > 330) + (use == "Agriculture")
            if 2 <= signs < 4: m = metal(G[i], grids); signs += (m[0] > 60) + (m[1] > 13)
            if signs >= 4: k = 2
        out[i] = 2 if round_[i] and plain else 3 if top[i] > 38 else k
    return out


def finish():
    """Everything measured so far, decided, completed, sorted and saved."""
    G, rec, lost = pickle.load(open(WORK / "outlines.pkl", "rb")); n = len(G); C, A = shapely.get_coordinates(shapely.centroid(G)), shapely.area(G); got = [None] * n
    for f in PARTS.glob("*.pkl"):
        for i, o in pickle.load(open(f, "rb")): got[i] = grounded(o, rec[i]["tags"], A[i])
    why = np.array(["" if o is None else o["why"] if "why" in o else "trees" if o["fit"] < .4 and o["like"] < .1 and a < 400 else "measured" for o, a in zip(got, A)], object); gone = exists(rec, why, A, C); keep = np.flatnonzero(gone == ""); log(f"{n} outlines, {len(keep)} stay; {dict(Counter(why[keep]))}")
    lost = [*lost, *((g, "OSM" if r["source"] == 0 else "FEMA", *c, a) for g, r, c, a in zip(gone, rec, C, A) if g)]
    G, C, A, why = G[keep], C[keep], A[keep], why[keep]; rec, got = [rec[i] for i in keep], [got[i] for i in keep]; n = len(G); B = [None] * n; eave, pitch, top, fit = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, np.float32); hip = np.zeros(n, bool); flags = np.array([WHY.get(w, MEASURED) for w in why]); seen = why == "measured"
    half = lambda q: min(math.hypot(*(q[1] - q[0])), math.hypot(*(q[2] - q[1]))) / 2
    def whole(q):                                               # a ring that touches itself in a corner keeps its larger part
        p = shapely.Polygon(q.astype(np.float32)); return q if p.is_valid else ordered(np.asarray(max((g for g in shapely.get_parts(shapely.make_valid(p)) if g.geom_type == "Polygon"), key=lambda g: g.area).exterior.coords)[:-1])
    def look(i):
        B[i] = [(whole(q) if len(q) > 4 else q, *b) for q, *b in B[i]]
        B[i] = sorted(((np.roll(q, -1, 0) if r == HIP and math.hypot(*(q[1] - q[0])) < math.hypot(*(q[2] - q[1])) else q, r, *b) for q, r, *b in B[i]), key=lambda b: -shapely.Polygon(b[0]).area); b = B[i][0]; eave[i], pitch[i], hip[i], top[i] = b[2], b[3] / half(b[0]) if b[1] in (GABLE, HIP, SHED) else 0, b[1] == HIP, max(q[2] for q in B[i])
    for i in np.flatnonzero(seen).tolist(): o = got[i]; B[i] = [(q, f, max(e - z, 2.), r, z) for (q, f, e, r), z in zip(o["bodies"], o["floor"])]; fit[i] = o["fit"]; look(i)
    tag = [(number(r["tags"].get("height", 0)), number(r["tags"].get("building:levels", 0)), next((h for q, h in LATER.items() if q in r["tags"].get("name", "")), 0) if a > 300 and math.hypot(*c) < 2500 else 0) for r, a, c in zip(rec, A, C)]
    old = np.array([s and max(k, h, 3 * l) > 1.6 * t + 3 for (h, l, k), t, s in zip(tag, top, seen)], bool); seen &= ~old; flags[old] = OPEN_GROUND; fit[old] = 0; log(f"{old.sum()} measured buildings are far lower than their tag says: built anew since: {[(rec[i]['osm'], round(float(top[i]), 1), tag[i]) for i in np.flatnonzero(old)[:40]]}")
    un = np.flatnonzero(~seen); e, p, h = borrow(un, np.flatnonzero(seen & (fit > .6)), C, A, eave, pitch, hip)
    for i, e, p, h in zip(un.tolist(), e.tolist(), p.tolist(), h.tolist()):
        S = guess(G[i]); high, storeys, known = tag[i]; flat = p == 0 or A[i] > 2 * BIG; th = direction(G[i])
        if high or storeys or known: flags[i] |= TAGGED; e = known or (high - (0 if flat else p * half(S[0][0])) if high else 3.3 * storeys + 2 if flat else 2.7 * storeys + 1); e = max(e, 2.4)      # storeys as the measured ones with that tag have it
        B[i] = [(ordered(np.asarray(straight(G[i], th, 1.).exterior.coords)[:-1]), FLAT, e, 0., np.nan)] if flat else [(q, HIP if h else GABLE, e * (.9 if k else 1), p * half(q), np.nan) for k, (q, _) in enumerate(S)]; look(i)
    truck = [s and trailer(b, r["tags"]) for b, r, s in zip(B, rec, seen)]; B = [[] if q else b for q, b in zip(truck, B)]
    doubles(B, seen); k = np.array([len(b) > 0 for b in B]); lost += [("a parked trailer" if truck[i] else "the same roof as another one", "OSM" if r["source"] == 0 else "FEMA", *c, a) for i, (r, c, a, q) in enumerate(zip(rec, C, A, k)) if not q]
    if not k.all(): k = np.flatnonzero(k); G, C, A, seen, eave, pitch, top, fit, flags = (v[k] for v in (G, C, A, seen, eave, pitch, top, fit, flags)); rec, B, n = [rec[i] for i in k], [B[i] for i in k], len(k)
    for (w, of), k in sorted(Counter((l[0], l[1]) for l in lost).items()): log(f"  left out: {of}, {w}: {k}")
    flags |= np.array([(BOTH if r["source"] == 0 and r["fema"] else 0) | (LARGER if r["more"] else 0) | (ON_ROAD if r["road"] >= .1 else 0) for r in rec]) | np.where(seen & (fit < .5), POOR, 0); kind = kinds(G, rec, A, C, eave, pitch, top, [len(b) == 1 for b in B], [b[0][1] == CONE for b in B])
    C = C.astype(np.float32).astype(float); c = np.floor((C - (WX0, WZ0)) / CELL).astype(int); nx, nz = round(WNX * TILE / CELL), round(WNZ * TILE / CELL); key = c[:, 1] * nx + c[:, 0]; o = np.argsort(key, kind="stable"); L = [(i, b) for i in o.tolist() for b in B[i]]; m = np.array([len(B[i]) for i in o]); rings = [b[0] for _, b in L]
    S = dict(ring=np.concatenate(rings).astype(np.float32), at=np.r_[0, np.cumsum([len(q) for q in rings])].astype(np.int32), eave=np.array([b[2] for _, b in L], np.float32), rise=np.array([b[3] for _, b in L], np.float32), roof=np.array([b[1] for _, b in L], np.uint8), ground=np.array([b[4] for _, b in L], np.float32), building=np.repeat(np.arange(n), m).astype(np.int32),
             centre=C[o].astype(np.float32), first=np.r_[0, np.cumsum(m)].astype(np.int32), osm=np.array([rec[i]["osm"] for i in o], np.int64), fema=np.array([rec[i]["fema"] for i in o], np.int32), source=np.array([rec[i]["source"] for i in o], np.uint8), kind=kind[o], flags=flags[o].astype(np.uint16), area=A[o].astype(np.float32), fit=fit[o], cell=np.searchsorted(key[o], np.arange(nx * nz + 1)).astype(np.int32))
    words = sorted({l[0] for l in lost}); S |= dict(gone=np.array([l[2:5] for l in lost], np.float32), gone_why=np.array([words.index(l[0]) for l in lost], np.uint8), gone_osm=np.array([l[1] == "OSM" for l in lost]), reasons=np.array(words))
    tmp = OUT.with_name("houses.part.npz"); np.savez(tmp, **S); tmp.replace(OUT); log(f"{n} buildings, {len(L)} bodies, {len(S['ring'])} corners, {OUT.stat().st_size / 1e6:.0f} MB; kinds {np.bincount(kind).tolist()}, roofs {dict(Counter(S['roof'].tolist()))}")


@functools.lru_cache(1)
def saved():
    """houses.npz as a namespace. B buildings, sorted by squares of CELL metres; M bodies, those of a building together, the largest first; C corners.
    Bodies: at (M+1) corners at[i] .. at[i+1] of ring (C, 2: x, z in game metres, counter-clockwise from above, open; the walls: the game lets a pitched roof
    stand out .35 m over them); roof (code of the map file: 1 flat, 2 gable, 3 hip, 4 shed, 5 cone; 2 to 4 have four corners with the ridge along the first edge, a shed
    is low there); ground (metres above sea level: the lowest under the ring in the survey, nan if not measured); eave (metres above that); rise (eaves to ridge); building (its index).
    Buildings: first (B+1) bodies first[i] .. first[i+1]; centre (x, z of the outline); osm (id, negative for a relation, 0 without); fema (BUILD_ID, 0 without; buildings that FEMA drew as one share it); source of the
    outline (0 OSM, 1 FEMA by ORNL, 2 FEMA by NGA); kind (0 house, 1 commercial, 2 industrial, barn, silo or tank, 3 tower); area (m2 of the outline); fit (share of its roof within CAP of the bodies, 0 if not measured);
    flags: 1 measured, else 2 open ground in the survey: built since, 4 only trees there, 8 beyond the survey; and 16 in both sources, 32 measured but a poor fit, 64 made larger by what only FEMA shows,
    128 a tenth or more on the pavement of a road, 256 height from a tag. cell: buildings cell[k] .. cell[k+1] lie in square k = row * 360 + column.
    Left out: gone (x, z, m2), gone_osm (from OSM?), gone_why (index in reasons)."""
    return SimpleNamespace(**np.load(OUT))


def block(rect):
    """All bodies of the buildings that have their centre in rect = (x0, z0, x1, z1), left and upper edge included: arrays per body, named as in saved(), with those of its building repeated; `at` starts at 0."""
    S = saved(); nx, nz = round(WNX * TILE / CELL), round(WNZ * TILE / CELL); x0, z0, x1, z1 = rect; i0, i1 = max(math.floor((x0 - WX0) / CELL), 0), min(math.floor((x1 - WX0) / CELL), nx - 1); rows = range(max(math.floor((z0 - WZ0) / CELL), 0), min(math.floor((z1 - WZ0) / CELL), nz - 1) + 1)
    b = np.concatenate([np.arange(S.cell[j * nx + i0], S.cell[j * nx + i1 + 1]) for j in rows] or [np.zeros(0, int)]).astype(int) if i1 >= i0 else np.zeros(0, int); c = S.centre[b]; b = b[(c[:, 0] >= x0) & (c[:, 0] < x1) & (c[:, 1] >= z0) & (c[:, 1] < z1)]
    k = spans(S.first, b); r = spans(S.at, k); w = S.building[k]; return SimpleNamespace(ring=S.ring[r], at=np.r_[0, np.cumsum(S.at[k + 1] - S.at[k])], eave=S.eave[k], rise=S.rise[k], roof=S.roof[k], ground=S.ground[k], building=w, **{q: getattr(S, q)[w] for q in ("centre", "osm", "fema", "source", "kind", "flags", "area", "fit")})


def spans(at, k):
    """The indices at[k] .. at[k + 1] - 1 of all k, one after the other."""
    n = at[k + 1] - at[k]; return np.repeat(at[k] - np.r_[0, np.cumsum(n)[:-1]] if len(k) else at[:0], n) + np.arange(n.sum())


def main():
    WORK.mkdir(parents=True, exist_ok=True); PARTS.mkdir(exist_ok=True); jobs = 7; f = WORK / "outlines.pkl"
    if not f.exists():
        with get_context("fork").Pool(jobs) as p: r = merge(p)
        pickle.dump(r, open(f, "wb"))
    g, rec, _ = pickle.load(open(f, "rb")); boot(g, rec); C = shapely.get_coordinates(shapely.centroid(g)); L = sorted(((r, q) for r, q in blocks(C, 1) if not (PARTS / f"{int(r[0])}_{int(r[1])}.pkl").exists()), key=lambda a: -len(a[1])); n = 0; log(f"{len(g)} outlines, {len(L)} squares to measure")
    with get_context("fork").Pool(jobs) as p:
        for k, m in enumerate(p.imap_unordered(job, L)):
            n += m
            if k % 50 == 49: log(f"  {k + 1} squares, {n} buildings")
    finish()


# ---- check

def check(sample=4000):
    """Goes from the saved file back to the survey, the tags and the heights FEMA has for a part of the buildings."""
    S = saved(); M, n = len(S.eave), len(S.first) - 1; b = S.building; seen = (S.flags & MEASURED) > 0; first = S.first[:-1]; ring = np.split(S.ring.astype(np.float64), S.at[1:-1]); P = np.array([shapely.Polygon(r) for r in ring], object); a = shapely.area(P); four = np.isin(S.roof, (GABLE, HIP, SHED)); pct = lambda v, q=(5, 25, 50, 75, 95): np.percentile(v, q).round(2).tolist()
    log(f"{n} buildings, {M} bodies ({M / n:.2f} each), {len(S.ring)} corners ({len(S.ring) / n:.1f} each); bodies per building {np.bincount(np.diff(S.first)).tolist()}"); e = np.array([r[1] - r[0] for r in ring])[four]; f = np.array([r[2] - r[1] for r in ring])[four]
    log(f"broken rings {int((~shapely.is_valid(P)).sum())}, clockwise from above {int(shapely.is_ccw(shapely.get_exterior_ring(P)).sum())}, pitched without four corners {int((np.diff(S.at)[four] != 4).sum())}, largest error of a right angle {np.degrees(np.arcsin(np.abs((e * f).sum(1) / np.hypot(*e.T) / np.hypot(*f.T)).max())):.2f} degrees, not finite {int((~np.isfinite(np.r_[S.eave, S.rise, S.ring.ravel()])).sum())}, smallest body {a.min():.1f} m2, eaves {S.eave.min():.1f} to {S.eave.max():.1f} m, largest rise {S.rise.max():.1f} m")
    for name, bit in (("measured", MEASURED), ("open ground in the survey", OPEN_GROUND), ("under trees", UNDER_TREES), ("beyond the survey", NO_SURVEY), ("both sources", BOTH), ("poor fit", POOR), ("height from a tag", TAGGED)): log(f"  {name}: {int(((S.flags & bit) > 0).sum())}" + (f" (OSM, ORNL, NGA {np.bincount(S.source[(S.flags & bit) > 0], minlength=3).tolist()})"))
    log(f"kinds {np.bincount(S.kind).tolist()}, roofs of main bodies on houses {dict(Counter(S.roof[first[S.kind == 0]].tolist()))}, on the rest {dict(Counter(S.roof[first[S.kind > 0]].tolist()))}")
    # every tile once through block(): each building exactly once
    c = [block((x, z, x + TILE, z + TILE)).building for x in WX0 + TILE * np.arange(WNX) for z in WZ0 + TILE * np.arange(WNZ)]; log(f"block() over all tiles gives each body once: {np.array_equal(np.sort(np.concatenate(c)), b)}")
    # the roofs against the survey, on a random sample
    G, rec, _ = pickle.load(open(WORK / "outlines.pkl", "rb")); where = {(r["osm"], r["fema"]): i for i, r in enumerate(rec)}; rows = []
    for i in np.random.default_rng(11).permutation(np.flatnonzero(seen))[:sample].tolist():
        k = range(S.first[i], S.first[i + 1]); u = shapely.union_all(P[k.start:k.stop]); g = G[where[int(S.osm[i]), int(S.fema[i])]]; w = shapely.union(u, g).bounds; B = Block(w[0] - 4, w[1] - 4, w[2] + 4, w[3] + 4); q = B.cells(u, ()); o = B.cells(g, ())
        if q is None: continue
        s = o.inside & (o.w > .4) if o else []; bare = 1 - shapely.contains_xy(u.buffer(OVER + .5), o.x[s], o.z[s]).mean() if np.sum(s) > 7 else np.nan      # roof within the outline that no body covers
        m = q.inside & (q.w > .4)
        if m.sum() < 8: rows.append((S.area[i], np.nan, 0, 0, bare)); continue
        H = model([(ring[j], S.roof[j], S.eave[j] + S.ground[j], S.rise[j]) for j in k], q.x[m], q.z[m]); d = np.where(np.abs(q.lo[m] - H) < np.abs(q.hi[m] - H), q.lo[m], q.hi[m]) - H; d = d[~np.isnan(d)]; rows.append((S.area[i], np.median(np.abs(d)), (np.abs(d) < CAP).mean(), np.median(d), bare))
    r = np.array(rows); log(f"saved roofs against the survey, {len(r)} random measured buildings: per building the median distance, the share of roof cells within {CAP} m, the median difference (survey higher = plus), the share of the roof cells in the outline that no body covers")
    for lo, hi in ((0, 60), (60, 120), (120, 300), (300, 1000), (1000, 1e9)):
        q = r[(r[:, 0] >= lo) & (r[:, 0] < hi) & ~np.isnan(r[:, 1])]; log(f"  {lo:.0f}-{hi:.0f} m2: {len(q)}, distance {pct(q[:, 1])}, share {pct(q[:, 2])}, difference {pct(q[:, 3])}, uncovered {pct(q[~np.isnan(q[:, 4]), 4])}")
    # tags and FEMA heights
    T = {r["osm"]: r["tags"] for r in rec if r["osm"]}; F = {r["fema"]: r["use"].get("HEIGHT") for r in rec if r["fema"]}; top = np.maximum.reduceat(S.eave + S.rise, first); eave = np.maximum.reduceat(S.eave, first); main = S.eave[first]; mean = np.maximum.reduceat(S.eave + S.rise / 2, first)
    for i in np.flatnonzero(seen):
        h = number(T.get(int(S.osm[i]), {}).get("height", 0))
        if h: log(f"  height tag {h:.1f}, here {top[i]:.1f}: {T[int(S.osm[i])].get('name', '')}")
    l = np.array([number(T.get(int(o), {}).get("building:levels", 0)) for o in S.osm])
    for k in (1, 2, 3, 4, 5): m = seen & (l == k); log(f"  {k} storeys by tag: {int(m.sum())} buildings, highest eaves {pct(eave[m]) if m.any() else ''}")
    m = seen & (l > 5); log(f"  more storeys: {int(m.sum())}, metres per storey {pct(eave[m] / l[m])}")
    h = np.array([F.get(int(o)) or 0 for o in S.fema], float); m = seen & (h > 0); d = mean[m] - h[m]; log(f"  FEMA has a height for {int(m.sum())} measured buildings: middle of the roof minus that {pct(d)}, correlation {np.corrcoef(mean[m], h[m])[0, 1]:.3f}")
    # heights borrowed from neighbours, tried on every fifth measured building
    C, A = S.centre.astype(float), S.area.astype(float); half = np.array([min(math.hypot(*(ring[j][1] - ring[j][0])), math.hypot(*(ring[j][2] - ring[j][1]))) / 2 for j in first]); f = S.roof[first]; pitch = np.where(np.isin(f, (GABLE, HIP, SHED)), S.rise[first] / half, 0); held = np.random.default_rng(3).random(n) < .2; q = np.flatnonzero(seen & held); e, p, h = borrow(q, np.flatnonzero(seen & ~held & (S.fit > .6)), C, A, main, pitch, f == HIP)
    for lo, hi in ((0, 60), (60, 300), (300, 1000), (1000, 1e9)): k = (A[q] >= lo) & (A[q] < hi); log(f"  borrowed eaves minus measured, {lo:.0f}-{hi:.0f} m2: {pct((e - main[q])[k])}, median error {np.median(np.abs(e - main[q])[k]):.2f} m; pitched or flat right {np.mean((p > 0)[k] == (pitch[q] > 0)[k]):.1%}")


if __name__ == "__main__": check() if sys.argv[1:] == ["check"] else main()
