#!/usr/bin/env python3
"""Cut the downloads of fetch.py down to the county and store them in raw/cache/ in a form every build process can open quickly.

  python3 tools/map/extract.py          (about two minutes, only needed again after a new fetch)
  python3 tools/map/extract.py dem      (one of the files again: osm, dem or nlcd)

  osm.pkl     nodes, ways and multipolygon relations around the county, projected to game metres (see common.Osm)
  dem.npy     one float32 elevation mosaic (see common.Dem)           nlcd.npy    land cover codes
  kent.json   the county line as [x, z] metres
Needs osmium (pip package) besides the packages of build.py.
"""
import glob, json, multiprocessing, pickle, sys
import numpy as np, shapely
from PIL import Image
from shapely.ops import polygonize
import osmium
from osmium.osm import NODE, WAY, RELATION
import fetch
from common import *

PBF = str(RAW / "osm" / "michigan-latest.osm.pbf")
Image.MAX_IMAGE_PIXELS = None


def near(lon, lat, m=0.0): return fetch.W - m < lon < fetch.E + m and fetch.S - m < lat < fetch.N + m


def osm_ways():
    """Tagged ways with a node in the area, and the members of multipolygons that reach into it. Coordinates come from osmium's own node index."""
    P, ways, rels = {}, {}, {}
    def take(w):
        l = []
        for n in w.nodes:
            if n.location.valid(): P[n.ref] = (n.location.lon, n.location.lat); l.append(n.ref)
        return l
    members = {}
    for r in osmium.FileProcessor(PBF, RELATION).with_filter(osmium.filter.TagFilter(("type", "multipolygon"), ("type", "boundary"))):
        members[r.id] = (dict(r.tags), [(m.ref, m.role) for m in r.members if m.type == "w"])
    want = {ref for t, l in members.values() for ref, _ in l}; spare = {}
    for w in osmium.FileProcessor(PBF, NODE | WAY).with_locations().with_filter(osmium.filter.EntityFilter(WAY)):
        ns = w.nodes
        if not len(ns): continue
        a = ns[0].location; tagged = len(w.tags) > 0; member = w.id in want
        if not (tagged or member) or not a.valid(): continue
        hit = near(a.lon, a.lat) or near(a.lon, a.lat, .35) and any(near(n.location.lon, n.location.lat) for n in ns if n.location.valid())
        if hit: ways[w.id] = (dict(w.tags), take(w))
        elif member and near(a.lon, a.lat, 1.2): spare[w.id] = (dict(w.tags), [(n.ref, n.location.lon, n.location.lat) for n in ns if n.location.valid()])
    for i, (t, l) in members.items():
        if not any(ref in ways for ref, _ in l): continue
        if t["type"] == "boundary" and t.get("name") != "Kent County": continue
        rels[i] = (t, l)
    for t, l in rels.values():                                   # the rest of an outline that only partly lies in the area
        for ref, _ in l:
            if ref not in ways and ref in spare:
                tg, q = spare[ref]; ways[ref] = (tg, [n for n, _, _ in q]); P.update((n, (x, y)) for n, x, y in q)
    return P, ways, rels


def osm_nodes():
    """Tagged nodes in the area."""
    out = {}
    for n in osmium.FileProcessor(PBF, NODE).with_filter(osmium.filter.EmptyTagFilter()):
        if near(n.location.lon, n.location.lat): out[n.id] = (dict(n.tags), n.location.lon, n.location.lat)
    return out


def osm(_=0):
    with multiprocessing.get_context("fork").Pool(1) as p:
        tagged = p.apply_async(osm_nodes); P, ways, rels = osm_ways(); tagged = tagged.get()
    P.update((i, (x, y)) for i, (_, x, y) in tagged.items())
    ids = np.array(sorted(P), np.int64); ll = np.array([P[i] for i in ids.tolist()]); xy = np.column_stack(proj(ll[:, 1], ll[:, 0]))
    ways = {i: (t, np.array(l, np.int64)) for i, (t, l) in ways.items()}
    pickle.dump(dict(ids=ids, xy=xy, node_tags={i: t for i, (t, _, _) in tagged.items()}, ways=ways, rels=rels), open(CACHE / "osm.pkl", "wb"), protocol=5)
    kent = next(l for t, l in rels.values() if t.get("name") == "Kent County" and t.get("admin_level") == "6"); at = lambda l: xy[np.searchsorted(ids, l)]
    g = shapely.union_all(list(polygonize(shapely.union_all([shapely.LineString(at(ways[r][1])) for r, _ in kent])))); assert g.geom_type == "Polygon", g.geom_type
    json.dump(np.asarray(shapely.simplify(g, .5).exterior.coords)[:-1].round(2).tolist(), open(CACHE / "kent.json", "w"))
    return f"osm: {len(ids)} nodes ({len(tagged)} tagged), {len(ways)} ways, {len(rels)} relations; county {g.area / 1e6:.1f} km2"


def _lone(a, step=3.0):
    """Pixels far above the highest or far below the lowest of their eight neighbours take the median of those: a machine in a gravel pit, a stray point under a slope. Changes a, returns [(row, column, metres)]."""
    out = []
    for r in range(1, a.shape[0] - 1, 1000):
        d = np.array(a[r - 1:r + 1001]); m = d[1:-1, 1:-1]; hi = np.full(m.shape, -np.inf, np.float32); lo = -hi
        for v in (-1, 0, 1):
            for u in (-1, 0, 1):
                if u or v: q = d[1 + v:d.shape[0] - 1 + v, 1 + u:d.shape[1] - 1 + u]; np.maximum(hi, q, out=hi); np.minimum(lo, q, out=lo)
        for j, i in np.argwhere((m > hi + step) | (m < lo - step)).tolist():
            q = d[j:j + 3, i:i + 3].copy(); w = np.median(np.delete(q.ravel(), 4)); out.append((r + j, i + 1, float(w - q[1, 1]))); a[r + j, i + 1] = w
    return out


def _holes(a, px, pz, steep=2.5, deep=10.0):
    """Closed pits with walls no ground has: the terrain was stretched down to a false point far below it. The steepest real pits of the county (gravel, still being dug) reach a slope of 1.5,
    railway cuts between walls are steep but not closed. Such a hole is closed smoothly from the ground around it. Changes a, returns [(row, column, metres at the deepest point, pixels)]."""
    from scipy.ndimage import label, binary_dilation; from scipy.sparse import coo_matrix; from scipy.sparse.linalg import spsolve; import heapq
    at = []
    for r in range(0, a.shape[0] - 1, 1000):
        d = np.asarray(a[r:r + 1001]); at.append(np.argwhere(np.maximum(np.abs(np.diff(d, axis=1))[:-1] / px, np.abs(np.diff(d, axis=0))[:, :-1] / pz) > steep) + (r, 0))
    at = np.concatenate(at); out = []; H, W_ = a.shape; R = 60; done = np.zeros(len(at), bool)
    for k in range(len(at)):
        near_ = (np.abs(at - at[k]) < 12).all(1)
        if done[k] or near_.sum() < 10: continue
        r0, c0 = np.maximum(at[k] - R, 0); d = np.array(a[r0:r0 + 2 * R, c0:c0 + 2 * R], float); lvl = np.full(d.shape, np.inf)      # the level up to which rain would fill each pixel
        h = [(d[j, i], j, i) for j in range(d.shape[0]) for i in range(d.shape[1]) if j in (0, d.shape[0] - 1) or i in (0, d.shape[1] - 1)]; heapq.heapify(h)
        for v, j, i in h: lvl[j, i] = v
        while h:
            v, j, i = heapq.heappop(h)
            for y, x in ((j - 1, i), (j + 1, i), (j, i - 1), (j, i + 1)):
                if 0 <= y < d.shape[0] and 0 <= x < d.shape[1] and lvl[y, x] == np.inf: lvl[y, x] = max(v, d[y, x]); heapq.heappush(h, (lvl[y, x], y, x))
        l, n = label(lvl - d > deep / 2)
        for b in range(1, n + 1):
            q = l == b; e = at - (r0, c0); e = e[((e >= 0) & (e < np.array(d.shape) - 1)).all(1)]; s = binary_dilation(q, iterations=2)[tuple(e.T)]
            if (lvl - d)[q].max() < deep or s.sum() < 10: continue
            w = binary_dilation(q, iterations=3); rim = np.percentile(d[binary_dilation(w, iterations=2) & ~w], 10); l2, _ = label((d < rim - .1) & binary_dilation(q, iterations=8)); q = binary_dilation(np.isin(l2, np.unique(l2[q])[np.unique(l2[q]) > 0]), iterations=1)
            no = np.full(d.shape, -1); no[q] = np.arange(q.sum()); J, I = np.nonzero(q); rhs = np.zeros(len(J)); A = [(np.arange(len(J)), np.arange(len(J)), np.full(len(J), 4.))]
            for y, x in ((-1, 0), (1, 0), (0, -1), (0, 1)): m = no[J + y, I + x]; o = m < 0; rhs[o] += d[J[o] + y, I[o] + x]; A.append((np.nonzero(~o)[0], m[~o], np.full((~o).sum(), -1.)))
            y, x, v = (np.concatenate(t) for t in zip(*A)); f = spsolve(coo_matrix((v, (y, x))).tocsc(), rhs); g = f - d[q]; m = np.argmax(g); out.append((int(r0 + J[m]), int(c0 + I[m]), float(g[m]), len(J))); a[r0 + J, c0 + I] = f
        done |= near_
    return out


def dem(_=0):
    """The squares share one pixel lattice, so they only need to be copied into place. Then the errors of the data itself are mended, so that the builder, verify.py and the survey see the same ground."""
    nx, nz = round((fetch.E - fetch.W) / fetch.PX) + fetch.SIZE, round((fetch.N - fetch.S) / fetch.PX) + fetch.SIZE; fs = glob.glob(str(RAW / "dem" / "dem_*.tif"))
    ni, nj = (max(int(f.rsplit("/", 1)[1][:-4].split("_")[k]) for f in fs) + 1 for k in (1, 2)); H, W_ = nj * fetch.SIZE, ni * fetch.SIZE; lat0 = fetch.S + H * fetch.PX
    new = CACHE / "dem.new.npy"; out = np.lib.format.open_memmap(new, "w+", np.float32, (H, W_)); bad = 0             # put in place when it is complete: whoever reads the old file goes on reading it
    for f in sorted(fs):
        im = Image.open(f); t = im.tag_v2; c = (t[33922][3] - fetch.W) / t[33550][0]; r = (lat0 - t[33922][4]) / t[33550][1]; assert abs(t[33550][0] - fetch.PX) < 1e-10 and max(abs(c - round(c)), abs(r - round(r))) < .02, f
        a = np.asarray(im, np.float32); q = ~np.isfinite(a) | (a < 100) | (a > 500); bad += q.sum()
        if q.any(): a = a.copy(); a[q] = np.median(a[~q])
        out[round(r):round(r) + a.shape[0], round(c):round(c) + a.shape[1]] = a
    px, pz = fetch.PX * KX, fetch.PX * KZ; at = lambda r, c: f"x={(fetch.W - LON0) * KX + (c + .5) * px:.0f} z={-(lat0 - LAT0) * KZ + (r + .5) * pz:.0f}"
    for r, c, h in _lone(out): log(f"dem: lone pixel at {at(r, c)} changed by {h:+.1f} m")
    for r, c, h, n in _holes(out, px, pz): log(f"dem: hole at {at(r, c)} filled, {n} px, up to {h:.1f} m")
    out.flush(); assert (np.asarray(out[::7, ::7]) > 100).all(), "holes in the mosaic"
    json.dump(dict(px=fetch.PX, lon0=fetch.W, lat0=lat0), open(CACHE / "dem.json", "w")); new.replace(CACHE / "dem.npy"); return f"dem: {W_} x {H} px, {bad} bad pixels, {np.nanmin(out[::9, ::9]):.0f}..{np.nanmax(out[::9, ::9]):.0f} m"


def nlcd(_=0):
    im = Image.open(RAW / "nlcd" / "nlcd_2021.tif"); t = im.tag_v2; np.save(CACHE / "nlcd.npy", np.asarray(im, np.uint8)); u, n = np.unique(np.asarray(im), return_counts=True)
    m = t[34264]                                 # affine matrix: this server writes no pixel-scale tag
    json.dump(dict(dx=m[0], dz=-m[5], lon0=m[3], lat0=m[7]), open(CACHE / "nlcd.json", "w")); return f"nlcd: {im.size}, " + ", ".join(f"{a}: {b / n.sum():.1%}" for a, b in zip(u, n) if b > .004 * n.sum())


if __name__ == "__main__":
    if len(sys.argv) > 1: raise SystemExit(log(*[globals()[f]() for f in sys.argv[1:]]))      # one part again: extract.py nlcd
    CACHE.mkdir(parents=True, exist_ok=True); from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("fork")) as ex:
        for r in [ex.submit(f) for f in (osm, dem, nlcd)]: log(r.result())
