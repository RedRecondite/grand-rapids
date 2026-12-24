#!/usr/bin/env python3
"""Turn the LiDAR survey (fetch_extra.py lidar, 8.4 billion points) into 1 m grids of the whole county that the later survey programs read by memory map.

  python tools/map/survey/grid.py [--jobs 7]          (needs laspy and lazrs; run again to resume, delete raw/cache/survey/grid/ to start over)

  raw/cache/survey/grid/NAME.npy    shape (WNZ*1440, WNX*1440); row r, column c covers z in [WZ0+r, WZ0+r+1), x in [WX0+c, WX0+c+1)
    ground  uint16  cm above sea level. The mean of the points the survey calls ground (or water) in the cell; between those, Dem plus their difference to Dem.
                    Defined everywhere, outside the survey it is Dem alone
    top     int16   cm above `ground` of the highest return, NONE where the cell has no return
    low     int16   the same for the lowest return
    n       uint8   returns in the cell (all counts stop at 255)
    above   uint8   of those, the ones more than HIGH above `ground`
    several uint8   of `above`, the ones whose pulse gave more than one return: branches, but also edges of roofs
    bright  uint8   intensity of the highest return, 0..255 (0 also where there is none)
  raw/cache/survey/grid/covered.npy uint8, one cell per 16 m: 1 inside the survey (lakes without a return included), 0 outside
  raw/cache/survey/grid/spikes.npy  float32 rows x, z, metres above ground, returns: what was taken out as standing alone in the air: birds, but also lamp posts and masts
  raw/cache/survey/grid/jobs/       one small file per finished job; a job without one is done (again) by the next run
  raw/cache/survey/grid/grid.json   the units above, the points used, and per tile "i_j" the days it was flown with the points of each

Every cell is computed once, by the job that owns its tile, from every point that falls into it, whichever file of the octree holds the point. So no two processes
write the same cell and nothing has to be merged. A job reads all nodes that touch its tiles and MARGIN around them, which costs a fifth more decoding.

Good to know. About 5 % of all cells have no return, on roofs too: fill them before looking for edges. The survey ends up to 0.9 km inside the north and east county line. It lies 0.5 m east and 0.6 to 0.9 m south of OSM and of Dem (it is in
NAD83, called WGS84 by its archive; the two differ by 0.66 and 0.92 m here); the grids are left as the survey has them. It was flown leaf-off in November 2017, the south
in April and May 2018, although its name says 2016. Bridge decks are not ground: `top` is their height above the river or road below.
"""
import argparse, gzip, io, json, multiprocessing as mp, pathlib, sys, time, zipfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common import CACHE, KX, KZ, LAT0, LON0, RAW, TILE, WNX, WNZ, WX0, WZ0, Dem

LIDAR, OUT = RAW / "lidar", CACHE / "survey" / "grid"
LAYERS = dict(ground="uint16", top="int16", low="int16", n="uint8", above="uint8", several="uint8", bright="uint8")
NONE = -32768
SPAN, MARGIN = 2, 32                    # tiles per side of a job; metres around it that shape the ground at its edge. 2*1440 + 2*32 divides by the 64 m of the coarsest fill
HIGH = 200                              # cm: above this a point counts as roof or tree
SKY, PIT = 20000, 100                   # cm: more than SKY above ground is cloud, an unclassified point more than PIT below it is an echo that took a detour
ALONE = 300                             # cm of empty air around a return that make it a bird or a post
TALL, PATCH = 9000, 50                  # cm, cells: the survey withholds nearly all of a building above 100 m as high noise. See towers()
GROUND, LOW_NOISE, HIGH_NOISE = (2, 9, 10), 7, 18          # survey classes; ground: ground, water, ground beside a breakline
SEVERAL, UNSURE = 1, 2                  # bits kept per point: pulse with several returns; not ground by class
EARTH = 6378137.0
SHAPE = (WNZ * TILE, WNX * TILE)


def window(name, x0, z0, x1, z1):
    """The part of a layer that covers a rectangle in game metres, cut to the lattice: (array, x, z) with x, z the corner of its first cell. A read-only view of the file."""
    c0, c1 = (int(np.clip(v, 0, SHAPE[1])) for v in (np.floor(x0 - WX0), np.ceil(x1 - WX0))); r0, r1 = (int(np.clip(v, 0, SHAPE[0])) for v in (np.floor(z0 - WZ0), np.ceil(z1 - WZ0)))
    return np.load(OUT / f"{name}.npy", mmap_mode="r")[r0:r1, c0:c1], WX0 + c0, WZ0 + r0


# ---- reading points

class Nodes:
    """Every LAZ file of the octree that was downloaded: what square it covers and in which zip it is."""
    def __init__(self):
        e = json.loads((LIDAR / "ept.json").read_text()); names = list(json.loads(gzip.decompress((LIDAR / "index.json.gz").read_bytes()))); k = np.array([n.split("-") for n in names], np.int64); d, deep = k[:, 0], e["depth"]
        have = {p.name for p in LIDAR.glob("*.zip")}; up = np.maximum(d - deep, 0); file = ["top.zip" if t < deep else f"{x}_{y}.zip" for t, x, y in zip(d.tolist(), (k[:, 1] >> up).tolist(), (k[:, 2] >> up).tolist())]
        s = (e["bounds"][3] - e["bounds"][0]) / 2.0 ** d; self.x, self.y, self.s = e["bounds"][0] + k[:, 1] * s, e["bounds"][1] + k[:, 2] * s, s
        self.here = np.array([f in have for f in file]); self.names, self.file = names, file
    def touching(self, x0, y0, x1, y1):
        hit = np.nonzero(self.here & (self.x < x1 + 1) & (self.x + self.s > x0 - 1) & (self.y < y1 + 1) & (self.y + self.s > y0 - 1))[0]; return sorted((self.file[i], self.names[i]) for i in hit)


def mercator(x, z):
    return np.radians(x / KX + LON0) * EARTH, np.arcsinh(np.tan(np.radians(LAT0 - z / KZ))) * EARTH


def cells(x0, z0, w, h):
    """For whole centimetres of Web Mercator from X0, Y0: the column and the row of the block they fall into, -1 outside. Each map runs along one axis, so two tables do for all points."""
    (a, c), (b, d) = mercator(x0, z0 + h), mercator(x0 + w, z0); X0, Y0 = int(a * 100) - 2, int(c * 100) - 2
    lon = np.degrees((X0 + np.arange(int(b * 100) + 3 - X0)) * .01 / EARTH); lat = np.degrees(np.arctan(np.sinh((Y0 + np.arange(int(d * 100) + 3 - Y0)) * .01 / EARTH)))
    tables = [np.where((t >= 0) & (t < size), t, -1).astype(np.int32) for t, size in ((np.floor((lon - LON0) * KX - x0), w), (np.floor(-(lat - LAT0) * KZ - z0), h))]
    assert all(t[0] == t[-1] == -1 for t in tables); return X0, Y0, *tables


def points(nodes, x0, z0, w, h):
    """The points of the block, node by node: (cell, height in cm above sea level, intensity, bits, day since the GPS epoch). First the valid ones, then those withheld as high noise."""
    import laspy
    X0, Y0, cols, rows = cells(x0, z0, w, h); (a, c), (b, d) = mercator(x0, z0 + h), mercator(x0 + w, z0); zips = {}; out, high = [], []; kind = np.full(32, UNSURE, np.uint8); kind[list(GROUND)] = 0
    for file, name in nodes.touching(a, c, b, d):
        if file not in zips: zips[file] = zipfile.ZipFile(LIDAR / file)
        with laspy.open(io.BytesIO(zips[file].read(name + ".laz")), laz_backend=laspy.LazBackend.Lazrs) as r: head = r.header; p = r.read_points(-1).array
        off = np.rint(head.offsets * 100).astype(np.int64); assert (head.scales == .01).all() and (off == head.offsets * 100).all(), name
        c, r = cols.take(p["X"] + int(off[0] - X0), mode="clip"), rows.take(p["Y"] + int(off[1] - Y0), mode="clip"); cls = p["raw_classification"]          # the top bit means withheld
        inside = (c >= 0) & (r >= 0); noise = cls & 31 == HIGH_NOISE
        for ok, to in ((inside & (cls < 128) & (cls & 31 != LOW_NOISE) & ~noise, out), (inside & noise, high)):
            ok = np.nonzero(ok)[0]
            if len(ok): to.append((r[ok] * w + c[ok], p["Z"][ok] + int(off[2]), np.rint(p["intensity"][ok] / 257).astype(np.uint8), kind[cls[ok] & 31] + (p["bit_fields"][ok] >> 3 & 7 > 1) * np.uint8(SEVERAL), ((p["gps_time"][ok] + 1e9 - 18) // 86400).astype(np.uint16)))
    return out, high


# ---- the ground

def upsample(a):
    """Twice the size, straight lines between cell centres."""
    for axis in (0, 1):
        a = np.moveaxis(a, axis, 0); p = np.concatenate([a[:1], a, a[-1:]]); b = np.empty((2 * len(a), *a.shape[1:]), a.dtype); b[0::2] = .75 * a + .25 * p[:-2]; b[1::2] = .75 * a + .25 * p[2:]; a = np.moveaxis(b, 0, axis)
    return a


def fill(v, known, levels=6):
    """Values for the cells that have none: averages over squares of 2, 4, ... 64 m, each blended smoothly from the next coarser one; 0 where even that holds nothing."""
    v = np.where(known, v, 0).astype(np.float32); four = lambda a: a.reshape(len(a) // 2, 2, -1, 2).sum((1, 3)); fine = []
    for _ in range(levels): fine.append((v, known)); m = four(known); v = four(v) / np.maximum(m, 1).astype(np.float32); known = m > 0
    for v2, k2 in reversed(fine): v = np.where(k2, v2, upsample(v))
    return v


def ground_of(pts, x0, z0, w, h):
    s, n = np.zeros(w * h), np.zeros(w * h)
    for c, z, _, bits, _ in pts:
        g = bits & UNSURE == 0; np.add.at(s, c[g], z[g].astype(np.float64)); np.add.at(n, c[g], 1.0)
    dem = Dem((x0, z0, x0 + w, z0 + h)); x = x0 + .5 + np.arange(w); base = np.concatenate([dem(*np.meshgrid(x, z0 + .5 + np.arange(r, min(r + 256, h)))).astype(np.float32) for r in range(0, h, 256)]) * 100
    known = (n > 0).reshape(h, w); mean = np.where(known, (s / np.maximum(n, 1)).reshape(h, w), 0); g = np.where(known, mean, base + fill(mean - base, known)); return np.rint(g).astype(np.int32)


# ---- one job

def gather(L, c, h, bright, several):
    """Add points to the layers. No step depends on the order of the points."""
    np.maximum.at(L["key"], c, (h + 1000 << 8) + bright); np.minimum.at(L["low"], c, h); np.add.at(L["n"], c, np.uint16(1)); up = h > HIGH; np.add.at(L["above"], c[up], np.uint16(1)); np.add.at(L["several"], c[up & several], np.uint16(1))


def empty(size): return dict(key=np.full(size, -1, np.int32), low=np.full(size, 32767, np.int32), **{k: np.zeros(size, np.uint16) for k in ("n", "above", "several")})


def heights(pts, ground):
    """Per node (cell, cm above ground, intensity, several), without clouds and echoes from below."""
    g = ground.ravel()
    for c, z, bright, bits, _ in pts:
        h = z - g[c]; ok = (h <= SKY) & ((h >= -PIT) | (bits & UNSURE == 0)); yield (c, h, bright, bits & SEVERAL > 0) if ok.all() else (c[ok], h[ok], bright[ok], bits[ok] & SEVERAL > 0)


def towers(L, high, ground, w):
    """The points withheld as noise that are the top of a building: above TALL, in a patch of at least PATCH cells (gaps of one cell allowed) that also holds a valid return above TALL."""
    from scipy.ndimage import binary_dilation, label
    sure = L["key"] >> 8 > TALL + 1000
    if not high or not sure.any(): return []
    p = [np.concatenate(a) for a in zip(*high)]; h = p[1] - ground.ravel()[p[0]]; k = (h > TALL) & (h <= SKY); p = [a[k] for a in p]; some = sure.copy(); some[p[0]] = True
    patch = label(binary_dilation(some.reshape(-1, w), np.ones((3, 3), bool)))[0].ravel(); good = (np.bincount(patch[some], minlength=patch.max() + 1) >= PATCH) & (np.bincount(patch[sure], minlength=patch.max() + 1) > 0)
    k = good[patch[p[0]]]; return [tuple(a[k] for a in p)] if k.any() else []


def alone(L, pts, ground, w):
    """Take out what stands alone in the air: at most two returns with ALONE of nothing below them, higher by as much than all within 2 m. Returns rows cell, height, returns."""
    from scipy.ndimage import maximum_filter
    top = (L["key"] >> 8).reshape(-1, w) - 1000; ring = np.ones((5, 5), bool); ring[2, 2] = False
    near = np.maximum(maximum_filter(top, footprint=ring, mode="constant", cval=-1000), 0).ravel(); odd = top.ravel() > near + ALONE; got = [[a[k] for a in q] for q in heights(pts, ground) for k in [odd[q[0]]]]
    if not got: return np.zeros((0, 3), np.int64)
    c, h, b, s = (np.concatenate(a) for a in zip(*got)); o = np.lexsort((-h, c)); c, h, b, s = c[o], h[o], b[o], s[o]; first = np.r_[True, c[1:] != c[:-1]]; at = np.nonzero(first)[0]; end = np.r_[at[1:], len(c)]; drop = np.zeros(len(c), bool); out = []
    below = lambda i, e, k: max(int(near[c[i]]), int(h[i + k]) if i + k < e else 0)
    for i, e in zip(at.tolist(), end.tolist()):
        for k in (1, 2):
            if i + k <= e and h[i + k - 1] > below(i, e, k) + ALONE: drop[i:i + k] = True; out.append((c[i], h[i], k)); break
    if not out: return np.zeros((0, 3), np.int64)
    out = np.array(out, np.int64); new = empty(1); hit = np.isin(c, out[:, 0])
    for k in L: L[k][out[:, 0]] = new[k][0]
    k = hit & ~drop; gather(L, c[k], h[k], b[k], s[k]); return out


def block(nodes, x0, z0, w, h):
    """All layers of a block, and what else is known about it."""
    pts, high = points(nodes, x0, z0, w, h); ground = ground_of(pts, x0, z0, w, h); L = empty(w * h)
    for q in heights(pts, ground): gather(L, *q)
    high = towers(L, high, ground, w); pts += high
    for q in heights(high, ground): gather(L, *q)
    spikes = alone(L, pts, ground, w); has = L["n"] > 0; key = L.pop("key"); u8 = lambda a: np.minimum(a, 255).astype(np.uint8)
    out = dict(ground=ground, top=np.where(has, (key >> 8) - 1000, NONE), low=np.where(has, L["low"], NONE), n=u8(L["n"]), above=u8(L["above"]), several=u8(L["several"]), bright=np.where(has, key & 255, 0))
    return {k: v.reshape(h, w).astype(LAYERS[k]) for k, v in out.items()}, pts, spikes


def job(ij):
    t = time.time(); i, j = ij; x0, z0 = WX0 + i * TILE - MARGIN, WZ0 + j * TILE - MARGIN; w = h = SPAN * TILE + 2 * MARGIN; L, pts, spikes = block(NODES, x0, z0, w, h)
    r0, c0 = j * TILE, i * TILE; nr, nc = min(SPAN * TILE, SHAPE[0] - r0), min(SPAN * TILE, SHAPE[1] - c0); m = MARGIN
    for k, f in FILES.items(): f[r0:r0 + nr, c0:c0 + nc] = L[k][m:m + nr, m:m + nc]
    r, c = spikes[:, 0] // w - m, spikes[:, 0] % w - m; own = (r >= 0) & (r < nr) & (c >= 0) & (c < nc); spikes = [[round(float(v), 2) for v in q] for q in np.column_stack([WX0 + c0 + c + .5, WZ0 + r0 + r + .5, spikes[:, 1] / 100, spikes[:, 2]])[own]]
    tiles = np.zeros((SPAN * SPAN, 16000), np.int64)
    for cell, _, _, _, day in pts:
        r, c = cell // w - m, cell % w - m; own = (r >= 0) & (r < nr) & (c >= 0) & (c < nc); d0 = int(day.min()); span = int(day.max()) - d0 + 1; q = np.bincount((r[own] // TILE * SPAN + c[own] // TILE) * span + day[own] - d0, minlength=SPAN * SPAN * span).reshape(SPAN * SPAN, span); tiles[:, d0:d0 + span] += q
    days = {f"{i + k % SPAN}_{j + k // SPAN}": {str(np.datetime64("1980-01-06") + np.timedelta64(int(d), "D")): int(tiles[k, d]) for d in np.nonzero(tiles[k])[0]} for k in range(SPAN * SPAN) if tiles[k].any()}
    f = OUT / "jobs" / f"{i}_{j}.json"; part = f.with_suffix(".part"); part.write_text(json.dumps(dict(days=days, spikes=spikes, seconds=round(time.time() - t, 1)))); part.replace(f); return ij, sum(int(a.sum()) for a in tiles), time.time() - t


def finish():
    """The small files that need all jobs: where the survey was, the spikes, the days."""
    from scipy.ndimage import binary_closing, binary_fill_holes
    k = 16; n = np.load(OUT / "n.npy", mmap_mode="r"); seen = np.concatenate([np.asarray(n[r:r + TILE]).reshape(TILE // k, k, -1, k).max((1, 3)) > 0 for r in range(0, SHAPE[0], TILE)]); pad = 20
    np.save(OUT / "covered.npy", binary_fill_holes(binary_closing(np.pad(seen, pad), iterations=pad - 2))[pad:-pad, pad:-pad].astype(np.uint8))
    got = [json.loads(p.read_text()) for p in sorted((OUT / "jobs").glob("*.json"))]; np.save(OUT / "spikes.npy", np.array([q for g in got for q in g["spikes"]], np.float32).reshape(-1, 4)); days = {k: v for g in got for k, v in g["days"].items()}
    total = {}
    for v in days.values():
        for d, m in v.items(): total[d] = total.get(d, 0) + m
    (OUT / "grid.json").write_text(json.dumps(dict(x0=WX0, z0=WZ0, cell=1, shape=SHAPE, none=NONE, layers=LAYERS, high_cm=HIGH, points=sum(total.values()), flown=dict(sorted(total.items())), days=days))); print("points used:", sum(total.values()), "flown:", dict(sorted(total.items())))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--jobs", type=int, default=7); a.add_argument("--only", nargs="*", help="I_J of single jobs, for trying things out"); a = a.parse_args(); t0 = time.time(); (OUT / "jobs").mkdir(parents=True, exist_ok=True); NODES = Nodes()
    for k, d in LAYERS.items():
        if not (OUT / f"{k}.npy").exists(): np.lib.format.open_memmap(OUT / f"{k}.npy", "w+", d, SHAPE)
    FILES = {k: np.load(OUT / f"{k}.npy", mmap_mode="r+") for k in LAYERS}; todo = [(i, j) for j in range(0, WNZ, SPAN) for i in range(0, WNX, SPAN) if (f"{i}_{j}" in a.only if a.only else not (OUT / "jobs" / f"{i}_{j}.json").exists())]; print(len(todo), "jobs to do", flush=True); got = 0
    with mp.get_context("fork").Pool(a.jobs, maxtasksperchild=20) as pool:
        for k, (ij, n, s) in enumerate(pool.imap_unordered(job, todo)): got += n; print(f"{k + 1}/{len(todo)} job {ij[0]}_{ij[1]}: {n / 1e6:.1f} million points in {s:.0f} s; {got / 1e9:.2f} billion in {time.time() - t0:.0f} s", flush=True)
    if not a.only: finish()
