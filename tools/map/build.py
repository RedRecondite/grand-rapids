#!/usr/bin/env python3
"""Build the map: public/map/*.bin.gz (the whole county in tiles) and assets/city.pack (the part inside the page). Format: docs/MAP_FORMAT.md.

  python3 tools/map/build.py [--tiles i0,j0,ni,nj] [--jobs 8] [--out public/map] [--pack assets/city.pack] [--fresh]

Needs raw/cache (fetch.py, extract.py, then county.py; survey/controls_lidar.py for signs on residential streets). Without --tiles every tile of the lattice is built. A build that was interrupted goes on where it stopped, as long as
neither the programs nor the data changed (--fresh starts over); tiles of another build are never mixed in.
The whole county, 1290 tiles, takes 34 minutes with 4 processes (ground 6, tiles 28; about 2 GB each) on a machine that is busy with other work as well; a single tile
costs the ground of the blocks around it and then its whole block: 1 to 5 minutes.

Two passes over blocks of 4 x 4 tiles, one block per process:
  1  the ground of the whole county, into raw/cache/tiles/ground.npy. After this pass every block sees the same heights.
  2  everything on it, and the tile files.
Then the world file, with the list of tiles, and the pack.

Stages and where to change things
  common.py    projection, lattice, OSM, elevation and land cover readers
  county.py    the road network: network.py (plan), heights.py (height solve), decks.py (what is a bridge)
  terrain.py   ground that meets the roads exactly and stays below the decks, water levels
  bridges.py   deck meshes, barriers, piers, abutment walls
  corridor.py  2D road shapes, polygons by chunk        drape.py  cutting them along the terrain triangles
  ground.py    which surface lies where, sidewalks, landcover
  buildings.py houses with their roofs, off the roads   survey/houses.py  where they are and how high, from LiDAR
  dress.py     paint, medians, landmarks                props.py  lamps, signals, simple bodies
  trees.py     trees, most of them measured (survey/crowns.py), and the floor of the woods
  detail/      neighbourhoods measured from aerial photos and LiDAR (detail.py)
  cut.py       cutting a block into tiles               pack.py   the file format
Checks: verify.py. Pictures: render.py. Needs numpy, scipy, shapely 2, mapbox_earcut, pillow.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, base64, gc, gzip, hashlib, multiprocessing, resource, traceback
import numpy as np, shapely
from scipy.ndimage import gaussian_filter
from common import *
import bridges as bg, buildings as bd, county, controls, cut, dress as ds, drape as dr, ground as gd, pack, props as pr, terrain as tr, trees
from corridor import Chunks

ROOT, STATE = HERE.parent.parent, CACHE / "tiles"
BLOCK, MARGIN = 4, 3                    # tiles a process takes at a time, chunks of surroundings it looks at
INPUTS = [CACHE / "survey" / "controls.npz", CACHE / "survey" / "houses.npz", *trees.INPUTS]                # files the build reads besides those named in build_hash, e.g. [*(CACHE / "survey").glob("*.npy")]


def build_hash(extra=()):
    """Changes with every module the build uses and every input. `extra` = more files the build reads, a file that is missing counts as well. Large ones by size and time, small ones by what is in them."""
    h = hashlib.md5(); used = {pathlib.Path(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)} | {HERE / "build.py"}
    for f in sorted(q for q in used if q.parent == HERE) + sorted((HERE / "detail").glob("*.json.gz")): h.update(f.name.encode() + f.read_bytes())
    for n in ("osm.pkl", "dem.npy", "nlcd.npy", "kent.json"): q = (CACHE / n).stat(); h.update(f"{n} {q.st_size} {q.st_mtime_ns}".encode())
    for f in sorted(county.DIR.glob("[!p]*.npy")): h.update(f.read_bytes())          # the solved roads
    for f in sorted(map(pathlib.Path, extra)): q = f.stat() if f.exists() else None; h.update(f.name.encode() + (b"-" if q is None else f.read_bytes() if q.st_size < 5e7 else f"{q.st_size} {q.st_mtime_ns}".encode()))
    return h.hexdigest()[:12]


def details():
    """The measured neighbourhoods that reach into FR."""
    out = []; box = shapely.box(*FR.rect)
    for f in sorted((HERE / "detail").glob("*.json.gz")):
        d = json.load(gzip.open(f)); d["poly"] = shapely.make_valid(shapely.Polygon(d["area"]))
        if d["poly"].intersects(box): shapely.prepare(d["poly"]); out.append(d)
    return out


# ── the two passes ────────────────────────────────────

def load(i, j, ni, nj):
    """Frame, roads and map data of a block with its margin."""
    FR.tiles(i, j, ni, nj, MARGIN); r = FR.rect; b = county.block(r); osm = Osm(r); areas = ds.osm_areas(osm); water = [(t, g) for t, g in areas if tr.is_water(t)]; dem = Dem(); return b, osm, areas, dem, tr.water_level(water, dem)


def ground_pass(a):
    """Pass 1: the ground of a whole block, kept for its tiles."""
    i, j = a; ni, nj = min(BLOCK, WNX - i), min(BLOCK, WNZ - j); b, osm, areas, dem, level = load(i, j, ni, nj); T, gap = tr.build(b.net, b.h, b.deck, b.dend, b.sheet, dem, level)
    T = tr.rounded(T, gap, tr.raster([g for t, g in areas if t.get("building", "no") != "no"])); K = Chunks(MARGIN - 1, MARGIN - 1, FR.ncx - MARGIN + 1, FR.ncz - MARGIN + 1)
    D = bg.Decks(b.net, b.h, b.dend, b.sheet, T, K); both = np.stack([T, D.push_down()]); S = tr.Store(STATE / "ground.npy")
    for x in range(i, i + ni):
        for z in range(j, j + nj): S.write(both, x, z)
    S.a.flush(); return a


def tile_pass(a):
    """Pass 2: everything that stands on the ground, and the files of the tiles in `owned`."""
    (i, j), owned, build, out = a; ni, nj = min(BLOCK, WNX - i), min(BLOCK, WNZ - j); b, osm, areas, dem, level = load(i, j, ni, nj); net, h, deck = b.net, b.h, b.deck; T0, T = tr.Store(STATE / "ground.npy", "r").read(); more = details()
    K = Chunks(MARGIN - 2, MARGIN - 2, FR.ncx - MARGIN + 2, FR.ncz - MARGIN + 2); own = Chunks(MARGIN, MARGIN, FR.ncx - MARGIN, FR.ncz - MARGIN); mine = np.nonzero((K.cx >= MARGIN) & (K.cx < FR.ncx - MARGIN) & (K.cz >= MARGIN) & (K.cz < FR.ncz - MARGIN))[0]
    seat = tr.seated(net, deck, b.dend); dens = gd.urban(areas); S = gd.Surfaces(K, net, ~deck | seat, osm, areas, dens, T, level, more); some = lambda G: shapely.get_parts(G[~shapely.is_empty(G)]); road = some(shapely.intersection(S.all, K.box))
    D = bg.Decks(net, h, b.dend, b.sheet, T0, K).finish(T, road); decks = np.array([g for _, _, g in D.cell] + [None], object)[:-1]

    # markings: on the ground, and lifted onto the decks
    con = controls.block(FR.rect, county.REACH); Q, C, s = ds.paint(net, h, con, S.dense); on = deck[s] & ~seat[s]; run = ds.runways(osm); white = np.concatenate([Q[~on & (C == 0)], run]); layers = {k: G[mine] for k, G in S.layers().items()} | dict(white=own.gather(shapely.polygons(white)), yellow=own.gather(shapely.polygons(Q[~on & (C == 1)])))
    inn = ((Q > [FR.x0 + CHUNK, FR.z0 + CHUNK]) & (Q < [FR.x1 - CHUNK, FR.z1 - CHUNK])).all((1, 2)); k = on & inn; at = Q[k].reshape(-1, 2); y = D.heights(np.repeat(D.sheet[s[k]], 4), at) + .03 if k.any() else np.zeros(0); pos = np.column_stack([at[:, 0], y, at[:, 1]]); q = np.arange(k.sum())[:, None] * 4; idx = np.concatenate([q + [0, 1, 2], q + [0, 2, 3]])
    n = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])[:, 1] < 0; idx[n] = idx[n][:, ::-1]
    drapes = dr.drape(own, layers, {k: G[mine] for k, G in S.above().items()})

    # walls and buildings
    es = np.ones(net.ne, bool); es[net.sa[~(deck & ~seat)]] = es[net.sb[~(deck & ~seat)]] = False; roads = pr.Taken([road, decks]); ahead = pr.ends(net); solid = pr.Taken([road, decks, ahead, some(S.gravel)]); lines = shapely.STRtree(road)
    def close(A, B): r = np.zeros(len(A), bool); r[lines.query(shapely.linestrings(np.stack([A, B], 1)), predicate="dwithin", distance=.35)[0]] = True; return r
    med = ds.medians(net, b.P, b.rel, h, T, es, close); walk = some(S.sidewalk); wet = some(S.water); lc = gd.landcover(areas, wet, dens, more); farm = gaussian_filter((lc == 5).astype(np.float32), 12)
    blocked = np.concatenate([shapely.buffer(road, .35), shapely.buffer(walk, .35), shapely.buffer(some(S.gravel), .35), shapely.buffer(decks, 1.2)]) if len(road) else decks
    info, ring, homes = bd.buildings(areas, blocked, T, dem, dens, farm, more, [q for q, _ in ds.LANDMARKS])
    houses = [shapely.polygons(shapely.linearrings(ring, indices=np.repeat(np.arange(len(info)), info[:, 1].astype(int))))] if len(info) else []; taken = pr.Taken([road, decks, ahead, walk, wet, some(S.parking), some(S.drive), some(S.pool), some(S.gravel)] + houses)

    # props
    lamp = pr.lamps(net, h, b.sheet, S, solid, pr.Taken([road, some(S.gravel)]), T)
    built = pr.Taken([np.zeros(0, object)] + houses); light = pr.signals(net, h, b.sheet, con, solid, T, built); sign = pr.signs(net, h, con, T, solid, pr.Taken([some(S.parking), some(S.drive), some(S.path), some(S.pool), wet] + houses), pr.Taken([walk]), np.concatenate([lamp, light]), built)
    taken = pr.Taken([taken.tree.geometries, pr.views(light, sign)]); posts = shapely.buffer(shapely.points(np.concatenate([light, sign[:, :4]])[:, [0, 2]]), .4)
    lc = trees.floor(lc, dens); tree = trees.trees(owned, osm, net, areas, S, lc, dens, homes, taken, decks, more); tree = pr.sight(tree, light, sign, gd.at_grid(lc, tree[:, 0], tree[:, 1]) == 4)
    body, stop = pr.solids(osm, areas, T, pr.Taken([road, decks, ahead, walk, some(S.parking), posts]), solid, covered(areas, net, D, T)); tint = None; info, ring, body, stop = bd.beside(info, ring, body, stop, T, more)
    for d in more:                                              # their own bodies, with the pylons that stand there, in place of the mapped ones
        r, w = np.array(d["solids"], float).reshape(-1, 9), np.array(d["walls"], float).reshape(-1, 5); y = lambda x, z: tr.sample(T, x, z); beam = r[:, 0] == 3; r = r[beam | (r[:, 6] > 4) | ~roads.near(r[:, [1, 3]], .3)]; beam = r[:, 0] == 3
        r = pr.clear(r, 0, solid); beam = r[:, 0] == 3; r[:, 2] += y(r[:, 1], r[:, 3]); r[beam, 6] += y(r[beam, 5], r[beam, 7]); g = np.stack([y(w[:, 0], w[:, 1]), y(w[:, 2], w[:, 3])]); out_of = lambda x, z: ~shapely.contains_xy(d["poly"], x, z)
        body = np.concatenate([body[out_of(body[:, 1], body[:, 3])], r]); stop = np.concatenate([stop[out_of(stop[:, 0], stop[:, 1])], np.column_stack([w[:, :4], g.min(0) - .5, g.max(0) + w[:, 4], np.full(len(w), WALL_BARRIER)])])
        tint = tinted(d, T.shape, tint)
    walls = np.concatenate([np.asarray(w, float).reshape(-1, 7) for w in (D.walls, med, stop)]); surf = S.raster(pack.SURFACE_OF); size = {}; over = 0.0
    for x, z, t in cut.tiles(owned, FR.x0, FR.z0, T, lc, surf, drapes, tint=tint, deck=dict(pos=D.pos, idx=D.idx, paint_pos=pos, paint_idx=idx, paint_color=np.repeat(C[k], 4), edges=D.edges, piers=D.piers), walls=walls, bld=(info, ring), trees=tree, lamps=lamp, signals=light, signs=sign, solids=body):
        for w in [np.asarray(t[n])[:, :m] for n, m in (("walls", 4), ("bldXZ", 2)) if n in t]: over = max(over, -w.min(), w.max() - TILE)
        f = pack.tile_bytes(build, x, z, **t); pack.write(pathlib.Path(out) / f"t_{x}_{z}.bin.gz", f); size[x, z] = (len(f), round(float(over), 2))
    return a[0], size


def covered(areas, net, D, T):
    """Covered bridges as (x, z, yaw, length, width, y of the floor); as wide as the road that runs through."""
    out = []
    for t, g in areas:
        if t.get("bridge") != "covered" and t.get("bridge:structure") != "covered": continue
        c = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]; m = c.mean(0); a, b = c[1] - c[0], c[2] - c[1]; a, b = (a, b) if np.hypot(*a) > np.hypot(*b) else (b, a); L, W = np.hypot(*a), np.hypot(*b)
        if not (FR.x0 + 60 < m[0] < FR.x1 - 60 and FR.z0 + 60 < m[1] < FR.z1 - 60): continue
        pi, si, _, d = net.segs_near(m[None], 6.0); k = si[D.sheet[si] >= 0]; ends = np.stack([m - a * .55, m + a * .55])
        y = float(tr.sample(T, ends[:, 0], ends[:, 1]).mean()) if not len(k) else float(D.height(D.sheet[k[0]], m[None])[0]); out.append((*m, float(np.arctan2(a[0], a[1])), L, W if not len(k) else 2 * net.w[net.sa[k[0]]] + 1.0, y))
    return out


def tinted(d, shape, tint):
    """Ground colours of a detail area on the grid of FR. Black = no photo: there the landcover keeps its colour."""
    t = d.get("tint")
    if not t: return tint
    if tint is None: tint = np.zeros((*shape, 3), np.uint8)
    a = np.frombuffer(base64.b64decode(t["rgb"]), np.uint8).reshape(t["nz"], t["nx"], 3); i, j = round((t["x0"] - FR.x0) / CELL), round((t["z0"] - FR.z0) / CELL); i0, j0, i1, j1 = max(i, 0), max(j, 0), min(i + t["nx"], shape[1]), min(j + t["nz"], shape[0])
    if i1 <= i0 or j1 <= j0: return tint
    gx, gz = tr.grid(); m = shapely.contains_xy(d["poly"], gx[j0:j1, i0:i1], gz[j0:j1, i0:i1]); tint[j0:j1, i0:i1][m] = np.maximum(a[j0 - j:j1 - j, i0 - i:i1 - i][m], 1); return tint


# ── running them ──────────────────────────────────────

def guarded(job):
    """One block in a worker. Returns (name, result or error, seconds, peak GB)."""
    f, a = job; t = time.time(); sys.stdout = open(os.devnull, "w")
    try: r = f(a), None
    except Exception: r = None, traceback.format_exc()
    sys.stdout.close(); sys.stdout = sys.__stdout__; return a, *r, time.time() - t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def run(name, f, jobs, n, done):
    """All blocks through a pool of forked workers, which share the map data the parent has loaded; done(result) after each."""
    if not jobs: return log(f"{name}: nothing to do")
    t = time.time(); left = len(jobs); cpu = 0.0; bad = []; log(f"{name}: {left} blocks, {n} at a time")
    with multiprocessing.get_context("fork").Pool(n, maxtasksperchild=1) as pool:
        for a, r, err, s, gb in pool.imap_unordered(guarded, [(f, a) for a in jobs]):
            left -= 1; cpu += s; at = a if isinstance(a[0], int) else a[0]
            if err: bad.append(at); log(f"  block {at} FAILED\n{err}"); continue
            done(r); log(f"  block {at}: {s:.0f} s, {gb:.2f} GB; {left} left, about {(time.time() - t) / (len(jobs) - left) * left / 60:.0f} min")
    log(f"{name}: {time.time() - t:.0f} s, {cpu / len(jobs):.0f} s per block")
    if bad: raise SystemExit(f"{len(bad)} blocks failed: {bad}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--tiles", help="i0,j0,ni,nj: only this rectangle of the lattice, or 'city'"); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--out", default=str(ROOT / "public/map")); ap.add_argument("--pack", default=str(ROOT / "assets/city.pack")); ap.add_argument("--fresh", action="store_true"); a = ap.parse_args()
    controls.ready(); build = build_hash(INPUTS); out = pathlib.Path(a.out); rects = CITY if a.tiles == "city" else [tuple(map(int, a.tiles.split(",")))] if a.tiles else [(0, 0, WNX, WNZ)]; want = sorted({(i, j) for i0, j0, ni, nj in rects for i in range(i0, i0 + ni) for j in range(j0, j0 + nj)}); assert all(0 <= i < WNX and 0 <= j < WNZ for i, j in want), "outside the lattice"
    book = STATE / "done.json"; state = json.load(open(book)) if book.exists() and not a.fresh else {}
    if state.get("build") != build or not (STATE / "ground.npy").exists(): state = dict(build=build, ground=[], tiles={}); tr.Store(STATE / "ground.npy", "w+")
    def save(): pack.write(book, json.dumps(state).encode())
    of = lambda i, j: (i // BLOCK * BLOCK, j // BLOCK * BLOCK); near = {of(min(max(i + x, 0), WNX - 1), min(max(j + z, 0), WNZ - 1)) for i, j in want for x in (-1, 0, 1) for z in (-1, 0, 1)}; key = lambda i, j: f"{out.resolve()}/t_{i}_{j}.bin.gz"
    log(f"build {build}: {len(want)} tiles"); county.saved(); controls.saved(); Osm._raw = Osm._open(); gc.collect(); gc.freeze(); log("map data loaded")
    def ground_done(r): state["ground"].append(list(r)); save()
    run("ground", ground_pass, sorted(near - {tuple(q) for q in state["ground"]}), a.jobs, ground_done)
    missing = [q for q in want if key(*q) not in state["tiles"] or not pathlib.Path(key(*q)).exists()]; blocks = {}
    for q in missing: blocks.setdefault(of(*q), []).append(q)
    def tiles_done(r): state["tiles"].update({key(*q): v for q, v in r[1].items()}); save()
    run("tiles", tile_pass, [(b, q, build, str(out)) for b, q in sorted(blocks.items(), key=lambda b: -sum((out / f"t_{i}_{j}.bin.gz").stat().st_size if (out / f"t_{i}_{j}.bin.gz").exists() else 0 for i, j in b[1]))], a.jobs, tiles_done)

    # the world file lists what belongs to this build; files of tiles that do not are removed
    size, over = np.zeros((WNZ, WNX), int), 0.0
    for f in out.glob("t_*.bin.gz"):
        q = f.name[2:-7].split("_"); v = state["tiles"].get(str(f.resolve()))
        if v is None: f.unlink()
        else: size[int(q[1]), int(q[0])] = v[0]; over = max(over, v[1])
    log(f"tiles: {(size > 0).sum()} files, {size.sum() / 1e6:.1f} MB, {size[size > 0].mean() / 1e3:.0f} kB on average, largest {size.max() / 1e3:.0f} kB, overhang {over:.1f} m")
    G = tr.Store(STATE / "ground.npy", "r").a[1]; marks = ds.landmarks(lambda x, z: G[int((z - WZ0) // CELL), int((x - WX0) // CELL)]); city = [(i, j) for i0, j0, ni, nj in CITY for i in range(i0, i0 + ni) for j in range(j0, j0 + nj)]
    whole = county.world(int(np.ceil(over)), size, build, marks); pack.write(out / "world.bin.gz", whole); log(f"world.bin.gz {len(whole) / 1e6:.2f} MB")
    if all(size[j, i] for i, j in city):
        part = np.zeros_like(size); part[tuple(np.array(city).T[::-1])] = size[tuple(np.array(city).T[::-1])]; files = {"world.bin.gz": county.world_cut(CITY, int(np.ceil(over)), part, build, marks), **{f"t_{i}_{j}.bin.gz": (out / f"t_{i}_{j}.bin.gz").read_bytes() for i, j in city}}
        pack.write_pack(a.pack, build, files); log(f"{a.pack} {pathlib.Path(a.pack).stat().st_size / 1e6:.2f} MB")
    else: log("city pack: not all of its tiles are built, left as it is")


if __name__ == "__main__": main()
