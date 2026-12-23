#!/usr/bin/env python3
"""Build assets/map.bin.gz from tools/map/raw (see fetch.py). Format: docs/MAP_FORMAT.md.

  python3 tools/map/build.py [--width-scale 1.5] [--out assets/map.bin.gz] [--debug DIR]
  python3 tools/map/verify.py [assets/map.bin.gz]      numeric checks, exits 1 on failure
  python3 tools/map/render.py OUTDIR [assets/map.bin.gz]   top-down pictures and bridge profiles

Stages and where to change things
  common.py    projection, bounds, OSM and elevation readers
  network.py   which ways are drivable, widths per class, curve smoothing, foot bridges opened as shortcuts
  heights.py   who passes over whom, local width limits, the height solve (PROFILE = grade and curvature limits)
  decks.py     which slices are bridge deck, sheets that never overlap themselves, height blending
  bridges.py   deck meshes, barriers, piers, abutment walls
  terrain.py   ground that meets the roads exactly and stays below the decks
  corridor.py  2D road shapes and corner rounding       drape.py  cutting them along the terrain triangles
  dress.py     paint, medians, buildings, trees, lamps, signals, landmarks
Needs numpy, scipy, shapely 2, mapbox_earcut, pillow.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, gzip, struct
import numpy as np, shapely
from PIL import Image, ImageDraw
from common import *
from network import *
import heights, decks as dk, terrain as tr, corridor as co, drape as dr, bridges as bg, dress as ds

LAYERS = ["water", "parking", "path", "sidewalk", "road", "highway", "white", "yellow"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--width-scale", type=float, default=1.5); ap.add_argument("--out", default=str(HERE.parent.parent / "assets/map.bin.gz")); ap.add_argument("--debug"); ap.add_argument("--plain", action="store_true", help="write version 1, without packed sections")
    a = ap.parse_args(); rng = np.random.default_rng(7)
    osm, dem = Osm(), Dem(); log("raw data loaded")

    # roads in plan
    edges, pos, sig = load_edges(osm, a.width_scale); edges = clip_to_bounds(edges, pos); edges = merge_degree2(largest_component(edges))
    smooth_horizontal(edges, pos); net = Net(edges, pos); log(f"network: {len(edges)} edges, {net.nn} nodes, {len(net.sa)} slices")
    d3 = dem.blurred(3.0); du = d3(net.ux[:, 0], net.ux[:, 1])
    P = heights.Pairs(net); cross, rel, geo = heights.relate(net, P, du); heights.limit_widths(net, P, rel, geo, du); log(f"{len(cross)} grade-separated crossings")
    areas = ds.osm_areas(osm); water = co.clean(shapely.union_all([g for t, g in areas if t.get("natural") == "water" and t.get("water") != "wastewater"]))

    # heights, then bridges; roads that cannot meet their neighbour on one slope become decks and the solve is repeated
    river = river_levels(net, water, dem); forced = np.zeros(len(net.sa), bool); free = None
    for rnd in range(3):
        h, dv = heights.solve(net, P, rel, geo, du, free, river); net.h = h
        deck = dk.flag_decks(net, P, rel, forced, h); more, free2 = heights.conflicts(net, P, rel, deck, dv)
        if not more.any(): break
        log(f"  {more.sum()} slices cannot share a slope with their neighbour, made decks"); forced |= more; free = free2 if free is None else free | free2
    net.h_at = lambda e, f: h[net.u[e]] * (1 - f) + h[net.u[e + 1]] * f if e + 1 < net.ne and net.eid[e + 1] == net.eid[e] else h[net.u[e]]
    dend, ends = dk.end_distance(net, deck); sheet, ns = dk.sheets(net, deck, h, rel, P); log(f"decks: {net.slen[deck].sum() / 1000:.1f} km ({net.slen[net.sbr].sum() / 1000:.1f} km tagged as bridge), {len(ends)} ends")
    level = tr.water_level(water, dem, lambda g: mask(g, CELL, NX, NZ, 0)); T, ybase, D, seat = tr.build(net, h, deck, dend, sheet, ns, dem, level)

    # ground surfaces in plan
    ground = ~deck | seat; hwy = net.ecls[net.seid] <= RAMP; box = shapely.box(X0, Z0, X1, Z1)
    nid, js = co.junction_shapes(net, ground); jh = np.array([min(edges[i].cls for i, _ in net.nodeedges[n]) <= RAMP and all(edges[i].cls <= RAMP for i, _ in net.nodeedges[n]) for n in nid], bool)
    js = np.array(js, object)
    road = co.clean(shapely.union_all(np.r_[dk.quads(net, np.nonzero(ground & ~hwy)[0]), js[~jh]])).intersection(box)
    high = co.clean(shapely.union_all(np.r_[dk.quads(net, np.nonzero(ground & hwy)[0]), js[jh]])).intersection(box).difference(road)
    allroad = shapely.union_all([road, high]); log("road shapes")
    deckpoly_raw = shapely.union_all(dk.quads(net, np.nonzero(deck)[0], .3))
    # sidewalks along the bigger streets, and along every street where the city is dense
    ur = urban(areas); mid = (net.x[net.sa] + net.x[net.sb]) / 2; dense = ur[np.clip(((mid[:, 1] - Z0) / CELL).astype(int), 0, NZ - 1), np.clip(((mid[:, 0] - X0) / CELL).astype(int), 0, NX - 1)] > .36
    city = (net.ecls[net.seid] > RAMP) & ((net.ecls[net.seid] < RES) | (net.ecls[net.seid] == RES) & dense); jc = np.array([any(city[edges[i].s0 - i + (0 if st else edges[i].n - 1)] for i, st in net.nodeedges[n]) for n in nid]) & ~jh
    walk_src = shapely.union_all(np.r_[dk.quads(net, np.nonzero(~deck & city)[0], 2.6), shapely.buffer(js[jc], 2.6)])
    walk = co.clean(walk_src.difference(shapely.union_all([allroad, water])), .08).intersection(box)
    parking, paths = lots(osm, areas); top = shapely.union_all([allroad, walk]); parking = co.clean(parking.difference(shapely.union_all([top, water])).intersection(box), .15); paths = co.clean(paths.difference(shapely.union_all([top, parking, water])).intersection(box), .1)
    wet = co.clean(tr.shore(T, level, water.intersection(box)).difference(allroad), .1); log("sidewalks, parking, paths")

    # bridges
    D_ = bg.Decks(net, h, deck, dend, sheet, ns, T, allroad, allroad)
    deckpoly = shapely.union_all(D_.poly)

    # paint
    nodes_xy = net.ux[:net.nn]; deg = np.array([len(net.nodeedges[n]) for n in range(net.nn)]); cand = np.nonzero(deg >= 3)[0]; snodes = set()
    for p in sig:
        if not box.contains(shapely.Point(*p)): continue
        d = np.hypot(*(nodes_xy[cand] - p).T); k = np.argmin(d)
        if d[k] < 32: snodes.add(int(cand[k]))
    snodes = [n for n in snodes if any(edges[i].cls > RAMP for i, _ in net.nodeedges[n])]
    Q, C, S = ds.paint(net, h, sig, snodes); ondeck = deck[S] & ~seat[S]; qp = shapely.polygons(Q); inb = shapely.within(qp, box); Q, C, S, ondeck, qp = Q[inb], C[inb], S[inb], ondeck[inb], qp[inb]
    g = ~ondeck; layers = [("water", wet), ("parking", parking), ("path", paths), ("sidewalk", walk), ("road", road), ("highway", high), ("white", qp[g & (C == 0)]), ("yellow", qp[g & (C == 1)])]
    dq, dc, ds_ = Q[ondeck], C[ondeck], sheet[S[ondeck]]; dpos = dq.reshape(-1, 2); dy = np.zeros(len(dpos)); sv = np.repeat(ds_, 4)
    for s in np.unique(sv): m = sv == s; dy[m] = D_.height(s, dpos[m])
    dpos = np.column_stack([dpos[:, 0], dy + .03, dpos[:, 1]]); b = np.arange(len(dq))[:, None] * 4; didx = np.concatenate([b + [0, 1, 2], b + [0, 2, 3]]) if len(dq) else np.zeros((0, 3), int)
    A, B_, C_ = (dpos[didx[:, k]] for k in range(3)); s = (B_[:, 0] - A[:, 0]) * (C_[:, 2] - A[:, 2]) - (B_[:, 2] - A[:, 2]) * (C_[:, 0] - A[:, 0]); didx[s > 0] = didx[s > 0][:, ::-1]
    log(f"paint: {len(Q)} marks, {len(snodes)} signal junctions")
    drapes = dr.drape_layers(layers); order = {n: i for i, n in enumerate(LAYERS)}; drapes.sort(key=lambda d: (order[d[0]], d[2], d[1])); log(f"drapes: {len(drapes)} pieces, {sum(len(d[4]) for d in drapes)} triangles")

    # walls, buildings, props
    esdeck = np.ones(net.ne, bool); esdeck[net.sa[~(deck & ~seat)]] = False; esdeck[net.sb[~(deck & ~seat)]] = False
    keep = shapely.buffer(allroad, 0); shapely.prepare(keep)
    med = ds.medians(net, P, rel, h, T, esdeck, lambda p, q: not keep.dwithin(shapely.LineString([p, q]), .35))
    walls = np.vstack([D_.wall_rows()] + [np.array(w, float).reshape(-1, 7) for w in (D_.pierwalls, D_.abut, med)]); log(f"walls: {len(walls)} ({len(med)} median)")
    blocked = shapely.union_all([shapely.union_all([allroad, walk]).buffer(.35), deckpoly.buffer(1.2)]); info, bxz = ds.buildings(areas, blocked, T, rng)
    bpoly = [shapely.Polygon(bxz[int(r[0]):int(r[0] + r[1])]) for r in info]
    solid = shapely.union_all([allroad, deckpoly]); L = ds.lamps(net, h, sheet, solid); L = lamp_filter(L, net, h); ly = np.where(np.isnan(L[:, 1]), tr.sample(T, L[:, 0], L[:, 2]) - .05, L[:, 1]); L[:, 1] = ly
    sg = ds.signals(net, h, snodes, solid); sg = np.array([(x, tr.sample(T, [x], [z])[0], z, y) for x, z, y in sg])
    tre = ds.trees(osm, net, areas, [solid, walk, parking, wet] + bpoly, T, rng); log(f"props: {len(tre)} trees, {len(L)} lamps, {len(sg)} signals")
    lms = ds.landmarks(osm, areas, T)
    lc = landcover(areas, wet, ur); surf = raster([(wet, 4), (parking, 3), (paths, 7), (walk, 2), (road, 1), (high, 1)])
    graph, gpts = make_graph(net, h, deck, snodes)

    # write
    sec, hdr = [], dict(version=1 if a.plain else 2, widthScale=a.width_scale, bounds=dict(minX=X0, maxX=X1, minZ=Z0, maxZ=Z1), grid=dict(nx=NX, nz=NZ, cell=CELL, x0=X0, z0=Z0, yBase=float(ybase)), chunk=CHUNK,
                        surfaceGrid=dict(nx=surf.shape[1], nz=surf.shape[0], cell=2, x0=X0, z0=Z0), sections={}, landmarks=lms, graph=graph)
    off = 0
    def packed(v):                                                # low bytes first, then high bytes
        v = (np.asarray(v, np.int64).ravel() & 0xffff).astype("<u2"); return v if a.plain else np.frombuffer(np.frombuffer(v.tobytes(), "u1").reshape(-1, 2).T.tobytes(), "<u2")
    def put(name, arr, dt):
        nonlocal off
        b = np.ascontiguousarray(arr, dtype=dict(u8="<u1", u16="<u2", i16="<i2", u32="<u4", f32="<f4")[dt]).tobytes(); hdr["sections"][name] = dict(dtype=dt, offset=off, count=int(np.size(arr))); b += b"\0" * (-len(b) % 4); sec.append(b); off += len(b)
    H16 = np.round((T - ybase) * 100).astype(np.int64)
    if not a.plain: r = np.diff(H16.ravel(), prepend=0); H16 = r - np.r_[np.zeros(NX, int), r[:-NX]]
    put("terrainH", packed(H16), "u16"); put("landcover", lc, "u8"); put("surface", surf, "u8")
    dl, v0, i0 = [], 0, 0
    for (n, cx, cz, v, f) in drapes: dl.append(dict(layer=n, cx=cx, cz=cz, v0=v0, nv=len(v), i0=i0, ni=f.size)); v0 += len(v); i0 += f.size; assert len(v) < 65536
    hdr["drapes"] = dl; XZ = np.concatenate([d[3] for d in drapes]).astype(np.int64); IX = [d[4].ravel() for d in drapes]
    if not a.plain: XZ = np.diff(XZ // 15, axis=0, prepend=0); IX = [np.maximum.accumulate(np.r_[0, i + 1])[:-1] - i for i in IX]
    put("drapeXZ", packed(XZ), "u16"); put("drapeIdx", packed(np.concatenate(IX)), "u16")
    c = D_.pos[D_.idx].mean(1); cx = np.clip((c[:, 0] - X0) // CHUNK, 0, NCX - 1).astype(int); cz = np.clip((c[:, 2] - Z0) // CHUNK, 0, NCZ - 1).astype(int); key = cz * NCX + cx; o = np.lexsort(((c[:, 0] // 6), (c[:, 2] // 6), key)); key = key[o]
    u, st, cn = np.unique(key, return_index=True, return_counts=True); hdr["deckChunks"] = [dict(cx=int(k % NCX), cz=int(k // NCX), i0=int(s * 3), ni=int(n * 3)) for k, s, n in zip(u, st, cn)]
    di = D_.idx[o]; fu, fi = np.unique(di, return_index=True); vo = fu[np.argsort(fi)]; re = np.empty(len(D_.pos), int); re[vo] = np.arange(len(vo))
    q8 = lambda v: np.round(np.asarray(v) * 256) / 256                # 4 mm, compresses far better than full floats
    put("deckPos", q8(D_.pos[vo]), "f32"); di = re[di].ravel(); put("deckIdx", di if a.plain else np.maximum.accumulate(np.r_[0, di + 1])[:-1] - di, "u32"); put("deckPaintPos", q8(dpos), "f32"); put("deckPaintIdx", didx, "u32"); put("deckPaintColor", np.repeat(dc, 4), "u8")
    put("deckEdges", q8(D_.edges), "f32"); put("piers", q8(D_.piers), "f32"); put("walls", q8(walls), "f32"); put("bldXZ", np.round(bxz * 8) / 8, "f32"); put("bldInfo", np.column_stack([info[:, :2], np.round(info[:, 2:4] * 8) / 8, info[:, 4], np.round(info[:, 5] * 64) / 64]), "f32")
    put("trees", np.round(tre * 16) / 16, "f32"); put("lamps", np.round(L * 16) / 16, "f32"); put("signals", np.round(sg * 16) / 16, "f32"); put("graphPts", np.column_stack([np.round(gpts[:, 0] * 16) / 16, np.round(gpts[:, 1] * 64) / 64, np.round(gpts[:, 2] * 16) / 16]), "f32")
    js_ = json.dumps(hdr, separators=(",", ":")).encode(); js_ += b" " * (-(len(js_) + 4) % 4); out = pathlib.Path(a.out); out.parent.mkdir(exist_ok=True); tmp = out.with_suffix(".tmp%d" % os.getpid())
    raw = struct.pack("<I", len(js_)) + js_ + b"".join(sec); tmp.write_bytes(gzip.compress(raw, 9, mtime=0)); os.replace(tmp, out)
    log(f"wrote {out} {out.stat().st_size / 1e6:.2f} MB (raw {len(raw) / 1e6:.1f} MB)")
    for n, s in sorted(hdr["sections"].items(), key=lambda q: -len(sec[list(hdr["sections"]).index(q[0])]))[:9]: log(f"   {n:12s} {len(gzip.compress(sec[list(hdr['sections']).index(n)], 6)) / 1e3:7.0f} kB")
    log(f"   header       {len(gzip.compress(js_, 6)) / 1e3:7.0f} kB")
    if a.debug:
        import pickle; d = pathlib.Path(a.debug); d.mkdir(exist_ok=True, parents=True)
        net.h_at = None; pickle.dump(dict(net=net, h=h, deck=deck, seat=seat, sheet=sheet, dend=dend, T=T, D=D, du=du), open(d / "build.pkl", "wb"))


def river_levels(net, water, dem):
    """Lowest height allowed for roads over open water."""
    shapely.prepare(water); m = shapely.contains_xy(water, net.ux[:, 0], net.ux[:, 1]); i = np.nonzero(m)[0]; return i, dem.blurred(3)(net.ux[i, 0], net.ux[i, 1]) + 3.4


def lots(osm, areas):
    """Parking areas and minor service lanes (surface only, not in the graph), and footpaths away from streets."""
    lot = [g for t, g in areas if t.get("amenity") == "parking" and t.get("parking") in (None, "surface", "lane", "street_side") and t.get("building", "no") == "no"]; path = []
    for w in osm.ways.values():
        t = w.get("tags", {}); hw = t.get("highway")
        if not hw or drivable(t) or t.get("tunnel") or t.get("bridge", "no") != "no" or t.get("covered") == "yes" or t.get("indoor") == "yes": continue
        l = osm.line(w)
        if len(l) < 2: continue
        if hw == "service": 
            if shapely.LineString(l).length < 28 or t.get("service") == "driveway": continue
            lot.append(shapely.LineString(l).buffer(2.6 if t.get("service") in ("driveway", "parking_aisle") else 3.0, 2, join_style="mitre", cap_style="flat"))
        elif hw in ("footway", "path", "cycleway", "pedestrian") and t.get("footway") not in ("sidewalk", "crossing", "access_aisle", "link", "traffic_island"): path.append(shapely.LineString(l).buffer(1.7 if hw == "cycleway" else 1.3, 2, join_style="mitre", cap_style="flat"))
    path += [g for t, g in areas if t.get("highway") == "pedestrian"]
    big = lambda g, m: shapely.multipolygons([p for p in co.polys_of(g) if p.area > m])
    return big(shapely.union_all(lot), 180), big(shapely.union_all(path), 60)


def raster(items):
    c = 2; W, H = (X1 - X0) // c, (Z1 - Z0) // c; out = np.zeros((H, W), np.uint8)
    for g, v in items: out[mask(g, c, W, H)] = v
    return out


def mask(g, c, W, H, at=.5):
    im = Image.new("1", (W, H)); d = ImageDraw.Draw(im); f = lambda r: [tuple(q) for q in ((np.asarray(r.coords) - [X0, Z0]) / c - at)]
    for p in sorted(co.polys_of(g), key=lambda p: -shapely.Polygon(p.exterior).area):
        d.polygon(f(p.exterior), fill=1)
        for r in p.interiors: d.polygon(f(r), fill=0)
    return np.asarray(im)


def urban(areas):
    """Share of ground covered by buildings and parking within ~50 m, on the terrain grid."""
    from scipy.ndimage import gaussian_filter
    g = np.zeros((NZ, NX))
    for t, p in areas:
        if t.get("building", "no") != "no" or t.get("amenity") == "parking":
            x0, z0, x1, z1 = p.bounds; i0, i1, j0, j1 = (int(np.clip(v, 0, m)) for v, m in (((x0 - X0) / CELL, NX), ((x1 - X0) / CELL + 1, NX), ((z0 - Z0) / CELL, NZ), ((z1 - Z0) / CELL + 1, NZ)))
            if i1 > i0 and j1 > j0: g[j0:j1, i0:i1] += p.area / ((i1 - i0) * (j1 - j0) * CELL * CELL)
    return gaussian_filter(np.minimum(g, 1), 7)


def landcover(areas, wet, dens):
    m = lambda g: mask(g, CELL, NX, NZ, 0); lc = np.zeros((NZ, NX), np.uint8); pick = lambda f: [g for t, g in areas if f(t)]; U = lambda l: shapely.union_all(l) if l else shapely.Polygon()
    lc[dens > .33] = 1
    lc[m(U(pick(lambda t: t.get("landuse") in ("industrial", "commercial", "retail", "railway", "construction"))))] = 1
    lc[m(U(pick(lambda t: t.get("leisure") in ("park", "golf_course", "garden", "pitch", "dog_park", "playground") or t.get("landuse") in ("grass", "cemetery", "recreation_ground"))))] = 2
    lc[m(U(pick(lambda t: t.get("natural") == "wood" or t.get("landuse") == "forest")))] = 4
    lc[m(wet)] = 3; return lc


def lamp_filter(L, net, h):
    """No lamp may stand in a lane of any road near its own height."""
    p = L[:, [0, 2]]; y = L[:, 1]; pi, si, t, d = net.segs_near(p, net.w.max()); w = net.w[net.sa[si]] * (1 - t) + net.w[net.sb[si]] * t; hs = h[net.u[net.sa[si]]] * (1 - t) + h[net.u[net.sb[si]]] * t
    bad = (d < w + .15) & (np.isnan(y[pi]) | (np.abs(hs - y[pi]) < 4)); k = np.ones(len(L), bool); k[pi[bad]] = False; return L[k]


def width_cuts(w, sl):
    """Where to split a road whose width changes, so that lanes counted from the graph width lie on the painted ones."""
    n = len(w) - 1; cum = np.r_[0, np.cumsum(sl)]; best = None
    if w.max() - w.min() < .9 or cum[-1] < 60: return []
    for k in range(1, n):
        if min(cum[k], cum[-1] - cum[k]) < 28: continue
        c = sum(np.abs(q - np.median(q)).sum() for q in (w[:k + 1], w[k:]))
        if best is None or c < best[0]: best = (c, k)
    if best is None or best[0] > .8 * np.abs(w - np.median(w)).sum(): return []
    k = best[1]; return width_cuts(w[:k + 1], sl[:k]) + [k] + [k + q for q in width_cuts(w[k:], sl[k:])]


def make_graph(net, h, deck, snodes):
    """Split edges where a deck starts or ends so the deck flag is exact, and where the width changes for good."""
    nodes = [[round(float(net.ux[n, 0]), 2), round(float(h[n]), 2), round(float(net.ux[n, 1]), 2), int(n in set(snodes))] for n in range(net.nn)]; names, ni, E, pts, np_ = [], {}, [], [], 0
    for i, e in enumerate(net.edges):
        s0 = e.s0 - i; d = deck[s0:s0 + e.n]; cuts = [0] + [k for k in range(1, e.n) if d[k] != d[k - 1]] + [e.n]; a = net.nodeid[e.a]
        cuts = sorted(set(cuts + [p + c for p, q in zip(cuts, cuts[1:]) for c in width_cuts(net.w[e.s0 + p:e.s0 + q + 1], net.slen[s0 + p:s0 + q])]))
        if e.name not in ni: ni[e.name] = len(names); names.append(e.name)
        for p, q in zip(cuts, cuts[1:]):
            k = np.arange(e.s0 + p, e.s0 + q + 1); xyz = np.column_stack([net.x[k, 0], h[net.u[k]], net.x[k, 1]])
            if q == e.n: b = net.nodeid[e.b]
            else: b = len(nodes); nodes.append([round(float(v), 2) for v in xyz[-1]] + [0])
            E.append([a, b, round(float(2 * min(np.median(net.w[k]), (1 if d[p] else 1.1) * net.w[k].min())), 2), e.lanes, int(e.oneway), int(e.cls), ni[e.name], e.speed, int(d[p]), np_, len(k)]); pts.append(xyz); np_ += len(k); a = b
    return dict(nodes=nodes, edges=E, names=names, classes=CLASSES), np.concatenate(pts)


if __name__ == "__main__": main()
