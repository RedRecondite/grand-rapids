#!/usr/bin/env python3
"""The road network of the whole county: one plan, one height solve and one set of bridges for all tiles together, so that nothing can disagree at a tile line.

  python3 tools/map/county.py             solve everything (about five minutes), save it to raw/cache/county/, print a report
  python3 tools/map/county.py report      the report again

  solve_all()            read, clip to the lattice, connect, smooth, sample; crossings, widths, heights, decks, sheets, signals
  block(rect)            the part of it around a rectangle, as the objects the tile stage works with. Opens in well under a second. Signs, stop lines and traffic lights: controls.block(rect), same numbers
  places(), map_water()  names of towns and quarters, lakes and rivers for the map screen; made by the solve and kept with it
  world(...)             bytes of the county's world file                world_cut(...)   the same for the tiles built into the page
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import functools, json, shutil, sys
from multiprocessing import get_context
from types import SimpleNamespace
import numpy as np, shapely
from common import *
from network import *
import heights, decks as dk, pack
sys.path.insert(0, str(HERE / "survey"))
import controls

DIR = CACHE / "county"
REACH = 260             # metres of network kept around a block: more than any road, bank or junction shape reaches
RING = 80               # the playable area ends this far beyond the county line, because several roads run along it
CULVERT = 1.2           # a "bridge" with nothing below it and less depth than this is road on solid ground
OVER_WATER = (1.6, 3.4) # lowest deck above a stream, above a lake or the Grand River
RIVERS = {"Grand River", "Thornapple River", "Flat River", "Rogue River"}   # drawn without a break on the map screen, 18 m wide where the data has a line only
QUARTERS = {"Heritage Hill Historic District": "Heritage Hill", **{n: n for n in ("Heritage Hill", "Godwin Heights", "Eastown", "Creston", "Alger Heights", "West Side", "Belknap Lookout", "Midtown", "East Hills", "Ottawa Hills", "Fulton Heights")}}   # parts of a city that people know by name. Other "neighbourhoods" in the data are subdivisions


# ── solving ───────────────────────────────────────────

def _dem_job(a): (x0, z0, x1, z1), sigma, p = a; return Dem((x0, z0, x1, z1), 60).blurred(sigma)(p[:, 0], p[:, 1])


def dem_at(p, sigma=3.0, cell=2880.0):
    """Blurred ground height at points anywhere on the lattice, read square by square."""
    p = np.asarray(p, float).reshape(-1, 2); g = np.floor(p / cell).astype(int); key = g[:, 0] * 100000 + g[:, 1]; o = np.argsort(key, kind="stable"); parts = np.split(o, np.flatnonzero(np.diff(key[o])) + 1) if len(o) else []; out = np.empty(len(p))
    jobs = [((*p[q].min(0), *p[q].max(0)), sigma, p[q]) for q in parts]
    if len(jobs) > 8:
        with get_context("fork").Pool(4) as pool: res = pool.map(_dem_job, jobs, chunksize=2)
    else: res = map(_dem_job, jobs)
    for q, r in zip(parts, res): out[q] = r
    return out


def water_areas(osm):
    """Lakes, ponds and rivers as polygons."""
    ok = lambda t: t.get("natural") == "water" and t.get("water") != "wastewater"
    out = [shapely.Polygon(osm.line(w)) for w in osm.ways.values() if ok(w["tags"]) and len(w["nodes"]) > 3 and w["nodes"][0] == w["nodes"][-1] and all(n in osm.xy for n in w["nodes"])]
    out += [g for g in (osm.multipolygon(r) for r in osm.rels.values() if ok(r["tags"])) if g is not None and not g.is_empty]; return shapely.make_valid(np.array(out, object))


def fill_culverts(net, osm, water):
    """Take the bridge tag off roads that only cross a pipe: no road, railway or open water below, and no dip in the ground."""
    s = np.flatnonzero(net.sbr); ua, ub = net.u[net.sa[s]], net.u[net.sb[s]]; u, inv = np.unique(np.r_[ua, ub], return_inverse=True); n = len(s)
    lab = connected_components(coo_matrix((np.ones(n), (inv[:n], inv[n:])), (len(u), len(u))), False)[1][inv[:n]]
    ls = shapely.linestrings(np.stack([net.x[net.sa[s]], net.x[net.sb[s]]], 1)); keep = np.isin(lab, lab[np.isin(s, [a for a, _ in find_crossings(net)[0]])])
    rail = np.array([shapely.LineString(osm.line(w)) for w in osm.ways.values() if w["tags"].get("railway") == "rail" and w["tags"].get("bridge", "no") == "no" and len(osm.line(w)) > 1], object)
    for g in (rail, water): keep |= np.isin(lab, lab[np.unique(shapely.STRtree(g).query(ls, predicate="intersects")[0])])
    k = np.flatnonzero(~keep); f = np.linspace(0, 1, 5); p = net.x[net.sa[s[k]]][:, None] * (1 - f[:, None]) + net.x[net.sb[s[k]]][:, None] * f[:, None]; low = np.full(lab.max() + 1, np.inf); np.minimum.at(low, lab[k], dem_at(p, 1.5).reshape(-1, 5).min(1))
    # the straight line between the two shores: the ground a slice beyond the ends
    first = np.flatnonzero(~keep & ~np.isin(ua, ub[~keep]) | ~keep & ~np.isin(ub, ua[~keep])); top = np.full(lab.max() + 1, -np.inf); q = np.r_[net.x[net.sa[s[first]]], net.x[net.sb[s[first]]]]; np.maximum.at(top, np.r_[lab[first], lab[first]], dem_at(q, 1.5))
    flat = ~keep & (top - low < CULVERT)[lab]; net.sbr[s[flat]] = False; net.slvl[s[flat]] = 0; log(f"bridges: {len(np.unique(lab))} tagged, {len(np.unique(lab[flat]))} of them culverts on solid ground"); return net


def river_levels(net, water, dem=None):
    """(unknowns on bridges over open water, the lowest height a road may have there). The ground model often still has the road in it, so the level is taken from the open water around."""
    tree = shapely.STRtree(water); u = np.unique(np.r_[net.u[net.sa[net.sbr]], net.u[net.sb[net.sbr]]]); hit = tree.query(shapely.points(net.ux[u]), predicate="intersects"); w, k = np.unique(hit[0], return_index=True); u, big = u[w], shapely.area(water)[hit[1][k]] > 3e5
    a = np.arange(12) * np.pi / 6; off = np.concatenate([[[0, 0]]] + [r * np.column_stack([np.cos(a), np.sin(a)]) for r in (10, 20, 30)]); p = (net.ux[u][:, None] + off).reshape(-1, 2); wet = np.zeros(len(p), bool); wet[tree.query(shapely.points(p), predicate="intersects")[0]] = True
    return u, np.where(wet, dem_at(p), np.inf).reshape(len(u), -1).min(1) + np.where(big, OVER_WATER[1], OVER_WATER[0])


def signal_nodes(net, sig):
    """Junctions with traffic lights: the closest real one to every signal in the data."""
    cand = np.array([n for n, l in net.nodeedges.items() if len(l) >= 3]); tree = shapely.STRtree(shapely.points(net.ux[cand])); _, k = tree.query_nearest(shapely.points(np.asarray(sig).reshape(-1, 2)), max_distance=32)
    return sorted({n for n in cand[k].tolist() if any(net.edges[i].cls > RAMP for i, _ in net.nodeedges[n])})


def solve(osm, width_scale):
    """All stages for the current frame."""
    edges, pos, sig = load_edges(osm, width_scale); edges = merge_degree2(largest_component(clip_to_bounds(edges, pos))); smooth_horizontal(edges, pos); trim_ends(edges, pos, dem_at); net = Net(edges, pos); water = water_areas(osm); fill_culverts(net, osm, water)
    log(f"network: {len(edges)} edges, {net.nn} nodes, {len(net.sa)} slices, {net.slen.sum() / 1000:.0f} km")
    du = dem_at(net.ux); P = heights.Pairs(net); cross, rel, geo = heights.relate(net, P, du); heights.limit_widths(net, P, rel, geo, du); log(f"{len(P.i)} neighbours, {len(cross)} grade-separated crossings"); river = river_levels(net, water)
    # heights, then bridges; roads that cannot meet their neighbour on one slope become decks and the solve is repeated around them
    forced = np.zeros(len(net.sa), bool); free, loose = np.zeros((2, len(P.i)), bool); start = None
    for rnd in range(4):
        h, dv = heights.solve(net, P, rel, geo, du, free, river, start=start, loose=loose); deck = dk.flag_decks(net, P, rel, forced, h, du); more, free2, room = heights.conflicts(net, P, rel, deck, dv, loose); steep = heights.strained(net, P, rel, dv, loose)
        if not more.any() and not steep.any() and not room.any(): break
        log(f"  {more.sum()} slices cannot share a slope with their neighbour, made decks; {len(np.unique(net.eid[P.i[room]]))} streets narrower for a bank between them; {len(np.unique(net.eid[P.i[steep]]))} streets too steep for a level junction"); forced |= more; start = h, np.unique(net.u[P.i[free2 & ~free | steep | room]]); free |= free2; loose |= steep
    dend, ends = dk.end_distance(net, deck); sheet, ns = dk.sheets(net, deck, h, rel, P); log(f"decks: {net.slen[deck].sum() / 1000:.1f} km ({net.slen[net.sbr].sum() / 1000:.1f} km tagged as bridge), {len(ends)} ends, {ns} sheets")
    return SimpleNamespace(net=net, P=P, rel=rel, geo=geo, h=h, deck=deck, dend=dend, sheet=sheet, ns=ns, sig=sig, snodes=signal_nodes(net, sig), river=river)


def solve_all(width_scale=1.5):
    """Solve the whole lattice and save it."""
    FR.tiles(0, 0, WNX, WNZ); osm = Osm(); log("raw data loaded"); r = solve(osm, width_scale); save(r, width_scale); places(osm); map_water(osm); report()


def save(r, width_scale):
    net, P = r.net, r.P; E = net.edges; m = np.array([e.n + 1 for e in E]); at = np.r_[0, np.cumsum(m)]; names = sorted({e.name for e in E} | {""}); ni = {n: i for i, n in enumerate(names)}; stroke = np.empty((len(E), 3), int); floor = np.full(net.nu, np.nan); floor[r.river[0]] = r.river[1]
    for k, ch in enumerate(net.strokes): stroke[[i for i, _ in ch]] = [(k, j, f) for j, (_, f) in enumerate(ch)]
    box = np.column_stack([np.minimum.reduceat(net.x, at[:-1]), np.maximum.reduceat(net.x, at[:-1])]); wide = np.maximum.reduceat(net.w, at[:-1])[:, None] * [-1, -1, 1, 1]
    A = dict(e_a=[net.nodeid[e.a] for e in E], e_b=[net.nodeid[e.b] for e in E], e_cls=[e.cls for e in E], e_name=[ni[e.name] for e in E], e_lanes=[e.lanes for e in E], e_flags=[e.oneway + 2 * e.foot + 4 * e.gravel for e in E], e_speed=np.array([e.speed for e in E], float), e_width=np.array([e.width for e in E], float),
             e_along=np.array([e.along for e in E], float), e_stroke=stroke, e_box=box + wide, e_at=at, e_pairs=np.searchsorted(P.i, at), x=net.x, t=net.t, w=net.w, h=r.h[net.u], dend=r.dend[net.u], floor=floor[net.u], s_lvl=net.slvl, s_br=net.sbr, s_deck=r.deck, s_sheet=r.sheet,
             p_i=P.i, p_j=P.j, p_t=P.t, p_d=P.d, p_over=P.over, p_dot=P.dot, p_nearx=P.nearx, p_rel=r.rel, p_geo=r.geo, n_signal=np.isin(np.arange(net.nn), r.snodes), sig=np.asarray(r.sig).reshape(-1, 2))
    tmp = DIR.with_name("county.new"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    for k, v in A.items(): v = np.asarray(v); np.save(tmp / f"{k}.npy", v.astype(np.int32) if v.dtype == np.int64 else v)
    json.dump(dict(width_scale=width_scale, names=names), open(tmp / "meta.json", "w"), ensure_ascii=False)
    for f in (*DIR.glob("places.json"), *DIR.glob("water.npz")): shutil.copy(f, tmp)
    shutil.rmtree(DIR, ignore_errors=True); tmp.rename(DIR); saved.cache_clear(); log(f"saved to {DIR}, {sum(f.stat().st_size for f in DIR.iterdir()) / 1e6:.0f} MB")


# ── the part around a block ───────────────────────────

@functools.cache
def saved():
    """The arrays of the last solve, mapped into memory."""
    if not (DIR / "meta.json").exists(): raise SystemExit("run tools/map/county.py first")
    return SimpleNamespace(**json.load(open(DIR / "meta.json")), **{f.stem: np.load(f, mmap_mode="r") for f in DIR.glob("*.npy")})


def ranges(a, b):
    """a[0]..b[0]-1, a[1]..b[1]-1, ... in one array."""
    n = b - a; return np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())


def block(rect):
    """Everything the tile stage needs about the roads in and around rect = (x0, z0, x1, z1). Edges, nodes, pairs and sheets are renumbered but keep the order they have in the whole
    county, and every number is the one saved, so what lies inside rect does not depend on which rect was asked for.
      net     network.Net: whole edges, also where they run far out of rect. e.a, e.b = node numbers of the county, net.nodeid[those] = unknown here; e.along = metres from the start of its stroke
              to the end of the edge that comes first on it, so that things spaced along a street (lamps) can be placed the same in every block
      P, rel, geo   heights.Pairs and heights.relate            h      height per unknown              deck, sheet   per slice (sheet -1 = ground), ns = number of sheets
      dend    metres to the nearest deck end, per unknown       river  (unknowns over water, lowest height)"""
    S = saved(); x0, z0, x1, z1 = rect; b = S.e_box; q = np.flatnonzero((b[:, 0] < x1 + REACH) & (b[:, 2] > x0 - REACH) & (b[:, 1] < z1 + REACH) & (b[:, 3] > z0 - REACH)); at0, at1 = S.e_at[q].astype(int), S.e_at[q + 1].astype(int); m = at1 - at0; es = ranges(at0, at1); sg = ranges(at0 - q, at1 - q - 1)
    a, b, stroke, fl, one = S.e_a[q], S.e_b[q], S.e_stroke[q].tolist(), S.e_flags[q].tolist(), lambda k: getattr(S, k)[q].tolist(); nodes = np.unique(np.r_[a, b]); nid = dict(zip(nodes.tolist(), range(len(nodes)))); at = np.r_[0, np.cumsum(m)]; x = np.array(S.x[es]); lvl, br = np.array(S.s_lvl[sg]), np.array(S.s_br[sg])
    edges = [Edge(ea, eb, x[i:j], lvl[i - k:j - k - 1], br[i - k:j - k - 1], c, S.names[n], l, bool(f & 1), w, v, bool(f & 2), bool(f & 4)) for k, (ea, eb, i, j, c, n, l, f, w, v) in enumerate(zip(a.tolist(), b.tolist(), at[:-1].tolist(), at[1:].tolist(), one("e_cls"), one("e_name"), one("e_lanes"), fl, one("e_width"), one("e_speed")))]
    for e, v in zip(edges, one("e_along")): e.along = v
    net = Net.__new__(Net); net.edges, net.nodeid = edges, nid; u = np.empty(at[-1], int); inner = np.ones(at[-1], bool); inner[at[:-1]] = inner[at[1:] - 1] = False; u[inner] = len(nodes) + np.arange(inner.sum()); u[at[:-1]] = np.searchsorted(nodes, a); u[at[1:] - 1] = np.searchsorted(nodes, b)
    net._fill(edges, m, x, u, lvl, br, np.array(S.w[es])); net.t = np.array(S.t[es]); net.nrm = np.stack([-net.t[:, 1], net.t[:, 0]], 1); per = lambda v: _per_unknown(net, v[es]); net.h = h = per(S.h); net.strokes = []; last = None
    for i in sorted(range(len(q)), key=stroke.__getitem__):                                  # pieces of the county's strokes, unbroken where the neighbours are here too
        k, j, f = stroke[i]; net.strokes.append([]) if last != (k, j - 1) else None; net.strokes[-1].append((i, bool(f))); last = k, j
    pr = ranges(S.e_pairs[q].astype(int), S.e_pairs[q + 1].astype(int)); j = np.array(S.p_j[pr]); own = np.searchsorted(S.e_at, j + np.searchsorted(S.e_at - np.arange(len(S.e_at)), j, "right") - 1, "right") - 1; k = np.minimum(np.searchsorted(q, own), len(q) - 1); ok = q[k] == own if len(q) else np.zeros(0, bool)
    pr, j, k, own = pr[ok], j[ok], k[ok], own[ok]; P = heights.Pairs.__new__(heights.Pairs); P.net = net; i = np.array(S.p_i[pr]); ie = np.searchsorted(at1, i, "right"); P.i = i - at0[ie] + at[ie]; P.j = j - (S.e_at[own] - own) + at[k] - k; P.t, P.d, P.over, P.dot, P.nearx = (np.array(getattr(S, n)[pr]) for n in ("p_t", "p_d", "p_over", "p_dot", "p_nearx"))
    sh = np.array(S.s_sheet[sg]); on = sh >= 0; ids, inv = np.unique(sh[on], return_inverse=True); sheet = np.full(len(sg), -1); sheet[on] = inv; f = per(S.floor); wet = np.flatnonzero(np.isfinite(f))
    return SimpleNamespace(net=net, P=P, rel=np.array(S.p_rel[pr], int), geo=np.array(S.p_geo[pr]), h=h, deck=np.array(S.s_deck[sg]), dend=per(S.dend), sheet=sheet, ns=len(ids), river=(wet, f[wet]))


def _per_unknown(net, v): out = np.empty(net.nu); out[net.u] = v; return out


# ── world file ────────────────────────────────────────

@functools.cache
def ring():
    """The edge of the playable area."""
    return shapely.simplify(kent().buffer(RING, quad_segs=3), 4)


def places(osm=None):
    """Named towns, townships and quarters, for the map and the HUD."""
    f = DIR / "places.json"
    if f.exists() and osm is None: return json.load(open(f))
    osm = osm or Osm(); kind = dict(city="city", town="city", village="village", hamlet="hamlet", suburb="suburb", neighbourhood="suburb"); area = dict(townships(osm)); out = {}
    for n, p in [(n, osm.xy[i]) for i, n in osm.nodes.items()] + [(w, tuple(shapely.LineString(osm.line(w)).centroid.coords[0])) for w in osm.ways.values() if "place" in w["tags"] and len(osm.line(w)) > 1]:
        t = n["tags"]; k = kind.get(t.get("place")); nm = t.get("name")
        if t.get("place") == "neighbourhood": nm = QUARTERS.get(nm)
        # a township is its area, not the point that census data puts on its town hall; a ward is a unit for elections
        if k and nm and not nm.endswith(" Ward") and _bare(nm) + " Township" not in area: out.setdefault(nm, (k, p))
    for nm, g in area.items(): p = g.representative_point(); out[nm] = "township", (p.x, p.y)
    out = [dict(name=n, kind=k, x=round(x), z=round(z)) for n, (k, (x, z)) in sorted(out.items())]; DIR.mkdir(parents=True, exist_ok=True); json.dump(out, open(f, "w"), ensure_ascii=False); return out


def _bare(n):
    """The name of a township without the word. Any other name gives something that is no township."""
    b = n.removeprefix("Charter Township of ").removeprefix("Township of ").removesuffix(" Township").removesuffix(" Charter"); return b if b != n else ""


def townships(osm):
    """(name, area) of the townships. Their boundaries are not in osm.pkl, but the ways they are made of are."""
    import osmium
    from osmium.osm import RELATION
    from shapely.ops import polygonize
    out = []
    for r in osmium.FileProcessor(str(RAW / "osm" / "michigan-latest.osm.pbf"), RELATION).with_filter(osmium.filter.TagFilter(("boundary", "administrative"))):
        t = dict(r.tags)
        if "ownship" not in t.get("name", ""): continue
        l = [osm.line(osm.ways[m.ref]) for m in r.members if m.type == "w" and m.role != "inner" and m.ref in osm.ways]; g = shapely.union_all(list(polygonize(shapely.union_all([shapely.LineString(p) for p in l if len(p) > 1])))) if l else None
        if g is not None and not g.is_empty: out.append((_bare(t["name"]) + " Township", g))
    return out


def map_water(osm=None):
    """Lakes from a hectare and the big rivers in one piece, for the map screen."""
    f = DIR / "water.npz"
    if f.exists() and osm is None: return shapely.from_wkb(np.load(f)["wkb"].tobytes())
    osm = osm or Osm(); g = water_areas(osm); line = shapely.union_all([shapely.LineString(osm.line(w)) for w in osm.ways.values() if w["tags"].get("waterway") == "river" and w["tags"].get("name") in RIVERS and len(osm.line(w)) > 1])
    g = shapely.union_all([*g, line.buffer(9, quad_segs=2)]).buffer(4, join_style="mitre").buffer(-4, join_style="mitre")          # a dam or a bridge between two areas is no gap
    g = np.array([shapely.Polygon(p.exterior, [r for r in p.interiors if shapely.Polygon(r).area > 600]) for p in shapely.get_parts(g)], object); g = g[(shapely.area(g) >= 1e4) | shapely.intersects(g, line)]
    g = shapely.make_valid(shapely.simplify(shapely.union_all(g), 6)); DIR.mkdir(parents=True, exist_ok=True); np.savez(f, wkb=np.frombuffer(shapely.to_wkb(g), "u1")); return g


def water_rings(area):
    """map_water inside `area` as the sections waterXZ and waterStart of the world file."""
    out = []
    for p in shapely.get_parts(map_water().intersection(area)):
        for r in (p.exterior, *p.interiors) if p.geom_type == "Polygon" else ():
            q = np.round(np.asarray(r.coords)[:-1] / 2).astype(int); q = q[np.any(q != np.roll(q, 1, 0), 1)]
            if len(q) > 2: out.append(q)
    return dict(waterXZ=np.concatenate(out or [np.zeros((0, 2), int)]).ravel(), waterStart=np.r_[0, np.cumsum([len(q) for q in out])].astype(int))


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


def graph(area, clip):
    """The road graph for the game: edges split where a deck starts or ends, so that the deck flag is exact, where the width changes for good, and at the edge of `area`. Traffic lights as in controls.py.
    What lies outside is left out (clip) or flagged. -> nodes, node flags, edge columns (a, b, name, width, lanes, cls, speed, flags), polylines"""
    S = saved(); x, w, h, at = S.x, S.w, S.h, S.e_at; shapely.prepare(area); inn = shapely.contains_xy(area, x[:, 0], x[:, 1]); nodes = {}; key = lambda k: nodes.setdefault(k, len(nodes)); E, pts, where = [], [], []; line = area.boundary; shapely.prepare(line)
    pos = lambda k: (float(x[k, 0]), float(h[k]), float(x[k, 1])); lens = np.hypot(*np.diff(x, axis=0).T); cols = [getattr(S, k).tolist() for k in ("e_a", "e_b", "e_name", "e_lanes", "e_cls", "e_speed", "e_flags")]
    for i, (a, b, name, lanes, cls, speed, fl) in enumerate(zip(*cols)):
        s, n = int(at[i]), int(at[i + 1] - at[i] - 1); io = inn[s:s + n + 1]
        if clip and not io.any(): continue
        d = S.s_deck[s - i:s - i + n]; sl, ww = lens[s:s + n], w[s:s + n + 1]; out = ~(io[1:] & io[:-1]); c = np.flatnonzero((d[1:] != d[:-1]) | (out[1:] != out[:-1])) + 1; cuts = [0, *c.tolist(), n]; cuts = sorted({*cuts, *(p + k for p, q in zip(cuts, cuts[1:]) for k in width_cuts(ww[p:q + 1], sl[p:q]))})
        for p, q in zip(cuts, cuts[1:]):
            k = np.arange(s + p, s + q + 1); P = np.column_stack([x[k, 0], h[k], x[k, 1]]); ends = [a if p == 0 else (i, p), b if q == n else (i, q)]
            if clip and out[p]:                                       # keep the part up to the line itself
                for e in ((0, 1), (-1, -2)):
                    if inn[k[e[0]]]: seg = shapely.LineString(P[list(e)][:, [0, 2]]); hit = line.intersection(seg); f = seg.project(hit if hit.geom_type == "Point" else hit.centroid) / max(seg.length, 1e-9); add = P[e[0]] + (P[e[1]] - P[e[0]]) * f; piece = [P[e[0]], add]
                    else: continue
                    if np.hypot(*(add - P[e[0]])[[0, 2]]) > 1: E.append((key(ends[e[0]]), key((i, p, q, e[0])), name, 2 * float(ww[p if e[0] == 0 else q]), lanes, cls, speed, (fl & 1) + 2 * bool(d[p]) + 8 * bool(fl & 4), e[0] == -1)); pts.append(np.array(piece)); where += [(E[-1][0], piece[0]), (E[-1][1], piece[1])]
                continue
            va, vb = key(ends[0]), key(ends[1]); where += [(va, P[0]), (vb, P[-1])]
            E.append((va, vb, name, 2 * float(min(np.median(ww[p:q + 1]), (1 if d[p] else 1.1) * ww[p:q + 1].min())), lanes, cls, speed, (fl & 1) + 2 * bool(d[p]) + 4 * bool(out[p]) + 8 * bool(fl & 4), False)); pts.append(P)
    XYZ = np.zeros((len(nodes), 3)); XYZ[[k for k, _ in where]] = [p for _, p in where]; E = np.array(E, float); flip = (E[:, 8] == 1) & (E[:, 7].astype(int) & 1 == 1)      # a one-way street cut at its far end still points the right way
    E[flip, 0], E[flip, 1] = E[flip, 1], E[flip, 0].copy()
    for k in np.flatnonzero(flip): pts[k] = pts[k][::-1]
    # what can only be reached from outside counts as outside
    ab = E[:, :2].astype(int); live = E[:, 7].astype(int) & 4 == 0; lab = connected_components(coo_matrix((np.ones(live.sum()), ab[live].T), (len(nodes),) * 2), False)[1]; L = np.array([np.hypot(*np.diff(p[:, [0, 2]], axis=0).T).sum() for p in pts]); main = np.bincount(lab[ab[live, 0]], L[live]).argmax(); lone = live & (lab[ab[:, 0]] != main)
    log(f"graph: {L[live & ~lone].sum() / 1000:.0f} km inside, {L[lone].sum() / 1000:.1f} km cut off by the edge, {L[~live].sum() / 1000:.0f} km outside")
    if clip: E, pts = E[~lone], [p for p, k in zip(pts, lone) if not k]
    else: E[lone, 7] += 4
    used = np.unique(E[:, :2].astype(int)); sig = controls.saved().signal; flag = np.zeros(len(nodes), int)
    for k, v in nodes.items():
        if not isinstance(k, tuple) and sig[k]: flag[v] = 1
    o = used[np.argsort(pack.morton(((XYZ[used, 0] - WX0) / 4).astype(int), ((XYZ[used, 2] - WZ0) / 4).astype(int)), kind="stable")]; re = np.zeros(len(nodes), int); re[o] = np.arange(len(o)); a, b = re[E[:, 0].astype(int)], re[E[:, 1].astype(int)]; eo = np.lexsort((b, a)); E, i = E[eo], lambda c: E[:, c].astype(int)
    return XYZ[o], flag[o], dict(a=a[eo], b=b[eo], name=i(2), width=E[:, 3], lanes=i(4), cls=i(5), speed=E[:, 6], flags=i(7)), [pts[k] for k in eo]


def _world(area, clip, build, overhang, tile_size, landmarks):
    S = saved(); nodes, flags, E, pts = graph(area, clip); u, E["name"] = np.unique(np.r_[S.names.index(""), E["name"]], return_inverse=True); E["name"] = E["name"][1:]; inside = lambda p: area.contains(shapely.Point(p["x"], p["z"]))
    poly = lambda r: np.asarray(shapely.LinearRing(r).coords)[:-1]; rings = [poly(p.exterior)[::1 if not p.exterior.is_ccw else -1] for p in getattr(area, "geoms", [area])]                          # z points down, so clockwise here is counter-clockwise from above
    b = pack.world_bytes(build, tile_size=tile_size, nodes=nodes, node_flags=flags, edges=E, points=pts, names=[S.names[k] for k in u], classes=CLASSES, places=[p for p in places() if inside(p)], landmarks=[l for l in landmarks if inside(l)], edge_rings=rings, width_scale=S.width_scale, overhang=overhang)
    hdr, d = pack._open(b); sec = {k: pack._section(d, q) for k, q in hdr.pop("sections").items()}; return pack._container(hdr, pack.WORLD_SECTIONS, sec | water_rings(area))


def world(overhang, tile_size, build, landmarks=()):
    """The county's world file. tile_size = bytes of every tile, WNZ x WNX, 0 where there is none."""
    return _world(ring(), False, build, overhang, tile_size, landmarks)


def world_cut(tiles, overhang, tile_size, build, landmarks=()):
    """The world file for the pack in the page: only the roads on `tiles`, rectangles (first i, first j, columns, rows) as in common.CITY. The outline of the tiles is the edge."""
    return _world(shapely.union_all([shapely.box(WX0 + i * TILE, WZ0 + j * TILE, WX0 + (i + a) * TILE, WZ0 + (j + b) * TILE) for i, j, a, b in tiles]), True, build, overhang, tile_size, landmarks)


# ── report ────────────────────────────────────────────

def report(n=6):
    """Grades, curvature and clearances of the saved solve, with the worst places."""
    S = saved(); x, h, at = S.x, S.h, S.e_at; eid = np.repeat(np.arange(len(S.e_cls)), np.diff(at)); same = eid[1:] == eid[:-1]; cls = S.e_cls[eid]; l = np.hypot(*np.diff(x, axis=0).T); g = np.where(same, np.diff(h) / np.maximum(l, .5), 0); c = np.where(same[1:] & same[:-1], np.diff(g) / np.maximum((l[1:] + l[:-1]) / 2, 1), 0)
    name = lambda k: f"{S.names[S.e_name[eid[k]]] or '-'} {np.asarray(x[k]).round().astype(int).tolist()}"
    def worst(v, k0=0):
        out, seen = [], []
        for k in np.argsort(-v)[:4000]:
            if v[k] <= 0 or len(out) >= n: break
            if all(np.hypot(*(x[k + k0] - p)) > 300 for p in seen): seen.append(x[k + k0]); out.append(f"{v[k]:.4g} {name(k + k0)}")
        return "; ".join(out)
    for q in range(7):
        m = cls[:-1] == q; log(f"{CLASSES[q]:12s} {l[same & m].sum() / 1000:6.0f} km   steepest {worst(np.abs(g) * m)}\n{'':23s}sharpest crest {worst(-c * m[:-1], 1)}\n{'':23s}sharpest sag {worst(c * m[:-1], 1)}")
    i, j, t = np.asarray(S.p_i), np.asarray(S.p_j), np.asarray(S.p_t); sa = j + np.searchsorted(at - np.arange(len(at)), j, "right") - 1; dy = h[i] - (h[sa] * (1 - t) + h[sa + 1] * t); gap = S.p_d - S.w[i] - (S.w[sa] * (1 - t) + S.w[sa + 1] * t); over = (S.p_rel != 0) & (gap < np.where(np.abs(S.p_dot) > .9, .4, 2.5)); room = np.full(len(x), np.inf); np.minimum.at(room, i[over], np.abs(dy[over]))
    log(f"room between roads over each other: {np.isfinite(room).sum()} samples, least {room.min():.2f} m; under {heights.DECK_TO_ROAD - .15:.0f} m: {worst(np.where(room < heights.DECK_TO_ROAD - .15, 10 - room, 0))}")
    v = x[sa] * (1 - t)[:, None] + x[sa + 1] * t[:, None] - x[i]; T = S.t[i]; side = gap + S.w[i] * (1 - np.minimum(1, np.abs(v[:, 0] * T[:, 1] - v[:, 1] * T[:, 0]) / np.maximum(S.p_d, .1)))       # as heights.Pairs.room: a street that climbs away from a junction is not beside the cross street
    near = (S.p_rel == 0) & (S.p_over < 1) & (side < .3); step = np.zeros(len(x)); np.maximum.at(step, i[near], np.abs(dy[near])); step[step <= .3] = 0; log(f"roads side by side on one level that differ by over 0.3 m: {(step > 0).sum()} samples: {worst(step)}")


if __name__ == "__main__": report() if sys.argv[1:] == ["report"] else solve_all()
