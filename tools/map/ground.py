"""What covers the ground: which surface lies where, chunk by chunk, and the landcover under the grass."""
import numpy as np, shapely
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from common import *
from network import UNPAVED, drivable
from corridor import areas_of, junction_shapes, polys_of, side_quads
from decks import quads
from terrain import grid, is_water, raster, shore

WALK = 2.6              # width of a sidewalk
DENSE = .36             # share of built-up ground from which a street counts as a city street
WALK_TAG = dict(both=(1, 1), yes=(1, 1), left=(1, 0), right=(0, 1))
COURT = {"tennis", "basketball", "pickleball", "volleyball", "skateboard", "shuffleboard"}


def urban(areas):
    """Share of ground covered by buildings and parking within ~50 m, on the terrain grid."""
    g = np.zeros((FR.nz, FR.nx))
    for t, p in areas:
        if t.get("building", "no") != "no" or t.get("amenity") == "parking":
            x0, z0, x1, z1 = p.bounds; i0, i1, j0, j1 = int((x0 - FR.x0) // CELL), int((x1 - FR.x0) // CELL + 1), int((z0 - FR.z0) // CELL), int((z1 - FR.z0) // CELL + 1)
            if i1 > 0 and j1 > 0 and i0 < FR.nx and j0 < FR.nz: g[max(j0, 0):j1, max(i0, 0):i1] += p.area / ((i1 - i0) * (j1 - j0) * CELL * CELL)
    return gaussian_filter(np.minimum(g, 1), 7)


def at_grid(g, x, z): return g[np.clip(((z - FR.z0) / CELL).astype(int), 0, FR.nz - 1), np.clip(((x - FR.x0) / CELL).astype(int), 0, FR.nx - 1)]


def sidewalks(net, osm, dense):
    """Per slice and side (left, right): is there a sidewalk? As mapped; along dense streets on both sides where nothing is mapped around."""
    cls = net.ecls[net.seid]; able = (cls > RAMP) & (cls < SVC) & ~np.array([e.gravel for e in net.edges], bool)[net.seid]; F = np.zeros((len(net.sa), 2), bool); mid = (net.x[net.sa] + net.x[net.sb]) / 2
    lines = [np.array(osm.line(w)) for w in osm.ways.values() if w["tags"].get("footway") == "sidewalk"]; lines = [l for l in lines if len(l) > 1]; known = np.zeros(len(F), bool)
    if lines:
        P = shapely.get_coordinates(shapely.segmentize(shapely.linestrings(np.concatenate(lines), indices=np.repeat(np.arange(len(lines)), [len(l) for l in lines])), 6)); known = np.isfinite(cKDTree(P).query(mid, distance_upper_bound=150)[0])
        pi, si, t, d = net.segs_near(P, net.w.max() + 9); k = able[si] & (d < net.w[net.sa[si]] + 9); pi, si, d = pi[k], si[k], d[k]; o = np.lexsort((si, np.round(d, 6), pi)); pi, si = pi[o], si[o]; k = np.r_[True, pi[1:] != pi[:-1]] if len(pi) else np.zeros(0, bool); pi, si = pi[k], si[k]
        F[si, (((P[pi] - mid[si]) * net.nrm[net.sa[si]]).sum(1) > 0).astype(int)] = True
    for w in osm.ways.values():                                  # tags on the road itself
        s = w["tags"].get("sidewalk")
        if s not in WALK_TAG or "highway" not in w["tags"]: continue
        l = osm.line(w)
        if len(l) < 2: continue
        P = shapely.get_coordinates(shapely.segmentize(shapely.LineString(l), 6)); D = np.gradient(P, axis=0); pi, si, t, d = net.segs_near(P, 4.0); k = able[si] & (np.abs((D[pi] * net.t[net.sa[si]]).sum(1)) > .8 * np.hypot(*D[pi].T)); pi, si = pi[k], si[k]; fw = (D[pi] * net.t[net.sa[si]]).sum(1) > 0
        for q in (0, 1):
            if WALK_TAG[s][q]: F[si, np.where(fw, q, 1 - q)] = True
    for grow in (True, True, False, False):                      # close gaps of a few slices, where a drive crosses
        same = net.seid[1:] == net.seid[:-1]; n, p = F.copy(), F.copy(); p[1:][same] = F[:-1][same]; n[:-1][same] = F[1:][same]; F = F | n | p if grow else F & n & p
    F |= (dense & ~known)[:, None]; return F & able[:, None]


def minus(a, b): return areas_of(shapely.difference, a, b)
def plus(a, b): return areas_of(shapely.union, a, b)


class Surfaces:
    """Shapes per chunk of K for every drape layer that lies on the ground. The attribute names are the layer names."""
    def __init__(s, K, net, ground, osm, areas, dens, T, level, details=()):
        s.K = K; cls = net.ecls[net.seid]; mid = (net.x[net.sa] + net.x[net.sb]) / 2; s.dense = at_grid(dens, mid[:, 0], mid[:, 1]) > DENSE; grav = np.array([e.gravel for e in net.edges], bool); g = grav[net.seid]; hwy = cls <= RAMP
        r0, r1 = (K.x.min() - 200, K.z.min() - 200), (K.x.max() + 300, K.z.max() + 300); near = ((net.ux[:net.nn] > r0) & (net.ux[:net.nn] < r1)).all(1); nid, js = junction_shapes(net, ground, np.nonzero(near)[0].tolist()); js = np.array(js + [None], object)[:-1]
        arms = [[i for i, _ in net.nodeedges[n]] for n in nid]; jh = np.array([all(net.edges[i].cls <= RAMP for i in a) for a in arms], bool); jg = np.array([any(grav[i] for i in a) for a in arms], bool)
        # where gravel meets asphalt the shape of the junction is gravel too. Asphalt only rounds the corners between roads of its own, and one that ends at a gravel road stops at the side of it
        ng = np.array([sum(bool(grav[i]) for i in a) for a in arms], int); np_ = np.array([len(a) for a in arms], int) - ng; at = lambda m: nid[m].tolist() if len(nid) else []
        paved = np.array(junction_shapes(net, ground & ~g, at(jg & (np_ > 1)))[1] + [None], object)[:-1]; stop = []
        for n in at((np_ == 1) & (ng > 1)):
            for i, st in net.nodeedges[n]:
                e = net.edges[i]; q = e.s0 - i + (np.arange(e.n) if st else np.arange(e.n)[::-1])
                if e.gravel: stop.append(q[np.cumsum(net.slen[q]) - net.slen[q] < 15])
        unpaved = quads(net, np.nonzero(ground & g & ~hwy)[0]); round_ = minus(K.gather(js[~jh & ~jg]), K.gather(unpaved))         # nor does a corner of asphalt reach over a gravel road that passes in front of the junction
        road = K.tidy(minus(plus(K.gather(np.r_[quads(net, np.nonzero(ground & ~hwy & ~g)[0]), paved]), round_), K.gather(quads(net, np.concatenate(stop + [np.zeros(0, int)]).astype(int))))); s.road = road
        s.highway = minus(K.tidy(K.gather(np.r_[quads(net, np.nonzero(ground & hwy)[0]), js[jh]])), road); s.gravel = minus(K.tidy(K.gather(np.r_[unpaved, js[jg]])), plus(road, s.highway))
        s.all = shapely.union_all(np.stack([road, s.highway, s.gravel]), axis=0); s.close()
        s.sides = sidewalks(net, osm, s.dense); w = s.sides & ground[:, None]; at_node = np.zeros(net.nn + 1, int); ends = np.minimum(np.r_[net.u[net.sa], net.u[net.sb]], net.nn); np.add.at(at_node, ends, np.r_[w.sum(1), w.sum(1)]); jc = (at_node[nid] > 1) & ~jh if len(nid) else jh
        corner = shapely.get_parts(js[jc]); corner = corner[shapely.area(corner) > 1.5]
        walk = K.gather(np.r_[side_quads(net, np.nonzero(w[:, 1])[0], 1, WALK), side_quads(net, np.nonzero(w[:, 0])[0], -1, WALK), shapely.buffer(corner, WALK)])
        water = [p for t, p in areas if is_water(t)]; s.water = K.gather(water); bank = K.gather(shore(T, level[0], water) + shore(-T, -level[0], water)); wet = minus(s.water, bank)
        s.sidewalk = K.tidy(minus(walk, plus(s.all, s.water)), 1.0, .5)
        src = sources(osm, areas, dens); G = {k: K.gather(v) for k, v in src.items()}
        for d in details:                                        # what is really there replaces what was guessed
            a = K.gather([d["poly"]])
            for k in ("parking", "drive", "path", "sand", "pool", "track"): G[k] = minus(G[k], a)
            for k, v in d["surfaces"].items():
                q = K.gather([shapely.Polygon(r[0], r[1:]).buffer(0) for r in v if len(r[0]) > 2])
                if k == "sidewalk": s.sidewalk = plus(minus(s.sidewalk, a), minus(q, s.all))
                elif k in G: G[k] = plus(G[k], q)
        top = plus(s.all, s.sidewalk); s.gravel = plus(s.gravel, minus(G["track"], shapely.union_all(np.stack([s.road, s.highway, s.sidewalk, s.water]), axis=0)))      # not cut along gravel roads: no slit there
        for k in ("parking", "drive", "path", "sand"): setattr(s, k, K.tidy(minus(G[k], plus(top, s.water)), 4.0, 1.0)); top = plus(top, G[k])
        s.pool = minus(G["pool"], s.all); s.water = K.tidy(minus(wet, s.all), 12.0, 4.0)

    def close(s, r=.25):
        """Pave the slits of up to 2 r between roads that nearly touch: grass a hand wide in the middle of a street looks like a crack."""
        c = np.nonzero(~shapely.is_empty(s.all))[0]; f = lambda g, r: shapely.buffer(g, r, join_style="mitre"); gap = minus(f(f(s.all[c], r), -r), s.all[c])
        for c, g in zip(c, gap):
            by = {}
            for p in polys_of(g):
                if p.area > .02: by.setdefault(next((k for k in ("road", "highway") if getattr(s, k)[c].distance(p) < .01), "gravel"), []).append(p)
            for k, l in by.items():
                for q in (getattr(s, k), s.all): q[c:c + 1] = plus(q[c:c + 1], shapely.union_all(l))

    def layers(s): return {k: getattr(s, k) for k in ("water", "sand", "parking", "drive", "path", "sidewalk", "gravel", "road", "highway", "pool")}

    def above(s):
        """What is drawn over each layer and may touch it. Without this every outline, simplified on its own, leaves slits of grass up to 25 cm wide beside its neighbour."""
        top = plus(s.all, s.sidewalk); path = plus(top, s.path); drive = plus(path, s.drive)
        return dict(sand=plus(drive, s.parking), parking=drive, drive=path, path=top, sidewalk=s.all, gravel=plus(s.road, s.highway), road=s.highway)

    def raster(s, code):
        """The surface grid of FR, code {layer: Surface}."""
        out = np.zeros(((FR.z1 - FR.z0) // 2, (FR.x1 - FR.x0) // 2), np.uint8)
        for k, G in s.layers().items(): out[raster(areas_of(shapely.intersection, G, s.K.box), 2, .5)] = code[k]
        return out


def strip(l, r): return shapely.LineString(l).buffer(r, 2, join_style="mitre", cap_style="flat")


def sources(osm, areas, dens):
    """Polygons by layer from what is mapped: lots, private lanes, driveways, paths, courts, runways, sand, pools."""
    out = dict(parking=[], drive=[], path=[], sand=[], pool=[], track=[]); lot, sand = out["parking"], out["sand"]; dug = [g for t, g in areas if t.get("surface") == "sand" and "golf" not in t]; dug_at = shapely.STRtree(dug)
    for t, g in areas:
        lei, sport = t.get("leisure"), t.get("sport", "")
        if t.get("amenity") == "parking" and t.get("parking") in (None, "surface", "lane", "street_side") and t.get("building", "no") == "no": lot.append(g)
        elif t.get("aeroway") in ("apron", "helipad"): out["drive"].append(g)
        elif t.get("aeroway") in ("runway", "taxiway", "taxilane"): lot.append(g)
        elif lei == "swimming_pool": out["pool"].append(g); out["drive"].append(g.buffer(1.6, 2))
        elif t.get("golf") == "bunker" or t.get("natural") in ("sand", "beach") or t.get("landuse") == "quarry" or lei == "playground" and g.area < 4000 or sport == "beachvolleyball" or t.get("surface") == "sand" and lei != "pitch": sand.append(g)
        elif lei == "pitch" and sport in ("baseball", "softball"):
            if not len(dug_at.query(g, predicate="intersects")): sand += diamond(g)
        elif lei == "pitch" and set(sport.split(";")) & COURT: out["drive"].append(g)
        elif lei == "track" or t.get("highway") == "pedestrian": out["path"].append(g)
    sand += [g for g in dug if g.area < 40000]
    for w in osm.ways.values():
        t = w["tags"]; hw, aero, sv = t.get("highway"), t.get("aeroway"), t.get("service")
        if not (hw or aero or t.get("golf") in ("cartpath", "path")) or t.get("area") == "yes": continue
        l = osm.line(w)
        if len(l) < 2: continue
        if aero in ("runway", "taxiway", "taxilane"):
            if w["nodes"][0] != w["nodes"][-1]: lot.append(strip(l, metres(t.get("width"), 45 if aero == "runway" else 20) / 2))
            continue
        if hw and drivable(t) or t.get("tunnel") or t.get("bridge", "no") != "no" or t.get("covered") == "yes" or t.get("indoor") == "yes": continue
        if hw in ("service", "track"):
            n = float(np.hypot(*np.diff(l, axis=0).T).sum()); p = np.mean(l, 0); rural = at_grid(dens, p[:1], p[1:])[0] < .06; loose = t.get("surface") in UNPAVED or hw == "track" or sv == "driveway" and "surface" not in t and rural and n > 70
            if loose: out["track"].append(strip(l, 1.7))
            elif sv == "driveway": out["drive"].append(strip(l, 1.8))
            elif n > 28: lot.append(strip(l, 2.6 if sv == "parking_aisle" else 3.0))
        elif hw in ("footway", "path", "cycleway", "pedestrian", "bridleway") and t.get("footway") not in ("sidewalk", "crossing", "access_aisle", "link", "traffic_island") or t.get("golf") in ("cartpath", "path"): out["path"].append(strip(l, 1.7 if hw == "cycleway" else 1.2))
    return out


def metres(v, other):
    try: return float(v) if "'" not in v else float(v.split("'")[0]) * .3048
    except Exception: return other


def diamond(g):
    """The bare infield of a ball field, from its outline: home plate is the square corner with the longest sides."""
    p = max(polys_of(g), key=lambda q: q.area, default=None)
    if p is None: return []
    c = np.asarray(shapely.simplify(p, 2.0).exterior.coords)[:-1]; a, b = np.roll(c, 1, 0) - c, np.roll(c, -1, 0) - c; la, lb = np.hypot(*a.T), np.hypot(*b.T); cos = (a * b).sum(1) / np.maximum(la * lb, 1e-6); n = np.where(np.abs(cos) < .35, np.minimum(la, lb), 0); k = int(np.argmax(n))
    if n[k] < 24: return []
    ea, eb = a[k] / la[k], b[k] / lb[k]; f = 1.0 if n[k] > 80 else .67; mid = (ea + eb) / np.hypot(*(ea + eb)); s = 27.4 * f; q = lambda u, v: c[k] + ea * u + eb * v
    return polys_of(shapely.Point(*(c[k] + mid * 18.4 * f)).buffer(29 * f, 6).intersection(p).difference(shapely.Polygon([q(4, 4), q(s - 1, 4), q(s - 1, s - 1), q(4, s - 1)])))


def landcover(areas, wet, dens, details=()):
    """0 grass, 1 urban ground, 2 park, 3 water, 4 woods, 5 farmland, 6 wetland, 7 bare earth, on the terrain vertices. First the 30 m satellite classes, with
    edges bent so that they do not run in steps, then what OSM knows better. `wet` = water shapes."""
    gx, gz = grid(); x, z = gx + 9 * np.sin(gz / 23 + np.sin(gx / 61)) + 5 * np.sin(gz / 9.1), gz + 9 * np.sin(gx / 27 + np.sin(gz / 53)) + 5 * np.sin(gx / 8.3); vote = np.zeros((8, *gx.shape), np.uint8); to = np.zeros(256, np.uint8); to[[23, 24]] = 1; to[[41, 42, 43, 90]] = 4; to[82] = 5; to[95] = 6; to[31] = 7
    for dx in (-11, 0, 11):
        for dz in (-11, 0, 11): np.put_along_axis(vote, (c := to[nlcd_at(x + dx, z + dz)][None].astype(int)), np.take_along_axis(vote, c, 0) + 1, 0)
    lc = vote.argmax(0).astype(np.uint8); trees = lc == 4; lc[(lc == 1) & (dens < .12)] = 0; lc[dens > .33] = 1; use = lambda f: raster([g for t, g in areas if f(t)])
    lc[use(lambda t: t.get("landuse") in ("industrial", "commercial", "retail", "railway", "construction")) & (dens > .1) & ~trees] = 1
    lc[use(lambda t: t.get("landuse") in ("farmland", "orchard", "vineyard", "allotments", "plant_nursery"))] = 5; lc[use(lambda t: t.get("landuse") in ("meadow", "pasture") or t.get("natural") in ("grassland", "scrub"))] = 0
    park = use(lambda t: t.get("leisure") in ("park", "golf_course", "garden", "pitch", "dog_park") or t.get("landuse") in ("grass", "cemetery", "recreation_ground", "village_green")); lc[park & ~trees] = 2
    lc[use(lambda t: t.get("golf") in ("fairway", "green", "tee", "driving_range") or t.get("leisure") == "pitch")] = 2
    lc[use(lambda t: t.get("natural") == "wetland")] = 6; lc[use(lambda t: t.get("natural") == "wood" or t.get("landuse") == "forest" or t.get("wetland") == "swamp")] = 4
    lc[use(lambda t: t.get("landuse") in ("quarry", "landfill", "brownfield") or t.get("natural") in ("sand", "beach"))] = 7; lc[raster(wet)] = 3; return lc
