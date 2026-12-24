"""The buildings of a block: what the survey measured (survey/houses.py) and the houses of the detail areas, off the game's wider roads and on the game's ground.

A building is one or more bodies with a roof each. Where a road, a sidewalk or a bridge needs the room, a small building steps aside as a whole if a short way is enough and its neighbours
leave the room; otherwise its bodies get smaller along their own axes, so that a pitched roof keeps its four right angles. Large flat buildings are cut to shape.
Nothing decided here depends on anything more than about 80 m away: two blocks agree about a building on the line between them."""
import numpy as np, shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from common import *
from corridor import polys_of
from ground import at_grid
from props import rnd
from terrain import sample
sys.path.append(str(HERE / "survey"))
import houses

FLAT, GABLE, HIP, SHED, CONE = 1, 2, 3, 4, 5          # roof codes of the map file
STEP, NEAR, FAR, LAST = .25, 2.5, 6.0, 12.0           # metres: ways aside are tried in steps; up to NEAR rather than trim a building, up to FAR if trimming would take more than LOSS of it, up to
LOSS, LEAST, SIDE = .2, .3, 2.2                       # LAST if less than a quarter would be left. A body of which less than LEAST is left, or a side of less than SIDE metres, is not worth keeping
MOVABLE, WIDE = 600.0, 45.0                           # m2 and metres: larger buildings stay where they are
APART = .3                                            # metres: closer than this two buildings touch
WAYS = np.array([(np.cos(a), np.sin(a)) for a in np.arange(24) * np.pi / 12])
REACH = 300.0                                         # metres from the middle of a building to its farthest body

BARNS = {"barn", "farm_auxiliary", "cowshed", "stable", "outbuilding"}; BARN_WALLS, BARN_ROOFS = (0x8c2f26, 0x8c2f26, 0xd9d6cd, 0x8b8074, 0x6f7f86), (0x9aa0a3, 0x7d8286, 0x6b3a30, 0xb4b8ba); SILO, TANK, DOME = 0xc9ccd0, 0xe4e8ea, 0x9aa2a8
MATERIAL = dict(brick=0x9d6b57, wood=0x9a7f62, stone=0xa59c8c, metal=0xaab0b4, cement_block=0xb3b0a8, concrete=0xb9b7b0)
NAMED = dict(white=0xf2f2ee, black=0x2b2b2b, grey=0x8a8a8a, gray=0x8a8a8a, brown=0x6b4a35, red=0x9c3a2e, green=0x4d6b4a, blue=0x4a5f80, beige=0xd8c9a8, silver=0xb8bcc0, tan=0xc8b088)


def colour(v):
    try: return NAMED[v] if v in NAMED else int(v[1:], 16) if v[0] == "#" and len(v) == 7 else -1
    except (IndexError, ValueError): return -1


def polygons(rings): n = [len(r) for r in rings]; return shapely.polygons(shapely.linearrings(np.concatenate(rings), indices=np.repeat(np.arange(len(n)), n))) if n else np.zeros(0, object)
def corners(r): x, z = r.T; return (x * np.roll(z, -1) - np.roll(x, -1) * z).sum() > 0        # clockwise from above, with z south
def groups(G, gap): i, j = shapely.STRtree(G).query(G, predicate="dwithin", distance=gap); return connected_components(coo_matrix((np.ones(len(i)), (i, j)), (len(G), len(G))))[1]


class Bodies:
    """Rings, and an array with one value per body for each name in COLS. The bodies of a building (`own`) are neighbours in the list. area = m2 of the building, ground = lowest ground under the
    body in the survey (nan if not measured), key = what chance is drawn from."""
    COLS = ("roof", "eave", "rise", "ground", "own", "area", "kind", "key", "osm", "wall", "cover")
    def __init__(s, rings, **c): s.rings = rings; s.__dict__.update({k: np.asarray(c[k]) for k in s.COLS})
    def __len__(s): return len(s.rings)
    def pick(s, k): k = np.nonzero(k)[0] if np.asarray(k).dtype == bool else k; return Bodies([s.rings[i] for i in k], **{c: getattr(s, c)[k] for c in s.COLS})
    def plus(s, o): return Bodies(s.rings + o.rings, **{c: np.concatenate([getattr(s, c), getattr(o, c)]) for c in s.COLS})
    def any(s, m): return np.bincount(s.own, m, s.own.max() + 1)[s.own] > 0 if len(s) else np.zeros(0, bool)        # is it so for any body of the building?


def surveyed(rect):
    H = houses.block(rect); n = len(H.eave)
    return Bodies(np.split(H.ring.astype(float), H.at[1:-1]) if n else [], roof=H.roof.astype(int), eave=H.eave.astype(float), rise=H.rise.astype(float), ground=H.ground.astype(float), own=np.unique(H.building, return_inverse=True)[1].astype(int), area=H.area.astype(float),
                  kind=H.kind.astype(int), key=np.where(H.osm != 0, H.osm, -(1 << 40) - H.fema.astype(np.int64)), osm=H.osm.astype(np.int64), wall=np.full(n, -1), cover=np.full(n, -1))


def detailed(d, first):
    """The houses of a detail area. Its list has bodies: those that touch are one building."""
    L = d["buildings"]; rings = [np.array(b["ring"], float) for b in L]; rings = [np.roll(r[::-1], 2, 0) if corners(r) else r for r in rings]; G = polygons(rings); own = groups(G, .05); o = np.argsort(own, kind="stable"); f = lambda k, t: np.array([L[q][k] for q in o], t); c = np.floor(shapely.get_coordinates(shapely.centroid(G)) * 8).astype(np.int64)
    return Bodies([rings[q] for q in o], roof=f("roof", int), eave=f("eave", float), rise=f("rise", float), ground=np.full(len(o), np.nan), own=own[o] + first, area=np.bincount(own, shapely.area(G))[own[o]], kind=f("kind", int), key=(c[:, 0] * 100003 + c[:, 1])[np.unique(own, return_index=True)[1]][own[o]], osm=np.zeros(len(o), np.int64), wall=f("wall", int), cover=f("cover", int))


# ── room for the roads ────────────────────────────────

def room(L, W, P):
    """The largest rectangle (u0, u1, v0, v1) within L x W that has none of the points P inside."""
    P = P[(P > .01).all(1) & (P[:, 0] < L - .01) & (P[:, 1] < W - .01)]; P = P[np.argsort(P[:, 1])]
    if not len(P): return 0.0, L, 0.0, W
    U = np.unique(np.r_[0, L, P[:, 0]]); U = U if len(U) <= 40 else np.unique(np.r_[0, np.ceil(P[:, 0] / L * 38) / 38 * L, np.floor(P[:, 0] / L * 38) / 38 * L, L]); a, b = np.triu_indices(len(U), 1); a, b = U[a], U[b]; q = np.arange(len(a))
    v = np.where((P[:, 0] > a[:, None] + .01) & (P[:, 0] < b[:, None] - .01), P[:, 1], np.nan); lo = np.maximum.accumulate(np.column_stack([np.zeros(len(a)), np.nan_to_num(v)]), 1); gap = np.column_stack([np.nan_to_num(v - lo[:, :-1]), W - lo[:, -1]]); k = gap.argmax(1); n = int((gap[q, k] * (b - a)).argmax())
    return float(a[n]), float(b[n]), float(lo[n, k[n]]), float(lo[n, k[n]] + gap[n, k[n]])


def smaller(r, roof, eave, rise, hit):
    """A body with four right angles, trimmed along its own axes until it is off `hit`: [(ring, eave, rise)], [] if too little is left. Its roof keeps its pitch."""
    a, L, W = r[0], np.hypot(*(r[1] - r[0])), np.hypot(*(r[2] - r[1]))
    if min(L, W) < .5: return []
    u, v = (r[1] - a) / L, (r[2] - r[1]) / W; p = shapely.get_coordinates(shapely.segmentize(shapely.intersection(shapely.Polygon(r), hit), .25)) - a; u0, u1, v0, v1 = room(L, W, np.column_stack([p @ u, p @ v]))
    for _ in range(12):
        q = np.array([a + u * s + v * t for s, t in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])
        if u1 - u0 < min(SIDE, .8 * L) or v1 - v0 < min(SIDE, .8 * W) or (u1 - u0) * (v1 - v0) < LEAST * L * W: return []
        if not shapely.intersects(shapely.Polygon(q), hit): return [(q, eave + (rise * v0 / W if roof == SHED else 0), rise * (v1 - v0) / W)]
        whole = v1 - v0 > W - .01 and u1 - u0 > L - .01; u0, u1, v0, v1 = u0 + .05 * (whole or u0 > 0), u1 - .05 * (whole or u1 < L), v0 + .05 * (whole or v0 > 0), v1 - .05 * (whole or v1 < W)
    return []


def cut(r, roof, eave, rise, hit):
    """A body of any outline without what lies in `hit`: [(ring, eave, rise)]. A round one stays round."""
    c = r.mean(0); d = np.hypot(*(r - c).T)
    if roof == CONE and len(r) > 7 and d.min() > .9 * d.max(): k = (shapely.distance(shapely.Point(c), hit) - .02) / d.max(); return [(c + (r - c) * k, eave, rise * k)] if k >= .5 else []
    p = shapely.Polygon(r); out = []
    for q in polys_of(p.difference(hit)):
        if q.area < max(14, .12 * p.area) or q.buffer(-1.4).is_empty: continue
        q = shapely.simplify(shapely.Polygon(q.exterior), .35)
        if q.is_empty or q.geom_type != "Polygon" or not q.is_valid: continue
        if q.intersects(hit):                                     # simplifying or a filled courtyard touched the road again
            q = max(polys_of(q.difference(hit.buffer(.05))), key=lambda g: g.area, default=None)
            if q is None or q.area < 14 or len(q.interiors) and shapely.Polygon(q.exterior).intersects(hit.buffer(-.1)): continue
        c = np.asarray(shapely.remove_repeated_points(q, .05).exterior.coords)[:-1]
        if len(c) > 2: out.append((c[::-1] if corners(c) else c, eave, rise))
    return out


def trimmed(B, k, G, hit):
    """The bodies k of one building without `hit`: ([(k, ring, eave, rise)], share of their ground that is left)."""
    out = []; a = shapely.area(G)
    for i, g, s in zip(k, G, a):
        r = B.rings[i]; d, e = r[1] - r[0], r[2] - r[1]; box = len(r) == 4 and abs(d @ e) < .02 * np.hypot(*d) * np.hypot(*e) and np.hypot(*(r[0] + r[2] - r[1] - r[3])) < .1
        out += [(i, *q) for q in ([(r, B.eave[i], B.rise[i])] if not shapely.intersects(g, hit) else smaller(r, B.roof[i], B.eave[i], B.rise[i], hit) if box and (B.roof[i] != FLAT or s < 300) else cut(r, B.roof[i], B.eave[i], B.rise[i], hit))]
    if len(k) > 1 and len(out) > 1:                               # a small part that no longer reaches the rest goes
        P = polygons([q[1] for q in out]); c = groups(P, .35); n = np.bincount(c, shapely.area(P))
        if len(n) > 1 and groups(G, .2).max() == 0: out = [q for q, s in zip(out, n[c]) if s >= .4 * n.sum()]
    return out, sum(shapely.area(polygons([q[1] for q in out]))) / a.sum()


def aside(G, others, hit, far):
    """The shortest way (x, z) that takes the shapes G off `hit` and no closer than APART to `others`, or None."""
    N = shapely.union_all(others) if len(others) else None
    if N is not None and shapely.distance(shapely.union_all(G), N) < APART: return None
    V = (np.arange(STEP, far + .01, STEP)[:, None, None] * WAYS).reshape(-1, 2); P, n = shapely.get_coordinates(G, return_index=True); m = len(G); Q = shapely.polygons(shapely.linearrings((P + V[:, None]).reshape(-1, 2), indices=(np.arange(len(V))[:, None] * m + n).ravel())).reshape(len(V), m)
    shapely.prepare(hit); ok = ~shapely.intersects(hit, Q).any(1); q = np.nonzero(ok)[0]
    if N is not None and len(q): ok[q] = (shapely.distance(N, Q[q]) >= APART).all(1)
    return V[ok.argmax()] if ok.any() else None


def make_room(B, blocked):
    """The bodies off everything in `blocked`: (bodies, how far each has moved, what happened to each building that was in the way: "moved" metres, "trimmed" share that is left)."""
    G = polygons(B.rings); move = np.zeros((len(B), 2)); roads, tree = shapely.STRtree(blocked), shapely.STRtree(G); me = np.unique(B.own[roads.query(G, predicate="intersects")[0]]); span = {b: np.arange(i, j) for b, i, j in zip(me.tolist(), np.searchsorted(B.own, me).tolist(), np.searchsorted(B.own, me, "right").tolist())}; way, new, left = {}, {}, {}
    for b, k in span.items():
        g = G[k]; r = shapely.total_bounds(g); small = shapely.area(g).sum() < MOVABLE and max(r[2] - r[0], r[3] - r[1]) < WIDE; hit = shapely.union_all(blocked[roads.query(shapely.box(*(r + np.array([-1, -1, 1, 1]) * (LAST + 1))))]); new[b], left[b] = trimmed(B, k, g, hit)
        if not small: continue
        far = NEAR if left[b] >= 1 - LOSS else FAR if left[b] >= .25 else LAST; n = np.unique(tree.query(g, predicate="dwithin", distance=far + 1)[1]); v = aside(g, G[n[B.own[n] != b]], hit, far)
        if v is not None: way[b] = v
    k = np.nonzero(np.isin(B.own, list(way)))[0]
    if len(k):                                                    # two that would step into each other's way both stay
        M = polygons([B.rings[i] + way[int(B.own[i])] for i in k]); i, j = shapely.STRtree(M).query(M, predicate="dwithin", distance=APART); w = B.own[k]
        for b in np.unique(w[i[w[i] != w[j]]]).tolist(): way.pop(b)
    gone = np.zeros(len(B), bool); more = []
    for b, k in span.items():
        if b in way: move[k] = way[b]; continue
        gone[k] = True
        if left[b] < .25: continue
        for i, r, e, h in new[b]:
            if gone[i]: gone[i] = False; B.rings[i], B.eave[i], B.rise[i] = r, e, h
            else: more.append((i, r, e, h))
    for i in np.nonzero(move.any(1))[0]: B.rings[i] = B.rings[i] + move[i]
    k = np.r_[np.nonzero(~gone)[0], np.array([q[0] for q in more], int)]; C = B.pick(k)
    for i, (_, r, e, h) in enumerate(more, len(k) - len(more)): C.rings[i], C.eave[i], C.rise[i] = r, e, h
    o = np.argsort(C.own, kind="stable"); return C.pick(o), move[k][o], dict(moved={b: float(np.hypot(*v)) for b, v in way.items()}, trimmed={b: left[b] if left[b] >= .25 else 0.0 for b in span if b not in way})


# ── on the ground, and what it looks like ─────────────

def seated(B, move, T, dem):
    """Lowest ground under each body and the height of its eaves above that. The game's ground differs from the real one where a road has levelled it: a building goes up or down as a whole with
    the ground under its walls, so that its bodies keep their heights to each other. None disappears in a slope: the eaves stay as far over the highest ground as they really are, up to 1.9 m,
    and 1.8 m over the middle."""
    n = len(B); L = shapely.segmentize(shapely.linearrings(np.concatenate(B.rings), indices=np.repeat(np.arange(n), [len(r) for r in B.rings])), 3.0); P, i = shapely.get_coordinates(L, return_index=True); at = np.searchsorted(i, np.arange(n)); t, real = sample(T, *P.T), dem(*(P - move[i]).T)
    def middle(k, v): o = np.lexsort((v, k)); m = np.unique(k, return_counts=True)[1]; a = np.cumsum(m) - m; return (v[o][a + (m - 1) // 2] + v[o][a + m // 2]) / 2
    low, high = np.minimum.reduceat(t, at), np.maximum.reduceat(t, at); w = np.unique(B.own, return_inverse=True)[1]; real_eave = np.where(np.isfinite(B.ground), B.ground, np.minimum.reduceat(real, at)) + B.eave; eave = real_eave + middle(w[i], t - real)[w]
    short = np.maximum(np.minimum(1.9, real_eave - np.maximum.reduceat(real, at)) - (eave - high), 1.8 - (eave - middle(i, t))); lift = np.zeros(w.max() + 1); np.maximum.at(lift, w, short); return low, eave + lift[w] - low


def looks(t, kind, area, roof, eave, dense, farm, key):
    """Kind and colours of a building from its tags, size and surroundings."""
    name, ty = t.get("name", ""), t.get("building", "yes"); wall, cover = colour(t.get("building:colour", "")), colour(t.get("roof:colour", "")); wall = MATERIAL.get(t.get("building:material"), -1) if wall < 0 else wall
    if kind == 2 and roof == CONE: return 2, TANK if area > 300 else SILO, TANK if area > 300 else DOME
    if kind == 2 and (ty in BARNS or ty == "yes" and dense < .1 and farm > .3 and not name): q = int(rnd([key], 3)[0] * 20); return 2, BARN_WALLS[q % 5] if wall < 0 else wall, BARN_ROOFS[q % 4] if cover < 0 else cover
    if kind == 1 and ty == "yes" and roof in (GABLE, HIP) and area < 350 and eave < 7 and not t.keys() & {"shop", "amenity", "office", "tourism", "leisure"}: kind = 0        # an office in a former house has no shop front
    return kind, wall, cover


def buildings(areas, blocked, T, dem, dens, farm, details=(), landmarks=(), note=None):
    """(info n x 10, ring vertices, centre and floor area of the homes). `blocked` = roads with their sidewalks and the decks, off which everything is kept; `farm` = share of farmland around, on the
    terrain grid; `landmarks` = parts of names that make a building a landmark; `note` = a dict that takes what make_room did."""
    lo, hi = np.array([FR.x0, FR.z0]) + 2 * CHUNK, np.array([FR.x1, FR.z1]) - 2 * CHUNK; B = surveyed((*(lo - REACH), *(hi + REACH))); mid = lambda B: np.array([r.mean(0) for r in B.rings]).reshape(-1, 2); near = lambda m: B.any(((mid(B) > lo - m) & (mid(B) < hi + m)).all(1)); B = B.pick(near(60))
    for d in details:                                             # it brings its own houses; one on its edge is in one of the two lists, or in both
        D = detailed(d, len(B) and B.own.max() + 1); G, E = polygons(B.rings), polygons(D.rings); a = shapely.area(G); i, j = shapely.STRtree(E).query(G, predicate="intersects"); both = np.bincount(i, shapely.area(shapely.intersection(G[i], E[j])), len(G)); full, both, inn = (np.bincount(B.own, v) for v in (a, both, a * shapely.contains_xy(d["poly"], *mid(B).T)))
        B = B.pick(((both < .2 * full) & (inn < .5 * full))[B.own]).plus(D)
    B = B.pick(near(60)); empty = np.zeros((0, 10)), np.zeros((0, 2)), np.zeros((0, 3))
    if not len(B): return empty
    B, move, what = make_room(B, blocked); k = near(0)
    if note is not None: note.update(what)
    B, move = B.pick(k), move[k]
    if not len(B): return empty
    low, high = seated(B, move, T, dem); tags = {t["@id"]: t for t, _ in areas if "building" in t}; c = mid(B); first = np.r_[True, B.own[1:] != B.own[:-1]]; dense, crop = at_grid(dens, *c.T), at_grid(farm, *c.T); seed = np.floor(rnd(B.key) * 256) / 256; rows, xz, homes, n = [], [], [], 0; top = np.zeros(B.own.max() + 1); np.maximum.at(top, B.own, B.eave)
    for i, r in enumerate(B.rings):
        t = tags.get(int(B.osm[i]), {}) if B.osm[i] else {}; name = t.get("name", "")
        if first[i]:
            one = B.wall[i] < 0; look = looks(t, int(B.kind[i]), B.area[i], B.roof[i], top[B.own[i]], dense[i], crop[i], int(B.key[i])) if one else (int(B.kind[i]), 0, 0)
            if name and B.area[i] > 250 and any(q in name for q in landmarks): look = 4, *look[1:]
            if look[0] == 0 and B.area[i] > 60: homes.append((*c[i], B.area[i]))
        elif "SUPERNAP" in name: continue
        kind, wall, cover = look if one else (look[0], B.wall[i], B.cover[i]); roof, rise, h = B.roof[i], B.rise[i], high[i]
        if "SUPERNAP" in name: kind, h, roof, rise, wall, cover = 4, 3.0, CONE, 34.0, 0xb9bcc0, 0x8d949c             # the pyramid Steelcase built as its research centre: one roof from the ground to the tip
        rows.append((n, len(r), low[i] - .5, h + .5, kind, seed[i], roof, rise, wall, cover)); xz.append(r); n += len(r)
    I = np.array(rows, float); I[:, [2, 3, 7]] = np.round(I[:, [2, 3, 7]] * 8) / 8; return I, np.concatenate(xz), np.array(homes).reshape(-1, 3)


# ── together with other things ────────────────────────

def beside(info, ring, body, stop, T, details=()):
    """Nothing twice: props.solids draws silos, tanks, water towers and open roofs from the map, the survey has them as buildings. The simple body stays and takes the height that was measured, but
    a large tank or hall in which one stands is the better picture of it. Returns what is left: (info, ring, body, stop)."""
    if not len(info) or not len(body): return info, ring, body, stop
    v0, n = info[:, 0].astype(int), info[:, 1].astype(int); R = np.split(ring, v0[1:]); G = polygons(R); area, eave, tip = shapely.area(G), info[:, 3] - .5, info[:, 3] - .5 + info[:, 7]; own = np.zeros(len(info), bool); c = np.array([r.mean(0) for r in R])
    for d in details: own |= shapely.contains_xy(d["poly"], *c.T)
    tree = shapely.STRtree(G); body = body.copy(); gone, lost, free = own.copy(), np.zeros(len(body), bool), np.ones(len(stop), bool); high = body[:, 2] - sample(T, body[:, 1], body[:, 3])
    for i in np.nonzero((body[:, 0] == 1) & (body[:, 5] >= 2.5) & (body[:, 6] > 5) & (high < 1))[0]:
        p = body[i, [1, 3]]; q = np.nonzero((np.hypot(*(body[:, [1, 3]] - p).T) < .2) & (body[:, 0] < 3))[0]; ball = q[body[q, 0] == 2]; tower = len(ball) and body[ball[0], 5] > 1.5 * body[i, 5]; r = body[q, 5].max() / 2; disc = shapely.Point(p).buffer(r); k = tree.query(disc, predicate="dwithin", distance=8); k = k[~own[k]]; both = shapely.area(shapely.intersection(G[k], disc))
        larger = k[shapely.contains_xy(G[k], *p) & (area[k] > (2.5 if not tower else 1.5) * disc.area) & (tip[k] < 25)]
        if len(larger): lost[q] = True; free &= np.hypot(*(stop[:, :2] - p).T) > r + 1; gone[larger] = own[larger]; continue
        same = (np.hypot(*(c[k] - p).T) < r + 8) & (eave[k] > 15) | (both > 0) & (area[k] < 300) & (np.hypot(*(c[k] - p).T) < r + 3) if tower else (both > .4 * area[k]) | (both > .5 * disc.area); m = k[same]; gone[m] = True; seen = m[eave[m] > (15 if tower else 3)] if tower else k[both > .5 * disc.area]
        if not len(seen): continue
        up = tip[seen].max() - (body[ball[0], 2] + body[ball[0], 6] - body[i, 2] - .5) if tower else eave[seen].max() - (body[i, 6] - .5)
        for b in q: body[b, 2] += up * (b != i); body[b, 6] += up * (b == i)
    for i in np.nonzero((body[:, 0] == 0) & (np.minimum(body[:, 5], body[:, 7]) > 3) & (high > 2) & (body[:, 6] < 1))[0]:
        w, s = np.cos(body[i, 4]), np.sin(body[i, 4]); f = shapely.Polygon([(body[i, 1] + w * u + s * v, body[i, 3] - s * u + w * v) for u, v in np.array([(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]) * body[i, [5, 7]]]); k = tree.query(f, predicate="intersects"); both = shapely.area(shapely.intersection(G[k], f)); gone[k[(both > .5 * area[k]) & (both > .35 * f.area) & (eave[k] < high[i] + 2) & ~own[k]]] = True
    keep = np.nonzero(~gone | own)[0]; I = info[keep].copy(); I[:, 0] = np.cumsum(I[:, 1]) - I[:, 1]; return I, np.concatenate([R[k] for k in keep] or [np.zeros((0, 2))]), body[~lost], stop[free]


def top_at(p):
    """Height of the building over a point, from the ground to the highest tip; 0 if there is none."""
    B = surveyed((p[0] - REACH, p[1] - REACH, p[0] + REACH, p[1] + REACH)); k = B.any(shapely.contains_xy(polygons(B.rings), *p)) if len(B) else []; return float((B.eave + B.rise)[k].max()) if np.any(k) else 0.0
