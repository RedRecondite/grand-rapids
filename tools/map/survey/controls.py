#!/usr/bin/env python3
"""What controls every arm of every junction of the road network, and where the signs and stop lines are.

  python3 tools/map/survey/controls.py            solve for the network now in raw/cache/county/ (about a minute), save to raw/cache/survey/controls.npz
  python3 tools/map/survey/controls.py check      the same with 30 % of the state's junctions held back, compared with them; consistency of the saved result
  controls.solve()        the first of these           controls.ready()      solve only if the saved result belongs to another network
  controls.block(rect)    signs, stop lines and kinds in and around a rectangle, numbered as county.block(rect) numbers nodes and edges

Four sources, none complete, are weighed against each other (class Judge):
  the state's junction inventory (raw/mdot/, junctions of main roads: signal, all stop, minor road stops, yield, nothing), which does not say which arm stops
  signs and lights drawn on the map (few), and a dozen junctions read off aerial photos (PHOTOS)
  thin poles where a sign would stand, from the LiDAR survey (controls_lidar.py): it sees three signs in ten, and a pole at 3 % of the arms without a sign. The only witness for residential streets
  a rule: which road goes through, and how likely a sign is, learned from the other three every time, so there are no numbers to keep up to date

Kinds of an arm (KINDS):
  0 free      right of way, or nothing to give way to              4 signal
  1 stop      this arm stops, the road it meets does not           5 gives way without a sign: merging, private drives, alleys, streets where nobody put one up, the short piece between two carriageways
  2 allway    everybody stops                                      6 away: one-way, nobody arrives here
  3 yield
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import functools, glob, gzip, hashlib, itertools, json, pathlib, sys
from collections import Counter, defaultdict
from multiprocessing import get_context
from types import SimpleNamespace
import numpy as np, shapely
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common import *
from network import drivable, CLS_OF
from scipy.optimize import minimize
from scipy.spatial import cKDTree

COUNTY, OUT = CACHE / "county", CACHE / "survey"
KINDS = ("free", "stop", "allway", "yield", "signal", "unsigned", "away"); FREE, STOP, ALLWAY, YIELD, SIGNAL, UNSIGNED, AWAY = range(7)
SOURCES = ("rule", "survey", "inventory", "map"); RULE, SURVEY, INVENTORY, MAP = range(4)
FILES = ("e_a", "e_b", "e_at", "e_box", "e_cls", "e_name", "e_lanes", "e_flags", "e_speed", "e_width", "e_stroke", "x", "t", "w", "s_deck")
JOBS = 6


# ── the network at hand ───────────────────────────────

def network():
    """Nodes and arms of the saved network. Arm k = end of edge k at its node a, arm k + number of edges = its end at node b."""
    N = SimpleNamespace(**{n: np.load(COUNTY / f"{n}.npy") for n in FILES}, names=json.load(open(COUNTY / "meta.json"))["names"]); ne = N.ne = len(N.e_a); nn = N.nn = int(max(N.e_a.max(), N.e_b.max())) + 1; at = N.at = N.e_at.astype(int); N.X = np.zeros((nn, 2)); N.X[N.e_a] = N.x[at[:-1]]; N.X[N.e_b] = N.x[at[1:] - 1]
    step = np.r_[0, np.hypot(*np.diff(N.x, axis=0).T)]; step[at[:-1]] = 0; N.cum = np.cumsum(step); two = lambda v: np.tile(v, 2); N.node = np.r_[N.e_a, N.e_b]; N.edge = two(np.arange(ne)); N.start = np.arange(2 * ne) < ne; N.far = np.r_[N.e_b, N.e_a]; N.L = two(N.cum[at[1:] - 1] - N.cum[at[:-1]])
    N.cls, N.name, N.speed, N.lanes, N.one, N.unpaved = two(N.e_cls), two(N.e_name), two(N.e_speed), two(N.e_lanes), two(N.e_flags & 1) > 0, two(N.e_flags & 4) > 0; N.arrives, N.leaves = ~(N.one & N.start), ~(N.one & ~N.start); N.half = N.w[np.r_[at[:-1], at[1:] - 1]]
    N.street = two(np.bincount(N.e_stroke[:, 0], N.L[:ne])[N.e_stroke[:, 0]])                     # length of the whole street an arm belongs to
    N.deg = np.bincount(N.node, minlength=nn); N.of = np.split(np.argsort(N.node, kind="stable"), np.cumsum(N.deg)[:-1]); v = along(N, np.arange(2 * ne), 16.0)[0] - N.X[N.node]; N.dir = v / np.maximum(np.hypot(*v.T), 1e-6)[:, None]
    N.half_of = np.full(2 * ne, -1)                                                               # where a divided road ends or crosses: the arm of its other carriageway on the same side of the junction
    for k in np.flatnonzero(N.one & N.arrives).tolist():
        o = [q for q in N.of[N.node[k]].tolist() if N.one[q] and not N.arrives[q] and N.name[q] == N.name[k] and N.cls[q] == N.cls[k] and N.names[N.name[k]] and N.dir[q] @ N.dir[k] > .3]
        if o: q = max(o, key=lambda q: N.dir[q] @ N.dir[k]); N.half_of[[k, q]] = q, k
    first = np.ones(len(N.x), bool); first[at[1:] - 1] = False; s = np.flatnonzero(first); N.p_edge = np.repeat(np.arange(ne), np.diff(at) - 1); N.p_first = s; N.pa = N.x[s]; v = N.x[s + 1] - N.pa; N.pl = np.maximum(np.hypot(*v.T), 1e-9); N.pu = v / N.pl[:, None]; N.pw = np.maximum(N.w[s], N.w[s + 1])      # pieces of road between two samples
    N.tree = shapely.STRtree(shapely.linestrings(np.stack([N.x[s], N.x[s + 1]], 1))); return N


def _at(N, arm, s):
    """Place on the running length N.cum of the point s metres from the node, and the piece of road it is on."""
    e, st = N.edge[arm], N.start[arm]; c0, c1 = N.cum[N.at[e]], N.cum[N.at[e + 1] - 1]; s = np.clip(s, 0, c1 - c0); t = np.where(st, c0 + s, c1 - s); return t, np.clip(np.searchsorted(N.cum, t, "right") - 1, N.at[e], N.at[e + 1] - 2)


def along(N, arm, s):
    """(point, unit direction away from the node) at s metres from the node along each arm, at most to the far end."""
    t, k = _at(N, arm, s); a, v = N.x[k], N.x[k + 1] - N.x[k]; l = np.maximum(np.hypot(*v.T), 1e-9); return a + v * ((t - N.cum[k]) / l)[:, None], v / l[:, None] * np.where(N.start[arm], 1, -1)[:, None]


def tags_of(N, osm):
    """The tags of the way each edge came from: the network keeps only class and name."""
    ways = [w for w in osm.ways.values() if drivable(w["tags"]) and len(osm.line(w)) > 1]; P = [np.array(osm.line(w)) for w in ways]; own = np.repeat(np.arange(len(P)), [len(p) - 1 for p in P]); A, B = np.concatenate([p[:-1] for p in P]), np.concatenate([p[1:] for p in P])
    cls = np.array([CLS_OF[w["tags"]["highway"]] for w in ways]); tree = shapely.STRtree(shapely.linestrings(np.stack([A, B], 1))); U = (B - A) / np.maximum(np.hypot(*(B - A).T), 1e-9)[:, None]; vote = [Counter() for _ in range(N.ne)]
    for f in (.3, .5, .7):
        p, d = along(N, np.arange(N.ne), f * N.L[:N.ne]); e, s = tree.query(shapely.points(p), predicate="dwithin", distance=9); q = shapely.distance(shapely.points(p[e]), tree.geometries[s]) + 25 * (1 - np.abs((U[s] * d[e]).sum(1))) + 12 * (cls[own[s]] != N.e_cls[e])
        o = np.lexsort((q, e)); e, s, q = e[o], s[o], q[o]; k = np.r_[True, e[1:] != e[:-1]] & (q < 12)
        for i, j in zip(e[k].tolist(), own[s[k]].tolist()): vote[i][j] += 1
    return [ways[v.most_common(1)[0][0]]["tags"] if v else {} for v in vote]


# ── the witnesses ─────────────────────────────────────

def map_signs(N, osm):
    """Signs and lights drawn on the map. -> sign per arm (0 where none is drawn), {node: kind} for signs drawn on the junction itself, positions of real traffic lights"""
    kinds = {"stop": STOP, "give_way": YIELD}; want = {i: n["tags"] for i, n in osm.nodes.items() if n["tags"].get("highway") in ("stop", "give_way", "traffic_signals", "mini_roundabout")}; on = defaultdict(list); J = np.flatnonzero(N.deg > 2); near = cKDTree(N.X[J]); arm, spot, lights = np.zeros(2 * N.ne, np.int8), {}, []
    for w in osm.ways.values():
        if drivable(w["tags"]):
            for k, n in enumerate(w["nodes"]):
                if n in want: on[n].append((w, k))
    for i, t in want.items():
        p = np.array(osm.xy[i]); d, k = near.query(p); n = int(J[k]); h = t["highway"]; kind = ALLWAY if t.get("stop") == "all" else kinds.get(h)
        if h == "traffic_signals":
            if t.get("traffic_signals") not in ("blinker", "pedestrian_crossing", "crossing") and on[i]: lights.append(p)
            elif t.get("stop") == "all" and d < 4: spot[n] = ALLWAY
        elif h == "mini_roundabout":
            if d < 6: spot[n] = YIELD
        elif on[i] and d < 4 and (len(on[i]) > 1 or "direction" not in t): spot[n] = kind
        elif on[i]:
            w, _ = on[i][0]; l = np.array(osm.line(w)); k = int(np.hypot(*(l - p).T).argmin()); v = l[min(k + 1, len(l) - 1)] - l[max(k - 1, 0)]; v = v / max(np.hypot(*v), 1e-6); s = N.tree.query(shapely.Point(p), predicate="dwithin", distance=9); s = s[(np.abs(N.pu[s] @ v) > .8) & (N.e_cls[N.p_edge[s]] == CLS_OF[w["tags"]["highway"]])]
            if not len(s): continue
            s = s[np.argmin(shapely.distance(shapely.Point(p), N.tree.geometries[s]))]; e = int(N.p_edge[s]); run = N.cum[N.p_first[s]] - N.cum[N.at[e]] + (p - N.pa[s]) @ N.pu[s]; left = N.L[e] - run
            way = {"forward": 1, "backward": -1}.get(t.get("direction"), 0) * (-1 if w["tags"].get("oneway") == "-1" else 1); to_b = way * (N.pu[s] @ v) > 0 if way else True if N.one[e] else left < run
            if (left if to_b else run) < 45: arm[e + N.ne * to_b] = kind
    return arm, spot, np.array(lights).reshape(-1, 2)


def inventory(N, reach=25.0):
    """The state's junction inventory, one row per position, and the row for every node (-1 where there is none). Nearest first; a different number of arms counts as 4 m each."""
    P = defaultdict(list)
    for f in sorted(glob.glob(str(RAW / "mdot" / "p_*.json.gz"))):
        for r in json.load(gzip.open(f)): P[round(r["p"][0], 6), round(r["p"][1], 6)].append(r["a"])
    keys = list(P); code = np.array([_code([a["TrafficControl"] for a in P[k]]) for k in keys]); arms = [len({a["ApproachId"] for a in P[k]}) for k in keys]
    pos = np.column_stack(proj(np.array([k[1] for k in keys]), np.array([k[0] for k in keys]))) + (.4, .9)      # its lines lie a metre north-west of the map's
    J = np.flatnonzero(N.deg > 2); C = []; row = np.full(N.nn, -1); used = set()
    for i, l in enumerate(cKDTree(N.X[J]).query_ball_point(pos, reach)): C += [(np.hypot(*(N.X[J[k]] - pos[i])) + 4 * abs(int(N.deg[J[k]]) - arms[i]), i, int(J[k])) for k in l]
    for _, i, n in sorted(C):
        if row[n] < 0 and i not in used: row[n] = i; used.add(i)
    return pos, code, row


def _code(l):
    """One answer for a position: lights if any row says so, else the most frequent of the known codes; -1 where none is given."""
    c = Counter(v for v in l if v is not None); return 5 if c[5] else c.most_common(1)[0][0] if +c else -1


def poles_seen(N):
    """Did the survey find a thin pole where the sign of each arm would stand? -> (looked, seen) per arm. That place is beside the arm's own lanes, 2.5 to 14 m short of the road it meets
    (real widths, not the game's), and the pole ends 1.9 to 3.6 m above the ground."""
    looked, seen = np.zeros(2 * N.ne, bool), np.zeros(2 * N.ne, bool)
    if not (OUT / "control_poles.npy").exists(): log("no survey of poles: run controls_lidar.py for signs on residential streets"); return looked, seen
    p = np.load(OUT / "control_poles.npy").astype(float); p = p[(p[:, 2] > 1.9) & (p[:, 2] < 3.6) & ((p[:, 5] <= 2) | (p[:, 3] > 50000))]; q = p[:, :2] + (WX0, WZ0); arms = np.flatnonzero((N.deg[N.node] > 2) & N.arrives & (N.L > 22)); arms = arms[surveyed(N.X[N.node[arms]])]; looked[arms] = True
    near = cKDTree(q).query_ball_point(N.X[N.node[arms]], 34); k = np.repeat(np.arange(len(arms)), [len(l) for l in near]); q = q[np.fromiter((i for l in near for i in l), int, len(k))]; s = np.arange(2.0, 33, 2.0)
    P, D = along(N, np.repeat(arms, len(s)), np.tile(s, len(arms))); P, D = P.reshape(len(arms), -1, 2), D.reshape(len(arms), -1, 2); i = ((q[:, None] - P[k]) ** 2).sum(2).argmin(1); v, d = q - P[k, i], D[k, i]
    cross = np.array([max((N.half[o] for o in N.of[N.node[a]].tolist() if o != a and abs(N.dir[o] @ N.dir[a]) < .8), default=N.half[a]) for a in arms.tolist()]); u, off = s[i] + (v * d).sum(1) - cross[k] / 1.5, v[:, 0] * d[:, 1] - v[:, 1] * d[:, 0] - N.half[arms[k]] / 1.5
    seen[arms[np.unique(k[(u > 2.5) & (u < 14) & (off > -.5) & (off < 4)])]] = True; return looked, seen


def surveyed(p):
    """Do these points lie in the LiDAR survey?"""
    E = json.load(open(RAW / "lidar" / "ept.json")); size = (E["bounds"][3] - E["bounds"][0]) / 2 ** E["depth"]; have = np.array([int(f.stem.split("_")[0]) * 1000 + int(f.stem.split("_")[1]) for f in (RAW / "lidar").glob("*_*.zip")])
    X, Y = np.radians(p[:, 0] / KX + LON0) * 6378137, np.arcsinh(np.tan(np.radians(LAT0 - p[:, 1] / KZ))) * 6378137; return np.isin(((X - E["bounds"][0]) // size).astype(int) * 1000 + ((Y - E["bounds"][1]) // size).astype(int), have)


def overhead(N, nodes):
    """Points of the survey 4.2 to 9.5 m above the real roadway of each junction: spans, mast arms and signal heads, or the odd tree."""
    f = OUT / "control_overhead.npy"
    if not f.exists() or not len(nodes): return np.zeros(len(nodes), int)
    q = np.load(f)[:, :2].astype(float) + (WX0, WZ0); near = cKDTree(q).query_ball_point(N.X[nodes], 20); out = np.zeros(len(nodes), int)
    for i, (n, l) in enumerate(zip(nodes.tolist(), near)):
        if l: v = q[l] - N.X[n]; a = N.of[n]; t = v @ N.dir[a].T; off = np.abs(v[:, :1] * N.dir[a][:, 1] - v[:, 1:] * N.dir[a][:, 0]); out[i] = ((t > -4) & (off < N.half[a] / 1.5 - .5)).any(1).sum()
    return out


# ── the verdict ───────────────────────────────────────

PAIR = ("straight", "same name", "class", "unclassified", "speed", "length", "lanes", "unpaved")
KIND = ("one", "nobody arrives", "cross", "through secondary up", "through tertiary", "minor tertiary up", "equal", "minor service", "minor one-way", "crossover", "minor merges", "minor short", "minor unnamed", "minor same name", "minor private", "minor unpaved", "minor length", "minor dead end", "dense", "near free", "near all")
CLAIMS = {10: 0, 2: 0, 4: 0, 1: 1, 3: 2, 7: 3}   # inventory code -> what it says: the minor road stops or yields; nothing; all stop; a flashing light, which can go with either
FLASHING = .01, .05, .2                            # how much likelier a flashing light is where nobody, the minor road, everybody stops. Not learned: the learning talks itself into "always everybody". Of 22 such
                                                   # junctions drawn at random, aerial photos show 6 where everybody stops, 6 where the main road does not and 10 that cannot be read; the poles say one in seven, 4 to 40 %
# Read off aerial photos (USDA NAIP): x, z, and STOP = the main road has no stop line; ALLWAY = a stop line on every arm. They count like a sign on the map
PHOTOS = ((650, 20322, ALLWAY), (-311, 1811, ALLWAY), (-333, 1811, ALLWAY), (-902, 4086, ALLWAY), (-6501, -28225, ALLWAY), (-1715, -89, ALLWAY), (2696, 3453, ALLWAY),
          (-1158, -2179, STOP), (-4199, 17642, STOP), (-8111, -28531, STOP), (-1366, -2590, STOP), (-7431, 7206, STOP), (17988, -13292, STOP))
NEAR_BY = 700.0                                    # neighbourhoods are alike within about this distance


def choices(N, T, nodes, drawn):
    """Every way to choose the road that goes straight through each junction, one row each: of = node, pair = its arms, two or, where it is divided, up to four (filled up with 2 * N.ne = none),
    a = what speaks for the choice (PAIR), b = what bears on whether the others carry a sign (KIND). A node where one road takes up all arms has no row: nobody gives way.
    Two things are not left to weights: a primary or secondary road never gives way to a lesser one or to a ramp (none of the 145 signs on the map at such junctions says otherwise), and no road
    gives way to a ramp that crosses or joins it; unless a sign on the map (`drawn`, per arm) stands there."""
    blank = N.names.index(""); tag = T * 2; plain = np.array([t.get("highway") == "unclassified" for t in tag]) * 1.0; private = np.array([t.get("access") in ("private", "no", "customers", "permit") for t in tag]); dead = (N.deg[N.far] == 1) | (N.far == N.node); J = np.flatnonzero(N.deg > 2); dense = np.zeros(N.nn); dense[J] = cKDTree(N.X[J]).query_ball_point(N.X[J], 400, return_length=True)
    rank = np.where(N.cls == RAMP, SEC + .5, N.cls); rows = []
    for n in nodes.tolist():
        a = N.of[n].tolist(); ways = {}
        for i, j in itertools.combinations(a, 2):
            if N.half_of[i] == j or not (N.arrives[i] and N.leaves[j] or N.arrives[j] and N.leaves[i]): continue
            t = sorted({i, j, int(N.half_of[i]), int(N.half_of[j])} - {-1}); bend = N.dir[i] @ N.dir[j]
            if tuple(t) not in ways or bend < ways[tuple(t)][2]: ways[tuple(t)] = i, j, bend, bend < -.3 or N.name[i] == N.name[j] != blank
        if any(len(t) == len(a) for t in ways): continue
        fair = [t for t, (i, j, _, ok) in ways.items() if ok and not drawn[list(t)].any()]; best = [t for t in fair if max(rank[list(t)]) <= SEC and max(rank[list(t)]) < min(rank[q] for q in a if q not in t)] or ([t for t in fair if (N.cls[list(t)] != RAMP).all()] and [t for t in ways if (N.cls[list(t)] != RAMP).all()])
        for t in best or ways:
            i, j, bend, _ = ways[t]; rest = [q for q in a if q not in t]; m = [q for q in rest if N.arrives[q]]; q = min(m or rest, key=lambda q: (rank[q], -N.street[q])); turn = max((-(N.dir[q] @ N.dir[k]) for k in t if N.leaves[k])); up = max(rank[i], rank[j])
            rows.append((n, *t, *[2 * N.ne] * (4 - len(t)), min(-bend, .9), N.name[i] == N.name[j] != blank, -(rank[i] + rank[j]), -(plain[i] + plain[j]), (N.speed[i] + N.speed[j]) / 10, np.log(N.street[i] * N.street[j] + 1) / 5, (N.lanes[i] + N.lanes[j]) / 2, -(N.unpaved[i] + N.unpaved[j] + 0),
                         1, not m, len(a) > 3, up <= SEC, up == TER, rank[q] <= TER, rank[q] == up, N.cls[q] == SVC, N.one[q], len(m) > 0 and N.one[[q, i, j]].all() and turn <= .77, len(m) > 0 and turn > .77, N.L[q] < 30, N.name[q] == blank, blank != N.name[q] in N.name[[i, j]], private[q], N.unpaved[q], np.log(N.street[q] + 1) / 5, dead[q], np.log(dense[n]) / 3, 0, 0))
    R = np.array(rows, float); return SimpleNamespace(of=R[:, 0].astype(int), pair=R[:, 1:5].astype(int), a=R[:, 5:5 + len(PAIR)], b=R[:, 5 + len(PAIR):])


class Judge:
    """Weighs all the ways each junction could be controlled: which road goes through, and whether nobody (0), the others (1) or everybody (2) carries a sign.
    prior = softmax(PAIR * weights) * softmax(KIND * weights), times how likely the evidence is under each. The weights and the reliability of every witness are learned together from all junctions."""
    def __init__(s, N, C, looked, seen, code):
        """code = inventory code per node, 0 where it says nothing or is not to be used"""
        s.N, s.C, s.n = N, C, len(C.of); s.nodes, s.first, s.own = np.unique(C.of, return_index=True, return_inverse=True); s.m = len(s.nodes); s.claim = np.array([CLAIMS.get(c, -1) for c in code[s.nodes].tolist()])
        s.table = np.array([[.35, .6, .04, 0], [.85, .1, .03, 0], [.25, .05, .5, 0]]); s.table[:, 3] = FLASHING; s.sees = np.array([.4, .02])          # claims (columns) given the truth (rows); a pole is seen where there is a sign, where there is none
        ok = looked & N.arrives; tot = [np.bincount(N.node, ok & v, N.nn)[C.of] for v in (seen, ~seen)]; s.minor = [t - np.r_[v & ok, False][C.pair].sum(1) for t, v in zip(tot, (seen, ~seen))]; s.all = tot; s.extra = np.zeros((s.n, 3)); s.b = C.b.copy(); k = s.b.shape[1]
        s.wa, s.wn, s.wl = np.array([3, 1.3, .7, 1.5, 2, .3, 0, 1.0]), np.zeros(k), np.zeros(k); s.wn[0], s.wl[0] = -1.0, -3.0
        x = N.X[s.nodes]; q = cKDTree(x).query_ball_point(x, 2.2 * NEAR_BY); s.pi = np.repeat(np.arange(s.m), [len(l) for l in q]); s.pj = np.fromiter((i for l in q for i in l), int, len(s.pi)); k = s.pi != s.pj; s.pi, s.pj = s.pi[k], s.pj[k]; s.pw = np.exp(-((x[s.pi] - x[s.pj]) ** 2).sum(1) / 2 / NEAR_BY ** 2)

    def told(s, arm, spot):
        """Signs on the map: each choice that contradicts one becomes unlikely."""
        for k in np.flatnonzero(arm).tolist():
            i = np.searchsorted(s.nodes, s.N.node[k])
            if i == s.m or s.nodes[i] != s.N.node[k]: continue
            r = np.flatnonzero(s.own == i); s.extra[r, 0] -= 4; s.extra[r[(s.C.pair[r] == k).any(1)], 1] -= 4; s.extra[r, 1 if arm[k] == ALLWAY else 2] -= 3
        for n, kind in spot.items():
            i = np.searchsorted(s.nodes, n)
            if i < s.m and s.nodes[i] == n: r = np.flatnonzero(s.own == i); s.extra[r, 0] -= 4; s.extra[r, 1 if kind == ALLWAY else 2] -= 4

    def prior(s, w):
        na, nb = len(PAIR), len(KIND); za = s.C.a @ w[:na]; za -= np.maximum.reduceat(za, s.first)[s.own]; pa = np.exp(za); pa /= np.bincount(s.own, pa)[s.own]; Z = np.stack([s.b @ w[na:na + nb], np.zeros(s.n), s.b @ w[na + nb:]], 1); pt = np.exp(Z - Z.max(1, keepdims=True)); return pa, pt / pt.sum(1, keepdims=True)

    def evidence(s):
        """Likelihood of what was seen and claimed, per choice and kind of control; the best of each junction = 1."""
        y, n = np.log(s.sees), np.log(1 - s.sees); (a1, a0), (m1, m0) = s.all, s.minor; L = np.stack([a1 * y[1] + a0 * n[1], m1 * y[0] + m0 * n[0] + (a1 - m1) * y[1] + (a0 - m0) * n[1], a1 * y[0] + a0 * n[0]], 1) + s.extra; g = s.claim[s.own]; k = g >= 0; L[k] += np.log(s.table[:, g[k]].T); return np.exp(L - np.maximum.reduceat(L.max(1), s.first)[s.own][:, None])

    def weigh(s):
        pa, pt = s.prior(s.w); p = pa[:, None] * pt; r = p * s.evidence(); return r / np.bincount(s.own, r.sum(1))[s.own][:, None], p

    def learn(s, rounds=4):
        na, nb = len(PAIR), len(KIND); s.w = np.r_[s.wa, s.wn, s.wl]
        for _ in range(rounds):
            L = s.evidence()
            def loss(w):
                pa, pt = s.prior(w); r = pa[:, None] * pt * L; t = np.bincount(s.own, r.sum(1)); r /= t[s.own][:, None]; ra = r.sum(1); g = r - ra[:, None] * pt; return -np.log(t).sum() + .5 * (w * w).sum(), w - np.r_[(ra - pa) @ s.C.a, g[:, 0] @ s.b, g[:, 2] @ s.b]
            s.w = minimize(loss, s.w, jac=True, method="L-BFGS-B", options=dict(maxiter=150)).x; r, p = s.weigh(); g = s.claim[s.own]; k = g >= 0; t = np.stack([np.bincount(g[k], r[k, c], 4) for c in range(3)]) + .5; s.table = t / t.sum(1, keepdims=True); s.table[:, 3] = FLASHING
            k = g == 0; hit, miss = ((r[k, 1] * m[k] + r[k, 2] * a[k]).sum() for m, a in zip(s.minor, s.all)); tot = [(r[k].sum(1) * a[k]).sum() for a in s.all]; s.sees = np.clip([(hit + 4) / (hit + miss + 10), (tot[0] - hit + 1) / (sum(tot) - hit - miss + 50)], .005, .8)     # judged where the inventory says that the minor road has a sign
            for c, t in ((-2, 0), (-1, 2)): e = np.bincount(s.own, r[:, t] - p[:, t]); s.b[:, c] = 5 * (np.bincount(s.pi, s.pw * e[s.pj], s.m) / (np.bincount(s.pi, s.pw, s.m) + 2))[s.own]        # more or fewer signs around here than the rule expects?
        return s


def signals(N, code, lights, pos, codes, use_state=True):
    """Junctions with traffic lights. The inventory and the map each miss some of the other's, so both count. The survey cannot settle it: it sees something hanging over the road at nine in ten of
    the junctions that both list and at eight in ten that only the inventory lists, and it was flown in 2017. A light on the map belongs to the nearest junction where at least two streams meet, but
    not to one that the inventory gives another control when lights are listed next to it: drawn on the approach, a light can be nearer to an alley. -> flag per node, list of the disagreements"""
    n_in = np.bincount(N.node, N.arrives, N.nn); lo = np.full(N.nn, 9); np.minimum.at(lo, N.node, N.cls); hi = np.zeros(N.nn, int); np.maximum.at(hi, N.node, N.cls); able = (N.deg > 2) & (n_in > 1) & (lo > MOT) & (hi > RAMP); J = np.flatnonzero(able); d, k = cKDTree(N.X[J]).query(lights, distance_upper_bound=32)
    state_at = pos[codes == 5]; near_light = cKDTree(lights).query(N.X)[0]; near_state = cKDTree(state_at).query(N.X)[0]; drawn = np.zeros(N.nn, bool); drawn[J[k[np.isfinite(d)]]] = True; drawn &= (code <= 0) | (code == 5) | (near_state > 40); state = able & (code == 5)
    if use_state:                                                # lights of the inventory that have no junction yet: they go to the nearest one, or where that has no crossing traffic to the nearest without an entry of its own
        lost = state_at[cKDTree(N.X[drawn | state]).query(state_at)[0] > 40]; J, F = np.flatnonzero(N.deg > 2), np.flatnonzero(able & (code <= 0)); (d, k), (g, f) = cKDTree(N.X[J]).query(lost), cKDTree(N.X[F]).query(lost); own = able[J[k]]; state[np.where(own, J[k], F[f])[np.where(own, d, g) < 25]] = True
    out = drawn | state
    odd = np.flatnonzero(drawn & ~state & (near_state > 40) | state & ~drawn & (near_light > 40))
    return out, [dict(x=round(float(N.X[n, 0])), z=round(float(N.X[n, 1])), roads=sorted({N.names[N.name[q]] for q in N.of[n]} - {""}), inventory=int(code[n]), map=bool(drawn[n]), overhead=int(o) if v else None) for n, o, v in zip(odd.tolist(), overhead(N, odd), surveyed(N.X[odd]))]


def decide(N, osm, use=None, drawn=True, view=None):
    """Kind, source and certainty of every arm, and the junctions with lights. For the check: `use` = nodes whose inventory code may be used, `drawn` = believe the signs on the map, `view` = nodes where the survey may be used."""
    T = tags_of(N, osm); arm, spot, lights = map_signs(N, osm); arm_shown = arm; arm = arm if drawn else 0 * arm; J = np.flatnonzero(N.deg > 2)
    if drawn:
        for x, z, k in PHOTOS: n = int(J[np.hypot(*(N.X[J] - (x, z)).T).argmin()]); spot[n] = k; lights = lights[np.hypot(*(lights - N.X[n]).T) > 35]
    pos, codes, row = inventory(N); code = np.where(row >= 0, codes[row], 0); code = code if use is None else np.where(use, code, 0); looked, seen = poles_seen(N); shown = looked, seen; log("witnesses read")
    if view is not None: looked, seen = looked & view[N.node], seen & view[N.node]
    light, report = signals(N, code, lights, pos, codes, use is None); ring = np.array([t.get("junction") in ("roundabout", "circular") for t in T] * 2) & N.one; on_ring = np.bincount(N.node, ring, N.nn) > 1; mini = np.isin(np.arange(N.nn), [n for n, k in spot.items() if k == YIELD]); fast = np.bincount(N.node, N.cls == MOT, N.nn) > 0
    kind = np.where(N.arrives, FREE, AWAY); source = np.zeros(2 * N.ne, int); sure = np.ones(2 * N.ne); at = lambda f: f[N.node] & N.arrives & (N.deg[N.node] > 2)
    kind[at(fast) & (N.cls != MOT)] = UNSIGNED; kind[at(on_ring) & ~ring] = YIELD; kind[at(mini & ~on_ring)] = YIELD; source[at(mini | on_ring)] = MAP; kind[at(light)] = SIGNAL; source[at(light)] = np.where(code[N.node] == 5, INVENTORY, MAP)[at(light)]
    J = np.flatnonzero((N.deg > 2) & (np.bincount(N.node, N.arrives, N.nn) > 1) & ~light & ~on_ring & ~mini & ~fast); C = choices(N, T, J, arm > 0); W = Judge(N, C, looked, seen, code); W.told(arm, {n: k for n, k in spot.items() if k != YIELD}) if drawn else None; W.learn(); r, p = W.weigh(); log(f"{W.m} junctions judged; the survey sees {W.sees[0]:.0%} of the signs, and {W.sees[1]:.1%} poles where none stands")
    last = np.r_[W.first[1:], W.n]
    for i, n in enumerate(W.nodes.tolist()):
        k = np.arange(W.first[i], last[i]); q = r[k]; mass = q.sum(0); t = int(mass.argmax()); b = k[q[:, min(t, 1)].argmax()]; a = N.of[n]; a = a[N.arrives[a]]                      # first who carries a sign, then which road goes through
        if t == 2 and len(a) > 1: kind[a] = ALLWAY
        else:
            pair = C.pair[b][C.pair[b] < 2 * N.ne]; m = a[~np.isin(a, pair)]; plain = (N.cls[m] == SVC) & ~seen[m] & (arm[m] == 0) & (code[n] not in (10, 2, 4)); slip = (code[n] == 4) | (arm[m] == YIELD) | (code[n] == 0) & (arm[m] == 0) & N.one[m] & (N.one[pair].all() | (W.C.b[b, KIND.index("minor merges")] > 0)); kind[m] = UNSIGNED if t == 0 else np.where(plain, UNSIGNED, np.where(slip, YIELD, STOP))
        sure[a] = r[b, 1] if t == 1 else mass[t]; source[a] = MAP if arm[a].any() or n in spot else INVENTORY if code[n] in CLAIMS else SURVEY if looked[a].any() and seen[a].any() else RULE
    return SimpleNamespace(kind=kind, source=source, sure=sure, light=light, report=report, judge=W, code=code, row=row, codes=codes, looked=shown[0], seen=shown[1], arm=arm_shown, spot=spot, tags=T)


# ── places for signs and stop lines ───────────────────

WALK, FILLET, RAMP_FILLET, SMALL_FILLET = 2.6, 9.0, 16.0, 3.0      # as in ground.py and corridor.py: width of a sidewalk, radius of the corners where streets meet, where a ramp begins, where they meet at less than 55 degrees
LINE_GAP = 3.0           # from the edge of the road that crosses to the stop line: room for the sidewalk that goes on across the mouth
CROSSWALK = 3.5          # at traffic lights the line stands back behind the crosswalk (dress.paint)
CLEAR = .45              # between the back of the sidewalk and the pole
FAR = 32.0               # a stop line further than this from the junction belongs to nothing
ROOM = 7.0               # metres a car needs to wait between two halves of one junction


def _near(N, arms, reach):
    """The pieces of road around the node of each arm."""
    nodes, inv = np.unique(N.node[arms], return_inverse=True); ni, si = N.tree.query(shapely.points(N.X[nodes]), predicate="dwithin", distance=reach); l = np.split(si, np.searchsorted(ni, np.arange(1, len(nodes)))); return [l[i] for i in inv]


def lines(N, arms):
    """Metres from the node to the stop line for each arm: the first place where the lanes that arrive are clear of every other road. The game's wide roads can hide that place where the other
    carriageway or a road merging at a sharp angle runs alongside: then it is enough to be clear of the real width of those. A road that ends here counts as if it went on across the arm: who turns out
    of it needs that room. NaN where the arm is over before that."""
    out = np.full(len(arms), np.nan); s = np.arange(2.0, FAR + .1, .5); near = _near(N, arms, 75); P, D = along(N, np.repeat(arms, len(s)), np.tile(s, len(arms))); P, D = P.reshape(len(arms), -1, 2), D.reshape(len(arms), -1, 2)
    for k, arm in enumerate(arms.tolist()):
        q = near[k][N.p_edge[near[k]] != N.edge[arm]]; n = int(np.searchsorted(s, min(FAR, N.L[arm] - 1) + .1)); r = np.column_stack([D[k, :n, 1], -D[k, :n, 0]]); beside = np.abs(D[k, :n] @ N.pu[q].T) > .8       # r = right-hand side of the traffic that arrives
        x = N.X[N.node[arm]] - N.pa[q]; lo, hi = (np.where((np.hypot(*(x - N.pu[q] * v[:, None]).T) < .01) & ~beside, N.half[arm] + 1, 1) for v in (0 * N.pl[q], N.pl[q])); lo, hi = -lo, N.pl[q] + hi
        for scale in (1, 1.5):
            h = N.half[arm] / scale; wide = N.pw[q] + LINE_GAP if scale == 1 else np.where(beside, N.pw[q] / 1.5, N.pw[q] + LINE_GAP); ok = np.ones(n, bool)
            for o in (-h + .4, 0, h - .4) if N.one[arm] else (.4, h * .5, h - .4): d = (P[k, :n] + r * o)[:, None] - N.pa[q]; t = (d * N.pu[q]).sum(2); ok &= ~((t > lo) & (t < hi) & (np.abs(d[..., 0] * N.pu[q, 1] - d[..., 1] * N.pu[q, 0]) < wide)).any(1)
            if ok.any(): out[k] = s[np.argmax(ok)]; break
    return out


def _corners(N, n):
    """What the build adds to the roads at a junction: the corner between two neighbouring arms, filled with a curve (corridor.junction_shapes). Each junction is worked out once per process."""
    if n in N.corners: return N.corners[n]
    a = N.of[n]; e = N.edge[a]; st = N.start[a]; d = N.t[np.where(st, N.at[e], N.at[e + 1] - 1)] * np.where(st, 1, -1)[:, None]; ang = np.arctan2(d[:, 1], d[:, 0]); o = np.argsort(ang); w = N.half[a]; reach = 42 + 2 * w.max(); x = N.X[n]; disc = shapely.Point(*x).buffer(w.min() * .98, 8); band = {}; out = []
    for i in o.tolist():
        k = np.arange(N.at[e[i]], N.at[e[i] + 1]); k = k if st[i] else k[::-1]; k = k[:np.searchsorted(np.abs(N.cum[k] - N.cum[k[0]]), reach) + 1]; p = N.x[k]; r = np.column_stack([-N.t[k, 1], N.t[k, 0]]) * N.w[k][:, None]
        band[i] = shapely.union_all(shapely.convex_hull(shapely.multipoints(np.stack([p[:-1] + r[:-1], p[1:] + r[1:], p[1:] - r[1:], p[:-1] - r[:-1]], 1))))
    for i, j in zip(o.tolist(), np.roll(o, -1).tolist()):
        th = (ang[j] - ang[i]) % (2 * np.pi); c = N.cls[a[[i, j]]]
        if i != j and th <= np.radians(155): r = (1.2 if c.min() <= RAMP else SMALL_FILLET) if th <= np.radians(55) else RAMP_FILLET if c.max() > RAMP and any(N.cls[a[q]] == RAMP and N.start[a[q]] for q in (i, j)) else FILLET; g = shapely.union_all([band[i], band[j], disc]); out.append(g.buffer(r, quad_segs=4).buffer(-r, quad_segs=4).intersection(shapely.Point(*x).buffer(reach * .8)))
    N.corners[n] = g = shapely.union_all(out); return g


def places(N, arms, line, most=4):
    """Where the sign of each arm can stand, best first: (arms, most, 2), NaN where there are fewer, and how each was found: 1 beside the stop line or up to 14 m before it, behind the sidewalk that
    may run along the road and round the corner; 2 at the kerb, because a building stands there; 3 at the kerb, close in the corner or between two roads."""
    out = np.full((len(arms), most, 2), np.nan); how = np.zeros((len(arms), most), np.int8); near = _near(N, arms, 55); t = np.arange(12) * np.pi / 6; circle = np.column_stack([np.cos(t), np.sin(t)])
    ds, do = (v.ravel() for v in np.meshgrid(np.arange(0, 14.1, 1.0), [0, .8, 1.6, 2.4])); order = np.argsort(ds + 1.6 * do, kind="stable"); ds, do = ds[order], do[order]; m = len(ds); S = (line[:, None] + ds).ravel(); A = np.repeat(arms, m); do = np.tile(do, len(arms))
    P, D = along(N, A, S); R = np.column_stack([D[:, 1], -D[:, 0]]); t, k = _at(N, A, S); half = np.interp(t, N.cum, N.w); on = (S < np.minimum(FAR + 6, N.L[A] * .8 + 2)) & ~N.s_deck[k - N.edge[A]]; ramp = np.bincount(N.node, N.cls == RAMP, N.nn) > 0
    for tier, base, step, need in ((1, WALK + CLEAR, 1, WALK + CLEAR - .01), (2, .5, .25, .45), (3, .5, 1, .45)):
        Q = P + R * (half + base + step * do)[:, None]; ok = on & np.repeat(~np.isfinite(out[:, 0, 0]), m); ok[ok] = ~N.taken(Q[ok], tier < 3)
        for k in np.flatnonzero(ok.reshape(-1, m).any(1)).tolist():
            i = np.flatnonzero(ok[k * m:k * m + m]) + k * m; q = near[k]; B, U, Lq, W = N.pa[q], N.pu[q], N.pl[q], N.pw[q]; o = N.of[N.node[arms[k]]]; o = o[o != arms[k]]
            def gap(p, m=slice(None)): v = p[:, None] - B[m]; v = v - U[m] * np.clip((v * U[m]).sum(2), 0, Lq[m])[..., None]; return (np.sqrt((v * v).sum(2)) - W[m]).min(1)
            i = i[gap(Q[i]) >= need]; f = N.far[arms[k]]; end = np.isin(N.p_edge[q], N.edge[N.of[f]]) & (N.p_edge[q] != N.edge[arms[k]])
            if N.deg[f] > 2 and end.any() and len(i): i = i[gap(P[i], end) >= 0]          # not beyond the road at the far end of a short arm: there the sign would stop that road
            r = SMALL_FILLET if tier == 3 or (N.dir[o] @ N.dir[arms[k]]).max() > .574 else RAMP_FILLET if ramp[N.node[arms[k]]] else FILLET; n = 0
            if len(i): i = i[shapely.distance(shapely.points(Q[i]), shapely.union_all([_corners(N, q) for q in N.J[N.near.query_ball_point(N.X[N.node[arms[k]]], 65)].tolist()])) >= need]
            for c in range(0, len(i), 6):                        # outside the rounded corner: a disc of its radius that clears all roads covers the spot
                j = i[c:c + 6]; p = Q[j]; free = np.zeros(len(j), bool)
                for f in (0, 1, .5): v = p[:, None] + (circle if f else circle[:1]) * max(r - need, 0) * f; free |= (gap(v.reshape(-1, 2)).reshape(len(j), -1) >= r).any(1)
                j = j[free][:most - n]; out[k, n:n + len(j)] = Q[j]; how[k, n:n + len(j)] = tier; n += len(j)
                if n == most: break
    return out, how


def obstacles(osm):
    """Buildings of the map, and the drives, lots and railways that are not part of the network. -> taken(points, drives too?)"""
    ring = lambda l: shapely.Polygon(l); B, V = [], []
    for w in osm.ways.values():
        t = w["tags"]; l = osm.line(w)
        if len(l) > 3 and t.get("building", "no") not in ("no", "roof", "canopy", "carport"): B.append(ring(l))
        elif len(l) > 1 and (t.get("railway") == "rail" or t.get("highway") in ("service", "track") and not drivable(t)): V.append(shapely.LineString(l))
        elif len(l) > 3 and t.get("amenity") == "parking" and w["nodes"][0] == w["nodes"][-1]: V.append(ring(l))
    b, v = shapely.STRtree(shapely.make_valid(np.array(B, object))), shapely.STRtree(shapely.make_valid(np.array(V, object))); is_lot = shapely.get_type_id(v.geometries) != 1
    def taken(P, drives):
        r = np.zeros(len(P), bool); g = shapely.points(P); r[b.query(g, predicate="dwithin", distance=.35)[0]] = True
        if drives: i, j = v.query(g, predicate="dwithin", distance=2.6); r[i[~is_lot[j] | shapely.intersects(g[i], v.geometries[j])]] = True
        return r
    return taken


def _job(a): f, part, rest = a; return f(_job.N, part, *rest)


def spread(f, N, arms, *rest, size=400):
    """f(N, arms, ...) in several processes, joined again."""
    cut = list(range(0, len(arms), size)); _job.N = N; jobs = [(f, arms[i:i + size], [r[i:i + size] for r in rest]) for i in cut]
    with get_context("fork").Pool(JOBS) as pool: R = pool.map(_job, jobs, chunksize=1)
    return tuple(np.concatenate(v) for v in zip(*R)) if isinstance(R[0], tuple) else np.concatenate(R)


# ── solving ───────────────────────────────────────────

@functools.cache
def fingerprint():
    """Of the network at hand, the poles found by the survey, the map and the inventory (by size, the map by time as well) and this program."""
    h = hashlib.sha1(pathlib.Path(__file__).read_bytes()); q = (CACHE / "osm.pkl").stat(); h.update(f"{q.st_size} {q.st_mtime_ns}".encode())
    for f in sorted((RAW / "mdot").glob("p_*.json.gz")): h.update(f"{f.name} {f.stat().st_size}".encode())
    for f in (*(COUNTY / f"{f}.npy" for f in FILES), OUT / "control_poles.npy"): h.update(f.read_bytes() if f.exists() else b"")
    return h.hexdigest()


def solve():
    """Everything for the network now in raw/cache/county/ -> raw/cache/survey/controls.npz, control_signals.json"""
    fingerprint.cache_clear(); mark = fingerprint(); N = network(); osm = Osm(); log("network and map read"); V = decide(N, osm); kind = V.kind; ask = np.flatnonzero((N.deg[N.node] > 2) & (kind != AWAY) & (N.cls > MOT)); line = np.full(2 * N.ne, np.nan); line[ask] = spread(lines, N, ask); log("stop lines")
    # between two carriageways, or in a junction drawn as several: no room to wait, so no sign and no line
    other = np.r_[np.arange(N.ne, 2 * N.ne), np.arange(N.ne)]; clear = np.where(np.isfinite(line), line, np.minimum(N.half * 1.2 + LINE_GAP, N.L)) - LINE_GAP; tight = (N.deg[N.far] > 2) & (N.L < FAR + 15) & (N.L - clear - clear[other] < ROOM + LINE_GAP); kind[tight & np.isin(kind, (STOP, YIELD, ALLWAY))] = UNSIGNED
    back = kind == SIGNAL; line[back] = np.where(line[back] + CROSSWALK < N.L[back] - 8, line[back] + CROSSWALK, line[back]); line[~np.isin(kind, (STOP, ALLWAY, YIELD, SIGNAL)) | tight] = np.nan
    N.J = np.flatnonzero(N.deg > 2); N.near = cKDTree(N.X[N.J]); N.corners = {}; N.taken = obstacles(osm); arms = np.flatnonzero(np.isin(kind, (STOP, ALLWAY, YIELD)) & np.isfinite(line)); P, how = spread(places, N, arms, line[arms], size=150); k = _apart(P); ok = k >= 0; arms, at, how = arms[ok], P[np.arange(len(P)), k][ok], how[np.arange(len(P)), k][ok]; D = along(N, arms, line[arms])[1]; sign = np.full(2 * N.ne, -1); sign[arms] = np.arange(len(arms))
    log(f"{len(arms)} signs, no place for {(~ok).sum()}"); two = lambda v, t: v.reshape(2, N.ne).astype(t); OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / "controls.part.npz"
    np.savez_compressed(tmp, fingerprint=mark, kind=two(kind, np.uint8), line=two(line, np.float32), source=two(V.source, np.uint8), sure=two(V.sure, np.float32), sign=two(sign, np.int32), signal=V.light, x=at[:, 0], z=at[:, 1], yaw=np.arctan2(D[:, 0], D[:, 1]).astype(np.float32), what=kind[arms].astype(np.uint8), node=N.node[arms].astype(np.int32), edge=N.edge[arms].astype(np.int32), end=(~N.start[arms]).astype(np.uint8), how=how.astype(np.uint8))
    tmp.rename(OUT / "controls.npz"); json.dump(V.report, open(OUT / "control_signals.json", "w"), ensure_ascii=False, indent=0); saved.cache_clear(); log(f"saved to {OUT / 'controls.npz'}"); return N, V


def _apart(P, least=1.6):
    """One place per arm out of several, never two signs within `least` metres. -> index of the place, -1 where none is left"""
    out = np.full(len(P), -1); grid = defaultdict(list)
    for k in range(len(P)):
        for j, (x, z) in enumerate(P[k].tolist()):
            if x != x: break
            c = int(x // 4), int(z // 4)
            if all((x - a) ** 2 + (z - b) ** 2 >= least ** 2 for i in (-1, 0, 1) for g in (-1, 0, 1) for a, b in grid.get((c[0] + i, c[1] + g), ())): grid[c].append((x, z)); out[k] = j; break
    return out


# ── for the build ─────────────────────────────────────

@functools.cache
def saved():
    f = OUT / "controls.npz"
    if not f.exists(): raise SystemExit("run tools/map/survey/controls.py first")
    S = SimpleNamespace(**np.load(f))
    if str(S.fingerprint) != fingerprint(): raise SystemExit("raw/cache/survey/controls.npz belongs to another network: run tools/map/survey/controls.py again")
    S.box = np.load(COUNTY / "e_box.npy"); S.a, S.b = np.load(COUNTY / "e_a.npy"), np.load(COUNTY / "e_b.npy"); return S


def ready():
    """Solve if there is no result for the network at hand. Call it once before the workers of a build start."""
    fingerprint.cache_clear(); saved.cache_clear()
    try: saved()
    except SystemExit: solve()


def block(rect, reach=260):
    """What stands and is painted in and around rect = (x0, z0, x1, z1). `reach` must be county.REACH: then nodes and edges have the numbers they have in county.block(rect).
      signs    (n, 4) x, z, yaw, kind of the signs inside rect; the face looks along (sin yaw, cos yaw), towards the driver who arrives. sign_arm = row of the arms below each belongs to
      node, edge, start    per arm of every junction: as in net.nodeedges[node] = [(edge, start), ...]
      kind, line, sure, source    per arm: KINDS; metres from the node along the edge to the stop line, NaN = none; how certain 0..1; SOURCES
      signals  nodes with traffic lights, sorted, to be used instead of snodes"""
    S = saved(); x0, z0, x1, z1 = rect; b = S.box; q = np.flatnonzero((b[:, 0] < x1 + reach) & (b[:, 2] > x0 - reach) & (b[:, 1] < z1 + reach) & (b[:, 3] > z0 - reach)); nodes = np.unique(np.r_[S.a[q], S.b[q]]); n = len(q); node = np.searchsorted(nodes, np.r_[S.a[q], S.b[q]])
    both = lambda v: v[:, q].ravel(); sign = both(S.sign); k = np.flatnonzero(sign >= 0); i = sign[k]; k, i = (v[(S.x[i] >= x0) & (S.x[i] < x1) & (S.z[i] >= z0) & (S.z[i] < z1)] for v in (k, i))
    return SimpleNamespace(signs=np.column_stack([S.x[i], S.z[i], S.yaw[i], S.what[i]]).astype(float), sign_arm=k, node=node, edge=np.tile(np.arange(n), 2), start=np.arange(2 * n) < n, kind=both(S.kind), line=both(S.line), sure=both(S.sure), source=both(S.source), signals=np.flatnonzero(S.signal[nodes]).tolist())


# ── check ─────────────────────────────────────────────

def check(share=.3):
    """Judge again without the inventory at `share` of its junctions, chosen at random, and without the signs on the map; compare with both. Then look over the saved result."""
    N = network(); osm = Osm(); held = np.random.default_rng(7).random(N.nn) < share; V = decide(N, osm, ~held, False); _, codes, row = inventory(N); code = np.where(row >= 0, codes[row], 0); K = V.kind; sort = {1: "nothing", 10: "minor", 2: "minor", 4: "minor", 3: "all", 5: "signal"}; tab = defaultdict(Counter)
    for n in np.flatnonzero(held & (row >= 0)).tolist():
        if code[n] not in sort: continue
        a = N.of[n]; k = set(K[a].tolist()); got = "signal" if SIGNAL in k else "all" if ALLWAY in k else "minor" if k & {STOP, YIELD} else "nothing"; up = CLASSES[int(np.sort(N.cls[a])[1])]; shape = "cross" if len(a) > 3 else "T"; shape = ("one-way " if N.one[a].any() else "") + shape
        for key in ("all junctions", shape, "main road " + up): tab[key][sort[code[n]], got] += 1
    names = ("nothing", "minor", "all", "signal"); log("junctions of the inventory that were held back: right answers, then per answer: right / given (precision), right / true (recall)")
    for key, c in sorted(tab.items(), key=lambda q: -sum(q[1].values())):
        n = sum(c.values()); right = sum(c[q, q] for q in names); f = lambda q: f"{q} {c[q, q]}/{sum(c[t, q] for t in names)} {c[q, q]}/{sum(c[q, t] for t in names)}"; log(f"  {key:24s} {right}/{n} = {right / n:.1%}   " + "   ".join(f(q) for q in names))
    k = np.flatnonzero((V.arm > 0) & (N.deg[N.node] > 2)); log(f"arms with a sign on the map, not shown to the judge: {np.isin(K[k], (STOP, ALLWAY, YIELD)).mean():.1%} of {len(k)} have one here; the kind is the same for {(K[k] == V.arm[k]).mean():.1%}")
    if V.looked.any(): log(f"  the survey sees {V.seen[k][V.looked[k]].mean():.1%} of them")
    V = decide(N, osm, None, True, ~held); K = V.kind; far = held[N.node] & (N.deg[N.node] > 2) & V.looked & (code[N.node] <= 0) & ~V.light[N.node]; minor = np.isin(K, (STOP, ALLWAY, YIELD)); log("the survey held back at the same share of all junctions; of the arms at those that the inventory does not list, it sees a pole at")
    for name, c in (("residential", N.cls == RES), ("larger", N.cls < RES), ("private drives and alleys", N.cls == SVC)): log(f"  {name:26s}" + "   ".join(f"{t} {V.seen[k].mean():.1%} of {k.sum()}" for t, k in (("with a sign", far & c & minor), ("that give way without one", far & c & (K == UNSIGNED)), ("with right of way", far & c & (K == FREE))) if k.any()))
    fine = held[N.node] & V.looked & minor & np.isin(code[N.node], (10, 2)); log(f"  at junctions where the inventory says that the minor road stops, arms with a sign: {V.seen[fine].mean():.1%} of {fine.sum()}")
    consistent(N)


def consistent(N):
    S = saved(); K, line, sign = S.kind.ravel(), S.line.ravel(), S.sign.ravel(); P = np.column_stack([S.x, S.z]); signed = np.isin(K, (STOP, ALLWAY, YIELD)); arm = S.edge + N.ne * S.end.astype(int); log(f"signs: {len(P)}, by kind {dict(Counter(KINDS[k] for k in S.what.tolist()))}, placed behind the sidewalk / at the kerb by a building / in a corner {np.bincount(S.how, minlength=4)[1:].tolist()}")
    log(f"  arms by kind {dict(Counter(KINDS[k] for k in K[N.deg[N.node] > 2].tolist()))}; {int(S.signal.sum())} junctions with lights"); log(f"  signs on a motorway {int((N.cls[arm] == MOT).sum())}, on an arm nobody arrives on {int((~N.arrives[arm]).sum())}, signed arms without a sign {int((signed & (sign < 0)).sum())}, without a line {int((signed & np.isnan(line)).sum())}")
    i, j = N.tree.query(shapely.points(P), predicate="dwithin", distance=20); d = shapely.distance(shapely.points(P[i]), N.tree.geometries[j]) - N.pw[j]; gap = np.full(len(P), 20.0); np.minimum.at(gap, i, d); pair = cKDTree(P).query(P, 2)[0][:, 1]; log(f"  nearest road edge: least {gap.min():.2f} m, median {np.median(gap):.2f} m; nearest other sign: least {pair.min():.2f} m")
    p, D = along(N, arm, line[arm]); v = P - p; right = v[:, 0] * D[:, 1] - v[:, 1] * D[:, 0]; before = (v * D).sum(1); face = np.sin(S.yaw) * D[:, 0] + np.cos(S.yaw) * D[:, 1]; log(f"  on the right-hand side {np.mean(right > 0):.2%}, short of the line by {np.percentile(before, [0, 50, 100]).round(1).tolist()} m, facing the driver within 1 degree {np.mean(face > .9998):.2%}")
    full = np.array([len({K[q] for q in a if N.arrives[q]} & {ALLWAY}) for a in N.of]) > 0; bad = sum(any(K[q] != ALLWAY for q in N.of[n] if N.arrives[q]) for n in np.flatnonzero(full)); free = np.bincount(N.node, (K == FREE) & (N.cls != MOT), N.nn); log(f"  all-way stops {full.sum()}, of which with an arm that need not stop (no room between two carriageways) {bad}; junctions where more than two arms have right of way {int((free > 2).sum())}")


if __name__ == "__main__": solve() if sys.argv[1:] != ["check"] else check()
