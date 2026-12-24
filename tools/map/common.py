"""Shared constants, projection, raw data access."""
import json, math, pathlib, pickle, sys, time
import numpy as np

HERE = pathlib.Path(__file__).parent
RAW, CACHE = HERE / "raw", HERE / "raw" / "cache"
LAT0, LON0 = 42.96555, -85.67140                       # Rosa Parks Circle
KX, KZ = 111320.0 * math.cos(math.radians(LAT0)), 111132.0
CELL, CHUNK, TILE = 6, 96, 1440                        # terrain cell, drape chunk, streamed tile (m)
# The tile lattice: tile (i,j) has its north-west corner at WX0 + i*TILE, WZ0 + j*TILE. Covers Kent County and at least 1.7 km around it.
WX0, WZ0, WNX, WNZ = -11588, -38253, 30, 43
WX1, WZ1 = WX0 + WNX * TILE, WZ0 + WNZ * TILE
# The part built into the page itself, as rectangles of tiles (first i, first j, columns, rows): central Grand Rapids, and north-west of it Alpine Avenue
# up to 3 Mile Road with the detailed neighbourhood around Bristol Avenue.
CITY = [(6, 25, 4, 4), (5, 22, 3, 3)]

CLASSES = ["motorway", "ramp", "primary", "secondary", "tertiary", "residential", "service"]
MOT, RAMP, PRI, SEC, TER, RES, SVC = range(7)
WALL_BUILDING, WALL_BARRIER, WALL_BOUNDARY, WALL_RAMP = range(4)


class Frame:
    """The rectangle a build stage works on, in whole chunks. Every module sees the one instance FR; a worker process sets it for its block."""
    def set(s, x0, z0, ncx, ncz):
        s.x0, s.z0, s.ncx, s.ncz = x0, z0, ncx, ncz; s.x1, s.z1 = x0 + ncx * CHUNK, z0 + ncz * CHUNK
        s.nx, s.nz = ncx * CHUNK // CELL + 1, ncz * CHUNK // CELL + 1; return s
    def tiles(s, i, j, ni, nj, margin=0):
        """Tiles i..i+ni-1, j..j+nj-1 plus `margin` chunks on every side."""
        k = TILE // CHUNK; return s.set(WX0 + i * TILE - margin * CHUNK, WZ0 + j * TILE - margin * CHUNK, ni * k + 2 * margin, nj * k + 2 * margin)
    @property
    def rect(s): return s.x0, s.z0, s.x1, s.z1


FR = Frame().tiles(0, 0, WNX, WNZ)

_t0 = time.time()
def log(*a):
    print(f"[{time.time() - _t0:6.1f}s]", *a, flush=True)

def proj(lat, lon):
    return (lon - LON0) * KX, -(lat - LAT0) * KZ

def kent():
    """The county line, a shapely polygon in game metres."""
    import shapely
    return shapely.Polygon(json.load(open(CACHE / "kent.json")))


class Osm:
    """What extract.py kept, all of it or only what touches a rectangle (x0, z0, x1, z1).
    nodes {id: {"tags"}} (tagged nodes only), ways {id: {"tags", "nodes"}}, rels {id: {"tags", "members": [(way id, role)]}}, xy {id: (x, z)}"""
    _raw = None

    def __init__(self, rect=None):
        if Osm._raw is None: Osm._raw = Osm._open()          # load before forking, so that workers share it
        r = Osm._raw; ids, xy = r["ids"], r["xy"]; keep = np.arange(len(r["wid"])); inside = None
        if rect is not None:
            x0, z0, x1, z1 = rect; b = r["wbox"]; keep = np.nonzero((b[:, 0] <= x1) & (b[:, 2] >= x0) & (b[:, 1] <= z1) & (b[:, 3] >= z0))[0]; inside = lambda p: x0 <= p[0] <= x1 and z0 <= p[1] <= z1
        W = r["ways"]; sel = r["wid"][keep].tolist(); have = set(sel)
        self.rels = {i: dict(tags=t, members=l) for i, (t, l) in r["rels"].items() if rect is None or any(q in have for q, _ in l)}
        have.update(q for v in self.rels.values() for q, _ in v["members"] if q in W)          # outlines stay whole
        self.ways = {i: dict(tags=W[i][0], nodes=W[i][1].tolist()) for i in sorted(have)}
        nd = np.unique(np.concatenate([W[i][1] for i in self.ways] or [np.zeros(0, np.int64)])); p = xy[np.searchsorted(ids, nd)]; self.xy = dict(zip(nd.tolist(), map(tuple, p.tolist())))
        self.nodes = {}
        for i, t in r["node_tags"].items():
            q = r["tagged"][i]
            if inside is None or inside(q): self.nodes[i] = dict(tags=t); self.xy[i] = q

    @staticmethod
    def _open():
        r = pickle.load(open(CACHE / "osm.pkl", "rb")); ids, xy = r["ids"], r["xy"]
        t = np.array(list(r["node_tags"]), np.int64); r["tagged"] = dict(zip(t.tolist(), map(tuple, xy[np.searchsorted(ids, t)].tolist())))
        r["wid"] = np.array(list(r["ways"]), np.int64); n = np.array([len(w[1]) for w in r["ways"].values()]); k = np.concatenate([w[1] for w in r["ways"].values()]); p = xy[np.searchsorted(ids, k)]; at = np.r_[0, np.cumsum(n)[:-1]]
        r["wbox"] = np.column_stack([np.minimum.reduceat(p[:, 0], at), np.minimum.reduceat(p[:, 1], at), np.maximum.reduceat(p[:, 0], at), np.maximum.reduceat(p[:, 1], at)]); return r

    def line(self, way):
        return [self.xy[n] for n in way["nodes"] if n in self.xy]

    def multipolygon(self, rel):
        """Stitch the outer/inner members we have. Rings cut by the download edge are dropped."""
        import shapely
        from shapely.ops import polygonize
        out = {"outer": [], "inner": []}
        for ref, role in rel["members"]:
            if ref in self.ways:
                l = self.line(self.ways[ref])
                if len(l) > 1: out["inner" if role == "inner" else "outer"].append(shapely.LineString(l))
        if not out["outer"]: return None
        g = shapely.union_all([p for p in polygonize(shapely.union_all(out["outer"]))] or [shapely.Polygon()])
        if out["inner"]: g = g.difference(shapely.union_all(list(polygonize(shapely.union_all(out["inner"])))))
        return g


class Dem:
    """Bilinear sampler over the part of the elevation mosaic around a rectangle (default: the current frame)."""
    def __init__(self, rect=None, margin=120.0):
        from scipy.ndimage import map_coordinates
        self.mc = map_coordinates; m = json.load(open(CACHE / "dem.json")); full = np.load(CACHE / "dem.npy", mmap_mode="r"); d = m["px"]; self.px, self.pz = d * KX, d * KZ
        x0, z0, x1, z1 = rect or FR.rect; ox, oz = (m["lon0"] - LON0) * KX, -(m["lat0"] - LAT0) * KZ
        c0, r0 = max(0, int((x0 - margin - ox) / self.px)), max(0, int((z0 - margin - oz) / self.pz)); c1, r1 = min(full.shape[1], int((x1 + margin - ox) / self.px) + 2), min(full.shape[0], int((z1 + margin - oz) / self.pz) + 2)
        self.a = np.asarray(full[r0:r1, c0:c1], np.float64); self.ox, self.oz = ox + c0 * self.px, oz + r0 * self.pz

    def blurred(self, sigma_m):
        from scipy.ndimage import gaussian_filter
        d = Dem.__new__(Dem); d.__dict__.update(self.__dict__)
        d.a = gaussian_filter(self.a, (sigma_m / self.pz, sigma_m / self.px)); return d

    def __call__(self, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        return self.mc(self.a, [(z - self.oz) / self.pz - .5, (x - self.ox) / self.px - .5], order=1, mode="nearest")


def nlcd_at(x, z):
    """National Land Cover code at each point: 11 water, 21-24 developed, 31 barren, 41-43 forest, 52 shrub, 71 grass, 81 pasture, 82 crops, 90/95 wetland."""
    m = json.load(open(CACHE / "nlcd.json")); a = np.load(CACHE / "nlcd.npy", mmap_mode="r"); lon, lat = np.asarray(x) / KX + LON0, LAT0 - np.asarray(z) / KZ
    return a[np.clip(((m["lat0"] - lat) / m["dz"]).astype(int), 0, a.shape[0] - 1), np.clip(((lon - m["lon0"]) / m["dx"]).astype(int), 0, a.shape[1] - 1)]
