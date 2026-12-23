"""Shared constants, projection, raw data access."""
import glob, json, math, pathlib, sys, time
import numpy as np

HERE = pathlib.Path(__file__).parent
RAW = HERE / "raw"
LAT0, LON0 = 42.96555, -85.67140
KX, KZ = 111320.0 * math.cos(math.radians(LAT0)), 111132.0
S, W, N, E = 42.9390, -85.7080, 42.9860, -85.6400      # downloaded area
CELL, CHUNK = 6, 96
# Grid: whole chunks inside the downloaded area.
_x0, _x1, _z0, _z1 = (W - LON0) * KX, (E - LON0) * KX, -(N - LAT0) * KZ, -(S - LAT0) * KZ
NCX, NCZ = int((_x1 - _x0) // CHUNK), int((_z1 - _z0) // CHUNK)
X0 = round((_x0 + _x1 - NCX * CHUNK) / 2); Z0 = round((_z0 + _z1 - NCZ * CHUNK) / 2)
X1, Z1 = X0 + NCX * CHUNK, Z0 + NCZ * CHUNK
NX, NZ = NCX * CHUNK // CELL + 1, NCZ * CHUNK // CELL + 1

CLASSES = ["motorway", "ramp", "primary", "secondary", "tertiary", "residential", "service"]
MOT, RAMP, PRI, SEC, TER, RES, SVC = range(7)
WALL_BUILDING, WALL_BARRIER, WALL_BOUNDARY, WALL_RAMP = range(4)

_t0 = time.time()
def log(*a):
    print(f"[{time.time() - _t0:6.1f}s]", *a, flush=True)

def proj(lat, lon):
    return (lon - LON0) * KX, -(lat - LAT0) * KZ


class Osm:
    def __init__(self):
        self.nodes, self.ways, self.rels = {}, {}, {}
        for f in sorted(glob.glob(str(RAW / "osm_*.json"))):
            for e in json.load(open(f))["elements"]:
                {"node": self.nodes, "way": self.ways, "relation": self.rels}[e["type"]][e["id"]] = e
        self.xy = {i: proj(n["lat"], n["lon"]) for i, n in self.nodes.items()}

    def line(self, way):
        return [self.xy[n] for n in way["nodes"] if n in self.xy]

    def multipolygon(self, rel):
        """Stitch the outer/inner members we have. Rings cut by the download edge are dropped."""
        import shapely
        from shapely.ops import polygonize, linemerge
        out = {"outer": [], "inner": []}
        for m in rel["members"]:
            if m["type"] == "way" and m["ref"] in self.ways:
                l = self.line(self.ways[m["ref"]])
                if len(l) > 1: out["inner" if m.get("role") == "inner" else "outer"].append(shapely.LineString(l))
        if not out["outer"]: return None
        g = shapely.union_all([p for p in polygonize(shapely.union_all(out["outer"]))] or [shapely.Polygon()])
        if out["inner"]: g = g.difference(shapely.union_all(list(polygonize(shapely.union_all(out["inner"])))))
        return g


class Dem:
    """Mosaic of the 5x5 tiles, bilinear sampler. NOTE: the elevation server grew each tile's bbox north and south to get
    square pixels in degrees, so tiles overlap: the georeference must come from the TIFF tags, not from the requested bbox."""
    def __init__(self):
        from PIL import Image
        from scipy.ndimage import map_coordinates
        self.mc = map_coordinates; acc = None
        for f in sorted(glob.glob(str(RAW / "dem_*.tif"))):
            im = Image.open(f); tag = im.tag_v2; px = tag[33550][0]; lon0, lat0 = tag[33922][3], tag[33922][4]
            a = np.asarray(im, np.float64).copy(); bad = ~np.isfinite(a) | (a < 100) | (a > 500)
            if bad.any(): a[bad] = np.median(a[~bad])
            if acc is None:
                self.d = px; self.lon0, self.lat0 = W, N + .003
                nx, nz = round((E - W) / px), round((N - S + .006) / px); acc, cnt = np.zeros((nz, nx)), np.zeros((nz, nx))
            c = (self.lon0 - lon0) / px + np.arange(nx); r = (lat0 - self.lat0) / px + np.arange(nz)
            ci, ri = np.nonzero((c > -.51) & (c < a.shape[1] - .49))[0], np.nonzero((r >= 0) & (r <= a.shape[0] - 1))[0]
            R, C = np.meshgrid(r[ri], c[ci], indexing="ij")
            acc[np.ix_(ri, ci)] += map_coordinates(a, [R, C], order=1, mode="nearest"); cnt[np.ix_(ri, ci)] += 1
        assert cnt.any(0).all()
        have = cnt.any(1); a = acc / np.maximum(cnt, 1); lo, hi = np.nonzero(have)[0][[0, -1]]; a[:lo] = a[lo]; a[hi + 1:] = a[hi]
        self.a, self.px, self.pz = a, self.d * KX, self.d * KZ
        self.ox, self.oz = (self.lon0 - LON0) * KX, -(self.lat0 - LAT0) * KZ

    def blurred(self, sigma_m):
        from scipy.ndimage import gaussian_filter
        d = Dem.__new__(Dem); d.__dict__.update(self.__dict__)
        d.a = gaussian_filter(self.a, (sigma_m / self.pz, sigma_m / self.px)); return d

    def __call__(self, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        return self.mc(self.a, [(z - self.oz) / self.pz - .5, (x - self.ox) / self.px - .5], order=1, mode="nearest")
