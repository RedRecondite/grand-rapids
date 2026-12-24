#!/usr/bin/env python3
"""Download what makes the county look like itself into tools/map/raw/ (not in git). Run extract.py first: it makes the county line this uses.

  python3 tools/map/fetch_extra.py [buildings] [junctions] [lidar]        (all three without arguments; run again to resume)

  raw/fema/b_I_J.json.gz      FEMA USA Structures: building outlines, use, some heights. CC BY 4.0, credit "FEMA / ORNL USA Structures"
  raw/mdot/p_N.json.gz        MDOT road inventory (MIRE): what controls each arm of every junction. Public record, no restrictions on use
  raw/lidar/X_Y.zip           USGS LiDAR of Kent County, 2016, all points: LAZ files in Web Mercator (metres, heights in metres), about 930 m square each.
                              Public domain, about 40 GB. From the USGS archive on Amazon's open data; the USGS server itself needs a day
"""
import concurrent.futures as cf, gzip, http.client, json, struct, sys, threading, time, urllib.parse, urllib.request, zipfile
import shapely
from common import *
from fetch import UA

HUB = "https://services2.arcgis.com/"
FEMA = HUB + "FiaPA4ga0iQKduv3/arcgis/rest/services/USA_Structures_View/FeatureServer/0/query"
MIRE = HUB + "67lKNkQ2TO1I3lhR/arcgis/rest/services/MIRE_FDE_Data/FeatureServer/1/query"
HOST, PATH = "s3-us-west-2.amazonaws.com", "/usgs-lidar-public/USGS_LPC_MI_31Co_Kent_2016_LAS_2019/"
DEPTH = 6                       # a column is 1268 m of Web Mercator, about 930 m on the ground
STEP = 3                                                    # tiles per side of one building request


def read(url, timeout=120): return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def retry(f, tries=6):
    for k in range(tries):
        try: return f()
        except Exception as ex: err = ex; time.sleep(3 * (k + 1))
    raise err


def pages(url, q, n=2000):
    """All features of an ArcGIS query, page by page. An answer that is an error message counts as a failure."""
    out = []
    while True:
        r = retry(lambda: check(json.loads(read(url + "?" + urllib.parse.urlencode(dict(q, f="json", outSR=4326, resultOffset=len(out), resultRecordCount=n)))))); out += r["features"]
        if not r.get("exceededTransferLimit"): return out


def check(r):
    if "features" not in r: raise OSError(str(r)[:200])
    return r


def save(path, data): tmp = path.with_suffix(".part"); tmp.write_bytes(data); tmp.replace(path)


def box(x0, z0, x1, z1): return dict(geometry=f"{x0 / KX + LON0:.7f},{LAT0 - z1 / KZ:.7f},{x1 / KX + LON0:.7f},{LAT0 - z0 / KZ:.7f}", geometryType="esriGeometryEnvelope", inSR=4326, spatialRel="esriSpatialRelIntersects")


def buildings():
    d = RAW / "fema"; d.mkdir(parents=True, exist_ok=True)
    def one(ij):
        i, j = ij; f = d / f"b_{i}_{j}.json.gz"
        if f.exists(): return 0
        x, z = WX0 + i * TILE, WZ0 + j * TILE; r = pages(FEMA, dict(where="1=1", outFields="BUILD_ID,OCC_CLS,PRIM_OCC,OUTBLDG,HEIGHT,FIPS,SOURCE", orderByFields="OBJECTID", geometryPrecision=7, **box(x, z, x + STEP * TILE, z + STEP * TILE)))
        save(f, gzip.compress(json.dumps([dict(a=q["attributes"], r=q["geometry"]["rings"]) for q in r if q.get("geometry")], separators=(",", ":")).encode())); return len(r)
    run("buildings", one, [(i, j) for j in range(0, WNZ, STEP) for i in range(0, WNX, STEP)], 4)


def junctions():
    d = RAW / "mdot"; d.mkdir(parents=True, exist_ok=True); n = retry(lambda: json.loads(read(MIRE + "?" + urllib.parse.urlencode(dict(where="1=1", returnCountOnly="true", f="json", **box(WX0, WZ0, WX1, WZ1))))))["count"]
    def one(k):
        f = d / f"p_{k}.json.gz"
        if f.exists(): return 0
        r = retry(lambda: check(json.loads(read(MIRE + "?" + urllib.parse.urlencode(dict(where="1=1", outFields="MireJunctionId,ApproachId,PR,PRMP,PR2,TrafficControl,IntersectionGeometry,InterchangeType", orderByFields="OBJECTID", outSR=4326, geometryPrecision=7, resultOffset=k * 2000, resultRecordCount=2000, f="json", **box(WX0, WZ0, WX1, WZ1)))))))["features"]
        save(f, gzip.compress(json.dumps([dict(a=q["attributes"], p=[q["geometry"]["x"], q["geometry"]["y"]]) for q in r if q.get("geometry")], separators=(",", ":")).encode())); return len(r)
    run("junctions", one, list(range((n + 1999) // 2000)), 3); print("junction points the service has:", n)


def lidar():
    """The survey as an octree of small LAZ files (Entwine). One zip per column of the tree at depth DEPTH, named x_y; the few coarse nodes above it, which hold a thinned
    share of the points of everything below them, are in top.zip. Every node's own header must give the number of points the index promises."""
    d = RAW / "lidar"; d.mkdir(parents=True, exist_ok=True); local = threading.local()
    def s3(name):                                            # a connection per thread, kept open: there are more than 100,000 files
        try:
            if not getattr(local, "c", None): local.c = http.client.HTTPSConnection(HOST, timeout=60)
            local.c.request("GET", PATH + name, headers=UA); r = local.c.getresponse(); b = r.read()
            if r.status != 200: raise OSError(f"{name}: HTTP {r.status}")
            return b
        except Exception: local.c = None; raise
    ept = json.loads(retry(lambda: s3("ept.json"))); cache = d / "index.json.gz"
    if cache.exists(): index = json.loads(gzip.decompress(cache.read_bytes()))
    else:
        index, todo, seen, t = {}, ["0-0-0-0"], {"0-0-0-0"}, time.time()
        with cf.ThreadPoolExecutor(24) as ex:
            while todo:
                got = list(ex.map(lambda k: json.loads(retry(lambda: s3(f"ept-hierarchy/{k}.json"))), todo)); print(f"lidar index: {len(todo)} parts read, {time.time() - t:.0f} s", flush=True); todo = []
                for h in got: index.update({k: n for k, n in h.items() if n > 0}); new = [k for k, n in h.items() if n == -1 and k not in seen]; todo += new; seen.update(new)
        save(cache, gzip.compress(json.dumps(index).encode()))
    x0, y0, _, x1 = ept["bounds"][:4]; size = (x1 - x0) / 2 ** DEPTH; area = kent().buffer(150); cols = {}
    for k, n in index.items():
        z, x, y, _ = map(int, k.split("-")); cols.setdefault("top" if z < DEPTH else (x >> z - DEPTH, y >> z - DEPTH), []).append((k, n))
    def near(c):
        if c == "top": return True
        X, Y = x0 + (np.array([0, 1, 1, 0]) + c[0]) * size, y0 + (np.array([0, 0, 1, 1]) + c[1]) * size; lon, lat = X / 6378137 * 180 / np.pi, np.degrees(np.arctan(np.sinh(Y / 6378137))); return area.intersects(shapely.Polygon(np.column_stack(proj(lat, lon))))
    keep = sorted((c for c in cols if near(c)), key=str); save(d / "ept.json", json.dumps(dict(bounds=ept["bounds"], depth=DEPTH, points=sum(n for c in keep for _, n in cols[c]))).encode())
    print(f"lidar: {len(keep)} of {len(cols)} columns touch the county, {sum(len(cols[c]) for c in keep)} nodes, {sum(n for c in keep for _, n in cols[c]) / 1e9:.2f} of {ept['points'] / 1e9:.2f} billion points", flush=True)
    def node(k, n):
        def go():
            b = s3(f"ept-data/{k}.laz"); m = struct.unpack_from("<I", b, 107)[0] or struct.unpack_from("<Q", b, 247)[0] if b[:4] == b"LASF" else -1
            if m != n: raise OSError(f"{k}: {m} of {n} points")
            return b
        return retry(go)
    def one(c):
        f = d / ("top.zip" if c == "top" else f"{c[0]}_{c[1]}.zip")
        if f.exists(): return 0
        t = f.with_suffix(".part"); size = 0
        with zipfile.ZipFile(t, "w") as q:
            for k, n in cols[c]: b = node(k, n); size += len(b); q.writestr(k + ".laz", b)
        t.replace(f); return size / 1e6
    run("lidar", one, keep, 20)


def run(name, f, jobs, threads):
    t, got, bad, last = time.time(), 0, [], 0
    if not jobs: FAIL.append(f"{name}: found nothing to download"); return
    with cf.ThreadPoolExecutor(threads) as ex:
        for k, (j, r) in enumerate(zip(jobs, [ex.submit(f, j) for j in jobs])):
            try: got += r.result()
            except Exception as err: bad.append(j); print("FAILED", name, j, repr(err)[:200], flush=True)
            if time.time() - last > 30 or k == len(jobs) - 1: last = time.time(); print(f"{name}: {k + 1}/{len(jobs)}, {got:.0f} new{' MB' if name == 'lidar' else ''} in {time.time() - t:.0f} s", flush=True)
    if bad: FAIL.append(f"{name}: {len(bad)} failed")


FAIL = []
if __name__ == "__main__":
    for w in sys.argv[1:] or ["junctions", "buildings", "lidar"]: dict(buildings=buildings, junctions=junctions, lidar=lidar)[w]()
    print("done" if not FAIL else f"FAILED: {FAIL}. Run it again."); raise SystemExit(bool(FAIL))
