#!/usr/bin/env python3
"""Download raw OSM + USGS 3DEP elevation for the play area into tools/map/raw/.

Usage: python3 tools/map/fetch.py            (skips tiles that already exist)
"""
import concurrent.futures as cf, json, pathlib, time, urllib.request, urllib.parse
RAW = pathlib.Path(__file__).parent / "raw"
S, W, N, E = 42.9390, -85.7080, 42.9860, -85.6400   # play area
NX, NY = 5, 5
UA = {"User-Agent": "osm-map-builder/0.1"}

def get(url, out, ok):
    if out.exists() and out.stat().st_size > 1000: return f"have {out.name}"
    for k in range(6):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            if ok(b):
                out.write_bytes(b); return f"got {out.name} {len(b)}"
            err = b[:120]
        except Exception as ex: err = ex
        time.sleep(1.5 * (k + 1))
    return f"FAILED {out.name}: {err}"

def jobs():
    for j in range(NY):
        for i in range(NX):
            w, e = W + (E - W) * i / NX, W + (E - W) * (i + 1) / NX
            s, n = S + (N - S) * j / NY, S + (N - S) * (j + 1) / NY
            yield (f"https://api.openstreetmap.org/api/0.6/map.json?bbox={w:.6f},{s:.6f},{e:.6f},{n:.6f}",
                   RAW / f"osm_{i}_{j}.json", lambda b: b[:1] == b"{")
            # DEM tile: 400x400 px, bbox stored in the file name order (i east, j north)
            q = urllib.parse.urlencode(dict(bbox=f"{w},{s},{e},{n}", bboxSR=4326, imageSR=4326, size="400,400",
                format="tiff", pixelType="F32", interpolation="RSP_BilinearInterpolation", f="image"))
            yield ("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?" + q,
                   RAW / f"dem_{i}_{j}.tif", lambda b: b[:2] in (b"II", b"MM"))

if __name__ == "__main__":
    RAW.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(4) as ex:
        for r in ex.map(lambda a: get(*a), jobs()): print(r, flush=True)
