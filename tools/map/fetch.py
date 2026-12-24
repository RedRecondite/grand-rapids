#!/usr/bin/env python3
"""Download the raw data for Kent County, Michigan into tools/map/raw/ (not in git, about 1.7 GB).

  python3 tools/map/fetch.py            (skips files that already exist)

  raw/osm/michigan-latest.osm.pbf   OpenStreetMap, the Geofabrik extract of Michigan. One file instead of thousands of
                                    calls to the OSM editing API, which is not meant for areas of this size.
  raw/dem/dem_I_J.tif               USGS 3DEP bare-earth elevation, 2000 x 2000 px squares of 0.068 degrees
  raw/nlcd/nlcd_2021.tif            USGS National Land Cover Database at 30 m: OSM knows few of the county's woods and fields

Then run extract.py once.
"""
import concurrent.futures as cf, hashlib, pathlib, time, urllib.request, urllib.parse
RAW = pathlib.Path(__file__).parent / "raw"
PBF = "https://download.geofabrik.de/north-america/us/michigan-latest.osm.pbf"
S, W, N, E = 42.7350, -85.8300, 43.3270, -85.2700      # the county and at least 2.5 km around it
PX, SIZE = 3.4e-5, 2000                                 # degrees per pixel (2.8 m east, 3.8 m north), pixels per square
UA = {"User-Agent": "osm-map-builder/0.1"}


def get(url, out, ok):
    if out.exists() and out.stat().st_size > 1000: return f"have {out.name}"
    err = None
    for k in range(6):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=240).read()
            if ok(b):
                tmp = out.with_suffix(".part"); tmp.write_bytes(b); tmp.replace(out); return f"got {out.name} {len(b)}"
            err = b[:120]
        except Exception as ex: err = ex
        time.sleep(3 * (k + 1))
    return f"FAILED {out.name}: {err}"


def extract():
    out = RAW / "osm" / PBF.rsplit("/", 1)[1]
    if out.exists(): return f"have {out.name}"
    want = urllib.request.urlopen(urllib.request.Request(PBF + ".md5", headers=UA), timeout=60).read().split()[0].decode()
    return get(PBF, out, lambda b: hashlib.md5(b).hexdigest() == want)


def landcover():
    q = urllib.parse.urlencode([("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("coverageId", "mrlc_display__NLCD_2021_Land_Cover_L48"), ("format", "image/tiff"),
                                ("subsettingCrs", "http://www.opengis.net/def/crs/EPSG/0/4326"), ("outputCrs", "http://www.opengis.net/def/crs/EPSG/0/4326"), ("subset", f"Long({W},{E})"), ("subset", f"Lat({S},{N})")])
    return get("https://www.mrlc.gov/geoserver/mrlc_display/NLCD_2021_Land_Cover_L48/wcs?" + q, RAW / "nlcd" / "nlcd_2021.tif", lambda b: b[:2] in (b"II", b"MM"))


def dem_jobs():
    step = PX * SIZE
    for j in range(int((N - S) / step) + 1):
        for i in range(int((E - W) / step) + 1):
            w, s = W + i * step, S + j * step
            q = urllib.parse.urlencode(dict(bbox=f"{w:.6f},{s:.6f},{w + step:.6f},{s + step:.6f}", bboxSR=4326, imageSR=4326, size=f"{SIZE},{SIZE}",
                format="tiff", pixelType="F32", interpolation="RSP_BilinearInterpolation", f="image"))
            yield ("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?" + q,
                   RAW / "dem" / f"dem_{i}_{j}.tif", lambda b: b[:2] in (b"II", b"MM") and len(b) > SIZE * SIZE * 4)


if __name__ == "__main__":
    for d in ("osm", "dem", "nlcd"): (RAW / d).mkdir(parents=True, exist_ok=True)
    first = [extract(), landcover()]; print(*first, sep="\n", flush=True)
    with cf.ThreadPoolExecutor(4) as ex: res = list(ex.map(lambda a: (lambda r: (print(r, flush=True), r)[1])(get(*a)), dem_jobs()))
    raise SystemExit(any(r.startswith("FAILED") for r in first + res))
