#!/usr/bin/env python3
"""Download aerial photos and LiDAR points for a neighbourhood that is modelled from what is really there (see detail.py).

  python3 tools/map/fetch_detail.py     ->  raw/detail/NAME/naip_I_J.tif (+ .json, bounds in game metres) and *.laz

Both are public domain: USDA NAIP orthophotos and the 2016 USGS LiDAR survey of Kent County, from The National Map.
"""
import concurrent.futures as cf, json, urllib.parse, urllib.request
from common import *
from fetch import get, UA

AREAS = dict(alpine_estates=(-3650, -6050, -2200, -4750))    # x0, z0, x1, z1 around Bristol Avenue and 3 Mile Road, Walker
PIC, STEP = 0.25, 500                                        # metres per pixel asked for, metres per picture


def jobs(name, rect):
    d = RAW / "detail" / name; d.mkdir(parents=True, exist_ok=True); x0, z0, x1, z1 = rect; ll = lambda x, z: (x / KX + LON0, LAT0 - z / KZ)
    for j, z in enumerate(np.arange(z0, z1, STEP)):
        for i, x in enumerate(np.arange(x0, x1, STEP)):
            (w, n), (e, s) = ll(x, z), ll(x + STEP, z + STEP); px = round(STEP / PIC)
            q = urllib.parse.urlencode(dict(bbox=f"{w:.7f},{s:.7f},{e:.7f},{n:.7f}", bboxSR=4326, imageSR=4326, size=f"{px},{round(px * (n - s) / (e - w))}", adjustAspectRatio="false", format="tiff", pixelType="U8", bandIds="0,1,2,3", interpolation="RSP_BilinearInterpolation", f="image"))
            json.dump(dict(x0=float(x), z0=float(z), x1=float(x + STEP), z1=float(z + STEP)), open(d / f"naip_{i}_{j}.json", "w"))
            yield "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage?" + q, d / f"naip_{i}_{j}.tif", lambda b: b[:2] in (b"II", b"MM")
    (w, n), (e, s) = ll(x0, z0), ll(x1, z1)
    q = urllib.parse.urlencode(dict(datasets="Lidar Point Cloud (LPC)", bbox=f"{w},{s},{e},{n}", max=100, outputFormat="JSON"))
    items = json.load(urllib.request.urlopen(urllib.request.Request("https://tnmaccess.nationalmap.gov/api/v1/products?" + q, headers=UA), timeout=120))["items"]
    for u in sorted({i["downloadURL"] for i in items if i["downloadURL"].startswith("https://rockyweb.usgs.gov/")}): yield u, d / u.rsplit("/", 1)[1], lambda b: b[:4] == b"LASF"


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(4) as ex: r = [q for n, a in AREAS.items() for q in ex.map(lambda t: get(*t), list(jobs(n, a)))]
    print(*r, sep="\n"); raise SystemExit(any(q.startswith("FAILED") for q in r))
