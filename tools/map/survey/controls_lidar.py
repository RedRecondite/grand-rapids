#!/usr/bin/env python3
"""Find what stands on a thin pole near every junction of the county in the LiDAR survey, once. controls.py reads the result to tell which arms carry a sign.

  python3 tools/map/survey/controls_lidar.py          (6 processes, 40 minutes on a busy machine, resumes; needs raw/lidar/ and raw/cache/osm.pkl, not the solved network)

  raw/cache/survey/control_poles.npy      points between 1.2 and 4 m above the ground with next to nothing around them, or that shine like a sign
  raw/cache/survey/control_overhead.npy   points 4.2 to 9.5 m above the ground near junctions that may have traffic lights: spans, mast arms, signal heads

A stop sign is a third of a metre of sheet metal seen from above, so the survey hits about three in ten of them. Those it hits stand out: one or two points at 2 to 3.5 m
with nothing below, often as bright as the sensor can tell, because the sheeting sends light back where it came from."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import glob, gzip, io, json, pathlib, sys, zipfile
from collections import Counter
from multiprocessing import get_context
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common import *
from network import drivable
from scipy.spatial import cKDTree

OUT = CACHE / "survey"
NEAR = 38                # metres around a junction
ROUND, CLOSE = 1.6, .45  # a pole has nothing else within ROUND, and its own points within CLOSE
SHINE = 50000            # intensity only a reflecting sign (or a roof at the right angle) reaches; the scale ends at 65535
COLS = ("x", "z", "height", "intensity", "close", "around", "above", "line")   # float32 columns of control_poles.npy, x and z relative to the junction lattice corner


def junctions():
    """Every point where drivable ways of the map meet."""
    osm = Osm(); use = Counter()
    for w in osm.ways.values():
        if drivable(w["tags"]):
            for k, n in enumerate(w["nodes"]): use[n] += 1 if k in (0, len(w["nodes"]) - 1) else 2
    lights = [osm.xy[i] for i, n in osm.nodes.items() if n["tags"].get("highway") == "traffic_signals"]; return np.array([osm.xy[n] for n, c in use.items() if c > 2 and n in osm.xy]), lights


def game(X, Y): return proj(np.degrees(np.arctan(np.sinh(Y / 6378137))), X / 6378137 * 180 / np.pi)


def points(data, near):
    """x, z, elevation, intensity, class and flight line of the points of one LAZ file that lie near a junction, without noise."""
    import laspy
    l = laspy.read(io.BytesIO(data)); X, Y = np.asarray(l.x), np.asarray(l.y); ok = ~np.isin(np.asarray(l.classification), (7, 18)) & (np.asarray(l.withheld) == 0)
    x, z = game(X[ok], Y[ok]); k = np.isfinite(near.query(np.column_stack([x, z]), distance_upper_bound=NEAR + ROUND)[0]); f = lambda v: np.asarray(v)[ok][k]
    return np.column_stack([x[k], z[k], f(l.z), f(l.intensity), f(l.classification), f(l.point_source_id)])


def column(job):
    name, top = job; f = RAW / "lidar" / f"{name}.zip"; near, lights = column.trees
    with zipfile.ZipFile(f) as q: P = [points(q.read(n), near) for n in q.namelist() if n.endswith(".laz")]
    P = np.concatenate(P + [top]); none = np.zeros((0, len(COLS)), np.float32)
    if len(P) < 10 or not (P[:, 4] == 2).any(): return name, none, none
    r = P[:, :2].min(0), P[:, :2].max(0); h = P[:, 2] - Dem((*r[0], *r[1]))(P[:, 0], P[:, 1]); up = (h > .1) & (h < 40); G = P[P[:, 4] == 2]; P, h = P[up], h[up]; ground = cKDTree(G[:, :2])
    def level(p): d, k = ground.query(p, 4); return np.median(np.where(np.isfinite(d), G[np.minimum(k, len(G) - 1), 2], np.nan), 1)
    c = np.flatnonzero((h > .9) & (h < 9.8)); h[c] = P[c, 2] - level(P[c, :2])            # the lattice of the ground model is too coarse for a bank or a ditch
    T = cKDTree(P[:, :2]); row = lambda k, *q: np.column_stack([P[k, 0] - WX0, P[k, 1] - WZ0, h[k], P[k, 3], *q, P[k, 5]]).astype(np.float32)
    c = np.flatnonzero((h > 1.2) & (h < 4.0)); near_n = T.query_ball_point(P[c, :2], CLOSE, return_length=True) - 1; all_n = T.query_ball_point(P[c, :2], ROUND, return_length=True) - 1; k = (all_n - near_n <= 2) | (P[c, 3] > SHINE); c, near_n, all_n = c[k], near_n[k], all_n[k]
    H = h > 4.2; above = cKDTree(P[H, :2]).query_ball_point(P[c, :2], ROUND, return_length=True) if H.any() else np.zeros(len(c), int); poles = row(c, near_n, all_n - near_n, above)
    c = np.flatnonzero((h > 4.2) & (h < 9.5)); c = c[np.isfinite(lights.query(P[c, :2], distance_upper_bound=NEAR)[0])]; return name, poles, row(c, 0 * c, 0 * c, 0 * c)


def main():
    parts = OUT / "control_parts"; parts.mkdir(parents=True, exist_ok=True); E = json.load(open(RAW / "lidar" / "ept.json")); size = (E["bounds"][3] - E["bounds"][0]) / 2 ** E["depth"]
    xy, lights = junctions()
    signals = [proj(q["p"][1], q["p"][0]) for f in glob.glob(str(RAW / "mdot" / "p_*.json.gz")) for q in json.load(gzip.open(f)) if q["a"]["TrafficControl"] in (3, 5, 6, 7, 9)]
    column.trees = cKDTree(xy), cKDTree(np.array(lights + signals)); names = sorted(f.stem for f in (RAW / "lidar").glob("*_*.zip")); todo = [n for n in names if not (parts / f"{n}.npz").exists()]; log(f"{len(xy)} junctions, {len(todo)} of {len(names)} columns to read")
    with get_context("fork").Pool(6) as pool:
        top = np.concatenate(pool.starmap(points, [(zipfile.ZipFile(RAW / "lidar" / "top.zip").read(n), column.trees[0]) for n in zipfile.ZipFile(RAW / "lidar" / "top.zip").namelist() if n.endswith(".laz")], chunksize=4)) if todo else None
    if todo:
        lon, lat = top[:, 0] / KX + LON0, LAT0 - top[:, 1] / KZ; X, Y = np.radians(lon) * 6378137, np.arcsinh(np.tan(np.radians(lat))) * 6378137; key = ((X - E["bounds"][0]) // size).astype(int) * 1000 + ((Y - E["bounds"][1]) // size).astype(int); o = np.argsort(key, kind="stable"); u, at = np.unique(key[o], return_index=True); share = dict(zip(u.tolist(), np.split(top[o], at[1:]))); log(f"{len(top)} coarse points near junctions")
        with get_context("fork").Pool(6) as pool:
            for k, (n, a, b) in enumerate(pool.imap_unordered(column, [(n, share.get(int(n.split("_")[0]) * 1000 + int(n.split("_")[1]), top[:0])) for n in todo])):
                np.savez(parts / f"{n}.part.npz", poles=a, over=b); (parts / f"{n}.part.npz").rename(parts / f"{n}.npz")
                if k % 100 == 0 or k == len(todo) - 1: log(f"{k + 1}/{len(todo)}")
    A = [np.load(parts / f"{n}.npz") for n in names]
    for k, f in (("poles", "control_poles.npy"), ("over", "control_overhead.npy")): v = np.concatenate([a[k] for a in A]); np.save(OUT / f, v); log(f"{f}: {v.shape}")


if __name__ == "__main__": main()
