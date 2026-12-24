#!/usr/bin/env python3
"""Look at the built map from above, any part of it, across tiles.

  python3 tools/map/render.py OUT --at x,z,radius [--at ...]       OUT is a folder, or the name of one .png
  python3 tools/map/render.py OUT --place "Rockford" --place "Division Avenue South & 44th Street Southwest,200"
                                                                  a place, landmark, street, crossing or usual crop, with a radius if you like
  python3 tools/map/render.py OUT --tiles i0,j0,ni,nj             whole tiles
  python3 tools/map/render.py OUT --overview                      the county at 20 m per pixel
  python3 tools/map/render.py OUT --profiles                      side views along the big bridges
  python3 tools/map/render.py OUT                                 the usual crops and the profiles

  --map public/map or assets/city.pack      --px 1200      --relief   height colours, hill shading and contours, surfaces faint
  --lines  tile and chunk lines             --names  street names     --bare  no trees, buildings and solids
In pictures decks run from violet (low) to orange (high), barriers are red, other walls cyan, piers black, lamps yellow, signals green, stop signs red and yield signs white, each with a line towards the driver who reads it.
"""
import argparse, colorsys, multiprocessing, pathlib, re, sys
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import CELL, CHUNK, TILE, WX0, WZ0, WNX, WNZ, log
from pack import LAYERS
from verify import MAP, Area, Source, around

LAND = np.array([(126, 150, 104), (152, 150, 140), (112, 156, 92), (70, 120, 170), (86, 116, 74), (172, 164, 112), (114, 138, 116), (172, 150, 118)], float)
COL = dict(water=(70, 120, 170), sand=(196, 172, 130), parking=(120, 122, 126), drive=(176, 174, 168), path=(188, 172, 140), sidewalk=(196, 196, 190), gravel=(160, 144, 118), road=(74, 76, 82), highway=(58, 60, 68), white=(240, 240, 240), yellow=(240, 200, 60), pool=(60, 180, 220))
ROOF = [(128, 104, 92), (150, 148, 144), (166, 164, 160), (142, 146, 154), (186, 170, 136)]           # automatic colours, by kind
CROPS = dict(interchange=(-500, -690, 330), scurve_n=(-450, 380, 330), scurve_s=(-30, 1050, 380), river=(-330, 0, 330), downtown=(120, 60, 330), i196_east=(400, -640, 330), i196_west=(-2300, -560, 330),
             wealthy=(-60, 1040, 160), leonard=(-250, -2130, 260), sixth=(-330, -1230, 260), hall=(-550, 2660, 260), college=(1170, -720, 260), lmd=(-2700, -30, 240), stack=(-520, -620, 150))
SS = 2                                                              # drawn this much larger, then scaled down


def font(n): return ImageFont.load_default(n)


def hill(y, step, k=.9):
    """Light from the north-west: 1 on flat ground."""
    gz, gx = np.gradient(np.nan_to_num(y, nan=np.nanmin(y) if np.isfinite(y).any() else 0), step); return np.clip(1 + (gx * .7 + gz * .7) * k, .45, 1.5)


def face(p, h, mid):
    """Brightness of a roof face through plan points p with heights h, seen from above; `mid` is a point under the roof."""
    a, b, c = (np.array([q[0], t, q[1]]) for q, t in zip(p[:3], h[:3])); n = np.cross(b - a, c - a); l = np.linalg.norm(n)
    if l < 1e-9: return 1.
    n *= np.sign(n[1]) / l if n[1] else 1 / l; return float(np.clip((n @ [-.45, .78, -.45]) / .78, .62, 1.35))


def roof(r, kind, form, rise):
    """[(points, brightness)] of one building's roof."""
    form = int(form) or (3 if kind == 0 and len(r) == 4 else 1); m = r.mean(0)
    if form == 5: return [((r[k], r[(k + 1) % len(r)], m), face((r[k], r[(k + 1) % len(r)], m), (0, 0, max(rise, 1)), m)) for k in range(len(r))]
    if form == 1 or len(r) != 4: return [(r, 1.)]
    a, b, c, d = r; half = np.hypot(*(c - b)) / 2; up = rise or half * .6
    if form == 4: return [(r, face((a, b, c), (0, 0, up), m))]
    e, f = (d + a) / 2, (b + c) / 2; t = min(.5, half / max(np.hypot(*(f - e)), .1)) if form == 3 else 0; e, f = e + (f - e) * t, f + (e - f) * t
    out = [((a, b, f, e), face((a, b, f), (0, 0, up), m)), ((c, d, e, f), face((c, d, e), (0, 0, up), m))]; return out + [((b, c, f), face((b, c, f), (0, 0, up), m)), ((d, a, e), face((d, a, e), (0, 0, up), m))] if form == 3 else out


def view(src, x0, z0, x1, z1, px=1200, relief=False, lines=False, names=False, bare=False):
    """The rectangle as a picture, `px` pixels wide."""
    from scipy.ndimage import map_coordinates
    M = Area(src, *around(x0 - 90, z0 - 90, x1 + 90, z1 + 90)); w, h = px, max(1, round(px * (z1 - z0) / (x1 - x0))); f = px / (x1 - x0); s = f * SS; mpp = 1 / f; inside = lambda x, z, m=0: (x > x0 - m) & (x < x1 + m) & (z > z0 - m) & (z < z1 + m)
    X, Z = np.meshgrid(x0 + (np.arange(w) + .5) * mpp, z0 + (np.arange(h) + .5) * mpp); at = [(Z - M.z0) / CELL + 1, (X - M.x0) / CELL + 1]; y = M.terrain(X.ravel(), Z.ravel()).reshape(h, w); shade = hill(y, mpp)
    G = LAND[np.minimum(M.landcover, 7)]
    for (i, j), t in M.tiles.items():
        if len(t.tint): a, b = (i - M.i0) * 240 + 1, (j - M.j0) * 240 + 1; q = t.tint.reshape(243, 243, 3)[1:-1, 1:-1]; m = q.any(-1); G[b:b + 241, a:a + 241][m] = q[m]          # black = no photo
    if relief:
        lo, hi = np.nanpercentile(y, [1, 99]) if np.isfinite(y).any() else (0, 1); t = np.clip((np.nan_to_num(y, nan=lo) - lo) / max(hi - lo, 1), 0, 1); stops = np.array([(92, 134, 120), (150, 172, 118), (214, 200, 140), (190, 150, 108), (236, 230, 224)], float); g = np.stack([np.interp(t, np.linspace(0, 1, 5), stops[:, k]) for k in range(3)], -1); shade = hill(y, mpp, 2.2)
        step = next(q for q in (1, 2, 5, 10) if q >= (hi - lo) / 40); c = np.floor(np.nan_to_num(y, nan=0) / step); e = (np.diff(c, axis=0, prepend=c[:1]) != 0) | (np.diff(c, axis=1, prepend=c[:, :1]) != 0); g[e] *= .72
    else: g = np.stack([map_coordinates(G[..., k], at, order=1, mode="nearest") for k in range(3)], -1)
    g[~np.isfinite(y)] = 200; ground = Image.fromarray(np.clip(g, 0, 255).astype("u1")).resize((w * SS, h * SS), Image.BILINEAR); im = ground.copy(); d = ImageDraw.Draw(im)
    T = lambda p: ((np.asarray(p, float).reshape(-1, 2) - [x0, z0]) * s); L = lambda p: T(p).ravel().tolist(); cut = lambda p, m=6: np.nonzero(inside(p[..., 0].mean(1), p[..., 1].mean(1), m))[0]

    P, F, layer = M.drape; tri = P[F]; k = cut(tri); k = k[np.argsort(layer[k], kind="stable")]; q = ((tri[k] - [x0, z0]) * s).reshape(-1, 6)
    for t, l in zip(q.tolist(), layer[k].tolist()): d.polygon(t, fill=COL[LAYERS[l]])
    if relief: im = Image.blend(ground, im, .38)
    up = np.asarray(Image.fromarray(shade.astype("f4")).resize(im.size, Image.BILINEAR)); im = Image.fromarray(np.clip(np.asarray(im) * up[..., None], 0, 255).astype("u1")); d = ImageDraw.Draw(im)

    info, ring = M.bld; R = [] if bare else [(b, ring[int(b[0]):int(b[0] + b[1])]) for b in info]; R = [(b, r) for b, r in R if len(r) > 2 and inside(r[:, 0], r[:, 1], 5).any()]
    tr, ti = M.join("treeXZ"), np.concatenate([t.treeInfo for t in M.tiles.values()] or [np.zeros((0, 4))]); m = inside(tr[:, 0], tr[:, 1], 12) & (not bare); tr, ti = tr[m], ti[m].astype(float); so = M.join("solids"); so = so[inside(so[:, 1], so[:, 3], 20) & (not bare)]
    if not relief:                                                  # shadows
        sh = Image.new("L", im.size); e = ImageDraw.Draw(sh)
        for b, r in R:
            v = np.array([.45, .45]) * min(b[3], 60); r2 = np.roll(r, -1, 0)
            for a, c in zip(r, r2): e.polygon(L([a, c, c + v, a + v]), fill=255)
            e.polygon(L(r + v), fill=255)
        if mpp < 1.2:
            for (x, z), t in zip(tr, ti): (a, b), = T([(x + t[0] * .1, z + t[0] * .1)]); r = t[1] * .1 * s; e.ellipse([a - r, b - r, a + r, b + r], fill=255)
        im = Image.composite(im.point(lambda v: int(v * .66)), im, sh); d = ImageDraw.Draw(im)

    for p in M.join("piers"): (a, b), = T([p[:2]]); q = p[4] * s; d.rectangle([a - q, b - q, a + q, b + q], fill=(20, 20, 20))
    P, I = M.deck; tri = P[I][..., [0, 2]]; k = cut(tri); hy = P[I[k], 1].mean(1); o = np.argsort(hy); k, hy = k[o], hy[o]; lo, hi = (hy.min(), hy.max()) if len(k) else (0, 1)
    for t, v in zip(((tri[k] - [x0, z0]) * s).reshape(-1, 6).tolist(), ((hy - lo) / max(hi - lo, 1)).tolist()): d.polygon(t, fill=(int(96 + 134 * v), int(94 + 40 * v), int(140 - 60 * v)))
    P, I = M.join("deckPaintPos"), M.index("deckPaintIdx", "deckPaintPos"); tri = P[I][..., [0, 2]]; c = np.concatenate([t.deckPaintColor for t in M.tiles.values()] or [np.zeros(0, int)])[I[:, 0]]; k = cut(tri)
    for t, y_ in zip(((tri[k] - [x0, z0]) * s).reshape(-1, 6).tolist(), c[k].tolist()): d.polygon(t, fill=COL["yellow" if y_ else "white"])
    for b, r in sorted(R, key=lambda q: q[0][2] + q[0][3]):
        c = int(b[9]); c = np.array([c >> 16, c >> 8 & 255, c & 255] if c >= 0 else ROOF[int(b[4])], float) * (1 if c >= 0 else .94 + .12 * b[5])
        for p, l in roof(r, b[4], b[6], b[7]): d.polygon(L(p), fill=tuple(np.clip(c * l, 0, 255).astype(int).tolist()))
        d.polygon(L(r), outline=(84, 72, 66), width=max(1, round(.18 * s)))
    W = M.join("walls"); W = W[inside((W[:, 0] + W[:, 2]) / 2, (W[:, 1] + W[:, 3]) / 2, 8)]
    for q in W: d.line(L(q[:4]), fill=(240, 60, 44) if q[6] == 1 else (30, 210, 220), width=max(1, round(.4 * s)))
    for q in so:
        c = int(q[8]); c = (c >> 16 & 255, c >> 8 & 255, c & 255)
        if q[0] == 3: d.line(L([(q[1], q[3]), (q[5], q[7])]), fill=c, width=max(1, round(q[4] * s))); continue
        co, si = np.cos(q[4]), np.sin(q[4]); g = [(-1, -1), (1, -1), (1, 1), (-1, 1)] if q[0] == 0 else [(np.cos(a), np.sin(a)) for a in np.arange(0, 6.28, .5)]; d.polygon(L([(q[1] + u * q[5] / 2 * co + v * q[7] / 2 * si, q[3] - u * q[5] / 2 * si + v * q[7] / 2 * co) for u, v in g]), fill=c, outline=(60, 60, 60) if s > 4 else None)
    base = np.array([(96, 130, 70), (58, 92, 66), (120, 146, 84)], float)
    for (x, z), t in zip(tr, ti):
        (a, b), = T([(x, z)]); r = max(t[1] * .1 * s, .8); c = base[int(min(t[2], 2))] * (.82 + .36 * t[3] / 255) + [(t[3] - 128) * .12, 0, 0]; d.ellipse([a - r, b - r, a + r, b + r], fill=tuple(np.clip(c, 0, 255).astype(int).tolist()))
        if r > 3: q = r * .55; a, b = a - r * .25, b - r * .25; d.ellipse([a - q, b - q, a + q, b + q], fill=tuple(np.clip(c * 1.16, 0, 255).astype(int).tolist()))
    if mpp < 1:
        for q in M.join("lamps"):
            if inside(q[0], q[2]): d.line(L([(q[0], q[2]), (q[0] - np.sin(q[3]) * 2.5, q[2] - np.cos(q[3]) * 2.5)]), fill=(255, 236, 90), width=max(1, round(.25 * s)))
        for q in M.join("signals"):
            if inside(q[0], q[2]): (a, b), = T([(q[0], q[2])]); r = .8 * s; d.ellipse([a - r, b - r, a + r, b + r], fill=(40, 210, 90))
        for q in M.join("signs"):
            if inside(q[0], q[2]): (a, b), = T([(q[0], q[2])]); c = (250, 250, 250) if q[4] == 3 else (225, 20, 20); r = .6 * s; d.line(L([(q[0], q[2]), (q[0] + np.sin(q[3]) * 3, q[2] + np.cos(q[3]) * 3)]), fill=c, width=max(1, round(.3 * s))); d.ellipse([a - r, b - r, a + r, b + r], fill=c, outline=(120, 0, 0) if q[4] == 3 else (255, 255, 255))
    im = im.resize((w, h), Image.BOX); a = np.array(im); a[~np.isfinite(y)] = 200 + 18 * (((np.arange(h)[:, None] + np.arange(w)) // 8) % 2)[~np.isfinite(y)][:, None]; im = Image.fromarray(a); d = ImageDraw.Draw(im); D = lambda x, z: ((x - x0) * f, (z - z0) * f)
    if lines:
        for step, c in ((CHUNK, (255, 255, 255)), (TILE, (255, 40, 200))):
            if step * f < 12: continue
            for v in np.arange(np.ceil((x0 - WX0) / step), (x1 - WX0) / step) * step + WX0: d.line([D(v, z0), D(v, z1)], fill=c, width=1 + 2 * (step == TILE))
            for v in np.arange(np.ceil((z0 - WZ0) / step), (z1 - WZ0) / step) * step + WZ0: d.line([D(x0, v), D(x1, v)], fill=c, width=1 + 2 * (step == TILE))
        for i, j in M.tiles: x, z = D(max(x0, WX0 + i * TILE), max(z0, WZ0 + j * TILE)); d.text((x + 6, z + 4), f"tile {i},{j}", fill=(255, 40, 200), font=font(16), stroke_width=2, stroke_fill=(255, 255, 255))
    if names: street_names(d, src.world, lambda p: (p - [x0, z0]) * f, x0, z0, x1, z1)
    bar = next(v for v in (5000, 2000, 1000, 500, 200, 100, 50, 20, 10, 5, 2, 1, .5, .2, .1) if v * f < w * .3); d.rectangle([0, h - 22, w, h], fill=(24, 26, 30)); d.rectangle([w - 10 - bar * f, h - 8, w - 10, h - 5], fill=(255, 255, 255)); d.text((w - 12 - bar * f, h - 20), f"{bar} m", fill=(255, 255, 255), font=font(11), anchor="rt")
    d.text((8, h - 18), f"x {x0:.0f}..{x1:.0f}   z {z0:.0f}..{z1:.0f}   tiles {M.i0},{M.j0}..{M.i0 + M.ni - 1},{M.j0 + M.nj - 1}   ground {np.nanmin(y) if np.isfinite(y).any() else 0:.0f}..{np.nanmax(y) if np.isfinite(y).any() else 0:.0f} m   north is up", fill=(255, 255, 255), font=font(12)); return im


def street_names(d, W, T, x0, z0, x1, z1):
    best = {}; A, B = W.pts[W.at[:-1]][:, [0, 2]], W.pts[W.at[1:] - 1][:, [0, 2]]; c = (A + B) / 2
    for e in np.nonzero((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > z0) & (c[:, 1] < z1) & (W.edge["name"] > 0))[0]:
        l = np.hypot(*(B[e] - A[e])); n = W.edge["name"][e]
        if l > best.get(n, (0,))[0]: best[n] = (l, e)
    for n, (_, e) in best.items(): p = W.pts[W.at[e]:W.at[e + 1]][:, [0, 2]]; d.text(tuple(T(p[len(p) // 2])), W.names[n], fill=(20, 20, 20), font=font(12), anchor="mm", stroke_width=2, stroke_fill=(255, 255, 255))


def find(W, text):
    """(name, x, z, radius) of a place, landmark, street or crossing of two streets."""
    m = re.fullmatch(r"(.*?)(?:,\s*(\d+))?", text.strip()); name, r = m[1].strip().lower(), int(m[2]) if m[2] else None
    if name in CROPS: x, z, q = CROPS[name]; return name, x, z, r or q
    E = W.edge; low = [n.lower() for n in W.names]; of = lambda t: np.nonzero(np.isin(E["name"], [k for k, n in enumerate(low) if t in n]))[0]
    if "&" in name:
        a, b = (set(np.r_[E["a"][k], E["b"][k]].tolist()) for k in (of(t.strip()) for t in name.split("&"))); n = sorted(a & b, key=lambda k: np.hypot(W.nodes[k, 0], W.nodes[k, 2]))
        if n: return name, W.nodes[n[0], 0], W.nodes[n[0], 2], r or 200
    else:
        for l, q in ((W.hdr["places"], 700), (W.hdr["landmarks"], 250)):
            k = sorted((p for p in l if name in p["name"].lower()), key=lambda p: len(p["name"]))
            if k: return k[0]["name"], k[0]["x"], k[0]["z"], r or q
        k = of(name)
        if len(k): e = k[np.argmax(W.at[k + 1] - W.at[k])]; p = W.pts[(W.at[e] + W.at[e + 1]) // 2]; return name, p[0], p[2], r or 300
    raise SystemExit(f"nothing called '{text}' in this map")


def small(a):
    """One tile at 20 m per pixel, from its ground and surfaces."""
    i, j = a; t = SRC.tile(i, j)
    if t is None: return i, j, None
    n = 72; g = LAND[np.minimum(t.landcover, 7)][1:241, 1:241]; g = g.reshape(80, 3, 80, 3, 3).mean((1, 3)); q = np.arange(n) * 80 // n; g = g[q][:, q]; s = t.surface.reshape(n, 10, n, 10)
    for v, c, k in ((4, (70, 120, 170), 1.), (3, (150, 150, 152), .7), (1, (120, 118, 116), .35)): m = (s == v).mean((1, 3))[..., None] * k; g = g * (1 - m) + np.array(c) * m
    b = np.zeros((n, n))
    if len(t.bldInfo): c = np.clip(t.bldXZ[np.minimum(t.bldInfo[:, 0].astype(int), len(t.bldXZ) - 1)] // 20, 0, n - 1).astype(int); np.add.at(b, (c[:, 1], c[:, 0]), .3)
    b = np.minimum(b, .55)[..., None]; g = g * (1 - b) + np.array((150, 110, 96)) * b; y = t.T[1:241, 1:241].reshape(80, 3, 80, 3).mean((1, 3))[q][:, q]; return i, j, np.clip(g * hill(y, 20, 2.5)[..., None], 0, 255).astype("u1")


def overview(src, jobs):
    """Every tile of the lattice, roads and places on top. Tiles pass through one at a time."""
    global SRC; SRC = src; W = src.world; w, h = WNX * 72, WNZ * 72; A = np.full((h, w, 3), 206, "u1"); A[(np.add.outer(np.arange(h), np.arange(w)) // 6) % 2 == 0] = 216; have = [(int(i), int(j)) for j, i in zip(*np.nonzero(W.tile_size))]
    with multiprocessing.get_context("fork").Pool(jobs) as p:
        for i, j, g in p.imap_unordered(small, have, 4):
            if g is not None: A[j * 72:(j + 1) * 72, i * 72:(i + 1) * 72] = g
    im = Image.fromarray(A).resize((w * 2, h * 2), Image.BILINEAR); d = ImageDraw.Draw(im); T = lambda p: ((np.asarray(p, float) - [WX0, WZ0]) / 10); col = [(178, 58, 50), (196, 104, 60), (240, 190, 70), (246, 220, 120), (250, 240, 190), (240, 240, 236), (214, 212, 206)]; wide = [6, 3, 5, 4, 3, 1, 1]
    P = T(W.pts[:, [0, 2]])
    for c in range(6, -1, -1):
        for e in np.nonzero(W.edge["cls"] == c)[0]: out = W.edge["flags"][e] & 4; d.line(P[W.at[e]:W.at[e + 1]].ravel().tolist(), fill=tuple((np.array(col[c]) + 2 * np.array((190, 190, 190))) // 3) if out else col[c], width=wide[c])
    for r in W.hdr["edge"]: q = T(np.array(r).reshape(-1, 2)); d.line(np.vstack([q, q[:1]]).ravel().tolist(), fill=(200, 30, 170), width=5)
    im = im.resize((w, h), Image.BOX); d = ImageDraw.Draw(im)
    for p in sorted(W.hdr["places"], key=lambda p: ["hamlet", "suburb", "township", "village", "city"].index(p["kind"])): d.text(tuple(T([p["x"], p["z"]]) / 2), p["name"], fill=(20, 20, 24), font=font(dict(city=30, village=22, township=16).get(p["kind"], 13)), anchor="mm", stroke_width=3, stroke_fill=(255, 255, 255))
    log(f"{len(have)} tiles, {len(W.at) - 1} edges, {len(W.hdr['places'])} places"); return im


def profile(src, chain, title):
    """Side view along a list of (edge, forward): road height, terrain below, every deck above or below."""
    W = src.world; P = []
    for i, f in chain: p = W.pts[W.at[i]:W.at[i + 1]]; p = p if f else p[::-1]; P.append(p[bool(P):])
    P = np.vstack(P); M = Area(src, *around(P[:, 0].min() - 9, P[:, 2].min() - 9, P[:, 0].max() + 9, P[:, 2].max() + 9)); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, [0, 2]], axis=0).T))]; t = np.arange(0, s[-1], 1.0); x, y, z = (np.interp(t, s, P[:, k]) for k in range(3)); ter = M.terrain(x, z); ter = np.where(np.isfinite(ter), ter, y); pi, hh = M.deck_hits(x, z)
    lo, hi = min(ter.min(), y.min()) - 3, max(y.max(), hh.max() if len(hh) else 0) + 4; W_, H = 1700, 330; im = Image.new("RGB", (W_, H), (250, 250, 248)); d = ImageDraw.Draw(im); fx = lambda a: a / s[-1] * (W_ - 60) + 45; fy = lambda b: H - 22 - (b - lo) / (hi - lo) * (H - 50)
    for v in range(int(lo // 5) * 5, int(hi) + 5, 5): d.line([45, fy(v), W_, fy(v)], fill=(225, 225, 225)); d.text((8, fy(v) - 6), str(v), fill=(90, 90, 90))
    d.polygon([(fx(0), fy(lo))] + [(fx(a), fy(b)) for a, b in zip(t, ter)] + [(fx(t[-1]), fy(lo))], fill=(196, 208, 178))
    half = max(.6, (W_ - 60) / s[-1] / 2 + .3)
    for a, b in zip(t[pi], hh): d.rectangle([fx(a) - half, fy(b), fx(a) + half, fy(b - 1)], fill=(120, 130, 160))
    d.line([(fx(a), fy(b)) for a, b in zip(t, y)], fill=(210, 40, 30), width=2); g = np.abs(np.diff(y)).max() * 100
    d.text((50, 6), f"{title}   {s[-1]:.0f} m, vertical x{(H - 50) / (hi - lo) * s[-1] / (W_ - 60):.0f}, max grade {g:.1f}%   red = graph, blue = deck slabs, green = terrain", fill=(20, 20, 20)); return im


def chain(W, start, names, length):
    """Follow a road by name and straightness from the edge nearest to start = (x, z)."""
    E, inc = W.edge, defaultdict(list); near = np.nonzero(np.hypot(*(W.nodes[E["a"]][:, [0, 2]] - start).T) < length + 4000)[0]; line = lambda i: W.pts[W.at[i]:W.at[i + 1]][:, [0, 2]]
    for i in near.tolist(): inc[int(E["a"][i])].append((i, True)); inc[int(E["b"][i])].append((i, False))
    cand = [i for i in near.tolist() if W.names[E["name"][i]] in names]
    if not cand: return None
    i = min(cand, key=lambda i: np.hypot(*(line(i) - start).T).min()); out = [(i, True)]; seen = {i}
    def d(i, f): p = line(i); p = p if f else p[::-1]; v = p[-1] - p[-min(3, len(p))]; u = p[min(2, len(p) - 1)] - p[0]; return u / max(np.hypot(*u), 1e-9), v / max(np.hypot(*v), 1e-9)
    for end in (1, 0):
        L = 0
        while L < length:
            i, f = out[-1] if end else out[0]; n = int(E["b"][i] if f == bool(end) else E["a"][i]); v = d(i, f)[1] if end else -d(i, f)[0]; best = None
            for j, st in inc[n]:
                if j in seen: continue
                c = d(j, st)[0] @ v + (.3 if W.names[E["name"][j]] in names else 0)
                if c > .75 and (best is None or c > best[0]): best = (c, j, st)
            if best is None: break
            _, j, st = best; seen.add(j); L += np.hypot(*np.diff(line(j), axis=0).T).sum(); out.append((j, st)) if end else out.insert(0, (j, not st))
    return out


PROFILES = [("Fulton St bridge", (-390, 255), ("Fulton Street West",), 350), ("Pearl St bridge", (-325, -108), ("Pearl Street Northwest",), 350), ("Bridge - Michigan St bridge", (-280, -550), ("Bridge Street Northwest", "Michigan Street Northwest"), 500), ("6th St bridge", (-240, -1235), ("6th Street Northwest",), 300),
            ("Leonard St bridge", (-120, -2130), ("Leonard Street Northwest",), 500), ("Wealthy St", (-60, 1040), ("Wealthy Street Southwest",), 700), ("Blue Bridge", (-330, 105), ("Blue Bridge",), 60), ("Gillett Bridge", (-330, -219), ("Gillett Bridge",), 60),
            ("US-131 S-curve, one carriageway", (-450, 400), ("US-131",), 1700), ("US-131 through the interchange", (-540, -700), ("US-131",), 1200), ("I-196 over the river", (-250, -680), ("Gerald R Ford Freeway", "I-196"), 1500), ("College Ave", (1171, -700), ("College Avenue Northeast",), 400), ("MLK St", (-300, 1860), ("Martin Luther King Jr. Street Southwest",), 500)]


def profiles(src, out):
    ims = [profile(src, c, t) for t, p, nm, L in PROFILES if (c := chain(src.world, np.array(p), nm, L))]
    for part in range(0, len(ims), 5):
        s = Image.new("RGB", (1700, 330 * len(ims[part:part + 5])))
        for k, i in enumerate(ims[part:part + 5]): s.paste(i, (0, 330 * k))
        s.save(out / f"profiles_{part // 5}.png")


if __name__ == "__main__":
    argv = [f"{a}={b}" if a == "--at" else a if p != "--at" else None for p, a, b in zip([""] + sys.argv[1:], sys.argv[1:], sys.argv[2:] + [""])]      # argparse takes -500,... for an option
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("out"); ap.add_argument("--map", default=str(MAP)); ap.add_argument("--at", action="append", default=[]); ap.add_argument("--place", action="append", default=[]); ap.add_argument("--tiles")
    for o in ("overview", "profiles", "relief", "lines", "names", "bare"): ap.add_argument("--" + o, action="store_true")
    ap.add_argument("--px", type=int); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args([q for q in argv if q is not None]); src = Source(a.map); one = a.out.endswith(".png"); out = pathlib.Path(a.out); (out.parent if one else out).mkdir(parents=True, exist_ok=True); shots = []
    for q in a.at: x, z, r = map(float, q.split(",")); shots.append((f"at_{x:.0f}_{z:.0f}", x - r, z - r, x + r, z + r))
    for q in a.place: n, x, z, r = find(src.world, q); shots.append((re.sub(r"\W+", "_", n), x - r, z - r, x + r, z + r))
    if a.tiles: i, j, ni, nj = map(int, a.tiles.split(",")); shots.append((f"tiles_{i}_{j}_{ni}_{nj}", WX0 + i * TILE, WZ0 + j * TILE, WX0 + (i + ni) * TILE, WZ0 + (j + nj) * TILE))
    usual = not (shots or a.overview or a.profiles)
    if usual: shots = [(n, x - r, z - r, x + r, z + r) for n, (x, z, r) in CROPS.items()]
    for n, *box in shots: f = out if one and len(shots) == 1 else (out.parent if one else out) / f"{n}.png"; view(src, *box, px=a.px or 1200, relief=a.relief, lines=a.lines, names=a.names, bare=a.bare).save(f); log(f)
    if usual or a.profiles: profiles(src, out.parent if one else out)
    if a.overview: f = out if one else out / "overview.png"; overview(src, a.jobs).save(f); log(f)
