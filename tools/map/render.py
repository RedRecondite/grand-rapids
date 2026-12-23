#!/usr/bin/env python3
"""Look at the built map: overview, zoomed crops and side profiles along bridges.
  python3 tools/map/render.py OUTDIR [map.bin.gz] [cx,cz,halfsize ...]"""
import sys, pathlib
import numpy as np
from PIL import Image, ImageDraw
from verify import Map
from collections import defaultdict

COL = dict(water=(70, 120, 170), parking=(120, 122, 126), path=(188, 172, 140), sidewalk=(196, 196, 190), road=(74, 76, 82), highway=(58, 60, 68), white=(240, 240, 240), yellow=(240, 200, 60))
CROPS = dict(interchange=(-500, -690, 330), scurve_n=(-450, 380, 330), scurve_s=(-30, 1050, 380), river=(-330, 0, 330), downtown=(120, 60, 330), i196_east=(400, -640, 330), i196_west=(-2300, -560, 330),
             wealthy=(-60, 1040, 160), leonard=(-250, -2130, 260), sixth=(-330, -1230, 260), hall=(-550, 2660, 260), college=(1170, -720, 260), lmd=(-2700, -30, 240), stack=(-520, -620, 150))


def view(M, cx, cz, r, px):
    s = px / (2 * r); g = M.g; X, Z = np.meshgrid(cx - r + (np.arange(px) + .5) / s, cz - r + (np.arange(px) + .5) / s); X = np.clip(X, g["x0"], g["x0"] + (g["nx"] - 1) * g["cell"] - .01); Z = np.clip(Z, g["z0"], g["z0"] + (g["nz"] - 1) * g["cell"] - .01)
    y = M.terrain(X.ravel(), Z.ravel()).reshape(px, px); gz, gx = np.gradient(y, 1 / s); sh = np.clip(1 + (gx * .7 + gz * .7) * .9, .45, 1.5)
    im = Image.new("RGB", (px, px), (126, 150, 104)); d = ImageDraw.Draw(im); T = lambda p: [((q[0] - cx + r) * s, (q[1] - cz + r) * s) for q in p]
    ox, oz, ch = g["x0"], g["z0"], 96
    for e in M.h["drapes"]:
        x0, z0 = ox + e["cx"] * ch, oz + e["cz"] * ch
        if x0 > cx + r or x0 + ch < cx - r or z0 > cz + r or z0 + ch < cz - r: continue
        v = (M.drapeXZ[e["v0"] * 2:(e["v0"] + e["nv"]) * 2].reshape(-1, 2) * (ch / 65535) + [x0 - cx + r, z0 - cz + r]) * s
        for t in M.drapeIdx[e["i0"]:e["i0"] + e["ni"]].reshape(-1, 3): d.polygon([tuple(v[k]) for k in t], fill=COL[e["layer"]])
    im = Image.fromarray(np.clip(np.asarray(im) * sh[..., None], 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    B = M.bldInfo.reshape(-1, 6); XZ = M.bldXZ.reshape(-1, 2)
    for v0, n, y0, h, k, _ in B:
        q = XZ[int(v0):int(v0 + n)]
        if abs(q[0, 0] - cx) < r + 80 and abs(q[0, 1] - cz) < r + 80: c = int(150 + min(h, 60)); d.polygon(T(q), fill=(c, c - 20, c - 40), outline=(90, 70, 60))
    c = (M.A + M.B + M.C) / 3; m = np.nonzero((np.abs(c[:, 0] - cx) < r + 4) & (np.abs(c[:, 2] - cz) < r + 4))[0]; m = m[np.argsort(c[m, 1])]; lo, hi = (c[m, 1].min(), c[m, 1].max()) if len(m) else (0, 1)
    for t in m:
        f = (c[t, 1] - lo) / max(hi - lo, 1); d.polygon(T([(p[0], p[2]) for p in (M.A[t], M.B[t], M.C[t])]), fill=(int(90 + 150 * f), int(90 + 40 * f), int(170 - 90 * f)))
    P = M.deckPaintPos.reshape(-1, 3)[M.deckPaintIdx.reshape(-1, 3)]
    for t in P[(np.abs(P[:, 0, 0] - cx) < r) & (np.abs(P[:, 0, 2] - cz) < r)]: d.polygon(T(t[:, [0, 2]]), fill=(235, 235, 200))
    for w in M.walls.reshape(-1, 7):
        if abs(w[0] - cx) < r and abs(w[1] - cz) < r: d.line(T([(w[0], w[1]), (w[2], w[3])]), fill=(255, 60, 40) if w[6] == 1 else (30, 230, 230), width=max(1, int(.5 * s)))
    for p in M.piers.reshape(-1, 5):
        if abs(p[0] - cx) < r and abs(p[1] - cz) < r: (a, b), = T([(p[0], p[1])]); q = p[4] * s; d.rectangle([a - q, b - q, a + q, b + q], fill=(20, 20, 20))
    if r < 400:
        for q in M.lamps.reshape(-1, 4): 
            if abs(q[0] - cx) < r and abs(q[2] - cz) < r: (a, b), (a2, b2) = T([(q[0], q[2]), (q[0] - np.sin(q[3]) * 3, q[2] - np.cos(q[3]) * 3)]); d.line([a, b, a2, b2], fill=(255, 240, 90))
    return im


def profile(M, chain, title, out):
    """Side view along a list of (edge, forward): road height, terrain below, every deck above or below."""
    E, G = M.h["graph"]["edges"], M.graphPts.reshape(-1, 3).astype(float); P = []
    for i, f in chain: p = G[E[i][9]:E[i][9] + E[i][10]]; p = p if f else p[::-1]; P.append(p if not P else p[1:])
    P = np.vstack(P); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, [0, 2]], axis=0).T))]; t = np.arange(0, s[-1], 1.0); x, y, z = (np.interp(t, s, P[:, k]) for k in range(3)); ter = M.terrain(x, z); pi, hh = M.deck_hits(x, z)
    lo, hi = min(ter.min(), y.min()) - 3, max(y.max(), hh.max() if len(hh) else 0) + 4; W, H = 1700, 330; im = Image.new("RGB", (W, H), (250, 250, 248)); d = ImageDraw.Draw(im); fx = lambda a: a / s[-1] * (W - 60) + 45; fy = lambda b: H - 22 - (b - lo) / (hi - lo) * (H - 50)
    for v in range(int(lo // 5) * 5, int(hi) + 5, 5): d.line([45, fy(v), W, fy(v)], fill=(225, 225, 225)); d.text((8, fy(v) - 6), str(v), fill=(90, 90, 90))
    d.polygon([(fx(0), fy(lo))] + [(fx(a), fy(b)) for a, b in zip(t, ter)] + [(fx(t[-1]), fy(lo))], fill=(196, 208, 178))
    for a, b in zip(t[pi], hh): d.rectangle([fx(a) - .6, fy(b), fx(a) + .6, fy(b - 1)], fill=(120, 130, 160))
    d.line([(fx(a), fy(b)) for a, b in zip(t, y)], fill=(210, 40, 30), width=2); g = np.abs(np.diff(y)).max() * 100
    d.text((50, 6), f"{title}   {s[-1]:.0f} m, vertical x{(H - 50) / (hi - lo) * s[-1] / (W - 60):.0f}, max grade {g:.1f}%   red = graph, blue = deck slabs, green = terrain", fill=(20, 20, 20)); im.save(out)


def chain(M, start, names, length):
    """Follow a road by name / straightness from the edge nearest to start=(x,z)."""
    E, G, nm = M.h["graph"]["edges"], M.graphPts.reshape(-1, 3), M.h["graph"]["names"]; inc = defaultdict(list)
    for i, e in enumerate(E): inc[e[0]].append((i, True)); inc[e[1]].append((i, False))
    cand = [i for i, e in enumerate(E) if nm[e[6]] in names]; i = min(cand, key=lambda i: np.hypot(*(G[E[i][9]:E[i][9] + E[i][10]][:, [0, 2]] - start).T).min()); out = [(i, True)]; seen = {i}
    def d(i, f): p = G[E[i][9]:E[i][9] + E[i][10]][:, [0, 2]]; p = p if f else p[::-1]; v = p[-1] - p[-min(3, len(p))]; u = p[min(2, len(p) - 1)] - p[0]; return u / np.hypot(*u), v / np.hypot(*v)
    for end in (1, 0):
        L = 0
        while L < length:
            i, f = out[-1] if end else out[0]; n = E[i][1] if f == bool(end) else E[i][0]; v = d(i, f)[1] if end else -d(i, f)[0]; best = None
            for j, st in inc[n]:
                if j in seen: continue
                c = d(j, st)[0] @ v + (.3 if nm[E[j][6]] in names else 0)
                if c > .75 and (best is None or c > best[0]): best = (c, j, st)
            if best is None: break
            _, j, st = best; seen.add(j); L += E[j][10] * 8; out.append((j, st)) if end else out.insert(0, (j, not st))
    return out


PROFILES = [("Fulton St bridge", (-390, 255), ("Fulton Street West",), 350), ("Pearl St bridge", (-325, -108), ("Pearl Street Northwest",), 350), ("Bridge - Michigan St bridge", (-280, -550), ("Bridge Street Northwest", "Michigan Street Northwest"), 500), ("6th St bridge", (-240, -1235), ("6th Street Northwest",), 300),
            ("Leonard St bridge", (-120, -2130), ("Leonard Street Northwest",), 500), ("Wealthy St", (-60, 1040), ("Wealthy Street Southwest",), 700), ("Blue Bridge", (-330, 105), ("Blue Bridge",), 60), ("Gillett Bridge", (-330, -219), ("Gillett Bridge",), 60),
            ("US-131 S-curve, one carriageway", (-450, 400), ("US-131",), 1700), ("US-131 through the interchange", (-540, -700), ("US-131",), 1200), ("I-196 over the river", (-250, -680), ("Gerald R Ford Freeway", "I-196"), 1500), ("College Ave", (1171, -700), ("College Avenue Northeast",), 400), ("MLK St", (-300, 1860), ("Martin Luther King Jr. Street Southwest",), 500)]


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); rest = sys.argv[2:]; M = Map(next((a for a in rest if a.endswith(".gz")), str(pathlib.Path(__file__).parent.parent.parent / "assets/map.bin.gz"))); own = [a for a in rest if "," in a]
    for a in own: cx, cz, r = map(float, a.split(",")); view(M, cx, cz, r, 1100).save(out / f"at_{cx:.0f}_{cz:.0f}.png")
    if not own:
        for n, (cx, cz, r) in CROPS.items(): view(M, cx, cz, r, 1100).save(out / f"{n}.png")
        ims = []
        for k, (t, p, nm, L) in enumerate(PROFILES): f = out / f"profile_{k}.png"; profile(M, chain(M, np.array(p), nm, L), t, f); ims.append(Image.open(f))
        for part in range(0, len(ims), 5):
            s = Image.new("RGB", (1700, 330 * len(ims[part:part + 5])))
            for k, i in enumerate(ims[part:part + 5]): s.paste(i, (0, 330 * k))
            s.save(out / f"profiles_{part // 5}.png")
        for f in out.glob("profile_*.png"): f.unlink()
        view(M, -212, 339, 2740, 1800).save(out / "overview.png")
