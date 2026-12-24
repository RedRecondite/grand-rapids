#!/usr/bin/env python3
"""Top-down pictures of the stunt layout on the real map.
  node tools/level/run.mjs tools/level/check.ts layout.json && python3 tools/level/overview.py OUTDIR layout.json [cx,cz,half ...]
Red wedge = ramp with its flight (60 m/s) in orange, yellow = smash gate, magenta = billboard, green = race and spawn."""
import json, math, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "map"))
from PIL import ImageDraw, ImageFont
from render import view
from verify import Source

ROOT = pathlib.Path(__file__).parent.parent.parent


def draw(src, L, cx, cz, r, px, names=True, grid=True):
    im = view(src, cx - r, cz - r, cx + r, cz + r, px); d = ImageDraw.Draw(im); s = px / (2 * r); font = ImageFont.load_default(max(11, px // 90)); small = ImageFont.load_default(max(10, px // 110))
    T = lambda x, z: ((x - cx + r) * s, (z - cz + r) * s)
    inside = lambda x, z: abs(x - cx) < r and abs(z - cz) < r
    W, E = src.world, src.world.edge
    if grid:
        step = 100 if r <= 450 else 500
        for v in range(int((cx - r) // step) * step, int(cx + r) + step, step): d.line([T(v, cz - r), T(v, cz + r)], fill=(0, 0, 0, 40)); d.text((T(v, 0)[0] + 2, 2), str(v), fill=(0, 0, 0), font=small)
        for v in range(int((cz - r) // step) * step, int(cz + r) + step, step): d.line([T(cx - r, v), T(cx + r, v)], fill=(0, 0, 0, 40)); d.text((2, T(0, v)[1] + 2), str(v), fill=(0, 0, 0), font=small)
    if names:
        placed = []
        for name, cls, a, b in zip(E["name"], E["cls"], W.at, W.at[1:]):
            n = W.names[name]; m = W.pts[(a + b) // 2]
            if not n or not inside(m[0], m[2]) or any(q == n and math.hypot(m[0] - u, m[2] - v) < r * .7 for q, u, v in placed): continue
            if r > 900 and cls > 2: continue
            placed.append((n, m[0], m[2])); d.text(T(m[0], m[2]), n, fill=(0, 40, 200), font=small)
    if L is None: return im
    for k, p in enumerate(L.get("paths", [])): d.line([T(a, b) for a, b in p["pts"]], fill=[(0, 190, 70), (0, 160, 220), (160, 80, 220), (240, 140, 0)][k % 4], width=max(3, px // 400)) if names else None
    for a in L["ramps"]:
        fx, fz = -math.sin(a["yaw"]), -math.cos(a["yaw"]); w = max(a["width"], 5 / s) / 2; ln = max(a["length"], 12 / s); q = [(a["x"] - fz * w * u + fx * v * ln, a["z"] + fx * w * u + fz * v * ln) for u, v in ((-1, 0), (1, 0), (1, 1), (-1, 1))]
        for f in a.get("flights", []): d.line([T(*p) for p in f["pts"]], fill=(255, 140, 0), width=max(2, px // 700)); x, y = T(*f["pts"][-1]); d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 140, 0))
        d.polygon([T(*p) for p in q], fill=(230, 30, 20), outline=(255, 255, 255))
        if inside(a["x"], a["z"]): d.text((T(a["x"], a["z"])[0] + 6, T(a["x"], a["z"])[1] - 6), a.get("name", ""), fill=(255, 255, 255), stroke_width=2, stroke_fill=(140, 0, 0), font=font)
    for key, col in (("gates", (255, 230, 0)), ("billboards", (255, 0, 200))):
        for i, g in enumerate(L[key]):
            w = max(g["width"], 8 / s) / 2; rx, rz = math.cos(g["yaw"]), -math.sin(g["yaw"]); d.line([T(g["x"] - rx * w, g["z"] - rz * w), T(g["x"] + rx * w, g["z"] + rz * w)], fill=col, width=max(3, px // 300))
            if r < 900 and inside(g["x"], g["z"]): d.text(T(g["x"] + 3, g["z"] + 3), f"{key[0]}{i}", fill=col, stroke_width=1, stroke_fill=(0, 0, 0), font=small)
    for n in ("spawn", "start", "finish"):
        if n in L: x, y = T(L[n]["x"], L[n]["z"]); d.ellipse([x - 8, y - 8, x + 8, y + 8], outline=(0, 255, 90), width=4); d.text((x + 10, y - 6), n, fill=(0, 255, 90), stroke_width=2, stroke_fill=(0, 60, 0), font=font)
    return im


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); L = next((json.load(open(a)) for a in sys.argv[2:] if a.endswith(".json")), None); src = Source(ROOT / "assets/city.pack"); own = [a for a in sys.argv[2:] if "," in a]
    for a in own: cx, cz, r = map(float, a.split(",")); draw(src, L, cx, cz, r, 1300).save(out / f"at_{cx:.0f}_{cz:.0f}.png")
    if not own: draw(src, L, -212, 339, 2740, 2000).save(out / "layout.png")
