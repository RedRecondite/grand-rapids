"""Writes and reads the version 3 map files. The format is described in docs/MAP_FORMAT.md; this is its reference implementation."""
import gzip, json, os, pathlib, struct, zlib
import numpy as np
from common import CELL, CHUNK, TILE, WX0, WZ0, WNX, WNZ

LAYERS = ["water", "sand", "parking", "drive", "path", "sidewalk", "gravel", "road", "highway", "white", "yellow", "pool"]
SURFACE_OF = dict(water=4, sand=0, parking=3, drive=3, path=7, sidewalk=2, gravel=1, road=1, highway=1, pool=4)
NV, NS, UNIT = TILE // CELL + 3, TILE // 2, CHUNK / 4369        # terrain vertices with the apron, surface cells, drape step
BLD_OFF, BLD_Q = 256, 32
DT = dict(u8="<u1", i8="<i1", u16="<u2", i16="<i2", u32="<u4", i32="<i4", f32="<f4")
STRIDE = dict(deckPos=3, deckN=2, deckIdx=3, deckPaintPos=3, deckPaintIdx=3, deckEdges=6, piers=5, walls=8, bldXZ=2, bldInfo=10, treeXZ=2, treeInfo=4, lamps=4, signals=4, signs=5, solids=9, drapeXZ=2, tint=3, waterXZ=2)
# name: (dtype, enc, plane)
TILE_SECTIONS = dict(terrainH=("u16", f"grid:{NV}", 1), landcover=("u8", None, 0), tint=("u8", "delta:3", 0), surface=("u8", None, 0), drapeXZ=("u16", "delta:2", 1), drapeIdx=("u16", "next", 1),
    deckPos=("f32", None, 1), deckN=("i16", "delta:2", 1), deckIdx=("u32", "next", 1), deckSide=("u8", None, 0), deckPaintPos=("f32", None, 1), deckPaintIdx=("u32", "next", 1), deckPaintColor=("u8", None, 0), deckEdges=("f32", None, 1),
    piers=("f32", None, 1), walls=("f32", None, 1), bldXZ=("u16", "delta:2", 1), bldInfo=("f32", None, 1), treeXZ=("u16", "delta:2", 1), treeInfo=("u8", None, 0), lamps=("f32", None, 1), signals=("f32", None, 1), signs=("f32", None, 1), solids=("f32", None, 1))
WORLD_SECTIONS = dict(tileSize=("u32", None, 1), nodeX=("i32", "delta:1", 1), nodeZ=("i32", "delta:1", 1), nodeY=("i32", "delta:1", 1), nodeFlags=("u8", None, 0), edgeA=("u32", "delta:1", 1), edgeB=("u32", "delta:1", 1), edgeName=("u32", "delta:1", 1),
    edgeWidth=("u16", None, 1), edgeLanes=("u8", None, 0), edgeCls=("u8", None, 0), edgeSpeed=("u8", None, 0), edgeFlags=("u8", None, 0), edgePts=("u16", None, 1), ptX=("i16", None, 1), ptZ=("i16", None, 1), ptY=("i16", None, 1), waterXZ=("i16", "delta:2", 1), waterStart=("u32", "delta:1", 1))


def _next(a):
    """Index coding: 0 = a vertex not seen before, else how far back."""
    a = np.asarray(a, np.int64).ravel(); n = np.maximum.accumulate(np.r_[0, a + 1])[:-1]; assert (a <= n).all(), "vertices must be numbered in order of first use"; return n - a


def _first_use(X):
    """(which vertices are used, in order of first use; the indices renumbered to match)"""
    X = np.asarray(X, int).ravel(); fu, fi = np.unique(X, return_index=True); vo = fu[np.argsort(fi)]; re = np.zeros(X.max(initial=-1) + 1, int); re[vo] = np.arange(len(vo)); return vo, re[X]


def _zig(dt, enc): return dt in ("u16", "i16") and enc is not None and enc != "next"          # small differences of either sign get a zero high byte: a twelfth less to download


def _encode(a, dt, enc):
    if enc == "next": a = np.concatenate([_next(q) for q in a] or [np.zeros(0, int)]) if isinstance(a, list) else _next(a)
    a = np.asarray(a).ravel()
    if dt == "f32": return a.astype("<f4")
    a = a.astype(np.int64)
    if enc and enc.startswith("delta:"): s = int(enc[6:]); a = np.r_[a[:s], a[s:] - a[:-s]]
    elif enc and enc.startswith("grid:"): w = int(enc[5:]); r = np.diff(a, prepend=0); a = r - np.r_[np.zeros(w, np.int64), r[:-w]]
    if enc is None: i = np.iinfo(DT[dt]); assert not len(a) or a.min() >= i.min and a.max() <= i.max, f"does not fit {dt}: {a.min()}..{a.max()}"
    if _zig(dt, enc): a = (a + 32768 & 65535) - 32768; a = a << 1 ^ a >> 15
    return (a & ((1 << 8 * np.dtype(DT[dt]).itemsize) - 1)).astype(DT[dt].replace("i", "u"))


def _container(hdr, table, data):
    sec, off = [], 0; hdr = dict(hdr, sections={}); extra = set(data) - set(table); assert not extra, extra
    for name, (dt, enc, plane) in table.items():
        if name not in data or len(data[name]) == 0: continue
        a = _encode(data[name], dt, enc); b = a.tobytes(); w = a.itemsize
        if plane and w > 1: b = np.frombuffer(b, "u1").reshape(-1, w).T.tobytes()
        d = dict(dtype=dt, offset=off, count=len(a))
        if enc: d["enc"] = enc
        if plane and w > 1: d["plane"] = 1
        if _zig(dt, enc): d["zig"] = 1
        hdr["sections"][name] = d; b += b"\0" * (-len(b) % 4); n = len(a) if "plane" in d else len(b); sec += [b[k:k + n] for k in range(0, len(b), n)]; off += len(b)
    j = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False).encode(); j += b" " * (-(len(j) + 4) % 4)
    return _gzip([struct.pack("<I", len(j)) + j] + sec)


def _gzip(parts):
    """One gzip member with a code table of its own for every byte plane (4 % smaller, rural tiles 8 %), each packed the way that suits it best (1 % more)."""
    out, crc = [b"\x1f\x8b\x08\0\0\0\0\0\x02\xff"], 0
    for b in parts:
        r = []
        for how in (zlib.Z_DEFAULT_STRATEGY, zlib.Z_FILTERED, zlib.Z_HUFFMAN_ONLY): z = zlib.compressobj(9, zlib.DEFLATED, -15, 8, how); r.append(z.compress(b) + z.flush(zlib.Z_SYNC_FLUSH))
        out.append(min(r, key=len)); crc = zlib.crc32(b, crc)
    return b"".join(out) + b"\x03\0" + struct.pack("<II", crc, sum(map(len, parts)) & 0xffffffff)


def _open(b):
    if not isinstance(b, (bytes, bytearray, memoryview)): b = pathlib.Path(b).read_bytes()
    b = gzip.decompress(b); n = struct.unpack("<I", b[:4])[0]; hdr = json.loads(b[4:4 + n]); return hdr, memoryview(b)[4 + n:]


def _section(d, s, starts=None):
    dt = np.dtype(DT[s["dtype"]]); w = dt.itemsize; raw = d[s["offset"]:s["offset"] + s["count"] * w]
    if s.get("plane"): raw = np.frombuffer(raw, "u1").reshape(w, -1).T.tobytes()
    a = np.frombuffer(raw, dt); e = s.get("enc")
    if not e: return a
    if e == "next":
        r = a.astype(np.int64); out = np.empty_like(r)
        for k0, k1 in zip(starts[:-1], starts[1:]) if starts is not None else [(0, len(r))]: q = r[k0:k1]; out[k0:k1] = np.r_[0, np.cumsum(q == 0)[:-1]] - q
        return out.astype(dt)
    u = a.astype(np.int64)
    if s.get("zig"): u = a.astype(dt.str.replace("i", "u")).astype(np.int64); u = u >> 1 ^ -(u & 1)
    if e.startswith("delta:"): k = int(e[6:]); u = np.cumsum(u.reshape(-1, k), 0).ravel()
    else: k = int(e[5:]); u = np.cumsum(np.cumsum(u.reshape(-1, k), 0).ravel())
    return (u & ((1 << 8 * w) - 1)).astype(dt.str.replace("i", "u")).view(dt)


def tile_bytes(build, i, j, *, terrain, landcover, surface, drapes, tint=None, deck=None, **sec):
    """One tile. `terrain` 243 x 243 heights in metres, absolute; `drapes` [(layer name, cx, cz, XZ in 0..4369, triangles)]; `deck` = dict(pos, n, idx, side), triangles
    already sorted by chunk; the rest under the section names of the format, tile-local, two-dimensional or flat. bldXZ and treeXZ in metres."""
    T = np.asarray(terrain, float); assert T.shape == (NV, NV); yb = float(np.floor(T.min())); H = np.round((T - yb) * 100).astype(int); assert H.max() < 65536
    order = {n: k for k, n in enumerate(LAYERS)}; drapes = sorted(drapes, key=lambda d: (order[d[0]], d[2], d[1]))
    for d in drapes: assert 0 < len(d[3]) < 65536 and 0 <= d[1] < 15 and 0 <= d[2] < 15, d[:3]
    data = dict(terrainH=H, landcover=np.asarray(landcover).reshape(NV, NV), surface=np.asarray(surface).reshape(NS, NS), drapeXZ=np.concatenate([np.asarray(d[3]).reshape(-1, 2) for d in drapes] or [np.zeros((0, 2), int)]), drapeIdx=[np.asarray(d[4]).ravel() for d in drapes])
    data = {k: v if isinstance(v, list) else np.asarray(v).ravel() for k, v in data.items()}
    if tint is not None: data["tint"] = np.asarray(tint).ravel()
    hdr = dict(version=3, kind="tile", build=build, i=int(i), j=int(j), x=WX0 + i * TILE, z=WZ0 + j * TILE, yBase=yb, drapes=[[order[d[0]], int(d[1]), int(d[2]), len(np.asarray(d[3]).reshape(-1, 2)), int(np.size(d[4]))] for d in drapes], deckChunks=[])
    if deck is not None and len(deck["idx"]):
        P, X = np.asarray(deck["pos"], float), np.asarray(deck["idx"], int).reshape(-1, 3); c = P[X].mean(1); ck = np.clip(c[:, [0, 2]] // CHUNK, 0, 14).astype(int); key = ck[:, 1] * 15 + ck[:, 0]; assert (np.diff(key) >= 0).all(), "deck triangles must be sorted by chunk"
        vo, X = _first_use(X)
        data |= dict(deckPos=np.round(P[vo] * 256).ravel() / 256, deckN=np.round(np.asarray(deck["n"], float)[vo] * 32767).astype(int).ravel(), deckIdx=X, deckSide=np.asarray(deck["side"]).ravel())
        u, n = np.unique(key, return_counts=True); hdr["deckChunks"] = [[int(k % 15), int(k // 15), int(m * 3)] for k, m in zip(u, n)]
    if len(sec.get("deckPaintIdx", ())): vo, X = _first_use(sec["deckPaintIdx"]); sec |= dict(deckPaintIdx=X, deckPaintPos=np.asarray(sec["deckPaintPos"], float).reshape(-1, 3)[vo], deckPaintColor=np.asarray(sec["deckPaintColor"])[vo])
    for k, v in sec.items():
        v = np.asarray(v, float).ravel()
        if k in ("bldXZ", "treeXZ"): v = np.round((v + BLD_OFF) * BLD_Q).astype(int); assert not len(v) or v.min() >= 0 and v.max() < 65536, (k, i, j)
        elif TILE_SECTIONS[k][0] == "f32" and k != "bldInfo": v = np.round(v * 256) / 256
        data[k] = v
    return _container(hdr, TILE_SECTIONS, data)


class Tile:
    """A decoded tile. Sections by name, shaped by their stride; heights in metres as `T`; `drapes` as dicts with layer, cx, cz, xz (tile-local metres) and tri."""
    def __init__(s, src):
        s.hdr, d = _open(src); h = s.hdr; assert h["version"] == 3 and h["kind"] == "tile"; s.i, s.j, s.x, s.z = h["i"], h["j"], h["x"], h["z"]
        for k in TILE_SECTIONS:
            a = _section(d, h["sections"][k], np.r_[0, np.cumsum([q[4] for q in h["drapes"]])] if k == "drapeIdx" else None) if k in h["sections"] else np.zeros(0, DT[TILE_SECTIONS[k][0]]); setattr(s, k, a.reshape(-1, STRIDE[k]) if k in STRIDE else a)
        s.T = h["yBase"] + s.terrainH.reshape(NV, NV) * .01; s.landcover = s.landcover.reshape(NV, NV); s.surface = s.surface.reshape(NS, NS); s.bldXZ, s.treeXZ = (a / BLD_Q - BLD_OFF for a in (s.bldXZ, s.treeXZ)); s.drapes = []; v = n = 0
        for l, cx, cz, nv, ni in h["drapes"]: s.drapes.append(dict(layer=LAYERS[l], cx=cx, cz=cz, xz=s.drapeXZ[v:v + nv] * UNIT + [cx * CHUNK, cz * CHUNK], tri=s.drapeIdx[n:n + ni].reshape(-1, 3))); v += nv; n += ni


def world_bytes(build, *, tile_size, nodes, node_flags, edges, points, names, classes, places, landmarks, edge_rings, width_scale, overhang):
    """`nodes` n x 3 metres in Morton order; `edges` = dict(a, b, name, width in m, lanes, cls, speed in m/s, flags), sorted by a then b; `points` = for every edge the xyz of its polyline, both ends included."""
    q = np.array([16, 64, 16]); N = np.round(np.asarray(nodes, float) * q).astype(np.int64); E = edges; pts = []
    for a, p in zip(E["a"], points):
        r = np.round(np.asarray(p, float) * q).astype(np.int64)[1:-1]
        if len(r): pts.append(np.diff(np.diff(np.vstack([N[a], r]), axis=0), axis=0, prepend=0))
    D = np.concatenate(pts or [np.zeros((0, 3), int)]); ring = np.concatenate([np.asarray(r).reshape(-1, 2) for r in edge_rings]); lo, hi = ring.min(0), ring.max(0)
    hdr = dict(version=3, kind="world", build=build, lattice=dict(x0=WX0, z0=WZ0, size=TILE, nx=WNX, nz=WNZ), widthScale=width_scale, overhang=float(overhang), bounds=dict(minX=float(lo[0]), maxX=float(hi[0]), minZ=float(lo[1]), maxZ=float(hi[1])),
               names=list(names), classes=list(classes), places=places, landmarks=landmarks, edge=[np.round(np.asarray(r, float).ravel(), 1).tolist() for r in edge_rings])
    return _container(hdr, WORLD_SECTIONS, dict(tileSize=np.asarray(tile_size).ravel(), nodeX=N[:, 0], nodeY=N[:, 1], nodeZ=N[:, 2], nodeFlags=node_flags, edgeA=E["a"], edgeB=E["b"], edgeName=E["name"], edgeWidth=np.round(np.asarray(E["width"]) * 100).astype(int),
        edgeLanes=E["lanes"], edgeCls=E["cls"], edgeSpeed=np.clip(np.round(np.asarray(E["speed"]) * 4), 0, 255).astype(int), edgeFlags=E["flags"], edgePts=[len(p) for p in points], ptX=D[:, 0], ptY=D[:, 1], ptZ=D[:, 2]))


class World:
    """The decoded world file: `nodes` n x 3, `edge` arrays by name (a, b, name, width, lanes, cls, speed, flags), `pts` all polylines with both ends, `at` = first point of every edge (one longer than the edges), `water` = rings n x 2 of the lakes and rivers, for the map only."""
    def __init__(s, src):
        s.hdr, d = _open(src); h = s.hdr; assert h["version"] == 3 and h["kind"] == "world"; g = {k: _section(d, h["sections"][k]) if k in h["sections"] else np.zeros(0, DT[v[0]]) for k, v in WORLD_SECTIONS.items()}
        s.tile_size = g["tileSize"].reshape(WNZ, WNX); N = np.column_stack([g["nodeX"], g["nodeY"], g["nodeZ"]]).astype(np.int64); q = np.array([16, 64, 16]); s.nodes = N / q; s.node_flags = g["nodeFlags"]
        s.edge = dict(a=g["edgeA"].astype(int), b=g["edgeB"].astype(int), name=g["edgeName"].astype(int), width=g["edgeWidth"] / 100, lanes=g["edgeLanes"], cls=g["edgeCls"], speed=g["edgeSpeed"] / 4, flags=g["edgeFlags"])
        n = g["edgePts"].astype(int); s.at = np.r_[0, np.cumsum(n)]; D = np.column_stack([g["ptX"], g["ptY"], g["ptZ"]]).astype(np.int64); P = np.empty((s.at[-1], 3), np.int64); o = 0
        for e in range(len(n)):
            k, m = s.at[e], n[e] - 2; P[k] = N[s.edge["a"][e]]; P[k + m + 1] = N[s.edge["b"][e]]
            if m: P[k + 1:k + m + 1] = P[k] + np.cumsum(np.cumsum(D[o:o + m], 0), 0); o += m
        s.pts = P / q; s.names, s.classes = h["names"], h["classes"]; at = g["waterStart"].astype(int); s.water = [r * 2. for r in np.split(g["waterXZ"].reshape(-1, 2).astype(int), at[1:-1])] if len(at) > 1 else []


def write_pack(path, build, files):
    """`files` {name: bytes}."""
    at, l = 0, []
    for n, b in files.items(): l.append(dict(name=n, offset=at, size=len(b))); at += len(b)
    j = json.dumps(dict(version=3, build=build, files=l), separators=(",", ":")).encode(); j += b" " * (-(len(j) + 4) % 4); write(path, struct.pack("<I", len(j)) + j + b"".join(files.values()))


def read_pack(path):
    b = pathlib.Path(path).read_bytes(); n = struct.unpack("<I", b[:4])[0]; return {f["name"]: b[4 + n + f["offset"]:4 + n + f["offset"] + f["size"]] for f in json.loads(b[4:4 + n])["files"]}


def write(path, b):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".tmp%d" % os.getpid()); tmp.write_bytes(b); os.replace(tmp, path)


def morton(x, z):
    """Sort key that keeps neighbours together. Integers from 0 to 2^21."""
    def spread(v):
        v = np.asarray(v, np.uint64)
        for s, m in ((32, 0x1f00000000ffff), (16, 0x1f0000ff0000ff), (8, 0x100f00f00f00f00f), (4, 0x10c30c30c30c30c3), (2, 0x1249249249249249)): v = (v | v << np.uint64(s)) & np.uint64(m)
        return v
    return spread(x) | spread(z) << np.uint64(1)
