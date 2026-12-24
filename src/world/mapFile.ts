/** Reader for the version 3 map files (docs/MAP_FORMAT.md). No three.js, no DOM: also runs in the tile worker, in tests and in Node tools. */
import type { Landmark, Place, RoadClass, RoadEdge, RoadGraph, RoadNode } from '../contracts';

const VERSION = 3;
/** Metres: terrain cell, drape chunk, tile. A tile has NV x NV terrain vertices (one ring more than it covers) and NS x NS surface cells of 2 m. */
export const CELL = 6, CHUNK = 96, TILE = 1440, NV = TILE / CELL + 3, NS = TILE / 2;
/** Drape positions are multiples of this many metres from the chunk corner. */
export const DRAPE_UNIT = CHUNK / 4369;

/** Layers of drapes in draw order, as numbered in the file. */
export const LAYERS = ['water', 'sand', 'parking', 'drive', 'path', 'sidewalk', 'gravel', 'road', 'highway', 'white', 'yellow', 'pool'] as const;
export type DrapeLayer = typeof LAYERS[number];
/** Numbers per record in the packed sections. */
export const STRIDE = { deckEdge: 6, pier: 5, wall: 8, bld: 10, lamp: 4, sign: 5, solid: 9 } as const;
/** Building kinds and roofs as stored in bldInfo. */
export const enum Bld { House = 0, Commercial = 1, Industrial = 2, Tower = 3, Landmark = 4 }
export const enum Roof { Auto = 0, Flat = 1, Gable = 2, Hip = 3, Shed = 4, Cone = 5 }
export const enum TreeKind { Broadleaf = 0, Conifer = 1, Shrub = 2 }
export const enum Sign { Stop = 1, AllWay = 2, Yield = 3 }
export const enum Solid { Box = 0, Cylinder = 1, Ball = 2, Beam = 3 }

export interface Lattice { x0: number; z0: number; size: number; nx: number; nz: number }
export interface Bounds { minX: number; maxX: number; minZ: number; maxZ: number }
export interface DrapeEntry { layer: DrapeLayer; cx: number; cz: number; v0: number; nv: number; i0: number; ni: number }
export interface DeckChunk { cx: number; cz: number; i0: number; ni: number }

/** One tile. x and z are tile-local metres everywhere, y is absolute. */
export interface TileFile {
  build: string; i: number; j: number; /** north-west corner */ x: number; z: number; yBase: number;
  terrainH: Uint16Array; landcover: Uint8Array; /** rgb per vertex, or empty */ tint: Uint8Array; surface: Uint8Array;
  drapes: DrapeEntry[]; drapeXZ: Uint16Array; drapeIdx: Uint16Array;
  deckPos: Float32Array; deckN: Int16Array; deckIdx: Uint32Array; deckSide: Uint8Array; deckChunks: DeckChunk[];
  deckPaintPos: Float32Array; deckPaintIdx: Uint32Array; deckPaintColor: Uint8Array; deckEdges: Float32Array;
  piers: Float32Array; walls: Float32Array;
  bldXZ: Float32Array; bldInfo: Float32Array;
  treeXZ: Float32Array; treeInfo: Uint8Array; lamps: Float32Array; signals: Float32Array; signs: Float32Array; solids: Float32Array;
}

/** Rings (even-odd, open) of x,z pairs in metres; ring k = points start[k] .. start[k + 1]. */
export interface Water { xz: Float32Array; start: Uint32Array }

/** Everything global. */
export interface WorldFile {
  build: string; lattice: Lattice; widthScale: number; /** how far walls and roofs may reach out of the tile that owns them */ overhang: number;
  bounds: Bounds; /** rings of the playable area, x,z pairs, counter-clockwise from above */ edge: number[][];
  places: Place[]; landmarks: Landmark[]; /** bytes per tile, 0 = there is none */ tileSize: Uint32Array;
  /** rivers and lakes for the map screen, if the file has any */ water: Water | null;
  graph: RoadGraph; /** the points of all edges in a row; every RoadEdge.pts is a window on it */ pts: Float32Array;
}

const DTYPES = { u8: Uint8Array, i8: Int8Array, u16: Uint16Array, i16: Int16Array, u32: Uint32Array, i32: Int32Array, f32: Float32Array } as const;
type DType = keyof typeof DTYPES;
type Section = { dtype: DType; offset: number; count: number; enc?: string; plane?: number; zig?: number };

/** The file is sound, but its format is not the one this program reads: page and map come from different days. */
export class OtherVersion extends Error {}

/** Header and a function that decodes one section into an array of its own. A missing section reads as empty. */
function open(buffer: ArrayBuffer, kind: string) {
  const n = buffer.byteLength > 4 ? new DataView(buffer).getUint32(0, true) : 0; if (!n || 4 + n > buffer.byteLength) throw new Error('not a map file');
  const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n))), base = 4 + n;
  if (typeof h.version === 'number' && h.version !== VERSION) throw new OtherVersion(`${kind} file of format version ${h.version}, not ${VERSION}`);
  if (h.version !== VERSION || h.kind !== kind) throw new Error(`not a version ${VERSION} ${kind} file`);
  /** `restarts` = lengths of the pieces that index coding starts afresh in */
  const sec = (name: string, dtype: DType, restarts?: number[]): any => {
    const s = (h.sections as Record<string, Section>)[name]; if (!s) return new DTYPES[dtype](0);
    if (s.dtype !== dtype) throw new Error(`section ${name} is ${s.dtype}, not ${dtype}`);
    const T = DTYPES[dtype], w = T.BYTES_PER_ELEMENT, m = s.count, at = base + s.offset;
    let a: any;
    if (s.plane) {
      const from = new Uint8Array(buffer, at, m * w), to = new Uint8Array(m * w);
      for (let b = 0; b < w; b++) for (let k = b, p = b * m, e = p + m; p < e; p++, k += w) to[k] = from[p];
      a = new T(to.buffer);
    } else a = new T(buffer.slice(at, at + m * w));
    // Small differences of either sign, folded so that their high byte is zero. The fold is on the unsigned value, whatever the array is.
    if (s.zig) { if (w !== 2) throw new Error(`section ${name}: zig on ${s.dtype}`); for (let i = 0; i < m; i++) { const v = a[i] & 0xffff; a[i] = (v >>> 1) ^ -(v & 1); } }
    if (!s.enc) return a;
    const [how, arg] = s.enc.split(':'), S = +arg;
    if (how === 'delta') for (let i = S; i < m; i++) a[i] += a[i - S];
    else if (how === 'grid') { for (let i = S; i < m; i++) a[i] += a[i - S]; for (let i = 1; i < m; i++) a[i] += a[i - 1]; }
    else if (how === 'next') { let i = 0; for (const len of restarts ?? [m]) for (let next = 0, e = i + len; i < e; i++) if ((a[i] = next - a[i]) === next) next++; }
    else throw new Error(`section ${name}: unknown coding ${s.enc}`);
    return a;
  };
  return { h, sec };
}

/** Footprints and trees are stored as 1/32 m from -256 m. */
const metres = (a: Uint16Array) => { const out = new Float32Array(a.length); for (let i = 0; i < a.length; i++) out[i] = a[i] / 32 - 256; return out; };

export function parseTile(buffer: ArrayBuffer): TileFile {
  const { h, sec } = open(buffer, 'tile'); let v = 0, n = 0, q = 0;
  const drapes = (h.drapes as number[][]).map(([l, cx, cz, nv, ni]): DrapeEntry => { const d = { layer: LAYERS[l], cx, cz, v0: v, nv, i0: n, ni }; v += nv; n += ni; return d; });
  const deckChunks = (h.deckChunks as number[][]).map(([cx, cz, ni]): DeckChunk => { const d = { cx, cz, i0: q, ni }; q += ni; return d; });
  return {
    build: h.build, i: h.i, j: h.j, x: h.x, z: h.z, yBase: h.yBase,
    terrainH: sec('terrainH', 'u16'), landcover: sec('landcover', 'u8'), tint: sec('tint', 'u8'), surface: sec('surface', 'u8'),
    drapes, drapeXZ: sec('drapeXZ', 'u16'), drapeIdx: sec('drapeIdx', 'u16', drapes.map(d => d.ni)),
    deckPos: sec('deckPos', 'f32'), deckN: sec('deckN', 'i16'), deckIdx: sec('deckIdx', 'u32'), deckSide: sec('deckSide', 'u8'), deckChunks,
    deckPaintPos: sec('deckPaintPos', 'f32'), deckPaintIdx: sec('deckPaintIdx', 'u32'), deckPaintColor: sec('deckPaintColor', 'u8'), deckEdges: sec('deckEdges', 'f32'),
    piers: sec('piers', 'f32'), walls: sec('walls', 'f32'),
    bldXZ: metres(sec('bldXZ', 'u16')), bldInfo: sec('bldInfo', 'f32'),
    treeXZ: metres(sec('treeXZ', 'u16')), treeInfo: sec('treeInfo', 'u8'), lamps: sec('lamps', 'f32'), signals: sec('signals', 'f32'), signs: sec('signs', 'f32'), solids: sec('solids', 'f32'),
  };
}

export function parseWorld(buffer: ArrayBuffer): WorldFile {
  const { h, sec } = open(buffer, 'world');
  const X: Int32Array = sec('nodeX', 'i32'), Y: Int32Array = sec('nodeY', 'i32'), Z: Int32Array = sec('nodeZ', 'i32'), F: Uint8Array = sec('nodeFlags', 'u8');
  const nodes: RoadNode[] = new Array(X.length);
  for (let i = 0; i < X.length; i++) nodes[i] = { x: X[i] / 16, y: Y[i] / 64, z: Z[i] / 16, edges: [], signal: (F[i] & 1) > 0 };

  const A: Uint32Array = sec('edgeA', 'u32'), B: Uint32Array = sec('edgeB', 'u32'), name: Uint32Array = sec('edgeName', 'u32'), width: Uint16Array = sec('edgeWidth', 'u16'), count: Uint16Array = sec('edgePts', 'u16');
  const lanes: Uint8Array = sec('edgeLanes', 'u8'), cls: Uint8Array = sec('edgeCls', 'u8'), speed: Uint8Array = sec('edgeSpeed', 'u8'), flags: Uint8Array = sec('edgeFlags', 'u8');
  const SX: Int16Array = sec('ptX', 'i16'), SY: Int16Array = sec('ptY', 'i16'), SZ: Int16Array = sec('ptZ', 'i16');
  let total = 0; for (let e = 0; e < count.length; e++) total += count[e];
  const pts = new Float32Array(total * 3), edges: RoadEdge[] = new Array(A.length), names: string[] = h.names, classes: RoadClass[] = h.classes;
  for (let e = 0, k = 0, o = 0; e < A.length; e++) {
    // The change of the step is stored, so two running sums give the points between the ends.
    const a = A[e], b = B[e], from = k, last = from + (count[e] - 1) * 3; let x = X[a], y = Y[a], z = Z[a], sx = 0, sy = 0, sz = 0, len = 0;
    pts[k++] = x / 16; pts[k++] = y / 64; pts[k++] = z / 16;
    while (k <= last) {
      const px = x, py = y, pz = z;
      if (k < last) { x += sx += SX[o]; y += sy += SY[o]; z += sz += SZ[o++]; } else { x = X[b]; y = Y[b]; z = Z[b]; }
      const dx = (x - px) / 16, dy = (y - py) / 64, dz = (z - pz) / 16; len += Math.sqrt(dx * dx + dy * dy + dz * dz);
      pts[k++] = x / 16; pts[k++] = y / 64; pts[k++] = z / 16;
    }
    const f = flags[e];
    edges[e] = { a, b, pts: pts.subarray(from, k), len, width: width[e] / 100, lanes: lanes[e], oneway: (f & 1) > 0, cls: classes[cls[e]], name: names[name[e]] ?? '', speed: speed[e] / 4, deck: (f & 2) > 0, outside: (f & 4) > 0, unpaved: (f & 8) > 0 };
    nodes[a].edges.push(e); if (b !== a) nodes[b].edges.push(e);
  }
  const W: Int16Array = sec('waterXZ', 'i16'), start: Uint32Array = sec('waterStart', 'u32');
  return {
    build: h.build, lattice: h.lattice, widthScale: h.widthScale, overhang: h.overhang, bounds: h.bounds, edge: h.edge, places: h.places ?? [], landmarks: h.landmarks ?? [],
    tileSize: sec('tileSize', 'u32'), water: start.length > 1 ? { xz: Float32Array.from(W, v => v * 2), start } : null, graph: { nodes, edges }, pts,
  };
}

/** The files built into the page, by name. */
export class Pack extends Map<string, Uint8Array<ArrayBuffer>> { build = '' }
export const tileName = (i: number, j: number) => `t_${i}_${j}.bin.gz`;

export function openPack(bytes: Uint8Array<ArrayBuffer>): Pack {
  const n = new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + n))), pack = new Pack();
  if (h.version !== VERSION) throw new Error(`not a version ${VERSION} pack`);
  pack.build = h.build;
  for (const f of h.files) pack.set(f.name, bytes.subarray(4 + n + f.offset, 4 + n + f.offset + f.size));
  return pack;
}

/** Accepts a gzipped file, or one that a server's Content-Encoding has already made the browser inflate. */
export async function inflate(bytes: Uint8Array<ArrayBuffer>): Promise<ArrayBuffer> {
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b)
    return bytes.byteLength === bytes.buffer.byteLength ? bytes.buffer : bytes.slice().buffer;
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

/** Milliseconds without a single byte after which a download counts as lost: a connection can die without anybody being told. The one file that has to come gets more patience. */
export const QUIET = 20_000, QUIET_WORLD = 45_000;

/** The server answers, and says that it has no such file. */
export class NoSuchFile extends Error {}
/** Statuses of the 4xx kind that pass: request timeout, too early, too many requests. */
const BUSY = [408, 425, 429];

export async function readBytes(url: string, init?: RequestInit, quiet = QUIET): Promise<Uint8Array<ArrayBuffer>> {
  // The single-file build inlines the pack as a data: URI, and the page it is hosted on may forbid fetch().
  if (url.startsWith('data:')) {
    const bin = atob(url.slice(url.indexOf(',') + 1)), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  // The limit is on silence, not on the whole download, which may take its time on a slow line.
  const stop = new AbortController(), parts: Uint8Array[] = []; let timer: ReturnType<typeof setTimeout> | undefined, n = 0;
  const alive = () => { clearTimeout(timer); timer = setTimeout(() => stop.abort(new Error(`map download failed: no data for ${quiet / 1000} s`)), quiet); };
  try {
    alive(); const res = await fetch(url, { ...init, signal: stop.signal });
    if (!res.ok) throw new (res.status >= 400 && res.status < 500 && !BUSY.includes(res.status) ? NoSuchFile : Error)(`map download failed: ${res.status}`);
    const body = res.body!.getReader();
    while (true) { alive(); const { done, value } = await body.read(); if (done) break; parts.push(value); n += value.length; }
  } catch (e) { stop.abort(); throw e; } finally { clearTimeout(timer); }
  const out = new Uint8Array(n); n = 0; for (const p of parts) { out.set(p, n); n += p.length; }
  return out;
}
