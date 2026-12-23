/** Reader for assets/map.bin.gz (docs/MAP_FORMAT.md). No three.js: also used by tests and headless bots. */
import type { Landmark, RoadClass, RoadEdge, RoadGraph, RoadNode } from '../contracts';

export interface Grid { nx: number; nz: number; cell: number; x0: number; z0: number }
export type DrapeLayer = 'water' | 'parking' | 'path' | 'sidewalk' | 'road' | 'highway' | 'white' | 'yellow';
export interface DrapeEntry { layer: DrapeLayer; cx: number; cz: number; v0: number; nv: number; i0: number; ni: number }
export interface DeckChunk { cx: number; cz: number; i0: number; ni: number }

/** Building kinds as stored in bldInfo. */
export const enum Bld { House = 0, Commercial = 1, Industrial = 2, Tower = 3, Landmark = 4 }
/** Floats per record in the packed sections. */
export const STRIDE = { deckEdge: 6, pier: 5, wall: 7, bld: 6, prop: 4 } as const;

export interface MapFile {
  widthScale: number;
  bounds: { minX: number; maxX: number; minZ: number; maxZ: number };
  chunk: number;
  grid: Grid & { yBase: number };
  terrainH: Uint16Array;
  landcover: Uint8Array;
  surfaceGrid: Grid;
  surface: Uint8Array;
  drapes: DrapeEntry[];
  drapeXZ: Uint16Array;
  drapeIdx: Uint16Array | Uint32Array;
  deckPos: Float32Array; deckIdx: Uint32Array; deckChunks: DeckChunk[];
  deckPaintPos: Float32Array; deckPaintIdx: Uint32Array; deckPaintColor: Uint8Array;
  deckEdges: Float32Array;
  piers: Float32Array;
  walls: Float32Array;
  bldXZ: Float32Array; bldInfo: Float32Array;
  trees: Float32Array; lamps: Float32Array; signals: Float32Array;
  graph: RoadGraph;
  landmarks: Landmark[];
}

const DTYPES = { u8: Uint8Array, u16: Uint16Array, i16: Int16Array, u32: Uint32Array, f32: Float32Array } as const;
type Section = { dtype: keyof typeof DTYPES; offset: number; count: number };
type RawEdge = [a: number, b: number, width: number, lanes: number, oneway: number, cls: number, name: number, speed: number, deck: number, ptStart: number, ptCount: number];

export function parseMap(buffer: ArrayBuffer): MapFile {
  const headerLen = new DataView(buffer).getUint32(0, true);
  const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLen)));
  if (h.version !== 1 && h.version !== 2) throw new Error(`map file version ${h.version} is not supported`);
  let base = 4 + headerLen, data = buffer;
  if (base % 4) { data = buffer.slice(base); base = 0; }

  const sections = h.sections as Record<string, Section>;
  /** Missing sections read as empty, so a partial map build still loads. */
  const sec = (name: string, dtype: keyof typeof DTYPES): any => {
    const s = sections[name];
    if (!s) return new DTYPES[dtype](0);
    return new DTYPES[s.dtype](data, base + s.offset, s.count);
  };

  const terrainH = sec('terrainH', 'u16'), drapeXZ = sec('drapeXZ', 'u16'), drapeIdx = sec('drapeIdx', 'u32'), deckIdx = sec('deckIdx', 'u32');
  const grid = h.grid, drapes = h.drapes ?? [];
if (h.version >= 2) {
  const unplane = (a: Uint16Array) => {            // stored as all low bytes, then all high bytes
    const b = new Uint8Array(a.buffer, a.byteOffset, a.byteLength).slice(), n = a.length;
    for (let i = 0; i < n; i++) a[i] = b[i] | b[n + i] << 8;
  };
  unplane(terrainH); unplane(drapeXZ); unplane(drapeIdx);
  const T = terrainH, X = drapeXZ, I = drapeIdx, nx = grid.nx;
  for (let i = nx; i < T.length; i++) T[i] += T[i - nx];                 // undo the row difference, then the column difference
  for (let i = 1; i < T.length; i++) T[i] += T[i - 1];
  for (let i = 2; i < X.length; i++) X[i] += X[i - 2];                   // running over the whole section
  for (let i = 0; i < X.length; i++) X[i] *= 15;                         // positions are multiples of 15/65535 of a chunk (2.2 cm)
  for (const d of drapes) for (let k = d.i0, next = 0; k < d.i0 + d.ni; k++) if ((I[k] = next - I[k]) === next) next++;
  for (let k = 0, next = 0; k < deckIdx.length; k++) if ((deckIdx[k] = next - deckIdx[k]) === next) next++;
}

  return {
    widthScale: h.widthScale, bounds: h.bounds, chunk: h.chunk, grid: h.grid, surfaceGrid: h.surfaceGrid,
    terrainH, landcover: sec('landcover', 'u8'), surface: sec('surface', 'u8'),
    drapes: h.drapes ?? [], drapeXZ, drapeIdx,
    deckPos: sec('deckPos', 'f32'), deckIdx, deckChunks: h.deckChunks ?? [],
    deckPaintPos: sec('deckPaintPos', 'f32'), deckPaintIdx: sec('deckPaintIdx', 'u32'), deckPaintColor: sec('deckPaintColor', 'u8'),
    deckEdges: sec('deckEdges', 'f32'), piers: sec('piers', 'f32'), walls: sec('walls', 'f32'),
    bldXZ: sec('bldXZ', 'f32'), bldInfo: sec('bldInfo', 'f32'),
    trees: sec('trees', 'f32'), lamps: sec('lamps', 'f32'), signals: sec('signals', 'f32'),
    graph: buildGraph(h.graph, sec('graphPts', 'f32')),
    landmarks: h.landmarks ?? h.graph?.landmarks ?? [],
  };
}

function buildGraph(g: { nodes: number[][]; edges: RawEdge[]; names: string[]; classes: string[] } | undefined, pts: Float32Array): RoadGraph {
  if (!g) return { nodes: [], edges: [] };
  const nodes: RoadNode[] = g.nodes.map(n => ({ x: n[0], y: n[1], z: n[2], edges: [], signal: !!n[3] }));
  const edges: RoadEdge[] = g.edges.map(([a, b, width, lanes, oneway, cls, name, speed, deck, p0, pn], i) => {
    const p = pts.subarray(p0 * 3, (p0 + pn) * 3);
    let len = 0;
    for (let k = 3; k < p.length; k += 3) len += Math.hypot(p[k] - p[k - 3], p[k + 1] - p[k - 2], p[k + 2] - p[k - 1]);
    nodes[a].edges.push(i);
    if (b !== a) nodes[b].edges.push(i);
    return { a, b, pts: p, len, width, lanes, oneway: !!oneway, cls: g.classes[cls] as RoadClass, name: g.names[name] ?? '', speed, deck: !!deck };
  });
  return { nodes, edges };
}

/** Accepts the raw file, gzipped or already inflated by a dev server's Content-Encoding. */
export async function inflate(bytes: Uint8Array<ArrayBuffer>): Promise<ArrayBuffer> {
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b)
    return bytes.byteLength === bytes.buffer.byteLength ? bytes.buffer : bytes.slice().buffer;
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

export async function readBytes(url: string): Promise<Uint8Array<ArrayBuffer>> {
  // The single-file build inlines the map as a data: URI, and the page it is hosted on may forbid fetch().
  if (url.startsWith('data:')) {
    const bin = atob(url.slice(url.indexOf(',') + 1)), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`map download failed: ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}
