/** From the bytes of a tile file to everything the game needs of it: lookup tables for the physics, vertex arrays, the light field. Runs in the tile worker, or on the page where workers are not allowed. */
import type { StyledBridge } from './bridgeStyles';
import { CsrGrid } from './csr';
import { heightsOf, lightField, type Heights } from './field';
import { deckMeshes, drapeMeshes, terrainMesh, type TerrainData } from './ground';
import { inflate, OtherVersion, parseTile, readBytes, type TileFile } from './mapFile';
import { MeshBuf, type MeshData } from './meshBuf';
import { lamps, signals, signs, trees, type Instances } from './props';
import { bridges, buildings, looseWalls, solids } from './structures';
import { BLOCKS } from './styles';
import { indexTile, TileSim, type TileIndex } from './tileSim';

export interface BlockData { drapes: { mesh: MeshData; /** indices before the markings */ solid: number } | null; decks: MeshData | null; paint: MeshData | null; structures: MeshData | null; solids: MeshData | null; trees: Instances | null; lamps: Instances | null; signals: Instances | null; signs: Instances | null }
export interface BuiltTile { type: 'tile'; i: number; j: number; tile: TileFile; index: TileIndex; terrain: TerrainData; blocks: BlockData[]; field: Uint16Array; ms: number }
export type FromBuilder = BuiltTile | { type: 'field'; i: number; j: number; field: Uint16Array } | { type: 'failed'; i: number; j: number; error: string; /** the server has a tile of another map: no use asking again */ outdated: boolean };
export type ToBuilder =
  | { type: 'bridges'; bridges: StyledBridge[] }
  /** `bytes` or a `url` to fetch; `build` = the only build that will do; `near` = bit per neighbour that the map has, row by row, 4 = itself */
  | { type: 'load'; i: number; j: number; build: string; near: number; bytes?: Uint8Array<ArrayBuffer>; url?: string }
  | { type: 'drop'; i: number; j: number };

/** Downloaded files are kept this long (bytes) after their tile is gone, for the car that turns around. */
const KEEP = 48e6;

export class TileBuilder {
  private styled: StyledBridge[] = [];
  private readonly raw = new Map<string, Uint8Array<ArrayBuffer>>(); private rawSize = 0;
  private readonly heights = new Map<number, Heights>(); private readonly near = new Map<number, number>(); private readonly settled = new Set<number>();
  constructor(private readonly send: (m: FromBuilder) => void) {}

  async handle(m: ToBuilder): Promise<void> {
    if (m.type === 'bridges') { this.styled = m.bridges; return; }
    const k = key(m.i, m.j);
    if (m.type === 'drop') { this.heights.delete(k); this.near.delete(k); this.settled.delete(k); return; }
    let outdated = false;
    try {
      const tile = parseTile(await inflate(m.bytes ?? await this.download(m.url!)));
      if (outdated = tile.build !== m.build) throw new Error(`tile of build ${tile.build}, not ${m.build}`);
      this.build(tile, m.near);
    } catch (e) { this.forget(m.url); this.send({ type: 'failed', i: m.i, j: m.j, error: String((e as Error)?.message ?? e), outdated: outdated || e instanceof OtherVersion }); }
  }

  private async download(url: string): Promise<Uint8Array<ArrayBuffer>> {
    const old = this.raw.get(url), bytes = old ?? await readBytes(url); this.raw.delete(url); this.raw.set(url, bytes); if (!old) this.rawSize += bytes.length;
    for (const [u, b] of this.raw) { if (this.rawSize <= KEEP) break; this.raw.delete(u); this.rawSize -= b.length; }
    return bytes;
  }
  private forget(url?: string) { const b = url && this.raw.get(url); if (b) { this.raw.delete(url); this.rawSize -= b.length; } }

  private build(tile: TileFile, near: number) {
    const t0 = performance.now(), { i, j } = tile, k = key(i, j), index = indexTile(tile), sim = new TileSim(tile, index), n = BLOCKS * BLOCKS, bufs = (standing: boolean) => Array.from({ length: n }, () => new MeshBuf(standing));
    const terrain = terrainMesh(sim), lifted = bufs(false), drapes = drapeMeshes(sim, lifted), decks = deckMeshes(sim, lifted), stand = bufs(true), small = bufs(true);
    buildings(sim, stand); bridges(sim, stand, this.styled); looseWalls(sim, stand); solids(tile, small);
    const T = trees(sim), L = lamps(sim, this.styled), X = signals(sim), P = signs(sim), data = (b: MeshBuf) => b.ni ? b.data() : null;
    const blocks = drapes.map((d, b): BlockData => ({ drapes: d, decks: data(decks.tops[b]), paint: data(decks.paint[b]), structures: data(stand[b]), solids: data(small[b]), trees: T[b], lamps: L[b], signals: X[b], signs: P[b] }));
    this.heights.set(k, heightsOf(sim)); this.near.set(k, near); this.settled.delete(k);
    const field = this.light(i, j);
    this.send({ type: 'tile', i, j, tile: physicsOnly(tile), index, terrain, blocks, field, ms: performance.now() - t0 });
    // Tiles built before all their neighbours were known get their light again once the last one is here.
    for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { const q = key(i + a, j + b); if ((a || b) && this.heights.has(q) && !this.settled.has(q) && this.surrounded(i + a, j + b)) this.send({ type: 'field', i: i + a, j: j + b, field: this.light(i + a, j + b) }); }
  }
  private around(i: number, j: number) { return Array.from({ length: 9 }, (_, q) => this.heights.get(key(i + q % 3 - 1, j + Math.floor(q / 3) - 1))); }
  private surrounded(i: number, j: number) { const near = this.near.get(key(i, j))!; return this.around(i, j).every((h, q) => h || !(near >> q & 1)); }
  private light(i: number, j: number) { if (this.surrounded(i, j)) this.settled.add(key(i, j)); return lightField(this.around(i, j)); }
}
const key = (i: number, j: number) => j * 1000 + i;

/** The page keeps only what the car touches. */
function physicsOnly(t: TileFile): TileFile {
  const f = new Float32Array(0), u8 = new Uint8Array(0), u16 = new Uint16Array(0), u32 = new Uint32Array(0);
  return { ...t, landcover: u8, tint: u8, drapes: [], drapeXZ: u16, drapeIdx: u16, deckPos: f, deckN: new Int16Array(0), deckIdx: u32, deckSide: u8, deckChunks: [], deckPaintPos: f, deckPaintIdx: u32, deckPaintColor: u8, deckEdges: f, piers: f, treeXZ: f, treeInfo: u8, lamps: f, signals: f, signs: f, solids: f };
}

/** Every buffer in a message, to hand over instead of copying. */
export function buffersOf(v: unknown, out = new Set<ArrayBuffer>()): Set<ArrayBuffer> {
  if (ArrayBuffer.isView(v)) { if (v.byteLength) out.add(v.buffer as ArrayBuffer); }
  else if (v && typeof v === 'object') for (const q of Object.values(v)) if (typeof q === 'object') buffersOf(q, out);
  return out;
}
/** Messages carry plain data: give the lookup grids their methods back. */
export function revive(x: TileIndex): TileIndex { const g = (q: CsrGrid) => new CsrGrid(q.x0, q.z0, q.cell, q.nx, q.nz, q.start, q.items); return { ...x, deck: g(x.deck), wall: g(x.wall), roof: g(x.roof) }; }
