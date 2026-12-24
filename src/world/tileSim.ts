/** Ground, decks, roofs and walls of one tile, in its own coordinates (0..1440 m from its north-west corner). groundAt and wallsNear are hot. */
import { Surface, WallKind, type GroundHit, type Wall } from '../contracts';
import { CsrGrid } from './csr';
import { CELL, NS, NV, STRIDE, TILE, type TileFile } from './mapFile';

const DECK_CELL = 8, WALL_CELL = 16, NN = TILE / CELL + 1;
/** A deck this far below the terrain still counts as on top: approaches are laid over the ground they join. */
const DECK_TIE = 0.06;
/** Floats per deck triangle: origin xz, inverse 2x2, then (value at a, per-u, per-v) for y, nx, nz. */
const TRI = 15;

/** Lookup tables, plain typed arrays only: the tile worker makes them, the main thread just uses them. */
export interface TileIndex {
  /** nx, nz times 32767 at the 241 x 241 vertices of the tile, from central differences. The renderer uses the same ones, so shading and suspension agree. */ terrainN: Int16Array;
  deckTri: Float32Array; deck: CsrGrid; wall: CsrGrid; roof: CsrGrid;
  /** the building that ring vertex k, and so the wall from k to the next one, belongs to */ owner: Uint16Array;
  /** box around all walls and roofs: minX, minZ, maxX, maxZ */ reach: number[];
}

export function indexTile(t: TileFile): TileIndex {
  const { bldXZ: XZ, bldInfo: B, walls: W } = t, rings = XZ.length / 2, owner = new Uint16Array(rings), nb = B.length / STRIDE.bld;
  const reach = [Infinity, Infinity, -Infinity, -Infinity], grow = (x: number, z: number) => { if (x < reach[0]) reach[0] = x; if (z < reach[1]) reach[1] = z; if (x > reach[2]) reach[2] = x; if (z > reach[3]) reach[3] = z; };
  for (let q = 0; q < nb; q++) { const o = q * STRIDE.bld; for (let k = B[o]; k < B[o] + B[o + 1]; k++) { owner[k] = q; grow(XZ[k * 2], XZ[k * 2 + 1]); } }
  for (let o = 0; o < W.length; o += STRIDE.wall) { grow(W[o], W[o + 1]); grow(W[o + 2], W[o + 3]); }
  const grid = (cell: number, each: Parameters<typeof CsrGrid.build>[5]) => CsrGrid.build(0, 0, cell, TILE / cell, TILE / cell, each);
  return {
    terrainN: terrainNormals(t), deckTri: deckTriangles(t), owner, reach,
    deck: grid(DECK_CELL, (g, add) => hashDecks(t, g, add)),
    // Walls are numbered: first one per ring vertex, then the rows of the wall section.
    wall: grid(WALL_CELL, (g, add) => {
      for (let q = 0; q < nb; q++) for (let k = B[q * STRIDE.bld], n = B[q * STRIDE.bld + 1], e = k + n, v = k; v < e; v++) { const w = v + 1 < e ? v + 1 : k; g.segment(XZ[v * 2], XZ[v * 2 + 1], XZ[w * 2], XZ[w * 2 + 1], c => add(c, v)); }
      for (let o = 0, id = rings; o < W.length; o += STRIDE.wall, id++) g.segment(W[o], W[o + 1], W[o + 2], W[o + 3], c => add(c, id));
    }),
    roof: grid(WALL_CELL, (g, add) => {
      for (let o = 0; o < B.length; o += STRIDE.bld) {
        let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
        for (let k = B[o] * 2, e = k + B[o + 1] * 2; k < e; k += 2) { x0 = Math.min(x0, XZ[k]); x1 = Math.max(x1, XZ[k]); z0 = Math.min(z0, XZ[k + 1]); z1 = Math.max(z1, XZ[k + 1]); }
        for (let j = g.iz(z0); j <= g.iz(z1); j++) for (let i = g.ix(x0); i <= g.ix(x1); i++) add(j * g.nx + i, o);
      }
    }),
  };
}

function terrainNormals(t: TileFile): Int16Array {
  const H = t.terrainH, out = new Int16Array(NN * NN * 2);
  for (let b = 0, q = 0; b < NN; b++) for (let a = 0, k = (b + 1) * NV + 1; a < NN; a++, k++) {
    const sx = (H[k + 1] - H[k - 1]) * 0.01 / (2 * CELL), sz = (H[k + NV] - H[k - NV]) * 0.01 / (2 * CELL), s = -32767 / Math.sqrt(sx * sx + 1 + sz * sz);
    out[q++] = Math.round(sx * s); out[q++] = Math.round(sz * s);
  }
  return out;
}

function deckTriangles(t: TileFile): Float32Array {
  const P = t.deckPos, I = t.deckIdx, N = t.deckN, n = I.length / 3, D = new Float32Array(n * TRI), S = 1 / 32767;
  for (let k = 0; k < n; k++) {
    const va = I[k * 3], vb = I[k * 3 + 1], vc = I[k * 3 + 2], a = va * 3, b = vb * 3, c = vc * 3, o = k * TRI;
    const ux = P[b] - P[a], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vz = P[c + 2] - P[a + 2], det = ux * vz - uz * vx;
    const inv = Math.abs(det) > 1e-6 ? 1 / det : 0;
    D[o] = inv ? P[a] : 1e9; D[o + 1] = P[a + 2]; // slivers are parked where no query can hit them
    D[o + 2] = inv ? vz * inv : 1; D[o + 3] = -vx * inv; D[o + 4] = -uz * inv; D[o + 5] = ux * inv;
    D[o + 6] = P[a + 1]; D[o + 7] = P[b + 1] - P[a + 1]; D[o + 8] = P[c + 1] - P[a + 1];
    for (let q = 0; q < 2; q++) { const n0 = N[va * 2 + q], p = o + 9 + q * 3; D[p] = n0 * S; D[p + 1] = (N[vb * 2 + q] - n0) * S; D[p + 2] = (N[vc * 2 + q] - n0) * S; }
  }
  return D;
}

function hashDecks(t: TileFile, g: CsrGrid, add: (cell: number, item: number) => void) {
  const P = t.deckPos, I = t.deckIdx, h = g.cell / 2 + 0.01;
  for (let k = 0; k < I.length / 3; k++) {
    const a = I[k * 3] * 3, b = I[k * 3 + 1] * 3, c = I[k * 3 + 2] * 3, ax = P[a], az = P[a + 2], bx = P[b], bz = P[b + 2], cx = P[c], cz = P[c + 2];
    const i0 = g.ix(Math.min(ax, bx, cx)), i1 = g.ix(Math.max(ax, bx, cx)), j0 = g.iz(Math.min(az, bz, cz)), j1 = g.iz(Math.max(az, bz, cz));
    const wind = (bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0 ? -1 : 1;
    // Skip cells wholly outside one edge: long thin deck triangles would otherwise fill their bounding box.
    const beyond = (px: number, pz: number, qx: number, qz: number, mx: number, mz: number) => { const ex = qx - px, ez = qz - pz; return wind * (ex * (mz - pz) - ez * (mx - px)) < -h * (Math.abs(ex) + Math.abs(ez)); };
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const mx = (i + 0.5) * g.cell, mz = (j + 0.5) * g.cell;
      if (i1 > i0 && j1 > j0 && (beyond(ax, az, bx, bz, mx, mz) || beyond(bx, bz, cx, cz, mx, mz) || beyond(cx, cz, ax, az, mx, mz))) continue;
      add(j * g.nx + i, k);
    }
  }
}

export class TileSim {
  readonly i: number; readonly j: number; readonly x: number; readonly z: number;
  private readonly rings: number;
  /** Made when first asked for: most walls of a tile never meet a car. */
  private readonly walls: Wall[];
  private readonly seen: Uint32Array;
  private query = 0;

  constructor(readonly tile: TileFile, readonly index: TileIndex = indexTile(tile)) {
    this.i = tile.i; this.j = tile.j; this.x = tile.x; this.z = tile.z;
    this.rings = tile.bldXZ.length / 2; const n = this.rings + tile.walls.length / STRIDE.wall;
    this.walls = new Array(n); this.seen = new Uint32Array(n);
  }

  /** Terrain height on the rendered triangles. */
  terrainY(x: number, z: number): number {
    const H = this.tile.terrainH, u = x / CELL, v = z / CELL;
    let i = u | 0, j = v | 0;
    if (i < 0) i = 0; else if (i > NN - 2) i = NN - 2;
    if (j < 0) j = 0; else if (j > NN - 2) j = NN - 2;
    const fx = u - i, fz = v - j, k = (j + 1) * NV + i + 1, h00 = H[k], h11 = H[k + NV + 1];
    const h = fz >= fx ? h00 + fz * (H[k + NV] - h00) + fx * (h11 - H[k + NV]) : h00 + fx * (H[k + 1] - h00) + fz * (h11 - H[k + 1]);
    return this.tile.yBase + h * 0.01;
  }

  /** Terrain height and smooth normal, ignoring decks. For draping meshes; groundAt repeats it inline for speed. */
  terrainAt(x: number, z: number, out: { y: number; nx: number; ny: number; nz: number }) {
    const N = this.index.terrainN, u = x / CELL, v = z / CELL, i = Math.max(0, Math.min(NN - 2, Math.floor(u))), j = Math.max(0, Math.min(NN - 2, Math.floor(v)));
    const fx = u - i, fz = v - j, k = (j * NN + i) * 2, m = fz >= fx ? k + NN * 2 : k + 2, e = k + NN * 2 + 2;
    const w0 = (1 - Math.max(fx, fz)) / 32767, w1 = Math.min(fx, fz) / 32767, wm = 1 / 32767 - w0 - w1;
    out.y = this.terrainY(x, z);
    out.nx = N[k] * w0 + N[m] * wm + N[e] * w1; out.nz = N[k + 1] * w0 + N[m + 1] * wm + N[e + 1] * w1;
    out.ny = Math.sqrt(Math.max(0, 1 - out.nx * out.nx - out.nz * out.nz));
  }

  /** As WorldSim.groundAt without the roofs, for 0 <= x, z <= 1440. */
  groundAt(x: number, z: number, yRef: number, out: GroundHit): void {
    const T = this.tile, H = T.terrainH, N = this.index.terrainN, u = x / CELL, v = z / CELL;
    let i = u | 0, j = v | 0;
    if (i > NN - 2) i = NN - 2;
    if (j > NN - 2) j = NN - 2;
    const fx = u - i, fz = v - j, k = (j + 1) * NV + i + 1, n = (j * NN + i) * 2;
    // Barycentric weights on whichever half of the quad we are in; the diagonal runs (0,0)-(1,1).
    const lower = fz >= fx, km = lower ? k + NV : k + 1, nm = lower ? n + NN * 2 : n + 2, n11 = n + NN * 2 + 2;
    const w0 = 1 - (lower ? fz : fx), w1 = lower ? fx : fz, wm = 1 - w0 - w1;
    let y = T.yBase + (H[k] * w0 + H[km] * wm + H[k + NV + 1] * w1) * 0.01, nX: number, nZ: number;

    const dg = this.index.deck, cell = dg.iz(z) * dg.nx + dg.ix(x), D = this.index.deckTri;
    const terrainOk = y <= yRef;
    let top = terrainOk ? y - DECK_TIE : -Infinity, deck = -1, du = 0, dv = 0;
    for (let q = dg.start[cell], e = dg.start[cell + 1]; q < e; q++) {
      const t = dg.items[q] * TRI, px = x - D[t], pz = z - D[t + 1];
      const s = D[t + 2] * px + D[t + 3] * pz, r = D[t + 4] * px + D[t + 5] * pz;
      if (s < -1e-4 || r < -1e-4 || s + r > 1.0001) continue;
      const h = D[t + 6] + s * D[t + 7] + r * D[t + 8];
      if (h > yRef || h <= top) continue;
      top = h; deck = t; du = s; dv = r;
    }
    if (deck >= 0) {
      if (!terrainOk || top > y) y = top;
      nX = D[deck + 9] + du * D[deck + 10] + dv * D[deck + 11];
      nZ = D[deck + 12] + du * D[deck + 13] + dv * D[deck + 14];
      out.surface = Surface.Deck;
    } else {
      nX = (N[n] * w0 + N[nm] * wm + N[n11] * w1) / 32767; nZ = (N[n + 1] * w0 + N[nm + 1] * wm + N[n11 + 1] * w1) / 32767;
      const si = (x / 2) | 0, sj = (z / 2) | 0;
      out.surface = T.surface[(sj < NS ? sj : NS - 1) * NS + (si < NS ? si : NS - 1)];
    }
    out.y = y; out.nx = nX; out.nz = nZ;
    const n2 = 1 - nX * nX - nZ * nZ;
    out.ny = n2 > 0 ? Math.sqrt(n2) : 0;
  }

  isWater(x: number, z: number): boolean { return this.tile.surface[Math.max(0, Math.min(NS - 1, (z / 2) | 0)) * NS + Math.max(0, Math.min(NS - 1, (x / 2) | 0))] === Surface.Water; }

  /** Highest roof (its eaves) at or below yRef over (x,z), or -Infinity. The point may lie outside the tile. */
  roofAt(x: number, z: number, yRef: number): number {
    const g = this.index.roof, c = g.iz(z) * g.nx + g.ix(x), XZ = this.tile.bldXZ, B = this.tile.bldInfo; let best = -Infinity;
    for (let q = g.start[c], e = g.start[c + 1]; q < e; q++) {
      const o = g.items[q], top = B[o + 2] + B[o + 3]; if (top > yRef || top <= best) continue;
      const v0 = B[o] * 2, v1 = v0 + B[o + 1] * 2; let inside = false;
      for (let k = v0, p = v1 - 2; k < v1; p = k, k += 2) if ((XZ[k + 1] > z) !== (XZ[p + 1] > z) && x < (XZ[p] - XZ[k]) * (z - XZ[k + 1]) / (XZ[p + 1] - XZ[k + 1]) + XZ[k]) inside = !inside;
      if (inside) best = top;
    }
    return best;
  }

  /** The box is in tile coordinates and may lie partly or wholly outside; the walls handed out are in world coordinates. */
  wallsNear(minX: number, minZ: number, maxX: number, maxZ: number, visit: (w: Wall) => void): void {
    const R = this.index.reach; if (minX > R[2] || maxX < R[0] || minZ > R[3] || maxZ < R[1]) return;
    const g = this.index.wall, i0 = g.ix(minX), i1 = g.ix(maxX), j0 = g.iz(minZ), j1 = g.iz(maxZ), seen = this.seen, { bldXZ: XZ, bldInfo: B, walls: W } = this.tile, rings = this.rings, owner = this.index.owner;
    // Taken once, so that a nested query from inside `visit` cannot disturb this one's stamp.
    const stamp = this.query = (this.query + 1) >>> 0;
    for (let j = j0; j <= j1; j++) for (let c = j * g.nx + i0, ce = j * g.nx + i1; c <= ce; c++) {
      for (let q = g.start[c], e = g.start[c + 1]; q < e; q++) {
        const id = g.items[q];
        if (seen[id] === stamp) continue;
        seen[id] = stamp;
        let ax: number, az: number, bx: number, bz: number;
        if (id < rings) {
          const o = owner[id] * STRIDE.bld, v = id + 1 < B[o] + B[o + 1] ? id + 1 : B[o];
          ax = XZ[id * 2]; az = XZ[id * 2 + 1]; bx = XZ[v * 2]; bz = XZ[v * 2 + 1];
        } else { const o = (id - rings) * STRIDE.wall; ax = W[o]; az = W[o + 1]; bx = W[o + 2]; bz = W[o + 3]; }
        if ((ax < minX && bx < minX) || (ax > maxX && bx > maxX) || (az < minZ && bz < minZ) || (az > maxZ && bz > maxZ)) continue;
        visit(this.walls[id] ??= this.makeWall(id, ax, az, bx, bz));
      }
    }
  }

  private makeWall(id: number, ax: number, az: number, bx: number, bz: number): Wall {
    const { bldInfo: B, walls: W } = this.tile, X = this.x, Z = this.z;
    if (id < this.rings) { const o = this.index.owner[id] * STRIDE.bld; return { ax: ax + X, az: az + Z, bx: bx + X, bz: bz + Z, y0: B[o + 2], y1: B[o + 2] + B[o + 3], kind: WallKind.Building, ends: 0, solid: true }; }
    const o = (id - this.rings) * STRIDE.wall;
    return { ax: ax + X, az: az + Z, bx: bx + X, bz: bz + Z, y0: W[o + 4], y1: W[o + 5], kind: W[o + 6], ends: W[o + 7], solid: false };
  }
}
