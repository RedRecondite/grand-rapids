/** Everything flat: terrain, the layers draped on it, bridge decks and their markings. Runs in the tile worker. */
import { Surface, type GroundHit } from '../contracts';
import { PAL } from '../view/palette';
import { CELL, CHUNK, DRAPE_UNIT, NV, TILE, type DrapeLayer } from './mapFile';
import { MeshBuf, rgb, type MeshData, type RGB } from './meshBuf';
import { BLOCK, BLOCKS, G } from './styles';
import type { TileSim } from './tileSim';

/** Order within the mesh of a block: within a draw call later triangles win. Markings come last, so that a shorter draw range leaves them out. */
const ORDER: DrapeLayer[] = ['water', 'sand', 'parking', 'drive', 'path', 'sidewalk', 'gravel', 'road', 'highway', 'pool', 'white', 'yellow'];
const LOOK: Record<DrapeLayer, [colour: RGB, style: number]> = {
  water: [rgb(PAL.water), G.Water], pool: [rgb(0x57b4c9), G.Water], sand: [rgb(0xc4ab84), G.Path], parking: [rgb(PAL.parking), G.Parking], drive: [rgb(0xaeaaa1), G.Concrete], path: [rgb(PAL.path), G.Path],
  sidewalk: [rgb(PAL.sidewalk), G.Sidewalk], gravel: [rgb(0xa49a87), G.Gravel], road: [rgb(PAL.road), G.Road], highway: [rgb(PAL.highway), G.Highway], white: [rgb(PAL.paintWhite), G.Paint], yellow: [rgb(PAL.paintYellow), G.Paint],
};
// The river bed is green like its banks: the water is a drape of its own, and blue corners would tint the slope above it.
const LANDCOVER = [PAL.grass, PAL.urban, PAL.park, PAL.park, PAL.woods, 0x9fa37b, 0x7f9068, 0xb3a080].map(c => rgb(c));

const N = TILE / CELL + 1, Q = BLOCK / CELL;
export const blockAt = (x: number, z: number) => Math.max(0, Math.min(BLOCKS - 1, Math.floor(z / BLOCK))) * BLOCKS + Math.max(0, Math.min(BLOCKS - 1, Math.floor(x / BLOCK)));
export const chunkBlock = (cx: number, cz: number) => Math.floor(cz * CHUNK / BLOCK) * BLOCKS + Math.floor(cx * CHUNK / BLOCK);

/** The triangles are the same in every tile: per block every cell, then every 2nd, then every 4th. From 500 m on a 6 m cell is a pixel high. */
export function terrainIndex(): { idx: Uint16Array; /** [first index, count] by block * 3 + step */ ranges: [number, number][] } {
  const idx: number[] = [], ranges: [number, number][] = [];
  for (let b = 0; b < BLOCKS * BLOCKS; b++) for (const s of [1, 2, 4]) {
    const from = idx.length, i0 = b % BLOCKS * Q, j0 = Math.floor(b / BLOCKS) * Q;
    for (let j = j0; j < j0 + Q; j += s) for (let i = i0; i < i0 + Q; i += s) { const a = j * N + i, e = a + s * N + s; idx.push(a, a + s * N, e, a, e, a + s); }
    ranges.push([from, idx.length - from]);
  }
  return { idx: Uint16Array.from(idx), ranges };
}

export interface TerrainData { pos: Float32Array; nrm: Int16Array; col: Uint8Array; /** bounding sphere of each block */ spheres: number[][] }

export function terrainMesh(sim: TileSim): TerrainData {
  const { terrainH: H, landcover: L, tint, yBase } = sim.tile, T = sim.index.terrainN, pos = new Float32Array(N * N * 3), nrm = new Int16Array(N * N * 4), col = new Uint8Array(N * N * 4);
  for (let j = 0, v = 0; j < N; j++) for (let i = 0, k = (j + 1) * NV + 1; i < N; i++, k++, v++) {
    const nx = T[v * 2], nz = T[v * 2 + 1], c = LANDCOVER[L[k]] ?? LANDCOVER[0], t = k * 3, p = v * 3, q = v * 4;
    pos[p] = i * CELL; pos[p + 1] = yBase + H[k] * 0.01; pos[p + 2] = j * CELL;
    nrm[q] = nx; nrm[q + 1] = Math.sqrt(Math.max(0, 32767 * 32767 - nx * nx - nz * nz)); nrm[q + 2] = nz;
    // black = no photo here
    const own = tint.length > 0 && tint[t] + tint[t + 1] + tint[t + 2] > 0;
    col[q] = own ? tint[t] : c[0]; col[q + 1] = own ? tint[t + 1] : c[1]; col[q + 2] = own ? tint[t + 2] : c[2]; col[q + 3] = G.Terrain;
  }
  const spheres: number[][] = [];
  for (let b = 0; b < BLOCKS * BLOCKS; b++) {
    const i0 = b % BLOCKS * Q, j0 = Math.floor(b / BLOCKS) * Q; let lo = Infinity, hi = -Infinity;
    for (let j = j0; j <= j0 + Q; j++) for (let k = j * N + i0, e = k + Q; k <= e; k++) { const y = pos[k * 3 + 1]; if (y < lo) lo = y; if (y > hi) hi = y; }
    spheres.push([(i0 + Q / 2) * CELL, (lo + hi) / 2, (j0 + Q / 2) * CELL, Math.hypot(BLOCK / 2, (hi - lo) / 2, BLOCK / 2)]);
  }
  return { pos, nrm, col, spheres };
}

/** A deck this close above the road it joins hides that road's markings; they are lifted onto it. */
const LIFT = 0.6;

/**
 * All layers of a block share one mesh. `solid` = indices before the markings.
 * Markings that a deck end covers go to `lifted` instead, for deckMeshes.
 */
export function drapeMeshes(sim: TileSim, lifted: MeshBuf[]): ({ mesh: MeshData; solid: number } | null)[] {
  const t = sim.tile, { drapeXZ: XZ, drapeIdx: I } = t, hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: 0 }, decks = t.deckIdx.length > 0;
  const onDeck = (x: number, z: number) => { sim.groundAt(x, z, sim.terrainY(x, z) + LIFT, hit); return hit.surface === Surface.Deck; };
  const by: Map<DrapeLayer, typeof t.drapes>[] = Array.from({ length: BLOCKS * BLOCKS }, () => new Map()), verts = new Array(BLOCKS * BLOCKS).fill(0);
  for (const d of t.drapes) { const b = chunkBlock(d.cx, d.cz), l = by[b].get(d.layer); verts[b] += d.nv; if (l) l.push(d); else by[b].set(d.layer, [d]); }
  return by.map((layers, b) => {
    if (!layers.size) return null;
    const buf = new MeshBuf(false, verts[b] + 1); let solid = -1;
    for (const layer of ORDER) {
      if (layer === 'white') solid = buf.ni;
      const [colour, style] = LOOK[layer], paint = style === G.Paint; buf.paint(colour, style);
      for (const d of layers.get(layer) ?? []) {
        const cx = d.cx * CHUNK, cz = d.cz * CHUNK, base = buf.nv, px = (k: number) => cx + XZ[(d.v0 + I[k]) * 2] * DRAPE_UNIT, pz = (k: number) => cz + XZ[(d.v0 + I[k]) * 2 + 1] * DRAPE_UNIT;
        for (let v = d.v0; v < d.v0 + d.nv; v++) { const x = cx + XZ[v * 2] * DRAPE_UNIT, z = cz + XZ[v * 2 + 1] * DRAPE_UNIT; sim.terrainAt(x, z, hit); buf.vert(x, hit.y, z, hit.nx, hit.ny, hit.nz); }
        for (let n = d.i0; n < d.i0 + d.ni; n += 3) {
          // Any corner counts: the deck hides the part that lies under it, and a piece left out shows as a notch in the line.
          if (paint && decks && (onDeck((px(n) + px(n + 1) + px(n + 2)) / 3, (pz(n) + pz(n + 1) + pz(n + 2)) / 3) || onDeck(px(n), pz(n)) || onDeck(px(n + 1), pz(n + 1)) || onDeck(px(n + 2), pz(n + 2)))) {
            const up = lifted[b].paint(colour, style), v = [0, 1, 2].map(k => { onDeck(px(n + k), pz(n + k)); return up.vert(px(n + k), hit.y + 0.02, pz(n + k), hit.nx, hit.ny, hit.nz); });
            up.tri(v[0], v[1], v[2]);
          } else buf.tri(base + I[n], base + I[n + 1], base + I[n + 2]);
        }
      }
    }
    return { mesh: buf.data(), solid };
  });
}

/** Driving surfaces and markings of the bridges, per block. `paint` already holds the lifted markings. */
export function deckMeshes(sim: TileSim, paint: MeshBuf[]): { tops: MeshBuf[]; paint: MeshBuf[] } {
  const t = sim.tile, P = t.deckPos, I = t.deckIdx, M = t.deckN, white = rgb(PAL.paintWhite), yellow = rgb(PAL.paintYellow), tops = paint.map(() => new MeshBuf());
  const at = new Int32Array(P.length / 3), owner = new Uint8Array(P.length / 3);
  for (let b = 0; b < tops.length; b++) {
    const buf = tops[b].paint(rgb(PAL.deck), G.Highway);
    const vert = (v: number) => {
      if (owner[v] !== b + 1) { const nx = M[v * 2] / 32767, nz = M[v * 2 + 1] / 32767; owner[v] = b + 1; at[v] = buf.vert(P[v * 3], P[v * 3 + 1], P[v * 3 + 2], nx, Math.sqrt(Math.max(0, 1 - nx * nx - nz * nz)), nz); }
      return at[v];
    };
    for (const d of t.deckChunks) if (chunkBlock(d.cx, d.cz) === b) for (let n = d.i0; n < d.i0 + d.ni; n += 3) buf.tri(vert(I[n]), vert(I[n + 1]), vert(I[n + 2]));
  }
  const Q = t.deckPaintPos, J = t.deckPaintIdx, C = t.deckPaintColor;
  for (let n = 0; n < J.length; n += 3) {
    const a = J[n] * 3, b = J[n + 1] * 3, c = J[n + 2] * 3, buf = paint[blockAt((Q[a] + Q[b] + Q[c]) / 3, (Q[a + 2] + Q[b + 2] + Q[c + 2]) / 3)].paint(C[J[n]] ? yellow : white, G.Paint);
    buf.tri(buf.vert(Q[a], Q[a + 1], Q[a + 2], 0, 1, 0), buf.vert(Q[b], Q[b + 1], Q[b + 2], 0, 1, 0), buf.vert(Q[c], Q[c + 1], Q[c + 2], 0, 1, 0));
  }
  return { tops, paint };
}
