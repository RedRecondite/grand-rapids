/**
 * Baked light, so that the city stays grounded beyond the reach of the real shadow map. One pass over a height field in the direction the
 * sunlight travels gives, for every point, the height below which the sun is blocked. A blurred copy of the heights says how much of the sky the
 * surroundings hide. Both look over the tile line: a tower shades the tile next door. Runs in the tile worker.
 */
import { STRIDE, TILE, type TileFile } from './mapFile';
import { FIELD_BASE, FIELD_CELL as C, SUN } from './styles';
import type { TileSim } from './tileSim';

export const FIELD_N = TILE / C;
/** Cells looked at around a tile: the shadow of something 140 m high. */
const M = 64, W = FIELD_N + 2 * M;

/** What a tile's neighbours need to know of it. */
export interface Heights { /** top of whatever stands in each cell */ H: Float32Array; /** footprints that reach out of the tile, as [top, x, z, x, z, ...] */ over: number[][] }

export function heightsOf(sim: TileSim): Heights {
  const t = sim.tile, N = FIELD_N, H = new Float32Array(N * N), over: number[][] = [], raise = (x: number, z: number, y: number) => { const i = Math.floor(x / C), j = Math.floor(z / C); if (i >= 0 && j >= 0 && i < N && j < N && H[j * N + i] < y) H[j * N + i] = y; };
  for (let j = 0, k = 0; j < N; j++) for (let i = 0; i < N; i++, k++) H[k] = sim.terrainY((i + 0.5) * C, (j + 0.5) * C);
  const { bldInfo: B, bldXZ: XZ, deckPos: P, deckIdx: I, treeXZ: T, treeInfo: F } = t;
  for (let o = 0; o < B.length; o += STRIDE.bld) {
    const ring = [B[o + 2] + B[o + 3], ...XZ.subarray(B[o] * 2, (B[o] + B[o + 1]) * 2)]; fill(H, N, 0, 0, ring);
    if (ring.some((v, k) => k > 0 && (v < 0 || v > TILE))) over.push(ring);
  }
  for (let q = 0; q < I.length; q += 3) {
    // Decks: a few samples per triangle are plenty at this resolution.
    const a = I[q] * 3, b = I[q + 1] * 3, c = I[q + 2] * 3, n = Math.ceil(Math.max(Math.hypot(P[b] - P[a], P[b + 2] - P[a + 2]), Math.hypot(P[c] - P[a], P[c + 2] - P[a + 2]), 1) / C) + 1;
    for (let u = 0; u <= n; u++) for (let v = 0; v <= n - u; v++) { const f = u / n, h = v / n, w = 1 - f - h; raise(P[a] * w + P[b] * f + P[c] * h, P[a + 2] * w + P[b + 2] * f + P[c + 2] * h, P[a + 1] * w + P[b + 1] * f + P[c + 1] * h); }
  }
  for (let k = 0; k < T.length / 2; k++) raise(T[k * 2], T[k * 2 + 1], sim.terrainY(T[k * 2], T[k * 2 + 1]) + F[k * 4] * 0.22);
  return { H, over };
}

/** Raises the cells of an n x n grid with corner (x0, z0) whose middle lies in the footprint. */
function fill(H: Float32Array, n: number, x0: number, z0: number, ring: number[]) {
  const y = ring[0], xs: number[] = []; let lo = Infinity, hi = -Infinity;
  for (let k = 2; k < ring.length; k += 2) { if (ring[k] < lo) lo = ring[k]; if (ring[k] > hi) hi = ring[k]; }
  for (let j = Math.max(0, Math.floor((lo - z0) / C)), j1 = Math.min(n - 1, (hi - z0) / C); j <= j1; j++) {
    const z = z0 + (j + 0.5) * C; xs.length = 0;
    for (let k = 1, p = ring.length - 2; k < ring.length; p = k, k += 2) if (ring[k + 1] > z !== ring[p + 1] > z) xs.push(ring[k] + (ring[p] - ring[k]) * (z - ring[k + 1]) / (ring[p + 1] - ring[k + 1]));
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) for (let i = Math.max(0, Math.round((xs[k] - x0) / C)), e = Math.min(n, Math.round((xs[k + 1] - x0) / C)); i < e; i++) if (H[j * n + i] < y) H[j * n + i] = y;
  }
}

/** Two half floats per cell: blocked height and blurred skyline, both above FIELD_BASE. `around[(dz + 1) * 3 + dx + 1]` are the neighbours, the tile itself in the middle; missing ones are taken to go on as flat as the tile's edge. */
export function lightField(around: (Heights | undefined)[]): Uint16Array {
  const H = new Float32Array(W * W), own = around[4]!, N = FIELD_N;
  for (let j = 0, k = 0; j < W; j++) for (let i = 0; i < W; i++, k++) {
    const x = i - M, z = j - M, a = x < 0 ? 0 : x < N ? 1 : 2, b = z < 0 ? 0 : z < N ? 1 : 2, h = around[b * 3 + a];
    H[k] = h ? h.H[(z - (b - 1) * N) * N + x - (a - 1) * N] : own.H[Math.max(0, Math.min(N - 1, z)) * N + Math.max(0, Math.min(N - 1, x))];
  }
  around.forEach((h, q) => { for (const r of h?.over ?? []) fill(H, W, -M * C - (q % 3 - 1) * TILE, -M * C - (Math.floor(q / 3) - 1) * TILE, r); });

  // March along the axis the light moves fastest on, one row or column at a time.
  const dx = -SUN.x, dz = -SUN.z, alongX = Math.abs(dx) >= Math.abs(dz), major = alongX ? dx : dz, minor = alongX ? dz : dx, sn = alongX ? 1 : W, sm = alongX ? W : 1;
  const dir = major > 0 ? 1 : -1, shift = minor / Math.abs(major), drop = SUN.y / Math.abs(major) * C, shade = new Float32Array(W * W).fill(-1e3), fl = Math.floor(-shift), fr = -shift - fl;
  for (let a = dir > 0 ? 1 : W - 2; a >= 0 && a < W; a += dir) for (let b = 0; b < W; b++) {
    const r0 = Math.max(0, Math.min(W - 1, b + fl)), r1 = Math.max(0, Math.min(W - 1, b + fl + 1)), row = (a - dir) * sn, k0 = row + r0 * sm, k1 = row + r1 * sm;
    const h0 = Math.max(H[k0], shade[k0]), h1 = Math.max(H[k1], shade[k1]); shade[a * sn + b * sm] = h0 + (h1 - h0) * fr - drop;
  }
  const blur = boxBlur(boxBlur(H, 4), 4), out = new Uint16Array(N * N * 2);
  for (let j = 0, o = 0; j < N; j++) for (let i = 0, k = (j + M) * W + M; i < N; i++, k++) { out[o++] = half(shade[k] - FIELD_BASE); out[o++] = half(blur[k] - FIELD_BASE); }
  return out;
}

function boxBlur(src: Float32Array, r: number): Float32Array {
  const pass = (from: Float32Array, sn: number, sm: number) => {
    const to = new Float32Array(from.length), w = 1 / (2 * r + 1);
    for (let b = 0; b < W; b++) {
      const o = b * sm; let sum = 0;
      for (let a = -r; a <= r; a++) sum += from[o + Math.max(0, a) * sn];
      for (let a = 0; a < W; a++) { to[o + a * sn] = sum * w; sum += from[o + Math.min(W - 1, a + r + 1) * sn] - from[o + Math.max(0, a - r) * sn]; }
    }
    return to;
  };
  return pass(pass(src, 1, W), W, 1);
}

const F32 = new Float32Array(1), U32 = new Uint32Array(F32.buffer);
/** 16 bit float. Values here are never tiny enough or large enough to need the special cases. */
function half(v: number): number {
  F32[0] = v; const x = U32[0] + 0x1000, e = (x >>> 23 & 255) - 112;
  return x >>> 16 & 0x8000 | (e > 0 ? e << 10 | x >>> 13 & 0x3ff : 0);
}
