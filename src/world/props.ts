/** Where trees, street lamps, signals and signs stand, as instance data per block, and the shapes they share. No three.js: the first part runs in the tile worker. */
import { PAL } from '../view/palette';
import { deckOver, type StyledBridge } from './bridgeStyles';
import { blockAt } from './ground';
import { NS, NV, Sign, STRIDE, TreeKind } from './mapFile';
import { MeshBuf, rgb } from './meshBuf';
import { BLOCKS, FACES, LEAFY, S } from './styles';
import type { TileSim } from './tileSim';

export interface Instances {
  /** x, y, z of the foot, then the yaw, or for trees their rank: those with a low one are drawn furthest */ at: Float32Array;
  /** trees: height / 0.25 m, crown radius / 0.1 m, kind, tint; signs: kind, 0, 0, 0 */ look?: Uint8Array; sphere: number[];
}
/** Ranks run to 1 only in blocks with more trees than this, so that the few trees of a city street stay when a forest thins out. */
export const SPARSE = 160;

/** A fixed number 0..1 for a pair of whole ones. */
const chance = (a: number, b: number) => { let h = Math.imul(a, 0x9e3779b1) ^ Math.imul(b, 0x85ebca6b); h = Math.imul(h ^ h >>> 15, 0x2c1b3c6d); h = Math.imul(h ^ h >>> 12, 0x297a2d39); return ((h ^ h >>> 15) >>> 0) / 2 ** 32; };
/** Smooth field 0..1 with patches of some 70 m, the same on both sides of a tile line. */
function patch(x: number, z: number): number {
  const a = Math.floor(x /= 70), b = Math.floor(z /= 70); x -= a; z -= b; x *= x * (3 - 2 * x); z *= z * (3 - 2 * z);
  return (chance(a, b) * (1 - x) + chance(a + 1, b) * x) * (1 - z) + (chance(a, b + 1) * (1 - x) + chance(a + 1, b + 1) * x) * z;
}

const AROUND = Array.from({ length: 8 }, (_, k) => [Math.cos(k * Math.PI / 4), Math.sin(k * Math.PI / 4)]), last = NS - 1;
/** Whether a tree stands in a wood with no road, wall or water within r of it. */
function leafy(sim: TileSim, x: number, z: number, r: number): boolean {
  const { landcover, surface } = sim.tile; if (landcover[(Math.round(z / 6) + 1) * NV + Math.round(x / 6) + 1] !== 4) return false;
  for (const [c, s] of AROUND) { const i = (x + c * r) >> 1, j = (z + s * r) >> 1; if (surface[(j < 0 ? 0 : j > last ? last : j) * NS + (i < 0 ? 0 : i > last ? last : i)] !== 0) return false; }
  return true;
}

export function trees(sim: TileSim): (Instances | null)[] {
  const { treeXZ: XZ, treeInfo: F, x: X, z: Z } = sim.tile, n = XZ.length / 2, start = new Uint32Array(BLOCKS * BLOCKS + 1), order = new Float64Array(n);
  for (let k = 0; k < n; k++) start[blockAt(XZ[k * 2], XZ[k * 2 + 1]) + 1]++;
  for (let b = 0; b < BLOCKS * BLOCKS; b++) start[b + 1] += start[b];
  // The order they thin out in with distance: left to chance, but the same every time, and a wide crown stays longer than a small one. Key and index share a number, because those sort fastest.
  const next = start.slice();
  for (let k = 0; k < n; k++) { const r = Math.max(F[k * 4 + 1], 5); order[next[blockAt(XZ[k * 2], XZ[k * 2 + 1])]++] = Math.floor(Math.min(-Math.log(chance(k, n) + 1e-9) / (r * r), 1) * 2 ** 32) * 65536 + k; }
  return Array.from({ length: BLOCKS * BLOCKS }, (_, b) => {
    const l = order.subarray(start[b], start[b + 1]).sort(), m = l.length; if (!m) return null;
    const at = new Float32Array(m * 4), look = new Uint8Array(m * 4), full = Math.max(SPARSE, m); let tall = 0;
    for (let i = 0, o = 0; i < m; i++, o += 4) {
      const k = l[i] % 65536, x = XZ[k * 2], z = XZ[k * 2 + 1], f = k * 4;
      at[o] = x; at[o + 1] = sim.terrainY(x, z); at[o + 2] = z; at[o + 3] = i / full;
      // Without a green of its own a tree has one like its neighbours'
      look[o] = F[f]; look[o + 1] = F[f + 1]; look[o + 2] = F[f + 2] === TreeKind.Broadleaf && chance(k, 3) < 0.6 && leafy(sim, x, z, F[f + 1] / 10 + 1) ? LEAFY : F[f + 2]; look[o + 3] = F[f + 3] || 4 + 240 * Math.max(0, Math.min(1, 0.5 + 1.2 * (patch(x + X, z + Z) - 0.5) + 0.7 * (chance(k, 7) - 0.5))); tall = Math.max(tall, F[f] / 4);
    }
    return { at, look, sphere: around(at, tall, 14) };
  });
}

function posts(P: Float32Array, keep: (x: number, z: number) => boolean, tall: number): (Instances | null)[] {
  const by: number[][] = Array.from({ length: BLOCKS * BLOCKS }, () => []);
  for (let o = 0; o < P.length; o += STRIDE.lamp) if (keep(P[o], P[o + 2])) by[blockAt(P[o], P[o + 2])].push(...P.subarray(o, o + STRIDE.lamp));
  return by.map(l => { if (!l.length) return null; const at = Float32Array.from(l); return { at, sphere: around(at, tall, 7) }; });
}
export const lamps = (sim: TileSim, styled: StyledBridge[]) => {
  const { x: X, z: Z } = sim.tile, truss = styled.filter(b => b.kind === 'truss');       // its steel stands where the posts would
  return posts(sim.tile.lamps, (x, z) => !truss.some(b => deckOver(b, x + X, z + Z) - sim.terrainY(x, z) > 3.2), 8.4);
};
export const signals = (sim: TileSim) => posts(sim.tile.signals, () => true, 6.7);
export function signs(sim: TileSim): (Instances | null)[] {
  const P = sim.tile.signs, n = STRIDE.sign, by: number[][] = Array.from({ length: BLOCKS * BLOCKS }, () => []);
  for (let o = 0; o + n <= P.length; o += n) if (P[o + 4] >= Sign.Stop && P[o + 4] <= Sign.Yield) by[blockAt(P[o], P[o + 2])].push(o);
  return by.map(l => {
    if (!l.length) return null;
    const at = new Float32Array(l.length * 4), look = new Uint8Array(l.length * 4); l.forEach((o, i) => { at.set(P.subarray(o, o + 4), i * 4); look[i * 4] = P[o + 4]; });
    return { at, look, sphere: around(at, 2.8, 1) };
  });
}

function around(at: Float32Array, tall: number, wide: number): number[] {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let k = 0; k < at.length; k += 4) { x0 = Math.min(x0, at[k]); x1 = Math.max(x1, at[k]); y0 = Math.min(y0, at[k + 1]); y1 = Math.max(y1, at[k + 1]); z0 = Math.min(z0, at[k + 2]); z1 = Math.max(z1, at[k + 2]); }
  return [(x0 + x1) / 2, (y0 + y1 + tall) / 2, (z0 + z1) / 2, Math.hypot(x1 - x0, y1 - y0 + tall, z1 - z0) / 2 + wide];
}

/**
 * One tree for all kinds: a unit ball for the crown (style Leaf) on a unit stick (y 0..1), shaped by the vertex shader. Four levels of detail in one
 * index buffer: a round one, a plain one, and two without a trunk of sixteen and eight triangles.
 */
export function treeShape(): { buf: MeshBuf; lods: [number, number][] } {
  const buf = new MeshBuf(true), lods: [number, number][] = [];
  const ball = (n: number, rows: number) => {
    const first = buf.nv; buf.paint(rgb(PAL.tree), S.Leaf);
    for (let j = 0; j <= rows; j++) for (let i = 0; i < (j % rows ? n : 1); i++) { const a = (i + (j & 1) / 2) / n * 2 * Math.PI, t = j / rows * Math.PI, r = Math.sin(t), x = Math.cos(a) * r, z = Math.sin(a) * r, y = -Math.cos(t); buf.vert(x, y, z, x, y, z); }
    const at = (j: number, i: number) => j === 0 ? first : j === rows ? first + 1 + (rows - 1) * n : first + 1 + (j - 1) * n + i % n;
    for (let j = 0; j < rows; j++) for (let i = 0; i < n; i++) {
      // Odd rows are turned by half a step: strips of triangles that lean one way, then the other.
      const o = j & 1; if (j) buf.tri(at(j, i), at(j + 1, i + o), at(j, i + 1)); if (j < rows - 1) buf.tri(at(j + 1, i + o), at(j + 1, i + 1 + o), at(j, i + 1));
    }
  };
  const stick = (n: number) => { buf.paint(rgb(PAL.trunk), S.Plain); const first = buf.nv; for (const y of [0, 1]) for (let i = 0; i < n; i++) { const a = i / n * 2 * Math.PI; buf.vert(Math.cos(a), y, Math.sin(a), Math.cos(a), 0, Math.sin(a)); } for (let i = 0; i < n; i++) { const a = first + i, b = first + (i + 1) % n; buf.tri(b, a, a + n); buf.tri(b, a + n, b + n); } };
  for (const [n, rows, sides] of [[8, 5, 5], [6, 3, 3], [4, 3, 0], [4, 2, 0]]) { const from = buf.ni; ball(n, rows); if (sides) stick(sides); lods.push([from, buf.ni - from]); }
  return { buf, lods };
}
export function lampShape(): MeshBuf {
  const b = new MeshBuf(true).paint(rgb(PAL.lamp), S.Plain);
  b.box(-0.09, -0.3, -0.09, 0.09, 8.4, 0.09); b.box(-0.06, 8.25, -2.6, 0.06, 8.4, 0);
  b.paint(rgb(0xf4efe2), S.Plain).box(-0.16, 8.12, -2.9, 0.16, 8.3, -2.2);
  return b;
}
export function signalShape(): MeshBuf {
  const b = new MeshBuf(true).paint(rgb(PAL.lamp, 0.75), S.Plain);
  b.box(-0.13, -0.3, -0.13, 0.13, 6.6, 0.13); b.box(-0.08, 6.2, -6.4, 0.08, 6.36, 0);
  for (const z of [-3.2, -6]) {
    b.paint(rgb(0xd9a62e), S.Plain).box(-0.2, 5.5, z - 0.2, 0.2, 6.7, z + 0.2);
    for (const [y, c] of [[6.45, 0xd8483a], [6.1, 0xe0b040], [5.75, 0x4fb06a]]) b.paint(rgb(c), S.Plain).box(-0.24, y - 0.11, z - 0.11, 0.24, y + 0.11, z + 0.11);
  }
  return b;
}
/** All signs in one: the vertex shader folds away the faces that a sign does not have. Seen from its front the face looks along +z. */
export function signShape(): MeshBuf {
  const b = new MeshBuf(true).paint(rgb(0x8b9195), S.Plain), F = FACES;
  b.box(-0.045, -0.3, -0.1, 0.045, F.stop.y + 0.36, -0.02);
  /** A flat plate, corners counter-clockwise from the front, with a bare back. */
  const plate = (style: S, y: number, ring: number[][]) => {
    b.paint(rgb(0x9a9fa3), style);
    for (const z of [1, -1]) { const v = ring.map(([x, h]) => b.vert(x, y + h, z * 0.012, 0, 0, z)); for (let k = 2; k < v.length; k++) if (z > 0) b.tri(v[0], v[k - 1], v[k]); else b.tri(v[0], v[k], v[k - 1]); }
  };
  const a = F.stop.w / 2, c = a * Math.tan(Math.PI / 8), p = F.allWay, u = F.yield.w / 2, h = F.yield.h / 2, r = 0.05;
  plate(S.Stop, F.stop.y, [[a, -c], [a, c], [c, a], [-c, a], [-a, c], [-a, -c], [-c, -a], [c, -a]]);
  plate(S.AllWay, p.y, [[p.w / 2, -p.h / 2], [p.w / 2, p.h / 2], [-p.w / 2, p.h / 2], [-p.w / 2, -p.h / 2]]);
  plate(S.Yield, F.yield.y, [[r, -h + r], [u, h - r * 1.6], [u - r, h], [r - u, h], [-u, h - r * 1.6], [-r, -h + r], [0, -h + r * 0.4]]);
  return b;
}
