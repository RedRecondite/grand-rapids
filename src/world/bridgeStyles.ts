/**
 * What makes the river bridges recognisable: the 1886 trusses of Sixth Street, the blue steel of the Blue Bridge and the
 * concrete arches of Pearl, Gillett, Bridge Street and Leonard. Looks only, the decks and barriers the car touches are
 * the same as everywhere. Structure types are the ones OpenStreetMap records.
 *
 * A bridge may span several tiles, so its steel is not part of any tile: it is built once, when all of them are there.
 */
import { Surface, type GroundHit, type RoadGraph } from '../contracts';
import type { CountySim } from './countySim';
import { MeshBuf, rgb } from './meshBuf';
import { S } from './styles';

export const SLAB = 1.2;
type Kind = 'truss' | 'blue' | 'arch';
const STYLES: { name: RegExp; kind: Kind; spans: number }[] = [
  { name: /^6th Street Northwest$/, kind: 'truss', spans: 4 }, { name: /^Blue Bridge$/, kind: 'blue', spans: 6 },
  { name: /^Pearl Street Northwest$/, kind: 'arch', spans: 5 }, { name: /^Gillett Bridge$/, kind: 'arch', spans: 6 },
  { name: /^(Bridge|Michigan) Street Northwest$/, kind: 'arch', spans: 5 }, { name: /^Leonard Street Northwest$/, kind: 'arch', spans: 6 },
];
/** They are all downtown. The same street names occur elsewhere in the county. */
const DOWNTOWN = { minX: -1500, maxX: 600, minZ: -2300, maxZ: 1000 };
export const BLUE = 0x5a90c4;
const GREEN = 0x6f8579, CONCRETE = 0xc4bfb3;

/** What the road graph alone says about a styled bridge. Plain data: the tile worker gets it to leave out what the steel replaces. */
export interface StyledBridge { kind: Kind; spans: number; /** deck segments as ax, ay, az, bx, by, bz, half width */ segs: number[] }

export function styledBridges(graph: RoadGraph): StyledBridge[] {
  const D = DOWNTOWN;
  return STYLES.map(st => {
    const segs: number[] = [];
    for (const e of graph.edges) if (e.deck && st.name.test(e.name) && e.pts[0] > D.minX && e.pts[0] < D.maxX && e.pts[2] > D.minZ && e.pts[2] < D.maxZ)
      for (let k = 0; k + 5 < e.pts.length; k += 3) segs.push(...e.pts.subarray(k, k + 6), e.width / 2);
    return { kind: st.kind, spans: st.spans, segs };
  }).filter(b => b.segs.length);
}

/** Deck height of the bridge over (x,z), or NaN beside it. */
export function deckOver(b: StyledBridge, x: number, z: number, side = 1.5): number {
  const s = b.segs; let best = Infinity, y = NaN;
  for (let k = 0; k < s.length; k += 7) {
    const dx = s[k + 3] - s[k], dz = s[k + 5] - s[k + 2], t = Math.max(0, Math.min(1, ((x - s[k]) * dx + (z - s[k + 2]) * dz) / (dx * dx + dz * dz || 1))), d = Math.hypot(x - s[k] - dx * t, z - s[k + 2] - dz * t);
    if (d < best && d < s[k + 6] + side) { best = d; y = s[k + 1] + (s[k + 4] - s[k + 1]) * t; }
  }
  return y;
}

interface RiverBridge { kind: Kind; spans: number; /** unit vector along it, west to east, and the point at s = 0 */ dx: number; dz: number; x: number; z: number; half: number; /** deck height at s */ deck(s: number): number; water: number; /** stretch that stands clear of the banks */ s0: number; s1: number }

/** All river bridges are straight, so one line describes each. Null if it does not cross water after all. */
function survey(b: StyledBridge, sim: CountySim): RiverBridge | null {
  const hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: 0 }, wet = (x: number, z: number, y: number) => sim.groundAt(x, z, y, hit) && hit.surface === Surface.Water;
  const all: number[][] = []; for (let k = 0; k < b.segs.length; k += 7) all.push([...b.segs.slice(k, k + 3), b.segs[k + 6]], [...b.segs.slice(k + 3, k + 6), b.segs[k + 6]]);
  const wetAt = all.filter(q => wet(q[0], q[2], q[1] - 2.5)), P = all.filter(p => wetAt.some(q => Math.hypot(q[0] - p[0], q[2] - p[2]) < 90)).sort((p, q) => p[0] - q[0]); if (P.length < 4) return null;
  const a = P[0], c = P[P.length - 1], len = Math.hypot(c[0] - a[0], c[2] - a[2]), dx = (c[0] - a[0]) / len, dz = (c[2] - a[2]) / len, T = P.map(p => (p[0] - a[0]) * dx + (p[2] - a[2]) * dz);
  const deck = (s: number) => { let i = 0; while (i < T.length - 2 && T[i + 1] < s) i++; const t = (s - T[i]) / Math.max(T[i + 1] - T[i], 1e-3); return P[i][1] + (P[i + 1][1] - P[i][1]) * Math.min(1, Math.max(0, t)); };
  let s0 = -1, s1 = 0, water = 1e9;
  for (let s = 0; s <= len; s += 2) {
    const x = a[0] + dx * s, z = a[2] + dz * s, g = sim.terrainY(x, z); if (deck(s) - g < 3.2) continue;
    if (s0 < 0) s0 = s; s1 = s; if (wet(x, z, g + 0.5)) water = Math.min(water, g);
  }
  return s0 < 0 || water > 1e8 || s1 - s0 < 40 ? null : { kind: b.kind, spans: b.spans, dx, dz, x: a[0], z: a[2], half: Math.max(...P.map(p => p[3])), deck, water, s0, s1 };
}

/** The steel or concrete of one bridge, with vertices relative to (ox, oz). Null if there is nothing to dress. All tiles under it must be loaded. */
export function dressBridge(style: StyledBridge, sim: CountySim, ox: number, oz: number): MeshBuf | null {
  const b = survey(style, sim); if (!b) return null;
  const buf = new MeshBuf(true), at = (s: number, o: number, y: number) => [b.x + b.dx * s - b.dz * o - ox, y, b.z + b.dz * s + b.dx * o - oz];
  const floor = (s: number) => sim.terrainY(b.x + b.dx * s, b.z + b.dz * s), L = (b.s1 - b.s0) / b.spans, side = b.half + 0.55;
  for (let k = 0; k < b.spans; k++) {
    const a = b.s0 + L * k, e = a + L;
    if (b.kind === 'truss') truss(buf.paint(rgb(GREEN), S.Plain), b, at, a + 0.6, e - 0.6, side);
    else if (b.kind === 'blue') underTruss(buf.paint(rgb(BLUE), S.Plain), b, at, a, e, side - 0.3);
    else arch(buf.paint(rgb(CONCRETE), S.Plain), b, at, a, e, side - 0.15);
    if (k && b.kind !== 'arch') pier(buf.paint(rgb(CONCRETE, 0.85), S.Plain), at, a, side, b.deck(a) - (b.kind === 'blue' ? 3.1 : SLAB) + 0.02, floor(a) - 1);
  }
  if (b.kind === 'arch') for (let k = 0; k <= b.spans; k++) { const s = b.s0 + L * k; pier(buf.paint(rgb(CONCRETE, 0.93), S.Plain), at, s, side, b.water + 1.3, floor(s) - 1); }
  return buf;
}

type At = (s: number, o: number, y: number) => number[];

/** Solid wall across the river bed under a span end. */
function pier(buf: MeshBuf, at: At, s: number, side: number, top: number, foot: number) {
  if (top - foot < 0.5) return;
  buf.bar(at(s, -side - 0.6, (top + foot) / 2), at(s, side + 0.6, (top + foot) / 2), 1.1, (top - foot) / 2);
  for (const q of [-1, 1]) {                                 // ends of the wall
    const A = at(s - 1.1 * q, q * (side + 0.6), foot), B = at(s + 1.1 * q, q * (side + 0.6), foot);
    buf.quad(B[0], foot, B[2], A[0], foot, A[2], A[0], top, A[2], B[0], top, B[2]);
  }
}

/** Through truss, driven between: inclined end posts, verticals with crossing diagonals, struts overhead. */
function truss(buf: MeshBuf, b: RiverBridge, at: At, a: number, e: number, side: number) {
  const n = Math.max(4, 2 * Math.round((e - a) / 11)), H = 7.4, y = (s: number) => b.deck(s) + 0.3, p = (i: number) => a + (e - a) * i / n;
  for (const sd of [-side, side]) {
    buf.bar(at(a, sd, y(a) - 0.3), at(e, sd, y(e) - 0.3), 0.2, 0.28);
    buf.bar(at(p(1), sd, y(p(1)) + H), at(p(n - 1), sd, y(p(n - 1)) + H), 0.24, 0.24);
    buf.bar(at(a, sd, y(a)), at(p(1), sd, y(p(1)) + H), 0.24, 0.24); buf.bar(at(e, sd, y(e)), at(p(n - 1), sd, y(p(n - 1)) + H), 0.24, 0.24);
    for (let i = 1; i < n; i++) {
      buf.bar(at(p(i), sd, y(p(i))), at(p(i), sd, y(p(i)) + H), 0.13);
      if (i < n - 1) { const up = i < n / 2; buf.bar(at(p(i), sd, y(p(i)) + (up ? H : 0)), at(p(i + 1), sd, y(p(i + 1)) + (up ? 0 : H)), 0.08); }
    }
  }
  for (let i = 1; i < n; i++) {
    buf.bar(at(p(i), -side, y(p(i)) + H), at(p(i), side, y(p(i)) + H), 0.14);
    if (i === 1 || i === n - 1) buf.bar(at(p(i), -side, y(p(i)) + H - 0.9), at(p(i), side, y(p(i)) + H - 0.9), 0.1);
    if (i < n - 1) for (const q of [-1, 1]) buf.bar(at(p(i), -side * q, y(p(i)) + H), at(p(i + 1), side * q, y(p(i + 1)) + H), 0.07);
  }
}

/** Lattice girders below the deck. */
function underTruss(buf: MeshBuf, b: RiverBridge, at: At, a: number, e: number, side: number) {
  const n = 8, D = 1.9, y = (s: number) => b.deck(s) - SLAB, p = (i: number) => a + (e - a) * i / n;
  for (const sd of [-side, side]) {
    buf.bar(at(a, sd, y(a) - D), at(e, sd, y(e) - D), 0.18, 0.2);
    for (let i = 0; i < n; i++) { const up = i % 2 === 0; buf.bar(at(p(i), sd, y(p(i)) - (up ? D : 0)), at(p(i + 1), sd, y(p(i + 1)) - (up ? 0 : D)), 0.12); }
    for (let i = 0; i <= n; i++) buf.bar(at(p(i), sd, y(p(i)) - D), at(p(i), sd, y(p(i))), 0.1);
  }
}

/** Concrete arch: spandrel walls on both sides and the vault between them. */
function arch(buf: MeshBuf, b: RiverBridge, at: At, a: number, e: number, side: number) {
  const N = 12, a1 = a + 1.1, e1 = e - 1.1, low = b.water + 1.2, crown = Math.min(b.deck(a1), b.deck(e1)) - SLAB - 0.35; if (crown < low + 0.8) return;
  const s = (i: number) => a1 + (e1 - a1) * i / N, y = (i: number) => { const t = 2 * i / N - 1; return low + (crown - low) * Math.sqrt(Math.max(0, 1 - t * t)); }, top = (i: number) => b.deck(s(i)) - SLAB + 0.05;
  for (const q of [-1, 1]) {
    const face = (s0: number, y0: number, t0: number, s1: number, y1: number, t1: number) => {
      const A = at(s0, q * side, y0), B = at(s1, q * side, y1), C = at(s1, q * side, t1), D = at(s0, q * side, t0);
      if (q > 0) buf.quad(A[0], A[1], A[2], B[0], B[1], B[2], C[0], C[1], C[2], D[0], D[1], D[2]); else buf.quad(B[0], B[1], B[2], A[0], A[1], A[2], D[0], D[1], D[2], C[0], C[1], C[2]);
    };
    face(a, low - 0.2, b.deck(a) - SLAB + 0.05, a1, low - 0.2, top(0)); face(e1, low - 0.2, top(N), e, low - 0.2, b.deck(e) - SLAB + 0.05);
    for (let i = 0; i < N; i++) face(s(i), y(i), top(i), s(i + 1), y(i + 1), top(i + 1));
  }
  for (let i = 0; i < N; i++) { const A = at(s(i), side, y(i)), B = at(s(i), -side, y(i)), C = at(s(i + 1), -side, y(i + 1)), D = at(s(i + 1), side, y(i + 1)); buf.quad(B[0], B[1], B[2], C[0], C[1], C[2], D[0], D[1], D[2], A[0], A[1], A[2]); }
}
