/**
 * What makes the river bridges recognisable: the 1886 trusses of Sixth Street, the blue steel of the Blue Bridge and the
 * concrete arches of Pearl, Gillett, Bridge Street and Leonard. Looks only, the decks and barriers the car touches are
 * the same as everywhere. Structure types are the ones OpenStreetMap records.
 */
import { Surface, type GroundHit, type RoadEdge } from '../contracts';
import { S } from './materials';
import { rgb, type MeshBuf } from './meshBuf';
import type { MapWorldSim } from './worldSim';

export const SLAB = 1.2;
type Kind = 'truss' | 'blue' | 'arch';
const STYLES: { name: RegExp; kind: Kind; spans: number }[] = [
  { name: /^6th Street Northwest$/, kind: 'truss', spans: 4 }, { name: /^Blue Bridge$/, kind: 'blue', spans: 6 },
  { name: /^Pearl Street Northwest$/, kind: 'arch', spans: 5 }, { name: /^Gillett Bridge$/, kind: 'arch', spans: 6 },
  { name: /^(Bridge|Michigan) Street Northwest$/, kind: 'arch', spans: 5 }, { name: /^Leonard Street Northwest$/, kind: 'arch', spans: 6 },
];
export const BLUE = 0x5a90c4;
const GREEN = 0x6f8579, CONCRETE = 0xc4bfb3;

export interface RiverBridge { kind: Kind; spans: number; /** unit vector along it, west to east, and the point at s = 0 */ dx: number; dz: number; x: number; z: number; len: number; half: number; /** deck height at s */ deck(s: number): number; water: number; /** stretch that stands clear of the banks */ s0: number; s1: number }

/** All river bridges are straight, so one line describes each. */
export function riverBridges(sim: MapWorldSim): RiverBridge[] {
  const out: RiverBridge[] = [], hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: 0 };
  const wet = (x: number, z: number, y: number) => sim.groundAt(x, z, y, hit) && hit.surface === Surface.Water;
  for (const st of STYLES) {
    const es = sim.graph.edges.filter((e: RoadEdge) => e.deck && st.name.test(e.name));
    const P = es.flatMap(e => { const l: number[][] = []; for (let i = 0; i < e.pts.length; i += 3) l.push([e.pts[i], e.pts[i + 1], e.pts[i + 2]]); return l; })
      .filter(([x, , z], _, all) => all.some(q => Math.hypot(q[0] - x, q[2] - z) < 90 && wet(q[0], q[2], q[1] - 2.5)));
    if (P.length < 4) continue;
    P.sort((a, b) => a[0] - b[0]);
    const a = P[0], b = P[P.length - 1], len = Math.hypot(b[0] - a[0], b[2] - a[2]), dx = (b[0] - a[0]) / len, dz = (b[2] - a[2]) / len;
    const S_ = P.map(p => (p[0] - a[0]) * dx + (p[2] - a[2]) * dz);
    const deck = (s: number) => { let i = 0; while (i < S_.length - 2 && S_[i + 1] < s) i++; const t = (s - S_[i]) / Math.max(S_[i + 1] - S_[i], 1e-3); return P[i][1] + (P[i + 1][1] - P[i][1]) * Math.min(1, Math.max(0, t)); };
    let s0 = -1, s1 = 0, water = 1e9;
    for (let s = 0; s <= len; s += 2) {
      const x = a[0] + dx * s, z = a[2] + dz * s, g = sim.terrainY(x, z); if (deck(s) - g < 3.2) continue;
      if (s0 < 0) s0 = s; s1 = s; if (wet(x, z, g + 0.5)) water = Math.min(water, g);
    }
    if (s0 < 0 || water > 1e8 || s1 - s0 < 40) continue;
    const near = es.filter(e => P.some(p => p[0] === e.pts[0] && p[2] === e.pts[2])), half = Math.max(...near.map(e => e.width)) / 2;
    out.push({ kind: st.kind, spans: st.spans, dx, dz, x: a[0], z: a[2], len, half, deck, water, s0, s1 });
  }
  return out;
}

/** Is (x,z) on this bridge? */
export const onBridge = (b: RiverBridge, x: number, z: number, side = 1.5) => {
  const s = (x - b.x) * b.dx + (z - b.z) * b.dz; return s > b.s0 - 2 && s < b.s1 + 2 && Math.abs((x - b.x) * -b.dz + (z - b.z) * b.dx) < b.half + side;
};

/** Square bar between two points. */
function strut(buf: MeshBuf, a: number[], b: number[], hw: number, hh = hw) {
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = Math.hypot(d[0], d[1], d[2]) || 1, f = d.map(v => v / l), h = Math.hypot(f[0], f[2]);
  const r = h > 1e-3 ? [-f[2] / h, 0, f[0] / h] : [1, 0, 0], u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  const c = (p: number[], i: number, j: number) => [p[0] + r[0] * i * hw + u[0] * j * hh, p[1] + r[1] * i * hw + u[1] * j * hh, p[2] + r[2] * i * hw + u[2] * j * hh] as const;
  for (const [i0, j0, i1, j1] of [[1, -1, 1, 1], [1, 1, -1, 1], [-1, 1, -1, -1], [-1, -1, 1, -1]]) {
    const A = c(a, i0, j0), B = c(b, i0, j0), C = c(b, i1, j1), D = c(a, i1, j1);
    // whichever winding faces away from the bar's axis
    const mx = (A[0] + C[0]) / 2 - (a[0] + b[0]) / 2, my = (A[1] + C[1]) / 2 - (a[1] + b[1]) / 2, mz = (A[2] + C[2]) / 2 - (a[2] + b[2]) / 2;
    const e = [C[0] - A[0], C[1] - A[1], C[2] - A[2]], g = [D[0] - B[0], D[1] - B[1], D[2] - B[2]];
    const out = (e[1] * g[2] - e[2] * g[1]) * mx + (e[2] * g[0] - e[0] * g[2]) * my + (e[0] * g[1] - e[1] * g[0]) * mz > 0;
    if (out) buf.quad(...A, ...B, ...C, ...D); else buf.quad(...D, ...C, ...B, ...A);
  }
}

export function dressBridges(list: RiverBridge[], sim: MapWorldSim, bufAt: (x: number, z: number) => MeshBuf) {
  for (const b of list) {
    const at = (s: number, o: number, y: number) => [b.x + b.dx * s - b.dz * o, y, b.z + b.dz * s + b.dx * o];
    const L = (b.s1 - b.s0) / b.spans, side = b.half + 0.55;
    for (let k = 0; k < b.spans; k++) {
      const a = b.s0 + L * k, e = a + L, mid = at((a + e) / 2, 0, 0), buf = bufAt(mid[0], mid[2]);
      if (b.kind === 'truss') truss(buf.paint(rgb(GREEN), S.Plain), b, at, a + 0.6, e - 0.6, side);
      else if (b.kind === 'blue') underTruss(buf.paint(rgb(BLUE), S.Plain), b, at, a, e, side - 0.3);
      else arch(buf.paint(rgb(CONCRETE), S.Plain), b, at, a, e, side - 0.15);
      if (k && b.kind !== 'arch') { const p = at(a, 0, 0); pier(bufAt(p[0], p[2]).paint(rgb(CONCRETE, 0.85), S.Plain), sim, b, at, a, side, b.deck(a) - (b.kind === 'blue' ? 3.1 : SLAB) + 0.02); }
    }
    if (b.kind === 'arch') for (let k = 0; k <= b.spans; k++) { const s = b.s0 + L * k, p = at(s, 0, 0); pier(bufAt(p[0], p[2]).paint(rgb(CONCRETE, 0.93), S.Plain), sim, b, at, s, side, b.water + 1.3); }
  }
}

type At = (s: number, o: number, y: number) => number[];

/** Solid wall across the river bed under a span end. */
function pier(buf: MeshBuf, sim: MapWorldSim, b: RiverBridge, at: At, s: number, side: number, top: number) {
  const c = at(s, 0, 0), foot = sim.terrainY(c[0], c[2]) - 1; if (top - foot < 0.5) return;
  strut(buf, at(s, -side - 0.6, (top + foot) / 2), at(s, side + 0.6, (top + foot) / 2), 1.1, (top - foot) / 2);
  for (const q of [-1, 1]) {                                 // ends of the wall
    const A = at(s - 1.1 * q, q * (side + 0.6), foot), B = at(s + 1.1 * q, q * (side + 0.6), foot);
    buf.quad(B[0], foot, B[2], A[0], foot, A[2], A[0], top, A[2], B[0], top, B[2]);
  }
}

/** Through truss, driven between: inclined end posts, verticals with crossing diagonals, struts overhead. */
function truss(buf: MeshBuf, b: RiverBridge, at: At, a: number, e: number, side: number) {
  const n = Math.max(4, 2 * Math.round((e - a) / 11)), H = 7.4, y = (s: number) => b.deck(s) + 0.3, p = (i: number) => a + (e - a) * i / n;
  for (const sd of [-side, side]) {
    strut(buf, at(a, sd, y(a) - 0.3), at(e, sd, y(e) - 0.3), 0.2, 0.28);
    strut(buf, at(p(1), sd, y(p(1)) + H), at(p(n - 1), sd, y(p(n - 1)) + H), 0.24, 0.24);
    strut(buf, at(a, sd, y(a)), at(p(1), sd, y(p(1)) + H), 0.24, 0.24); strut(buf, at(e, sd, y(e)), at(p(n - 1), sd, y(p(n - 1)) + H), 0.24, 0.24);
    for (let i = 1; i < n; i++) {
      strut(buf, at(p(i), sd, y(p(i))), at(p(i), sd, y(p(i)) + H), 0.13);
      if (i < n - 1) { const up = i < n / 2; strut(buf, at(p(i), sd, y(p(i)) + (up ? H : 0)), at(p(i + 1), sd, y(p(i + 1)) + (up ? 0 : H)), 0.08); }
    }
  }
  for (let i = 1; i < n; i++) {
    strut(buf, at(p(i), -side, y(p(i)) + H), at(p(i), side, y(p(i)) + H), 0.14);
    if (i === 1 || i === n - 1) strut(buf, at(p(i), -side, y(p(i)) + H - 0.9), at(p(i), side, y(p(i)) + H - 0.9), 0.1);
    if (i < n - 1) for (const q of [-1, 1]) strut(buf, at(p(i), -side * q, y(p(i)) + H), at(p(i + 1), side * q, y(p(i + 1)) + H), 0.07);
  }
}

/** Lattice girders below the deck. */
function underTruss(buf: MeshBuf, b: RiverBridge, at: At, a: number, e: number, side: number) {
  const n = 8, D = 1.9, y = (s: number) => b.deck(s) - SLAB, p = (i: number) => a + (e - a) * i / n;
  for (const sd of [-side, side]) {
    strut(buf, at(a, sd, y(a) - D), at(e, sd, y(e) - D), 0.18, 0.2);
    for (let i = 0; i < n; i++) { const up = i % 2 === 0; strut(buf, at(p(i), sd, y(p(i)) - (up ? D : 0)), at(p(i + 1), sd, y(p(i + 1)) - (up ? 0 : D)), 0.12); }
    for (let i = 0; i <= n; i++) strut(buf, at(p(i), sd, y(p(i)) - D), at(p(i), sd, y(p(i))), 0.1);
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
