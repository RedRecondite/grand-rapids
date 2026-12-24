/** Everything that stands up: buildings, the sides and undersides of bridges, barriers, piers, small bodies. Runs in the tile worker. */
import { Earcut } from 'three/src/extras/Earcut.js';
import { WallKind } from '../contracts';
import { PAL } from '../view/palette';
import { BLUE, deckOver, SLAB, type StyledBridge } from './bridgeStyles';
import { CsrGrid } from './csr';
import { blockAt, chunkBlock } from './ground';
import { Bld, Roof, Solid, STRIDE, TILE, type TileFile } from './mapFile';
import { MeshBuf, rgb, type RGB } from './meshBuf';
import { S } from './styles';
import type { TileSim } from './tileSim';

const BARRIER_H = 0.9, BARRIER_HALF = 0.16;
/** Roofs reach this far over the walls, and their edge is this thick. */
const EAVES = 0.35, EDGE = 0.17;
const WALLS = [PAL.house, PAL.commercial, PAL.industrial, PAL.tower, PAL.landmark].map(c => rgb(c)), STYLE = [S.House, S.Office, S.Industrial, S.Office, S.Office], SHINGLES = [0x8a7f78, 0x77736f, 0x94877a, 0x6f7678].map(c => rgb(c));
/** Siding, brick and paint of houses nobody has looked at: mostly whites, beiges and greys, now and then sage, slate blue, tan or brick. */
const SIDING = [0xd9d4ca, 0xe4e1da, 0xcfc8b8, 0xc4c4c0, 0xd9d4ca, 0xbdb4a2, 0xaeb1ae, 0xe4e1da, 0xa9b0a0, 0x9aa5ae, 0xb79f85, 0xa27a68].map(c => rgb(c));
const tone = (c: RGB, k: number): RGB => [Math.min(255, c[0] * k), Math.min(255, c[1] * k), Math.min(255, c[2] * k)];

type P2 = { x: number; /** z of the world */ y: number };

export function buildings(sim: TileSim, bufs: MeshBuf[]) {
  const { bldXZ: XZ, bldInfo: B } = sim.tile, lifts = flatLifts(sim);
  for (let o = 0; o < B.length; o += STRIDE.bld) {
    const v0 = B[o], n = B[o + 1], y0 = B[o + 2], y1 = y0 + B[o + 3], kind = B[o + 4], seed = B[o + 5], rise = B[o + 7], wall = B[o + 8], cover = B[o + 9];
    const ring: P2[] = []; for (let k = v0; k < v0 + n; k++) ring.push({ x: XZ[k * 2], y: XZ[k * 2 + 1] });
    const type = n !== 4 && B[o + 6] !== Roof.Cone ? Roof.Flat : B[o + 6] || (kind === Bld.House ? Roof.Hip : Roof.Flat);
    const buf = bufs[blockAt(ring[0].x, ring[0].y)], c = tone(kind === Bld.House ? SIDING[Math.floor(seed * 91.7 % 1 * SIDING.length)] : WALLS[kind] ?? WALLS[1], 0.86 + 0.2 * seed), warm = (seed * 7.13 % 1 - 0.5) * 16;
    // A little warm/cool drift between neighbours keeps rows of boxes readable.
    const face: RGB = wall >= 0 ? rgb(wall) : [Math.min(255, c[0] + warm), c[1], Math.min(255, c[2] - warm)], roof = cover >= 0 ? rgb(cover) : kind === Bld.House ? SHINGLES[Math.floor(seed * 3.999)] : rgb(PAL.commercial, 0.8 + 0.14 * seed);
    const style = STYLE[kind] ?? S.Office; buf.paint(face, style, y0 + 0.5);
    for (let k = 0; k < n; k++) { const a = ring[k], b = ring[(k + 1) % n]; buf.quad(a.x, y0, a.y, b.x, y0, b.y, b.x, y1, b.y, a.x, y1, a.y); }
    if (type === Roof.Flat) flat(buf.paint(roof, S.Roof), ring, y1 + lifts[o / STRIDE.bld]);
    else if (type === Roof.Cone) cone(buf.paint(roof, S.Roof), ring, y1, rise);
    else {
      // Ridge along edge 0 -> 1, or along the longer side when the map does not say.
      const turn = B[o + 6] === Roof.Auto && dist(ring[0], ring[1]) + dist(ring[2], ring[3]) < dist(ring[1], ring[2]) + dist(ring[3], ring[0]);
      pitched(buf, type, turn ? [ring[1], ring[2], ring[3], ring[0]] : ring, y1, rise, roof, () => buf.paint(face, style, y0 + 0.5));
    }
  }
}
const dist = (a: P2, b: P2) => Math.hypot(a.x - b.x, a.y - b.y);

/** Flat roofs of overlapping wings at the same height would flicker through each other: raise the later ones by a hair. */
function flatLifts(sim: TileSim): Float32Array {
  const B = sim.tile.bldInfo, XZ = sim.tile.bldXZ, n = B.length / STRIDE.bld, lift = new Float32Array(n), box = new Float32Array(n * 4), g = sim.index.roof, isFlat = (o: number) => B[o + 6] === Roof.Flat || (B[o + 6] === Roof.Auto && (B[o + 4] !== Bld.House || B[o + 1] !== 4));
  for (let q = 0; q < n; q++) {
    let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity; const o = q * STRIDE.bld;
    for (let k = B[o] * 2, e = k + B[o + 1] * 2; k < e; k += 2) { x0 = Math.min(x0, XZ[k]); x1 = Math.max(x1, XZ[k]); z0 = Math.min(z0, XZ[k + 1]); z1 = Math.max(z1, XZ[k + 1]); }
    box.set([x0, z0, x1, z1], q * 4); if (!isFlat(o)) continue;
    for (let j = g.iz(z0); j <= g.iz(z1); j++) for (let c = j * g.nx + g.ix(x0), e = j * g.nx + g.ix(x1); c <= e; c++) for (let i = g.start[c]; i < g.start[c + 1]; i++) {
      const p = g.items[i], r = p / STRIDE.bld * 4;
      if (p < o && isFlat(p) && Math.abs(B[p + 2] + B[p + 3] - B[o + 2] - B[o + 3]) < 0.05 && box[r] < x1 && box[r + 2] > x0 && box[r + 1] < z1 && box[r + 3] > z0) lift[q] = Math.max(lift[q], lift[r / 4] + 0.025);
    }
  }
  return lift;
}

function flat(buf: MeshBuf, r: P2[], y: number) {
  const first = buf.nv; for (const p of r) buf.vert(p.x, y, p.y, 0, 1, 0);
  const T = Earcut.triangulate(r.flatMap(p => [p.x, p.y]));
  for (let k = 0; k < T.length; k += 3) {
    const [a, b, c] = [T[k], T[k + 1], T[k + 2]], up = (r[b].y - r[a].y) * (r[c].x - r[a].x) - (r[b].x - r[a].x) * (r[c].y - r[a].y) > 0;
    if (up) buf.tri(first + a, first + b, first + c); else buf.tri(first + a, first + c, first + b);
  }
}

function cone(buf: MeshBuf, r: P2[], y: number, rise: number) {
  let cx = 0, cz = 0; for (const p of r) { cx += p.x / r.length; cz += p.y / r.length; }
  const top = y + (rise || Math.max(2, 0.7 * dist(r[0], { x: cx, y: cz })));
  for (let k = 0; k < r.length; k++) { const a = r[k], b = r[(k + 1) % r.length]; buf.face(a.x, y, a.y, b.x, y, b.y, cx, top, cz); }
}

/** Gable, hip or shed over four corners a, b, c, d; the ridge runs along a -> b, a shed is low there. A slab with an edge that reaches over the walls. */
function pitched(buf: MeshBuf, type: Roof, [a, b, c, d]: P2[], y: number, rise: number, roof: RGB, wall: () => void) {
  const w = Math.min(dist(b, c), dist(d, a)), l = Math.min(dist(a, b), dist(c, d)); if (w < 0.5 || l < 0.5) return;
  const shed = type === Roof.Shed, h = rise || (shed ? w * 0.18 : Math.min(3.6, w * 0.38)), drop = EAVES * h / (shed ? w : w / 2), low = y - drop, out = (p: P2, q: P2, r: P2) => push(p, q, r, EAVES);
  // corners of the roof, moved out from both walls that meet there
  const A = out(d, a, b), Bq = out(a, b, c), C = out(b, c, d), D = out(c, d, a);
  const edge = (p: P2, py: number, q: P2, qy: number) => buf.quad(p.x, py - EDGE, p.y, q.x, qy - EDGE, q.y, q.x, qy, q.y, p.x, py, p.y);
  if (shed) {
    const high = y + h + drop;
    wall(); buf.quad(c.x, y, c.y, d.x, y, d.y, d.x, y + h, d.y, c.x, y + h, c.y); buf.face(b.x, y, b.y, c.x, y, c.y, c.x, y + h, c.y); buf.face(d.x, y, d.y, a.x, y, a.y, d.x, y + h, d.y);
    buf.paint(roof, S.Roof); buf.quad(A.x, low, A.y, Bq.x, low, Bq.y, C.x, high, C.y, D.x, high, D.y); buf.quad(Bq.x, low - EDGE, Bq.y, A.x, low - EDGE, A.y, D.x, high - EDGE, D.y, C.x, high - EDGE, C.y);
    edge(A, low, Bq, low); edge(Bq, low, C, high); edge(C, high, D, high); edge(D, high, A, low); return;
  }
  const top = y + h, mid = (p: P2, q: P2): P2 => ({ x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 });
  if (type === Roof.Gable) {
    const m0 = mid(d, a), m1 = mid(b, c), R0 = mid(D, A), R1 = mid(Bq, C);
    wall(); buf.face(b.x, y, b.y, c.x, y, c.y, m1.x, top, m1.y); buf.face(d.x, y, d.y, a.x, y, a.y, m0.x, top, m0.y);
    buf.paint(roof, S.Roof);
    buf.quad(A.x, low, A.y, Bq.x, low, Bq.y, R1.x, top, R1.y, R0.x, top, R0.y); buf.quad(C.x, low, C.y, D.x, low, D.y, R0.x, top, R0.y, R1.x, top, R1.y);
    buf.quad(Bq.x, low - EDGE, Bq.y, A.x, low - EDGE, A.y, R0.x, top - EDGE, R0.y, R1.x, top - EDGE, R1.y); buf.quad(D.x, low - EDGE, D.y, C.x, low - EDGE, C.y, R1.x, top - EDGE, R1.y, R0.x, top - EDGE, R0.y);
    edge(A, low, Bq, low); edge(C, low, D, low); edge(Bq, low, R1, top); edge(R1, top, C, low); edge(D, low, R0, top); edge(R0, top, A, low); return;
  }
  // The same pitch on all four sides, or a little steeper at the ends so that a ridge is left.
  const k = Math.min(0.46, w / 2 / l), m0 = mid(d, a), m1 = mid(b, c), e0 = { x: m0.x + (m1.x - m0.x) * k, y: m0.y + (m1.y - m0.y) * k }, e1 = { x: m1.x + (m0.x - m1.x) * k, y: m1.y + (m0.y - m1.y) * k };
  buf.paint(roof, S.Roof);
  buf.quad(A.x, low, A.y, Bq.x, low, Bq.y, e1.x, top, e1.y, e0.x, top, e0.y); buf.quad(C.x, low, C.y, D.x, low, D.y, e0.x, top, e0.y, e1.x, top, e1.y);
  buf.face(Bq.x, low, Bq.y, C.x, low, C.y, e1.x, top, e1.y); buf.face(D.x, low, D.y, A.x, low, A.y, e0.x, top, e0.y);
  buf.quad(A.x, low - EDGE, A.y, D.x, low - EDGE, D.y, C.x, low - EDGE, C.y, Bq.x, low - EDGE, Bq.y);
  edge(A, low, Bq, low); edge(Bq, low, C, low); edge(C, low, D, low); edge(D, low, A, low);
}
/** The corner q of p -> q -> r (counter-clockwise from above, so outside is on the right), moved out by `m` from both edges. */
function push(p: P2, q: P2, r: P2, m: number): P2 {
  const l0 = dist(p, q) || 1, l1 = dist(q, r) || 1, ax = -(q.y - p.y) / l0, az = (q.x - p.x) / l0, bx = -(r.y - q.y) / l1, bz = (r.x - q.x) / l1, k = m / Math.max(0.35, 1 + ax * bx + az * bz);
  return { x: q.x + (ax + bx) * k, y: q.y + (az + bz) * k };
}

/** Slab sides and underside, barriers on the edges, columns. The outline flags in the map close open ends and merges as well. */
export function bridges(sim: TileSim, bufs: MeshBuf[], styled: StyledBridge[]) {
  const t = sim.tile, P = t.deckPos, I = t.deckIdx, under = rgb(PAL.pier, 0.72), side = rgb(PAL.pier, 0.95), low = (p: number) => P[p + 1] - sim.terrainY(P[p], P[p + 2]) < 0.12;
  for (const d of t.deckChunks) {
    const buf = bufs[chunkBlock(d.cx, d.cz)];
    for (let n = d.i0; n < d.i0 + d.ni; n += 3) {
      const a = I[n] * 3, b = I[n + 1] * 3, c = I[n + 2] * 3, flags = t.deckSide[n / 3]; buf.paint(under, S.Plain);
      buf.tri(buf.vert(P[a], P[a + 1] - SLAB, P[a + 2], 0, -1, 0), buf.vert(P[c], P[c + 1] - SLAB, P[c + 2], 0, -1, 0), buf.vert(P[b], P[b + 1] - SLAB, P[b + 2], 0, -1, 0));
      if (flags) buf.paint(side, S.Plain);
      for (let k = 0; k < 3; k++) {
        const p = I[n + k] * 3, q = I[n + (k + 1) % 3] * 3;
        // Where the deck lies on the road it joins, a side would only show as a pale line across the lanes.
        if (!(flags >> k & 1) || (low(p) && low(q))) continue;
        buf.quad(P[p], P[p + 1] - SLAB, P[p + 2], P[q], P[q + 1] - SLAB, P[q + 2], P[q], P[q + 1], P[q + 2], P[p], P[p + 1], P[p + 2]);
      }
    }
  }
  // Outlines run counter-clockwise, so right of travel is off the bridge: the barrier overhangs like a coping.
  const E = t.deckEdges, concrete = rgb(PAL.barrier), steel = rgb(BLUE), blue = styled.filter(b => b.kind === 'blue');
  for (let o = 0; o < E.length; o += STRIDE.deckEdge)
    bufs[blockAt(E[o], E[o + 2])].paint(blue.some(b => deckOver(b, E[o] + t.x, E[o + 2] + t.z) - sim.terrainY(E[o], E[o + 2]) > 2.5) ? steel : concrete, S.Barrier).beam(E[o], E[o + 1] + BARRIER_H, E[o + 2], E[o + 3], E[o + 4] + BARRIER_H, E[o + 5], BARRIER_HALF, BARRIER_H + 0.15, 0.08);
  const C = t.piers;
  for (let o = 0; o < C.length; o += STRIDE.pier) {
    const x = C[o], z = C[o + 1], h = C[o + 4];
    // Styled bridges stand on walls of their own in the water; columns stay on the banks, where a car can touch them.
    if (sim.isWater(x, z) && styled.some(b => Math.abs(C[o + 3] - deckOver(b, x + t.x, z + t.z)) < 2)) continue;
    bufs[blockAt(x, z)].paint(rgb(PAL.pier, 0.9), S.Plain).box(x - h, C[o + 2] - 1, z - h, x + h, C[o + 3], z + h);
  }
}

/** Walls nothing else draws: barriers on the ground, and abutments that close the low end under a bridge. */
export function looseWalls(sim: TileSim, bufs: MeshBuf[]) {
  const t = sim.tile, W = t.walls, C = t.piers, onDeck = deckEdgeTest(t), concrete = rgb(PAL.barrier), stone = rgb(PAL.pier, 0.9), piers = new Set<number>(), cell = (x: number, z: number) => Math.round(z) * 4096 + Math.round(x);
  for (let o = 0; o < C.length; o += STRIDE.pier) for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) piers.add(cell(C[o] + i, C[o + 1] + j));
  for (let o = 0; o < W.length; o += STRIDE.wall) {
    const ax = W[o], az = W[o + 1], bx = W[o + 2], bz = W[o + 3], y0 = W[o + 4], y1 = W[o + 5], mx = (ax + bx) / 2, mz = (az + bz) / 2, buf = bufs[blockAt(mx, mz)];
    if (W[o + 6] === WallKind.Building) { if (!piers.has(cell(mx, mz))) buf.paint(stone, S.Plain).beam(ax, y1, az, bx, y1, bz, 0.15, y1 - y0); continue; }
    // The barrier on a deck is drawn with the deck. Close to a tile line its edge may belong to the next tile: then its height gives it away.
    if (W[o + 6] !== WallKind.Barrier || onDeck(mx, mz, y1) || (y1 - y0 > 2.05 && y1 - sim.terrainY(mx, mz) > 1.6)) continue;
    const ya = Math.min(y1, sim.terrainY(ax, az) + BARRIER_H), yb = Math.min(y1, sim.terrainY(bx, bz) + BARRIER_H);
    buf.paint(concrete, S.Barrier).beam(ax, ya, az, bx, yb, bz, BARRIER_HALF, BARRIER_H + 0.4);
  }
}

function deckEdgeTest(t: TileFile): (x: number, z: number, y1: number) => boolean {
  const E = t.deckEdges, n = E.length / STRIDE.deckEdge, grid = CsrGrid.build(0, 0, 16, TILE / 16, TILE / 16, (h, add) => { for (let k = 0; k < n; k++) h.segment(E[k * 6], E[k * 6 + 2], E[k * 6 + 3], E[k * 6 + 5], c => add(c, k)); });
  return (x, z, y1) => {
    const c = grid.iz(z) * grid.nx + grid.ix(x);
    for (let q = grid.start[c]; q < grid.start[c + 1]; q++) {
      const o = grid.items[q] * 6, dx = E[o + 3] - E[o], dz = E[o + 5] - E[o + 2], s = Math.max(0, Math.min(1, ((x - E[o]) * dx + (z - E[o + 2]) * dz) / (dx * dx + dz * dz || 1)));
      if (Math.hypot(x - E[o] - dx * s, z - E[o + 2] - dz * s) < 0.4 && Math.abs(E[o + 1] + (E[o + 4] - E[o + 1]) * s + 1.1 - y1) < 1.5) return true;
    }
    return false;
  };
}

/** Playground, shelter, pylon, fence, mailbox, parked car: whatever makes a real place recognisable. */
export function solids(t: TileFile, bufs: MeshBuf[]) {
  const B = t.solids;
  for (let o = 0; o < B.length; o += STRIDE.solid) {
    const [shape, x, y, z, yaw, sx, sy, sz, colour] = B.subarray(o, o + STRIDE.solid), beam = shape === Solid.Beam, buf = bufs[blockAt(beam ? (x + sx) / 2 : x, beam ? (z + sz) / 2 : z)].paint(rgb(colour), S.Plain);
    if (beam) { buf.bar([x, y, z], [sx, sy, sz], yaw / 2); continue; }
    // yaw turns like three's rotation.y: local x goes to (cos, -sin), local z to (sin, cos)
    const c = Math.cos(yaw), s = Math.sin(yaw), at = (u: number, v: number): [number, number] => [x + u * c + v * s, z - u * s + v * c], hx = sx / 2, hz = sz / 2;
    if (shape === Solid.Box) {
      const q = [at(-hx, hz), at(hx, hz), at(hx, -hz), at(-hx, -hz)];
      for (let k = 0; k < 4; k++) { const [ax, az] = q[k], [bx, bz] = q[(k + 1) % 4]; buf.quad(ax, y, az, bx, y, bz, bx, y + sy, bz, ax, y + sy, az); }
      buf.quad(q[0][0], y + sy, q[0][1], q[1][0], y + sy, q[1][1], q[2][0], y + sy, q[2][1], q[3][0], y + sy, q[3][1]);
      buf.quad(q[3][0], y, q[3][1], q[2][0], y, q[2][1], q[1][0], y, q[1][1], q[0][0], y, q[0][1]);
      continue;
    }
    // Rings of a lathe: straight for a cylinder, round for a ball.
    const n = Math.max(sx, sz) > 1.5 ? 12 : 7, rows = shape === Solid.Ball ? [0, 0.15, 0.5, 0.85, 1] : [0, 1], first = buf.nv;
    for (const f of rows) {
      const r = shape === Solid.Ball ? 2 * Math.sqrt(f * (1 - f)) : 1;
      for (let k = 0; k <= n; k++) { const a = k / n * 2 * Math.PI, u = Math.cos(a), v = Math.sin(a), [px, pz] = at(u * hx * r, v * hz * r), up = shape === Solid.Ball ? 2 * f - 1 : 0; buf.vert(px, y + sy * f, pz, (u * c + v * s) * r, up, (v * c - u * s) * r); }
    }
    for (let j = 0; j + 1 < rows.length; j++) for (let k = 0; k < n; k++) { const a = first + j * (n + 1) + k, b = a + n + 1; buf.tri(a, b, b + 1); buf.tri(a, b + 1, a + 1); }
    if (shape === Solid.Cylinder) { const m = buf.vert(x, y + sy, z, 0, 1, 0); for (let k = 0; k <= n; k++) { const a = k / n * 2 * Math.PI, [px, pz] = at(Math.cos(a) * hx, Math.sin(a) * hz); buf.vert(px, y + sy, pz, 0, 1, 0); if (k) buf.tri(m, m + k + 1, m + k); } }
  }
}
