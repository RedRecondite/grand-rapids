/** Everything that stands up: buildings, the sides and undersides of bridges, barriers, piers. One mesh per tile. */
import * as THREE from 'three';
import { WallKind } from '../contracts';
import { PAL } from '../view/palette';
import { CsrGrid } from './csr';
import { S, type Materials } from './materials';
import { Bld, STRIDE, type MapFile } from './mapFile';
import { MeshBuf, rgb } from './meshBuf';
import type { Tiles } from './tiles';
import { weldDeck, type MapWorldSim } from './worldSim';
import { BLUE, dressBridges, onBridge, SLAB, type RiverBridge } from './bridgeStyles';

const BARRIER_H = 0.9, BARRIER_HALF = 0.16;

export class StructureBuilder {
  private readonly bufs = new Map<number, MeshBuf>();
  constructor(private readonly tiles: Tiles, private readonly sim: MapWorldSim, private readonly river: RiverBridge[]) {}

  private buf(x: number, z: number): MeshBuf {
    const t = this.tiles.index(x, z);
    let b = this.bufs.get(t);
    if (!b) this.bufs.set(t, b = new MeshBuf(true));
    return b;
  }

  buildings(from: number, to: number) {
    const { bldXZ: XZ, bldInfo: B } = this.sim.map;
    const wall = [PAL.house, PAL.commercial, PAL.industrial, PAL.tower, PAL.landmark], style = [S.House, S.Office, S.Industrial, S.Office, S.Office];
    for (let q = from; q < to; q++) {
      const o = q * STRIDE.bld, v0 = B[o], n = B[o + 1], y0 = B[o + 2], y1 = y0 + B[o + 3], kind = B[o + 4], seed = B[o + 5];
      const ring: THREE.Vector2[] = [];
      let area = 0;
      for (let k = 0; k < n; k++) {
        const a = (v0 + k) * 2, b = (v0 + (k + 1) % n) * 2;
        area += XZ[a + 1] * XZ[b] - XZ[a] * XZ[b + 1];
        ring.push(new THREE.Vector2(XZ[a], XZ[a + 1]));
      }
      if (area < 0) ring.reverse();
      const buf = this.buf(ring[0].x, ring[0].y), c = rgb(wall[kind] ?? PAL.commercial, 0.86 + 0.2 * seed);
      // A little warm/cool drift between neighbours keeps rows of boxes readable.
      const warm = (seed * 7.13 % 1 - 0.5) * 16, tint = [Math.min(255, c[0] + warm), c[1], Math.min(255, c[2] - warm)] as const;
      buf.paint(tint, style[kind] ?? S.Office, y0 + 0.5);
      for (let k = 0; k < n; k++) {
        const a = ring[k], b = ring[(k + 1) % n];
        buf.quad(a.x, y0, a.y, b.x, y0, b.y, b.x, y1, b.y, a.x, y1, a.y);
      }
      const roof = kind === Bld.House ? rgb([0x8a7f78, 0x77736f, 0x94877a, 0x6f7678][Math.floor(seed * 3.999)]) : rgb(PAL.commercial, 0.8 + 0.14 * seed);
      buf.paint(roof, S.Roof);
      if (kind === Bld.House && n === 4) { hipRoof(buf, ring, y1); continue; }
      const first = buf.nv;
      for (const p of ring) buf.vert(p.x, y1, p.y, 0, 1, 0);
      // ShapeUtils works in x,y with y up; ours is x,z with z down the page, so its triangles come out flipped.
      for (const [a, b, d] of THREE.ShapeUtils.triangulateShape(ring, [])) {
        const up = (ring[b].y - ring[a].y) * (ring[d].x - ring[a].x) - (ring[b].x - ring[a].x) * (ring[d].y - ring[a].y) > 0;
        if (up) buf.tri(first + a, first + b, first + d); else buf.tri(first + a, first + d, first + b);
      }
    }
  }

  /** Slab sides and underside. Sides follow the mesh outline, so open ends and merges are closed as well. */
  bridges() {
    const map = this.sim.map, P = map.deckPos, I = map.deckIdx, weld = weldDeck(map), n = P.length / 3, edges = new Map<number, number>();
    const key = (a: number, b: number) => weld[a] * n + weld[b], under = rgb(PAL.pier, 0.72), side = rgb(PAL.pier, 0.95);
    for (let t = 0; t < I.length; t += 3) for (let k = 0; k < 3; k++) { const e = key(I[t + k], I[t + (k + 1) % 3]); edges.set(e, (edges.get(e) ?? 0) + 1); }
    for (let t = 0; t < I.length; t += 3) {
      const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3, buf = this.buf((P[a] + P[b] + P[c]) / 3, (P[a + 2] + P[b + 2] + P[c + 2]) / 3);
      buf.paint(under, S.Plain);
      const v = [a, c, b].map(p => buf.vert(P[p], P[p + 1] - SLAB, P[p + 2], 0, -1, 0));
      buf.tri(v[0], v[1], v[2]);
      buf.paint(side, S.Plain);
      for (let k = 0; k < 3; k++) {
        const u = I[t + k], w = I[t + (k + 1) % 3], p = u * 3, q = w * 3;
        if (edges.has(key(w, u))) continue;
        // Where the deck lies on the road it joins, a side would only show as a pale line across the lanes.
        if (P[p + 1] - this.sim.terrainY(P[p], P[p + 2]) < 0.12 && P[q + 1] - this.sim.terrainY(P[q], P[q + 2]) < 0.12) continue;
        buf.quad(P[p], P[p + 1] - SLAB, P[p + 2], P[q], P[q + 1] - SLAB, P[q + 2], P[q], P[q + 1], P[q + 2], P[p], P[p + 1], P[p + 2]);
      }
    }
    // Outlines run counter-clockwise, so right of travel is off the bridge: the barrier overhangs like a coping.
    const E = map.deckEdges, concrete = rgb(PAL.barrier);
    const blue = this.river.filter(b => b.kind === 'blue'), steel = rgb(BLUE);
    for (let o = 0; o < E.length; o += STRIDE.deckEdge)
      this.buf(E[o], E[o + 2]).paint(blue.some(b => onBridge(b, E[o], E[o + 2])) ? steel : concrete, S.Barrier).beam(E[o], E[o + 1] + BARRIER_H, E[o + 2], E[o + 3], E[o + 4] + BARRIER_H, E[o + 5], BARRIER_HALF, BARRIER_H + 0.15, 0.08);
    const C = map.piers;
    for (let o = 0; o < C.length; o += STRIDE.pier) {
      const x = C[o], z = C[o + 1], h = C[o + 4];
      // these stand on walls of their own; columns stay on the banks, where a car can touch them
      if (this.river.some(b => C[o + 2] < b.water + 0.2 && Math.abs(C[o + 3] - b.deck((x - b.x) * b.dx + (z - b.z) * b.dz)) < 2 && onBridge(b, x, z))) continue;
      this.buf(x, z).paint(rgb(PAL.pier, 0.9), S.Plain).box(x - h, C[o + 2] - 1, z - h, x + h, C[o + 3], z + h);
    }
    dressBridges(this.river, this.sim, (x, z) => this.buf(x, z));
  }

  /** Walls nothing else draws: barriers on the ground, and abutments that close the low end under a bridge. */
  looseWalls() {
    const map = this.sim.map, W = map.walls, onDeck = deckEdgeTest(map), concrete = rgb(PAL.barrier), C = map.piers;
    const piers = new Set<string>(), cell = (x: number, z: number) => `${Math.round(x)},${Math.round(z)}`;
    for (let o = 0; o < C.length; o += STRIDE.pier) for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) piers.add(cell(C[o] + i, C[o + 1] + j));
    for (let o = 0; o < W.length; o += STRIDE.wall) {
      const ax = W[o], az = W[o + 1], bx = W[o + 2], bz = W[o + 3], y1 = W[o + 5];
      if (W[o + 6] === WallKind.Building) {
        if (!piers.has(cell((ax + bx) / 2, (az + bz) / 2))) this.buf(ax, az).paint(rgb(PAL.pier, 0.9), S.Plain).beam(ax, y1, az, bx, y1, bz, 0.15, y1 - W[o + 4]);
        continue;
      }
      if (W[o + 6] !== WallKind.Barrier || onDeck((ax + bx) / 2, (az + bz) / 2, y1)) continue;
      const ya = Math.min(y1, this.sim.terrainY(ax, az) + BARRIER_H), yb = Math.min(y1, this.sim.terrainY(bx, bz) + BARRIER_H);
      this.buf(ax, az).paint(concrete, S.Barrier).beam(ax, ya, az, bx, yb, bz, BARRIER_HALF, BARRIER_H + 0.4);
    }
  }

  finish(mats: Materials) {
    this.bufs.forEach((buf, t) => {
      const m = new THREE.Mesh(buf.geometry(), mats.structure);
      m.castShadow = m.receiveShadow = true; m.name = 'structures';
      this.tiles.at(t).group.add(m);
    });
  }
}

function deckEdgeTest(map: MapFile): (x: number, z: number, y1: number) => boolean {
  const E = map.deckEdges, n = E.length / STRIDE.deckEdge, g = map.grid, cell = 16;
  const grid = new CsrGrid(g.x0, g.z0, cell, Math.ceil(g.nx * g.cell / cell), Math.ceil(g.nz * g.cell / cell), (h, add) => {
    for (let k = 0; k < n; k++) h.segment(E[k * 6], E[k * 6 + 2], E[k * 6 + 3], E[k * 6 + 5], c => add(c, k));
  });
  return (x, z, y1) => {
    const c = grid.iz(z) * grid.nx + grid.ix(x);
    for (let q = grid.start[c]; q < grid.start[c + 1]; q++) {
      const o = grid.items[q] * 6, dx = E[o + 3] - E[o], dz = E[o + 5] - E[o + 2], t = Math.max(0, Math.min(1, ((x - E[o]) * dx + (z - E[o + 2]) * dz) / (dx * dx + dz * dz || 1)));
      if (Math.hypot(x - E[o] - dx * t, z - E[o + 2] - dz * t) < 0.4 && Math.abs(E[o + 1] + (E[o + 4] - E[o + 1]) * t + 1.1 - y1) < 1.5) return true;
    }
    return false;
  };
}

/** Hipped roof on a four-cornered house, ridge along the longer side. Ring is counter-clockwise from above. */
function hipRoof(buf: MeshBuf, r: THREE.Vector2[], y: number) {
  const long = r[0].distanceTo(r[1]) + r[2].distanceTo(r[3]) >= r[1].distanceTo(r[2]) + r[3].distanceTo(r[0]);
  const [a, b, c, d] = long ? r : [r[1], r[2], r[3], r[0]];
  const w = Math.min(b.distanceTo(c), d.distanceTo(a)), l = a.distanceTo(b), top = y + Math.min(3.6, w * 0.38), k = Math.min(0.42, w * 0.35 / Math.max(l, 1));
  const m0x = (a.x + d.x) / 2, m0z = (a.y + d.y) / 2, m1x = (b.x + c.x) / 2, m1z = (b.y + c.y) / 2;
  const e0x = m0x + (m1x - m0x) * k, e0z = m0z + (m1z - m0z) * k, e1x = m1x + (m0x - m1x) * k, e1z = m1z + (m0z - m1z) * k;
  buf.quad(a.x, y, a.y, b.x, y, b.y, e1x, top, e1z, e0x, top, e0z);
  buf.quad(c.x, y, c.y, d.x, y, d.y, e0x, top, e0z, e1x, top, e1z);
  buf.quad(b.x, y, b.y, c.x, y, c.y, e1x, top, e1z, e1x, top, e1z);
  buf.quad(d.x, y, d.y, a.x, y, a.y, e0x, top, e0z, e0x, top, e0z);
}
