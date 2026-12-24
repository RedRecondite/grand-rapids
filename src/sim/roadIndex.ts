/**
 * Which roads are near here? A coarse grid over the road graph, shared by traffic, the maps and everything else that may not look at all 60,000 edges.
 * Heights play no part: ask WorldSim.nearestRoad for the road under a car.
 */
import type { NearestRoad, RoadEdge, RoadGraph } from '../contracts';

const CELL = 256;

export class RoadIndex {
  /** minX, minZ, maxX, maxZ of every edge */ readonly box: Float32Array;
  private readonly x0: number; private readonly z0: number; private readonly nx: number; private readonly nz: number;
  private readonly start: Int32Array; private readonly items: Int32Array;
  private readonly seen: Int32Array; private stamp = 0;

  constructor(private readonly graph: RoadGraph) {
    const E = graph.edges, box = this.box = new Float32Array(E.length * 4); let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
    for (let i = 0; i < E.length; i++) {
      const P = E[i].pts; let ax = P[0], az = P[2], bx = ax, bz = az;
      for (let k = 3; k < P.length; k += 3) { const x = P[k], z = P[k + 2]; if (x < ax) ax = x; else if (x > bx) bx = x; if (z < az) az = z; else if (z > bz) bz = z; }
      box[i * 4] = ax; box[i * 4 + 1] = az; box[i * 4 + 2] = bx; box[i * 4 + 3] = bz;
      x0 = Math.min(x0, ax); z0 = Math.min(z0, az); x1 = Math.max(x1, bx); z1 = Math.max(z1, bz);
    }
    if (!E.length) x0 = z0 = x1 = z1 = 0;
    this.x0 = x0; this.z0 = z0; this.nx = Math.floor((x1 - x0) / CELL) + 1; this.nz = Math.floor((z1 - z0) / CELL) + 1;
    const n = this.nx * this.nz, last = new Int32Array(n).fill(-1), start = this.start = new Int32Array(n + 1);
    this.each((c, e) => { if (last[c] !== e) { last[c] = e; start[c + 1]++; } });
    for (let c = 0; c < n; c++) start[c + 1] += start[c];
    const at = start.slice(), items = this.items = new Int32Array(start[n]); last.fill(-1);
    this.each((c, e) => { if (last[c] !== e) { last[c] = e; items[at[c]++] = e; } });
    this.seen = new Int32Array(E.length);
  }
  /** Every cell an edge runs through. The points are close together, so the box of each piece will do. */
  private each(add: (cell: number, edge: number) => void) {
    const { x0, z0, nx } = this, E = this.graph.edges;
    for (let e = 0; e < E.length; e++) {
      const P = E[e].pts; let i = Math.floor((P[0] - x0) / CELL), j = Math.floor((P[2] - z0) / CELL); add(j * nx + i, e);
      for (let k = 3; k < P.length; k += 3) {
        const i1 = Math.floor((P[k] - x0) / CELL), j1 = Math.floor((P[k + 2] - z0) / CELL); if (i1 === i && j1 === j) continue;
        for (let b = Math.min(j, j1); b <= Math.max(j, j1); b++) for (let a = Math.min(i, i1); a <= Math.max(i, i1); a++) add(b * nx + a, e);
        i = i1; j = j1;
      }
    }
  }

  /** Calls `visit` once for every edge whose box touches this one. Not to be nested. */
  query(minX: number, minZ: number, maxX: number, maxZ: number, visit: (edge: number) => void): void {
    const { box, seen, nx, items, start } = this, mark = ++this.stamp;
    const i0 = Math.max(0, Math.floor((minX - this.x0) / CELL)), i1 = Math.min(nx - 1, Math.floor((maxX - this.x0) / CELL)), j0 = Math.max(0, Math.floor((minZ - this.z0) / CELL)), j1 = Math.min(this.nz - 1, Math.floor((maxZ - this.z0) / CELL));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) for (let q = start[j * nx + i], end = start[j * nx + i + 1]; q < end; q++) {
      const e = items[q]; if (seen[e] === mark) continue; seen[e] = mark; const o = e * 4;
      if (box[o] <= maxX && box[o + 2] >= minX && box[o + 1] <= maxZ && box[o + 3] >= minZ) visit(e);
    }
  }

  /** The nearest road in plan view, or null. For a finger on a map, which has no height. */
  nearest(x: number, z: number, maxDist: number, filter?: (e: RoadEdge) => boolean): NearestRoad | null {
    for (let r = Math.min(CELL, maxDist); ; r = Math.min(r * 3, maxDist)) {
      let best = r * r, edge = -1, at = 0, bt = 0;
      this.query(x - r, z - r, x + r, z + r, e => {
        const E = this.graph.edges[e], P = E.pts; if (filter && !filter(E)) return;
        for (let k = 0; k + 3 < P.length; k += 3) {
          const dx = P[k + 3] - P[k], dz = P[k + 5] - P[k + 2], t = Math.max(0, Math.min(1, ((x - P[k]) * dx + (z - P[k + 2]) * dz) / (dx * dx + dz * dz || 1))), ex = x - P[k] - dx * t, ez = z - P[k + 2] - dz * t, d = ex * ex + ez * ez;
          if (d < best) { best = d; edge = e; at = k; bt = t; }
        }
      });
      if (edge >= 0) {
        const P = this.graph.edges[edge].pts, dx = P[at + 3] - P[at], dz = P[at + 5] - P[at + 2]; let s = Math.hypot(dx, dz) * bt;
        for (let k = 0; k < at; k += 3) s += Math.hypot(P[k + 3] - P[k], P[k + 5] - P[k + 2]);
        return { edge, dist: Math.sqrt(best), s, x: P[at] + dx * bt, y: P[at + 1] + (P[at + 4] - P[at + 1]) * bt, z: P[at + 2] + dz * bt, yaw: Math.atan2(-dx, -dz) };
      }
      if (r >= maxDist) return null;
    }
  }
}

const cache = new WeakMap<RoadGraph, RoadIndex>();
export function roadIndex(g: RoadGraph): RoadIndex { let i = cache.get(g); if (!i) cache.set(g, i = new RoadIndex(g)); return i; }
