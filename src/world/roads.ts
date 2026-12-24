/** Finds the nearest road centreline among a million points. */
import type { NearestRoad, RoadEdge } from '../contracts';
import { CsrGrid } from './csr';
import type { WorldFile } from './mapFile';

const ROAD_CELL = 48;

export class RoadIndex {
  private readonly pts: Float32Array;
  private readonly edges: RoadEdge[];
  /** which edge point k belongs to; segment k runs from point k to k + 1 */ private readonly edgeOf: Uint32Array;
  private readonly grid: CsrGrid;

  constructor(world: WorldFile) {
    const P = this.pts = world.pts, edges = this.edges = world.graph.edges, n = P.length / 3, of = this.edgeOf = new Uint32Array(n);
    let x0 = 0, x1 = 1, z0 = 0, z1 = 1;
    for (let k = 0; k < P.length; k += 3) { if (P[k] < x0) x0 = P[k]; else if (P[k] > x1) x1 = P[k]; if (P[k + 2] < z0) z0 = P[k + 2]; else if (P[k + 2] > z1) z1 = P[k + 2]; }
    for (let e = 0, k = 0; e < edges.length; e++) for (const end = k + edges[e].pts.length / 3; k < end; k++) of[k] = e;
    this.grid = CsrGrid.build(x0, z0, ROAD_CELL, Math.ceil((x1 - x0) / ROAD_CELL), Math.ceil((z1 - z0) / ROAD_CELL), (g, add) => {
      let id = 0; const put = (c: number) => add(c, id);
      for (let k = 0; k + 1 < n; k++) {
        if (of[k] !== of[k + 1]) continue;
        const o = k * 3, a = g.iz(P[o + 2]) * g.nx + g.ix(P[o]), b = g.iz(P[o + 5]) * g.nx + g.ix(P[o + 3]); id = k;
        if (a === b) add(a, k); else g.segment(P[o], P[o + 2], P[o + 3], P[o + 5], put);
      }
    });
  }

  nearest(x: number, y: number, z: number, maxDist: number, filter?: (e: RoadEdge) => boolean): NearestRoad | null {
    const g = this.grid, P = this.pts, of = this.edgeOf, edges = this.edges, ci = Math.floor((x - g.x0) / ROAD_CELL), cj = Math.floor((z - g.z0) / ROAD_CELL);
    let best = Infinity, bk = -1, bt = 0, bd = 0;
    for (let r = 0; ; r++) {
      // Anything in ring r is at least this far away.
      const reach = (r - 1) * ROAD_CELL;
      if (!(reach <= maxDist && reach <= best)) break;
      if (ci - r < 0 && cj - r < 0 && ci + r >= g.nx && cj + r >= g.nz) break;
      for (let j = Math.max(0, cj - r), j1 = Math.min(g.nz - 1, cj + r); j <= j1; j++) {
        const step = j === cj - r || j === cj + r || r === 0 ? 1 : 2 * r;
        for (let i = ci - r; i <= ci + r; i += step) {
          if (i < 0 || i >= g.nx) continue;
          const c = j * g.nx + i;
          for (let q = g.start[c], e = g.start[c + 1]; q < e; q++) {
            const k = g.items[q]; if (filter && !filter(edges[of[k]])) continue;
            const p = k * 3, ax = P[p], az = P[p + 2], dx = P[p + 3] - ax, dz = P[p + 5] - az, l2 = dx * dx + dz * dz;
            let t = l2 > 0 ? ((x - ax) * dx + (z - az) * dz) / l2 : 0;
            if (t < 0) t = 0; else if (t > 1) t = 1;
            const ex = x - ax - dx * t, ez = z - az - dz * t, d = Math.sqrt(ex * ex + ez * ez);
            if (d > maxDist || d >= best) continue;
            const dy = Math.abs(y - (P[p + 1] + (P[p + 4] - P[p + 1]) * t));
            const score = dy > 4 ? d + 50 + (dy - 4) * 10 : d + dy * 0.1; // the other level of an overpass is a last resort
            if (score < best) { best = score; bk = k; bt = t; bd = d; }
          }
        }
      }
    }
    if (bk < 0) return null;
    const edge = of[bk], p = bk * 3, dx = P[p + 3] - P[p], dy = P[p + 4] - P[p + 1], dz = P[p + 5] - P[p + 2]; let s = bt * Math.hypot(dx, dy, dz);
    for (let q = p - 3; q >= 0 && of[q / 3] === edge; q -= 3) s += Math.hypot(P[q + 3] - P[q], P[q + 4] - P[q + 1], P[q + 5] - P[q + 2]);
    return { edge, dist: bd, s, x: P[p] + dx * bt, y: P[p + 1] + dy * bt, z: P[p + 2] + dz * bt, yaw: Math.atan2(-dx, -dz) };
  }
}
