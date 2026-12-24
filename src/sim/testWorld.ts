/**
 * Tiny synthetic city used by unit tests and by `?world=test`: a flat grid of streets (blocks of 120 m), one
 * building per block, one long bridge deck over a street, and a rolling hill at z > 600. Implements WorldSim.
 */
import { Surface, WallKind, type GroundHit, type NearestRoad, type RoadEdge, type RoadGraph, type RoadNode, type Wall, type WorldSim } from '../contracts';

const N = 12, BLOCK = 120, HALF = (N * BLOCK) / 2, W = 18;

export class TestWorld implements WorldSim {
  readonly bounds = { minX: -HALF - 200, maxX: HALF + 200, minZ: -HALF - 200, maxZ: HALF + 200 };
  readonly graph: RoadGraph;
  readonly walls: Wall[] = [];

  constructor() {
    const nodes: RoadNode[] = [], edges: RoadEdge[] = [];
    for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) { const x = i * BLOCK - HALF, z = j * BLOCK - HALF; nodes.push({ x, y: this.h(x, z), z, edges: [], signal: (i + j) % 3 === 0 }); }
    const link = (a: number, b: number, name: string, oneway: boolean, lanes: number) => {
      const A = nodes[a], B = nodes[b], n = 15, pts = new Float32Array((n + 1) * 3);
      for (let k = 0; k <= n; k++) { const x = A.x + (B.x - A.x) * k / n, z = A.z + (B.z - A.z) * k / n; pts.set([x, this.h(x, z), z], k * 3); }
      A.edges.push(edges.length); B.edges.push(edges.length);
      edges.push({ a, b, pts, len: BLOCK, width: W, lanes, oneway, cls: lanes > 2 ? 'primary' : 'residential', name, speed: 13, deck: false });
    };
    for (let j = 0; j <= N; j++) for (let i = 0; i < N; i++) { const a = j * (N + 1) + i; j % 4 === 1 ? link(a + 1, a, `${j} Street`, true, 2) : link(a, a + 1, `${j} Street`, false, j % 3 === 0 ? 4 : 2); }
    for (let i = 0; i <= N; i++) for (let j = 0; j < N; j++) { const a = j * (N + 1) + i; link(a, a + N + 1, `${i} Avenue`, false, i % 3 === 0 ? 4 : 2); }
    this.graph = { nodes, edges };
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const x0 = i * BLOCK - HALF + 16, x1 = x0 + BLOCK - 32, z0 = j * BLOCK - HALF + 16, z1 = z0 + BLOCK - 32;
      const P = [x0, z0, x0, z1, x1, z1, x1, z0], y1 = 20 + ((i * 7 + j * 13) % 5) * 8;
      for (let k = 0; k < 4; k++) this.walls.push({ ax: P[k * 2], az: P[k * 2 + 1], bx: P[(k * 2 + 2) % 8], bz: P[(k * 2 + 3) % 8], y0: -5, y1: y1 + 20, kind: WallKind.Building });
    }
  }
  /** base ground height */
  h(_x: number, z: number) { return z > 200 ? 6 * (1 - Math.cos((z - 200) / 60)) : 0; }
  private onRoad(x: number, z: number) {
    const f = (v: number) => { const m = ((v + HALF) % BLOCK + BLOCK) % BLOCK; return Math.min(m, BLOCK - m); };
    return Math.min(f(x), f(z)) < W / 2;
  }
  edgeDistance(x: number, z: number) { const b = this.bounds; return Math.min(x - b.minX, b.maxX - x, z - b.minZ, b.maxZ - z); }
  loaded() { return true; }
  groundAt(x: number, z: number, _yRef: number, out: GroundHit) {
    const b = this.bounds; if (x < b.minX || x > b.maxX || z < b.minZ || z > b.maxZ) return false;
    const e = 0.5, dz = (this.h(x, z + e) - this.h(x, z - e)) / (2 * e), l = Math.hypot(1, dz);
    out.y = this.h(x, z); out.nx = 0; out.ny = 1 / l; out.nz = -dz / l; out.surface = this.onRoad(x, z) ? Surface.Road : Surface.Sidewalk;
    return true;
  }
  wallsNear(minX: number, minZ: number, maxX: number, maxZ: number, visit: (w: Wall) => void) {
    for (const w of this.walls) if (Math.max(w.ax, w.bx) >= minX && Math.min(w.ax, w.bx) <= maxX && Math.max(w.az, w.bz) >= minZ && Math.min(w.az, w.bz) <= maxZ) visit(w);
  }
  nearestRoad(x: number, y: number, z: number, maxDist: number, filter?: (e: RoadEdge) => boolean): NearestRoad | null {
    let best: NearestRoad | null = null, bd = maxDist;
    this.graph.edges.forEach((e, edge) => {
      if (filter && !filter(e)) return;
      const A = this.graph.nodes[e.a], B = this.graph.nodes[e.b], dx = B.x - A.x, dz = B.z - A.z;
      const t = Math.max(0, Math.min(1, ((x - A.x) * dx + (z - A.z) * dz) / (dx * dx + dz * dz)));
      const px = A.x + dx * t, pz = A.z + dz * t, d = Math.hypot(x - px, z - pz);
      if (d < bd) { bd = d; best = { edge, dist: d, s: t * e.len, x: px, y: this.h(px, pz), z: pz, yaw: Math.atan2(-dx, -dz) }; }
    });
    return best;
  }
}
