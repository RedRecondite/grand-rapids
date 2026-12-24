/** The edge of the playable area: how far it is, and the invisible wall just inside it. */
import { WallKind, type Wall } from '../contracts';
import { CsrGrid } from './csr';
import type { Bounds } from './mapFile';

/** Distance from the edge to the invisible wall that keeps cars inside. */
const INSET = 8;
/** Up to here distances are exact; beyond, any value above it will do. */
const EXACT = 500, FAR = 1000;
const GRID = 128, HALF = GRID * Math.SQRT1_2, MARGIN = EXACT + HALF;

export class Edge {
  /** ring edges as ax, az, bx, bz */ private readonly seg: Float64Array;
  /** per cell: distance from its middle to the edge (Infinity = far), whether its middle is inside, and the edges that can be the nearest to a point in it */
  private readonly d: Float32Array; private readonly inside: Uint8Array; private readonly near: CsrGrid;
  private readonly walls: Wall[] = []; private readonly wallGrid: CsrGrid; private readonly seen: Uint32Array; private query = 0;

  constructor(rings: number[][], b: Bounds) {
    const S: number[] = [];
    for (const r of rings) { for (let k = 0; k < r.length; k += 2) S.push(r[k], r[k + 1], r[(k + 2) % r.length], r[(k + 3) % r.length]); this.fence(r); }
    const seg = this.seg = Float64Array.from(S), x0 = b.minX - MARGIN, z0 = b.minZ - MARGIN, nx = Math.ceil((b.maxX - b.minX + 2 * MARGIN) / GRID), nz = Math.ceil((b.maxZ - b.minZ + 2 * MARGIN) / GRID);
    const d = this.d = new Float32Array(nx * nz).fill(Infinity), inside = this.inside = new Uint8Array(nx * nz), reach = MARGIN + 2 * HALF;
    const around = (g: CsrGrid, s: number, f: (cell: number, dist: number) => void) => {
      const i0 = g.ix(Math.min(seg[s], seg[s + 2]) - reach), i1 = g.ix(Math.max(seg[s], seg[s + 2]) + reach), j0 = g.iz(Math.min(seg[s + 1], seg[s + 3]) - reach), j1 = g.iz(Math.max(seg[s + 1], seg[s + 3]) + reach);
      for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) f(j * nx + i, this.dist(s, x0 + (i + 0.5) * GRID, z0 + (j + 0.5) * GRID));
    };
    let first = true;
    this.near = CsrGrid.build(x0, z0, GRID, nx, nz, (g, add) => {
      if (first) for (let s = 0; s < seg.length; s += 4) around(g, s, (c, q) => { if (q < d[c]) d[c] = q; });
      first = false;
      for (let s = 0; s < seg.length; s += 4) around(g, s, (c, q) => { if (d[c] <= MARGIN && q <= d[c] + 2 * HALF) add(c, s); });
    });
    const xs: number[] = [];
    for (let j = 0; j < nz; j++) {
      const z = z0 + (j + 0.5) * GRID; xs.length = 0;
      for (let s = 0; s < seg.length; s += 4) if (seg[s + 1] > z !== seg[s + 3] > z) xs.push(seg[s] + (seg[s + 2] - seg[s]) * (z - seg[s + 1]) / (seg[s + 3] - seg[s + 1]));
      xs.sort((p, q) => p - q);
      for (let k = 0; k + 1 < xs.length; k += 2) for (let i = Math.max(0, Math.ceil((xs[k] - x0) / GRID - 0.5)); i < nx && x0 + (i + 0.5) * GRID < xs[k + 1]; i++) inside[j * nx + i] = 1;
    }
    this.seen = new Uint32Array(this.walls.length);
    this.wallGrid = CsrGrid.build(x0, z0, GRID, nx, nz, (g, add) => this.walls.forEach((w, i) => g.segment(w.ax, w.az, w.bx, w.bz, c => add(c, i))));
  }

  /** The ring moved inwards. Rings run counter-clockwise, so inside is on the left. */
  private fence(r: number[]) {
    const n = r.length / 2, P: number[] = [], dir = (k: number) => { const a = (k + n) % n * 2, b = (k + 1) % n * 2, x = r[b] - r[a], z = r[b + 1] - r[a + 1], l = Math.hypot(x, z) || 1; return [z / l, -x / l]; };
    for (let k = 0; k < n; k++) { const [ax, az] = dir(k - 1), [bx, bz] = dir(k), m = INSET / Math.max(0.25, 1 + ax * bx + az * bz); P.push(r[k * 2] + (ax + bx) * m, r[k * 2 + 1] + (az + bz) * m); }
    for (let k = 0; k < n; k++) { const q = (k + 1) % n; this.walls.push({ ax: P[k * 2], az: P[k * 2 + 1], bx: P[q * 2], bz: P[q * 2 + 1], y0: -1e4, y1: 1e4, kind: WallKind.Boundary, ends: 0, solid: false }); }
  }

  private dist(s: number, x: number, z: number): number {
    const S = this.seg, ax = S[s], az = S[s + 1], dx = S[s + 2] - ax, dz = S[s + 3] - az, l = dx * dx + dz * dz;
    let t = l > 0 ? ((x - ax) * dx + (z - az) * dz) / l : 0; if (t < 0) t = 0; else if (t > 1) t = 1;
    const ex = x - ax - dx * t, ez = z - az - dz * t; return Math.sqrt(ex * ex + ez * ez);
  }

  /** Positive inside. Exact within 500 m of the edge, 1000 or -1000 far from it. */
  distance(x: number, z: number): number {
    const g = this.near, i = Math.floor((x - g.x0) / GRID), j = Math.floor((z - g.z0) / GRID); if (!(i >= 0 && j >= 0 && i < g.nx && j < g.nz)) return -FAR;
    const c = j * g.nx + i; let inside = this.inside[c] === 1; if (this.d[c] > MARGIN) return inside ? FAR : -FAR;
    const S = this.seg, mx = g.x0 + (i + 0.5) * GRID, mz = g.z0 + (j + 0.5) * GRID, ux = x - mx, uz = z - mz; let best = Infinity;
    for (let q = g.start[c], e = g.start[c + 1]; q < e; q++) {
      const s = g.items[q], d = this.dist(s, x, z); if (d < best) best = d;
      // Every edge crossed on the way from the middle of the cell to the point changes sides.
      const ax = S[s], az = S[s + 1], bx = S[s + 2], bz = S[s + 3];
      if (ux * (az - mz) - uz * (ax - mx) > 0 !== ux * (bz - mz) - uz * (bx - mx) > 0 && (bx - ax) * (mz - az) - (bz - az) * (mx - ax) > 0 !== (bx - ax) * (z - az) - (bz - az) * (x - ax) > 0) inside = !inside;
    }
    return inside ? best : -best;
  }

  wallsNear(minX: number, minZ: number, maxX: number, maxZ: number, visit: (w: Wall) => void): void {
    const g = this.wallGrid, i0 = g.ix(minX), i1 = g.ix(maxX), j0 = g.iz(minZ), j1 = g.iz(maxZ), stamp = this.query = (this.query + 1) >>> 0;
    for (let j = j0; j <= j1; j++) for (let c = j * g.nx + i0, ce = j * g.nx + i1; c <= ce; c++) for (let q = g.start[c], e = g.start[c + 1]; q < e; q++) {
      const id = g.items[q], w = this.walls[id]; if (this.seen[id] === stamp) continue; this.seen[id] = stamp;
      if ((w.ax < minX && w.bx < minX) || (w.ax > maxX && w.bx > maxX) || (w.az < minZ && w.bz < minZ) || (w.az > maxZ && w.bz > maxZ)) continue;
      visit(w);
    }
  }
}
