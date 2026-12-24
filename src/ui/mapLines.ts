/**
 * The road network as a drawing sees it, for the full-screen map. The graph has a road for every piece between two corners and a point every 8 m; here the pieces of one
 * look are strung together into long lines, and every point knows from which scale on it matters. Drawing them gives the same picture for a small part of the work.
 */
import type { RoadClass, RoadEdge, RoadGraph } from '../contracts';

/** What decides the colour and the width of a line, besides the class. */
export const enum Look { Paved = 0, Gravel = 1, Outside = 2 }
export const lookOf = (e: RoadEdge): Look => (e.outside ? Look.Outside : e.unpaved ? Look.Gravel : Look.Paved);
/** Lines of one class, one look, and on bridges or not. Line i has the points from[i] .. from[i + 1]. */
class Group {
  n = 0; from: number[] = [0]; /** minX, minZ, maxX, maxZ of each line */ box: number[] = [];
  /** x, z and the distance in metres by which the line would be off without this point, in thousands of points at a time */ pts = new Float32Array(3 * 1024); size = 0;
}
/** Metres: how long a line gets before the next one begins, so that few of them reach far out of the picture, and what is too little to matter at any scale. */
const LONG = 4000, LEAST = 0.12;

export class MapLines {
  private readonly groups = new Map<number, Group>();
  private readonly order: Int32Array; private readonly used: Uint8Array; private done = 0;
  private readonly rank: Record<RoadClass, number>;
  // the line being strung
  private line = new Float64Array(2 * 4096); private sig = new Float32Array(4096); private count = 0; private readonly stack: number[] = [];

  /** `rank`: 0..7, important classes high. They are strung first. */
  constructor(private readonly graph: RoadGraph, rank: Record<RoadClass, number>) {
    const E = graph.edges, by: number[][] = Array.from({ length: 8 }, () => []); this.rank = rank; this.used = new Uint8Array(E.length);
    E.forEach((e, i) => by[7 - rank[e.cls]].push(i)); this.order = Int32Array.from(by.flat());
  }
  private key(cls: RoadClass, look: Look, deck: boolean) { return this.rank[cls] * 8 + look * 2 + (deck ? 1 : 0); }

  /** Goes on stringing for `ms` milliseconds, or until everything from `rank` up is there. True when it is. */
  work(ms: number, rank = 0): boolean {
    const E = this.graph.edges, end = performance.now() + ms;
    for (let k = 0; this.done < this.order.length; this.done++) {
      const i = this.order[this.done]; if (this.rank[E[i].cls] < rank) return true; if (this.used[i]) continue;
      if (!(++k & 7) && performance.now() > end) return false;
      this.string(i);
    }
    return true;
  }

  /** Adds the lines of one kind that touch the box to a path, without the points that would move them by less than `tol` metres. */
  trace(c: { moveTo(x: number, y: number): void; lineTo(x: number, y: number): void }, cls: RoadClass, look: Look, deck: boolean, x0: number, z0: number, x1: number, z1: number, tol: number): boolean {
    const g = this.groups.get(this.key(cls, look, deck)); if (!g) return false; const { box, from, pts } = g; let any = false;
    for (let i = 0; i < g.n; i++) {
      const o = i * 4; if (box[o] > x1 || box[o + 2] < x0 || box[o + 1] > z1 || box[o + 3] < z0) continue; any = true;
      let p = from[i] * 3; const end = from[i + 1] * 3; c.moveTo(pts[p], pts[p + 1]); for (p += 3; p < end; p += 3) if (pts[p + 2] > tol) c.lineTo(pts[p], pts[p + 1]);
    }
    return any;
  }

  /** One line, beginning with edge i: at every corner on with the road that looks the same and leads straightest ahead. */
  private string(i: number) {
    const { graph: { nodes, edges: E }, used } = this, first = E[i], look = lookOf(first); this.count = 0; used[i] = 1; this.add(first, true);
    for (let len = first.len, node = first.b; len < LONG;) {
      const L = this.line, n = this.count * 2, ax = L[n - 2] - L[n - 4], az = L[n - 1] - L[n - 3], la = Math.hypot(ax, az) || 1; let best = -1, most = 0.5, along = true;
      for (const q of nodes[node].edges) {
        const e = E[q]; if (used[q] || e.cls !== first.cls || e.deck !== first.deck || lookOf(e) !== look) continue;
        const P = e.pts, k = P.length, f = e.a === node, bx = f ? P[3] - P[0] : P[k - 6] - P[k - 3], bz = f ? P[5] - P[2] : P[k - 4] - P[k - 1], c = (ax * bx + az * bz) / la / (Math.hypot(bx, bz) || 1);
        if (c > most) { most = c; best = q; along = f; }
      }
      if (best < 0) break; used[best] = 1; this.add(E[best], along); len += E[best].len; node = along ? E[best].b : E[best].a;
    }
    this.thin(); this.keep(this.key(first.cls, look, first.deck));
  }
  private add(e: RoadEdge, along: boolean) {
    const P = e.pts, n = P.length / 3; while ((this.count + n) * 2 > this.line.length) { const l = new Float64Array(this.line.length * 2); l.set(this.line); this.line = l; this.sig = new Float32Array(l.length / 2); }
    for (let k = this.count ? 1 : 0; k < n; k++) { const j = 3 * (along ? k : n - 1 - k); this.line[this.count * 2] = P[j]; this.line[this.count++ * 2 + 1] = P[j + 2]; }
  }
  /** Douglas and Peucker's way, run to the end once: each point gets the tolerance at which it would go, never more than the one it hangs on. */
  private thin() {
    const { line: L, sig, stack } = this, n = this.count; sig.fill(0, 0, n); sig[0] = sig[n - 1] = Infinity; stack.push(0, n - 1);
    while (stack.length) {
      const b = stack.pop()!, a = stack.pop()!; if (b - a < 2) continue;
      const ax = L[a * 2], az = L[a * 2 + 1], dx = L[b * 2] - ax, dz = L[b * 2 + 1] - az, l2 = dx * dx + dz * dz || 1; let worst = -1, at = a;
      for (let j = a + 1; j < b; j++) { const ux = L[j * 2] - ax, uz = L[j * 2 + 1] - az, t = Math.max(0, Math.min(1, (ux * dx + uz * dz) / l2)), ex = ux - dx * t, ez = uz - dz * t, d = ex * ex + ez * ez; if (d > worst) { worst = d; at = j; } }
      worst = Math.sqrt(worst); if (worst < LEAST) continue; sig[at] = Math.min(sig[a], sig[b], worst); stack.push(a, at, at, b);
    }
  }
  private keep(key: number) {
    let g = this.groups.get(key); if (!g) this.groups.set(key, g = new Group()); let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
    for (let k = 0; k < this.count; k++) {
      if (!this.sig[k]) continue; if ((g.size + 1) * 3 > g.pts.length) { const p = new Float32Array(g.pts.length * 2); p.set(g.pts); g.pts = p; }
      const x = this.line[k * 2], z = this.line[k * 2 + 1]; g.pts[g.size * 3] = x; g.pts[g.size * 3 + 1] = z; g.pts[g.size++ * 3 + 2] = this.sig[k];
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (z < z0) z0 = z; if (z > z1) z1 = z;
    }
    g.box.push(x0 - LEAST, z0 - LEAST, x1 + LEAST, z1 + LEAST); g.from.push(g.size); g.n++;
  }
}
