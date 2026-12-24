/**
 * Suggested route to a fixed goal. One reverse shortest-path search over directed road pieces (a road driven one way) is run
 * when the goal is set (about 10 ms for the whole county); every later re-route only walks the stored "best next piece" pointers, so it costs microseconds.
 * Working on directed pieces instead of junctions lets turns cost time and stops the route from asking for U-turns.
 */
import type { RoadClass, RoadEdge, RoadGraph, WorldSim } from '../contracts';
import { clamp, wrapAngle } from '../core/math';

/** Rough speeds a player holds per class, m/s. Decides how strongly the route prefers big roads. */
const CRUISE: Record<RoadClass, number> = { motorway: 78, ramp: 42, primary: 52, secondary: 47, tertiary: 40, residential: 30, service: 16 };
const OPEN_ROAD = 62, GRAVEL = 44;           // the same on country roads (traffic faster than 45 mph), where nothing slows you down
const WRONG_WAY = 3, WRONG_WAY_FAST = 8;   // cost factors. Oncoming traffic is fun in town, not on a freeway
const U_TURN = 9;                            // seconds
const MERGE_DIST = 30;                       // junctions closer than this read as one (divided roads, split crossings)
const HEADING_SPAN = 14;                     // metres of road used to measure its direction at a junction
const DEG = Math.PI / 180;
const BUCKET = 0.2, BUCKETS = 1 << 14;       // the search queue: a bucket per this many seconds, the last one takes the rest

export type TurnDir = 'left' | 'right' | 'straight';
export interface Maneuver { at: number; angle: number; dir: TurnDir; street: string }

/** "Division Avenue South" and "Division Avenue North" are the same street to a driver. */
export const baseName = (n: string) => n.replace(/\s+(Northwest|Northeast|Southwest|Southeast|North|South|East|West|NW|NE|SW|SE)$/i, '');

/** Seconds lost turning by angle `a` (radians). Gentle bends are free. */
const turnCost = (a: number) => { a = Math.abs(a); return a < 0.35 ? 0 : a > 2.7 ? U_TURN : 0.6 + (a - 0.35) * 2.2; };
/** The same by angle in 1/256 of a circle. */
const TURN = Float32Array.from({ length: 256 }, (_, i) => turnCost((i < 128 ? i : i - 256) / 128 * Math.PI));
const inside = (e: RoadEdge) => !e.outside;
/** Math.hypot is ten times slower, which shows on a route of 10,000 points. */
const dist = (x: number, z: number, y = 0) => Math.sqrt(x * x + y * y + z * z);

export class RoutePlanner {
  /** Current route as x,y,z triples and running distance; valid for `count` points. */
  pts = new Float32Array(3 * 2048);
  cum = new Float32Array(2048);
  count = 0;
  readonly maneuvers: Maneuver[] = [];
  /** Progress along the route in metres, and which segment that is on. */
  along = 0;
  seg = 0;
  /** Estimated seconds to the goal at the last plan. */
  eta = 0;

  private readonly graph: RoadGraph;
  private readonly from: Int32Array; private readonly to: Int32Array;
  private readonly cost: Float32Array; private readonly legal: Uint8Array;
  private readonly dep: Float32Array; private readonly arr: Float32Array;  // heading leaving / arriving
  private readonly dep8: Uint8Array; private readonly arr8: Uint8Array;    // the same in 1/256 of a circle
  private readonly outStart: Int32Array; private readonly outArc: Int32Array;
  private readonly best: Float32Array; private readonly next: Int32Array;
  // Bucket queue: a double linked list of pieces per bucket. qPrev = -1 for the first one, -2 for a piece that is not queued
  private readonly qHead = new Int32Array(BUCKETS); private readonly qNext: Int32Array; private readonly qPrev: Int32Array; private readonly qAt: Int32Array;
  private readonly base: string[];
  private goalEdge = -1; private goalS = 0;
  private gx = 0; private gy = 0; private gz = 0;
  private path = new Int32Array(1024); private pathN = 0;

  constructor(private readonly world: WorldSim) {
    const g = this.graph = world.graph, E = g.edges.length, A = E * 2, V = g.nodes.length;
    this.from = new Int32Array(A); this.to = new Int32Array(A); this.next = new Int32Array(A); this.qNext = new Int32Array(A); this.qPrev = new Int32Array(A).fill(-2); this.qAt = new Int32Array(A);
    this.cost = new Float32Array(A); this.dep = new Float32Array(A); this.arr = new Float32Array(A); this.dep8 = new Uint8Array(A); this.arr8 = new Uint8Array(A); this.best = new Float32Array(A); this.legal = new Uint8Array(A);
    this.outStart = new Int32Array(V + 1); this.outArc = new Int32Array(A);
    const names = new Map<string, string>(); this.base = g.edges.map(e => { let n = names.get(e.name); if (n === undefined) names.set(e.name, n = baseName(e.name)); return n; });
    g.edges.forEach((e, i) => {
      const f = i * 2, r = f + 1, fast = e.cls === 'motorway' || e.cls === 'ramp';
      this.from[f] = this.to[r] = e.a; this.to[f] = this.from[r] = e.b;
      this.cost[f] = this.cost[r] = e.outside ? Infinity : e.len / (fast || e.cls === 'service' ? CRUISE[e.cls] : e.unpaved ? GRAVEL : e.speed > 16 ? OPEN_ROAD : CRUISE[e.cls]);
      if (e.oneway) this.cost[r] *= fast ? WRONG_WAY_FAST : WRONG_WAY;
      this.legal[f] = 1; this.legal[r] = e.oneway ? 0 : 1;
      this.dep[f] = headingFrom(e.pts, false); this.dep[r] = headingFrom(e.pts, true);
      this.arr[r] = wrapAngle(this.dep[f] + Math.PI); this.arr[f] = wrapAngle(this.dep[r] + Math.PI);
      for (const a of [f, r]) { this.dep8[a] = Math.round(this.dep[a] / Math.PI * 128); this.arr8[a] = Math.round(this.arr[a] / Math.PI * 128); }
      this.outStart[e.a + 1]++; this.outStart[e.b + 1]++;
    });
    for (let v = 0; v < V; v++) this.outStart[v + 1] += this.outStart[v];
    const fill = this.outStart.slice();
    for (let a = 0; a < A; a++) this.outArc[fill[this.from[a]]++] = a;
  }

  /** Solve the whole map towards this point. Returns false when no road is anywhere near it. */
  setGoal(x: number, y: number, z: number): boolean {
    this.gx = x; this.gy = y; this.gz = z; this.count = 0; this.pathN = 0;
    const near = this.roadAt(x, y, z, 80);
    this.goalEdge = near ? near.edge : -1;
    if (!near) return false;
    const { best, next, cost, outStart, outArc, arr8, dep8, from, qHead, qNext, qPrev } = this;
    best.fill(Infinity); next.fill(-1); qHead.fill(-1);
    const len = this.graph.edges[near.edge].len || 1, f = near.edge * 2;
    this.goalS = clamp(near.s, 0, len);
    this.lower(f, cost[f] * this.goalS / len); this.lower(f + 1, cost[f + 1] * (1 - this.goalS / len));
    for (let b = 0; b < BUCKETS; b++) for (let r; (r = qHead[b]) >= 0;) {
      const after = qNext[r]; qHead[b] = after; if (after >= 0) qPrev[after] = -1; qPrev[r] = -2;
      const n = from[r], base = best[r], d = dep8[r];
      for (let k = outStart[n], end = outStart[n + 1]; k < end; k++) {
        const p = outArc[k] ^ 1;                       // every piece that ends where r starts
        const c = Math.fround(base + cost[p] + (p === (r ^ 1) ? U_TURN : TURN[(d - arr8[p]) & 255]));
        if (c < best[p]) { next[p] = r; this.lower(p, c); }
      }
    }
    return true;
  }
  /** A road to start from or end at: the nearest one that is part of the game. */
  private roadAt(x: number, y: number, z: number, near: number) { return this.world.nearestRoad(x, y, z, near, inside) ?? this.world.nearestRoad(x, y, z, 1500, inside); }
  /** Queue a piece at its new, lower cost. Pieces of one bucket come out in any order; one that improves later is simply done again. */
  private lower(a: number, cost: number) {
    const { qHead, qNext, qPrev, qAt } = this, b = Math.min(BUCKETS - 1, (cost / BUCKET) | 0), was = qPrev[a]; this.best[a] = cost;
    if (was !== -2) {
      if (qAt[a] === b) return;
      const n = qNext[a]; if (was >= 0) qNext[was] = n; else qHead[qAt[a]] = n; if (n >= 0) qPrev[n] = was;
    }
    const h = qHead[b]; qNext[a] = h; qPrev[a] = -1; qAt[a] = b; qHead[b] = a; if (h >= 0) qPrev[h] = a;
  }

  /** Lay the route out from the player's position. `yaw` is where the car is heading. */
  plan(x: number, y: number, z: number, yaw: number): boolean {
    this.count = 0; this.along = 0; this.seg = 0; this.maneuvers.length = 0; this.pathN = 0; this.eta = 0;
    const near = this.goalEdge < 0 ? null : this.roadAt(x, y, z, 60);
    if (!near) { this.add(x, y, z); this.add(this.gx, this.gy, this.gz); return false; }
    const e = this.graph.edges[near.edge], len = e.len || 1, s = clamp(near.s, 0, len);
    let bestCost = Infinity, arc = -1, cont = -1;
    for (let d = 0; d < 2; d++) {
      const a = near.edge * 2 + d, done = d ? len - s : s, goalAt = d ? len - this.goalS : this.goalS;
      let n = this.next[a], c = this.best[a] - this.cost[a] * done / len;
      if (near.edge === this.goalEdge && goalAt < done) {   // goal is behind us on this very piece: go round
        c = Infinity;
        for (let k = this.outStart[this.to[a]]; k < this.outStart[this.to[a] + 1]; k++) {
          const o = this.outArc[k], t = this.cost[a] * (1 - done / len) + this.best[o] + (o === (a ^ 1) ? U_TURN : turnCost(wrapAngle(this.dep[o] - this.arr[a])));
          if (t < c) { c = t; n = o; }
        }
      } else if (near.edge === this.goalEdge) n = -1;
      c += turnCost(wrapAngle(near.yaw + (d ? Math.PI : 0) - yaw));
      if (c < bestCost) { bestCost = c; arc = a; cont = n; }
    }
    if (arc < 0) { this.add(x, y, z); this.add(this.gx, this.gy, this.gz); return false; }
    this.eta = bestCost;
    this.add(near.x, near.y, near.z);
    this.layArc(arc, arc & 1 ? len - s : s, cont < 0);
    const arcs = this.graph.edges.length * 2;
    for (let a = cont; a >= 0 && this.pathN < arcs; a = this.next[a]) this.layArc(a, -1, this.next[a] < 0);
    if (Math.hypot(this.gx - this.lastX(), this.gz - this.lastZ()) > 1) this.add(this.gx, this.gy, this.gz);
    this.findManeuvers();
    return true;
  }

  /** Move progress to the player. Returns the horizontal distance from the route, or Infinity when on another level. */
  track(x: number, y: number, z: number): number {
    const { pts, cum, count } = this; if (count < 2) return Infinity;
    let bd = Infinity, bi = this.seg, bt = 0;
    const stop = this.along + 120;
    for (let i = Math.max(0, this.seg - 3); i < count - 1 && cum[i] < stop; i++) {
      const p = i * 3, ax = pts[p], az = pts[p + 2], dx = pts[p + 3] - ax, dz = pts[p + 5] - az, l2 = dx * dx + dz * dz;
      const t = l2 > 0 ? clamp(((x - ax) * dx + (z - az) * dz) / l2, 0, 1) : 0, ex = x - ax - dx * t, ez = z - az - dz * t;
      let d = Math.sqrt(ex * ex + ez * ez);
      if (Math.abs(y - pts[p + 1] - (pts[p + 4] - pts[p + 1]) * t) > 6) d += 1000;   // driving under or over it
      if (d < bd) { bd = d; bi = i; bt = t; }
    }
    this.seg = bi; this.along = cum[bi] + (cum[bi + 1] - cum[bi]) * bt;
    return bd >= 1000 ? Infinity : bd;
  }

  get length() { return this.count ? this.cum[this.count - 1] : 0; }

  /** Remaining route as x,z pairs starting at the current progress. */
  remaining(out: Float32Array): number {
    const { pts, cum, count, seg } = this; if (count < 2) return 0;
    const span = cum[seg + 1] - cum[seg], t = span > 0 ? (this.along - cum[seg]) / span : 0, p = seg * 3;
    out[0] = pts[p] + (pts[p + 3] - pts[p]) * t; out[1] = pts[p + 2] + (pts[p + 5] - pts[p + 2]) * t;
    let n = 1;
    for (let i = seg + 1; i < count; i++, n++) { out[n * 2] = pts[i * 3]; out[n * 2 + 1] = pts[i * 3 + 2]; }
    return n;
  }

  private lastX() { return this.pts[this.count * 3 - 3]; }
  private lastZ() { return this.pts[this.count * 3 - 1]; }

  private add(x: number, y: number, z: number) {
    let n = this.count;
    if (n * 3 + 3 > this.pts.length) {
      const p = new Float32Array(this.pts.length * 2), c = new Float32Array(this.cum.length * 2);
      p.set(this.pts); c.set(this.cum); this.pts = p; this.cum = c;
    }
    const d = n ? dist(x - this.lastX(), z - this.lastZ()) : 0;
    if (n && d < 0.05) return;
    this.pts[n * 3] = x; this.pts[n * 3 + 1] = y; this.pts[n * 3 + 2] = z; this.cum[n] = n ? this.cum[n - 1] + d : 0;
    this.count = ++n;
  }

  /** Append one piece, from `s0` metres in, stopping at the goal if it is the last one. */
  private layArc(arc: number, s0: number, last: boolean) {
    if (this.pathN === this.path.length) { const p = new Int32Array(this.pathN * 2); p.set(this.path); this.path = p; }
    this.path[this.pathN++] = arc;
    const e = this.graph.edges[arc >> 1], P = e.pts, n = P.length / 3, rev = arc & 1;
    const s1 = last ? (rev ? e.len - this.goalS : this.goalS) : Infinity;
    let s = 0;
    for (let k = 0; k < n; k++) {
      const i = (rev ? n - 1 - k : k) * 3;
      if (k) {
        const j = i + (rev ? 3 : -3), d = dist(P[i] - P[j], P[i + 2] - P[j + 2], P[i + 1] - P[j + 1]);
        if (s + d >= s1) { const t = d > 0 ? (s1 - s) / d : 0; if (s1 > s0) this.add(P[j] + (P[i] - P[j]) * t, P[j + 1] + (P[i + 1] - P[j + 1]) * t, P[j + 2] + (P[i + 2] - P[j + 2]) * t); return; }
        s += d;
      }
      if (s > s0) this.add(P[i], P[i + 1], P[i + 2]);
    }
  }

  private findManeuvers() {
    const { graph, path, pathN, dep, arr, base, outStart, outArc, legal, maneuvers } = this;
    // Laid-out length up to each junction: accumulate piece lengths, the first one being cut short.
    let at = 0, name = base[path[0] >> 1];
    for (let i = 0; i + 1 < pathN; i++) {
      const a = path[i], b = path[i + 1], node = this.to[a], nb = graph.nodes[node];
      at = i ? at + horizontal(graph.edges[a >> 1].pts) : this.distanceTo(nb.x, nb.z);
      const d = wrapAngle(dep[b] - arr[a]), eb = graph.edges[b >> 1], next = base[b >> 1];
      const ca = graph.edges[a >> 1].cls, ramp = eb.cls === 'ramp' && ca !== 'ramp', offRamp = ca === 'ramp' && eb.cls !== 'ramp';
      const renamed = next !== '' && next !== name;
      // Something else a driver could have carried on along
      let other = NaN;
      for (let k = outStart[node]; k < outStart[node + 1]; k++) {
        const o = outArc[k]; if (o === b || o === (a ^ 1) || !legal[o] || (graph.edges[o >> 1].cls === 'service' && eb.cls !== 'service')) continue;
        const od = wrapAngle(dep[o] - arr[a]); if (!(Math.abs(od) >= Math.abs(other))) other = od;
      }
      let dir: TurnDir | '' = '';
      const junction = outStart[node + 1] - outStart[node] > 2;
      if (Math.abs(d) > 35 * DEG && (junction || renamed || offRamp)) dir = d > 0 ? 'left' : 'right';
      else if (Math.abs(other) < 40 * DEG && (Math.abs(other) < Math.abs(d) - 3 * DEG || ((renamed || ramp) && Math.abs(d - other) > 8 * DEG && Math.abs(other) < Math.abs(d) + 8 * DEG))) dir = d > other ? 'left' : 'right';
      else if (renamed) dir = 'straight';
      if (renamed) name = next;
      if (!dir) continue;
      const street = this.nameAhead(i + 1);
      const named = street ? baseName(street) : name;
      const prev = maneuvers[maneuvers.length - 1];
      if (prev && at - prev.at < MERGE_DIST && (prev.angle * d >= 0 || Math.min(Math.abs(prev.angle), Math.abs(d)) < 25 * DEG)) {
        const sum = prev.angle + d; prev.angle = sum; if (street) prev.street = street;
        if (Math.abs(sum) > 30 * DEG) prev.dir = sum > 0 ? 'left' : 'right';
        else if (prev.dir === 'straight') prev.dir = dir;
        else if (dir !== 'straight' && dir !== prev.dir) prev.dir = 'straight';
      } else maneuvers.push({ at, angle: d, dir, street });
      name = named;
    }
  }
  /** Ramps and link roads have no name: use the road they lead to. */
  private nameAhead(i: number): string {
    let d = 0;
    for (; i < this.pathN && d < 900; i++) { const e = this.graph.edges[this.path[i] >> 1]; if (e.name) return e.name; d += e.len; }
    return '';
  }
  /** Laid-out distance of the first point at this position (used for the first, shortened piece only). */
  private distanceTo(x: number, z: number): number {
    for (let i = 0; i < this.count; i++) if (Math.abs(this.pts[i * 3] - x) < 0.1 && Math.abs(this.pts[i * 3 + 2] - z) < 0.1) return this.cum[i];
    return 0;
  }
}

function horizontal(P: Float32Array): number {
  let s = 0; for (let i = 3; i < P.length; i += 3) s += dist(P[i] - P[i - 3], P[i + 2] - P[i - 1]); return s;
}
/** Yaw of the road over its first few metres, from node a or (reversed) from node b. */
function headingFrom(P: Float32Array, reversed: boolean): number {
  const n = P.length / 3, x0 = P[reversed ? P.length - 3 : 0], z0 = P[reversed ? P.length - 1 : 2]; let dx = 0, dz = 0;
  for (let k = 1; k < n; k++) { const i = (reversed ? n - 1 - k : k) * 3; dx = P[i] - x0; dz = P[i + 2] - z0; if (dist(dx, dz) >= HEADING_SPAN) break; }
  return Math.atan2(-dx, -dz);
}
