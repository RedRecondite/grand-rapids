/**
 * Traffic: a ring of cars that lives around the player and follows the road graph. The ring is wide where roads are few, so that country roads
 * have somebody coming the other way and nobody pops up on a straight.
 *
 * A car plans a short route of "legs". One leg = one lane of one edge plus the bezier through the junction
 * before it. Position on a leg is `u`: negative inside the junction curve, 0..L along the lane. Everything
 * that decides who follows whom is expressed in that one coordinate, so merges, queues and turns share code.
 *
 * Decisions (following, right of way, route) run at 20 Hz, motion at the full sim rate.
 */
import { CAR, Surface, type Emit, type GroundHit, type PlayerCar, type Quat, type RoadClass, type RoadEdge, type TrafficBody, type TrafficCar, type Wall, type WorldSim } from '../contracts';
import { clamp, dampAngle, lerp, mulberry32, quatFromYawNormal, quatIntegrate } from '../core/math';
import { roadIndex, type RoadIndex } from './roadIndex';
import { T } from './tuning';

/** Math.hypot boxes every argument, which is garbage by the kilobyte when sixty cars move 120 times a second. */
const hypot = (x: number, y: number, z = 0) => Math.sqrt(x * x + y * y + z * z);

/** What the views may use on top of the shared contract. */
export interface SimTrafficCar extends TrafficCar {
  /** 0..1 visibility, for dithered fade in/out */ fade: number;
  vx: number; vy: number; vz: number;
}

/** Traffic knobs that are not worth a slider. */
export const TRAFFIC = {
  pool: 220, base: 70,
  /** metres in town; `reach` times as much where little traffic fits into that */ spawnAhead: 230, spawnSide: 130, spawnMax: 450, despawn: 550, despawnBehind: 230, maxReach: 2.1,
  /** an oncoming car appears at least this many seconds before it meets the player */ meet: 2.6,
  accel: 3.4, brake: 4, headway: 1.0, standGap: 2.4, cornerG: 4.6, cornerBrake: 3,
  nearGap: 1.6, nearRel: 18, nearPlayer: 20, chainTime: 4,
  /** share of the player's speed lost: rear-ending / t-boning / head-on, for a light car */
  lossSame: 0.115, lossCross: 0.27, lossHead: 0.55, lossGlance: 0.03,
} as const;

interface BodyDef { hw: number; hl: number; h: number; heavy: number; weight: number }
export const BODIES: Record<TrafficBody, BodyDef> = {
  sedan: { hw: 0.92, hl: 2.3, h: 1.42, heavy: 0, weight: 50 },
  suv: { hw: 0.99, hl: 2.4, h: 1.75, heavy: 0.1, weight: 28 },
  van: { hw: 1.03, hl: 2.8, h: 2.25, heavy: 0.3, weight: 11 },
  truck: { hw: 1.22, hl: 4.1, h: 3.3, heavy: 0.8, weight: 7 },
  bus: { hw: 1.27, hl: 5.9, h: 3.1, heavy: 1, weight: 4 },
};
const BODY_NAMES = Object.keys(BODIES) as TrafficBody[];

/** Mostly greys so that the saturated few, and the player, stand out. */
const PAINTS = [0xe9e8e4, 0xe9e8e4, 0xc9ccce, 0xc9ccce, 0x9a9fa3, 0x6b7076, 0x6b7076, 0x3c4147, 0x3c4147, 0x8c8474, 0x5d6f7f, 0x47617a, 0x7c8b78, 0x2f6fb0, 0xb8433a, 0xd9a62e, 0x3f8f7a];
const HEAVY_PAINTS = [0xe9e8e4, 0xe9e8e4, 0xc9ccce, 0x8c9aa3, 0xc58b4a, 0x5f7f9a];

/**
 * Traffic in open country relative to town, per metre of lane. `rise` > 1 keeps it thin until the streets really get closer, `least` = cars around on the loneliest road,
 * gravel = how much more a gravel road counts than a paved one of its class. Set so that at 25 m/s somebody comes the other way every 20 to 30 s.
 */
const COUNTRY = { local: 0.02, freeway: 0.55, rise: 2, least: 4, gravel: 1.5 };

/** Metres of lane per car if the area were saturated, and how attractive the road is when picking a route. */
const CLASS: Record<RoadClass, { spacing: number; draw: number }> = {
  motorway: { spacing: 55, draw: 3 }, ramp: { spacing: 130, draw: 0.6 }, primary: { spacing: 70, draw: 2 }, secondary: { spacing: 85, draw: 1.5 },
  tertiary: { spacing: 130, draw: 0.9 }, residential: { spacing: 260, draw: 0.35 }, service: { spacing: 4000, draw: 0.02 },
};

const LEGS = 6, CN = 14 /* curve samples */, TICK = 0.05, ENT = TRAFFIC.pool * (LEGS + 2);
const SLOT = 60 /* metres of road per spawn slot */, PICKS = 8192, STUB = 250 /* no spawning this close to where a road beyond the county line stops */;

interface Leg {
  e: number; dir: 1 | -1; lane: number; key: number; fromKey: number;
  off: number; s0: number; L: number; v: number; node: number; claimed: boolean;
  /** junction curve into the lane */ tl: number; vt: number;
  c: Float64Array;   // x0,z0,x1,z1,x2,z2,x3,z3,y0,y3
  cum: Float32Array; px: Float32Array; pz: Float32Array;
}
const newLeg = (): Leg => ({ e: -1, dir: 1, lane: 0, key: -1, fromKey: -1, off: 0, s0: 0, L: 0, v: 0, node: -1, claimed: false, tl: 0, vt: 0, c: new Float64Array(10), cum: new Float32Array(CN + 1), px: new Float32Array(CN + 1), pz: new Float32Array(CN + 1) });

class Car implements SimTrafficCar {
  id = 0; body: TrafficBody = 'sedan'; color = 0xffffff;
  x = 0; y = 0; z = 0; yaw = 0; quat: Quat = { x: 0, y: 0, z: 0, w: 1 };
  speed = 0; braking = false; halfWidth = 0.92; halfLength = 2.3; height = 1.42;
  mode: 'drive' | 'knocked' = 'drive'; active = false;
  fade = 1; vx = 0; vy = 0; vz = 0;
  // driving
  legs: Leg[] = Array.from({ length: LEGS }, newLeg); n = 0; u = 0; prevKey = -1; prevL = 0; ended = false;
  acc = 0; vf = 1; wait = 0; stuck = 0; brakeHold = 0; leaving = false; heavy = 0;
  fx = 0; fz = -1; gOff = 0; gOffT = 0; nx = 0; ny = 1; nz = 0; tnx = 0; tny = 1; tnz = 0; roadY = 0;
  // knocked: centre of mass and spin
  cx = 0; cy = 0; cz = 0; wx = 0; wy = 0; wz = 0; t = 0; gy = 0; gt = 0;
  // player bookkeeping
  noHit = 0; passGap = 99; passed = false; approaching = false;
}

/** Per-edge data that never changes, made when a car first comes near the edge. `slots` = x,z of the places where cars may appear. */
interface EdgeInfo { cum: Float32Array; tx: Float32Array; tz: Float32Array; vmax: Float32Array; L: number; setA: number; setB: number; fwd: number; bwd: number; key0: number; slots: Float32Array | null }
const onStreet = (e: RoadEdge) => e.cls !== 'motorway' && e.cls !== 'ramp';
const lanesOf = (e: RoadEdge) => (e.oneway ? Math.max(1, e.lanes) : Math.max(1, e.lanes >> 1));

export class TrafficSystem {
  readonly cars: Car[] = Array.from({ length: TRAFFIC.pool }, () => new Car());
  /** driving cars, for a debug overlay */
  activeCount = 0;

  private readonly infos: (EdgeInfo | undefined)[];
  private readonly index: RoadIndex;
  /** first lane key of every edge */
  private readonly keys: Int32Array;
  private readonly rnd: () => number;
  /** directed edge (2e, 2e+1 for b→a) that only leads into a cul-de-sac */
  private readonly dead: Uint8Array;
  // places near the player where a car could appear, refreshed twice a second
  private readonly pickE = new Int32Array(PICKS); private readonly pickDir = new Int8Array(PICKS); private readonly pickK = new Int16Array(PICKS); private readonly pickCum = new Float64Array(PICKS); private nPick = 0;
  /** cars that fit in the ring at normal density */ private capacity = 0;
  /** size of the ring relative to town */ private reach = 1;
  /** cars on streets now, and how many there may be: those that a freeway close by has room for must not end up on the country road beside it */ private streets = 0; private room = 0;
  // who is where, rebuilt every decision tick: linked lists per lane and per junction
  private readonly laneHead: Int32Array; private readonly nodeHead: Int32Array;
  private readonly eCar = new Int16Array(ENT); private readonly eKey = new Int32Array(ENT); private readonly eU = new Float32Array(ENT); private readonly eNext = new Int32Array(ENT); private nEnt = 0;
  private readonly jCar = new Int16Array(ENT); private readonly jNode = new Int32Array(ENT); private readonly jLeg = new Int8Array(ENT); private readonly jNext = new Int32Array(ENT); private nJ = 0;

  private started = false; private tick = 0; private pickAge = 99; private nextId = 1;
  private lastX = 0; private lastZ = 0;
  private chain = 0; private chainLeft = 0;
  private readonly hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };
  private readonly q: Quat = { x: 0, y: 0, z: 0, w: 1 };
  private readonly p = { x: 0, y: 0, z: 0, fx: 0, fz: 0 };
  private wallCar: Car | null = null;

  constructor(private readonly world: WorldSim, seed = 1) {
    this.rnd = mulberry32(seed);
    const g = world.graph, n = g.edges.length; let key = 0;
    this.infos = new Array<EdgeInfo | undefined>(n); this.keys = new Int32Array(n); this.index = roadIndex(g);
    for (let i = 0; i < n; i++) { this.keys[i] = key; key += lanesOf(g.edges[i]) * (g.edges[i].oneway ? 1 : 2); }
    this.dead = this.findDead();
    this.laneHead = new Int32Array(key).fill(-1); this.nodeHead = new Int32Array(g.nodes.length).fill(-1);
  }

  private info(i: number) { return this.infos[i] ?? (this.infos[i] = this.study(i)); }
  private study(i: number): EdgeInfo {
    const e = this.world.graph.edges[i], n = e.pts.length / 3, cum = new Float32Array(n), tx = new Float32Array(n), tz = new Float32Array(n), vmax = new Float32Array(n);
    for (let i = 1; i < n; i++) cum[i] = cum[i - 1] + hypot(e.pts[i * 3] - e.pts[i * 3 - 3], e.pts[i * 3 + 2] - e.pts[i * 3 - 1]);
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1), dx = e.pts[b * 3] - e.pts[a * 3], dz = e.pts[b * 3 + 2] - e.pts[a * 3 + 2], l = hypot(dx, dz) || 1;
      tx[i] = dx / l; tz[i] = dz / l;
    }
    // speed the bends allow, spread out so that braking for them is gentle from either side
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1), d = (cum[b] - cum[a]) || 1;
      const bend = Math.abs(Math.atan2(tx[a] * tz[b] - tz[a] * tx[b], tx[a] * tx[b] + tz[a] * tz[b])) / d;
      vmax[i] = Math.max(5, Math.sqrt(TRAFFIC.cornerG / Math.max(bend, 1e-4)));
    }
    const spread = (i: number, j: number) => { vmax[i] = Math.min(vmax[i], Math.sqrt(vmax[j] ** 2 + 2 * TRAFFIC.cornerBrake * Math.abs(cum[i] - cum[j]))); };
    for (let i = 1; i < n; i++) spread(i, i - 1);
    for (let i = n - 2; i >= 0; i--) spread(i, i + 1);
    const L = cum[n - 1], a = this.setback(i, true), b = this.setback(i, false), k = Math.min(1, L * 0.84 / (a + b)), fwd = lanesOf(e);
    return { cum, tx, tz, vmax, L, setA: a * k, setB: b * k, fwd, bwd: e.oneway ? 0 : fwd, key0: this.keys[i], slots: null };
  }

  // ───────────────────────────── Graph helpers ─────────────────────────────

  /** How far before the node a car leaves its lane: enough to clear the crossing roads. */
  private setback(ei: number, atA: boolean) {
    const g = this.world.graph, e = g.edges[ei], nd = g.nodes[atA ? e.a : e.b], ho = e.width / 2;
    const d0 = this.outDir(ei, atA); let s = nd.edges.length <= 1 ? 8 : 2;
    for (const o of nd.edges) {
      if (o === ei) continue;
      const eo = g.edges[o], d1 = this.outDir(o, eo.a === (atA ? e.a : e.b));
      const cos = d0[0] * d1[0] + d0[1] * d1[1], sin = Math.abs(d0[0] * d1[1] - d0[1] * d1[0]);
      if (cos < -0.9) { s = Math.max(s, e.speed * 0.3 * Math.min(5, Math.abs(e.width - eo.width) / 2)); continue; } // straight on: ease over when the lanes shift
      if (nd.edges.length === 2) { s = Math.max(s, 5 + ho * (1 + cos)); continue; }
      s = Math.max(s, Math.min(26, (eo.width / 2 + Math.max(0, cos) * ho) / Math.max(sin, 0.2) + 5.5));
    }
    if (e.cls === 'motorway' || e.cls === 'ramp' && e.speed > 18) s = Math.max(s, e.speed * 0.95); // fast roads: spread any lane shift over about two seconds
    return s;
  }
  /** Direction leaving the node along the edge, averaged over the first few metres. */
  private outDir(ei: number, fromA: boolean): [number, number] {
    const P = this.world.graph.edges[ei].pts, n = P.length, a = fromA ? 0 : n - 3, d = fromA ? 3 : -3; let b = a + d;
    for (let l = 0; b > 0 && b < n - 3 && (l += hypot(P[b] - P[b - d], P[b + 2] - P[b - d + 2])) < 12;) b += d;
    const dx = P[b] - P[a], dz = P[b + 2] - P[a + 2], l = hypot(dx, dz) || 1;
    return [dx / l, dz / l];
  }
  private endNode(e: number, dir: number) { const E = this.world.graph.edges[e]; return dir > 0 ? E.b : E.a; }
  /** The road leaves the map here, as opposed to a cul-de-sac. */
  private isExit(e: number, dir: number) {
    const E = this.world.graph.edges[e], n = this.world.graph.nodes[this.endNode(e, dir)];
    return E.oneway || E.cls === 'motorway' || E.cls === 'ramp' || this.world.edgeDistance(n.x, n.z) < 70;
  }
  private findDead() {
    const g = this.world.graph, dead = new Uint8Array(g.edges.length * 2), todo: number[] = [];
    const check = (d: number) => {
      const e = d >> 1, dir = d & 1 ? -1 : 1; if (dead[d] || (dir < 0 && g.edges[e].oneway)) return;
      let any = false; const nd = this.endNode(e, dir);
      for (const o of g.nodes[nd].edges) {
        if (o === e) continue; const E = g.edges[o], od = E.a === nd ? 1 : -1; if (od < 0 && E.oneway) continue;
        any = true; if (!dead[o * 2 + (od < 0 ? 1 : 0)]) return;
      }
      if (any || !this.isExit(e, dir)) { dead[d] = 1; todo.push(d); }
    };
    for (let d = 0; d < dead.length; d++) check(d);
    // Every arc found dead may take the ones that lead to it along.
    for (let d; (d = todo.pop()) !== undefined;) { const nd = this.endNode(d >> 1, d & 1 ? 1 : -1); for (const o of g.nodes[nd].edges) { if (g.edges[o].b === nd) check(o * 2); if (g.edges[o].a === nd) check(o * 2 + 1); } }
    return dead;
  }
  /** Where cars may appear on an edge: every ~60 m, unless it is too short or beyond the county line and about to end. */
  private slots(i: number) {
    const I = this.info(i); if (I.slots) return I.slots;
    const g = this.world.graph, e = g.edges[i], n = I.L < 25 ? 0 : Math.max(1, Math.round(I.L / SLOT)), out = I.slots = new Float32Array(n * 2);
    const stubA = e.outside && g.nodes[e.a].edges.length < 2, stubB = e.outside && g.nodes[e.b].edges.length < 2;
    for (let k = 0; k < n; k++) {
      const s = (k + 0.5) / n * I.L, off = (stubA && s < STUB) || (stubB && I.L - s < STUB); this.at(i, 1, 0, s);
      out[k * 2] = off ? NaN : this.p.x; out[k * 2 + 1] = this.p.z;
    }
    return out;
  }

  private vProfile = 0;
  /** Pose on an edge, `s` metres along the travel direction, `off` metres right of the centreline. Writes this.p. */
  private at(e: number, dir: number, off: number, s: number) {
    const I = this.info(e), P = this.world.graph.edges[e].pts, n = I.cum.length, p = this.p, sa = clamp(dir > 0 ? s : I.L - s, 0, I.L);
    let i = Math.min(n - 2, (sa / I.L * (n - 1)) | 0);
    while (i > 0 && I.cum[i] > sa) i--; while (i < n - 2 && I.cum[i + 1] < sa) i++;
    const t = (sa - I.cum[i]) / ((I.cum[i + 1] - I.cum[i]) || 1), a = i * 3;
    let tx = I.tx[i] + (I.tx[i + 1] - I.tx[i]) * t, tz = I.tz[i] + (I.tz[i + 1] - I.tz[i]) * t; const l = hypot(tx, tz) || 1; tx *= dir / l; tz *= dir / l;
    p.fx = tx; p.fz = tz;
    p.x = P[a] + (P[a + 3] - P[a]) * t - tz * off; p.y = P[a + 1] + (P[a + 4] - P[a + 1]) * t; p.z = P[a + 2] + (P[a + 5] - P[a + 2]) * t + tx * off;
    this.vProfile = I.vmax[i] + (I.vmax[i + 1] - I.vmax[i]) * t;
  }

  private setLeg(l: Leg, e: number, dir: 1 | -1, lane: number) {
    const E = this.world.graph.edges[e], I = this.info(e), lw = E.width / Math.max(E.lanes, E.oneway ? 1 : 2);
    l.e = e; l.dir = dir; l.lane = lane; l.key = I.key0 + (dir < 0 ? I.fwd : 0) + lane;
    l.off = E.width / 2 - lw * (lane + 0.5);          // lane 0 is the kerb lane
    l.s0 = dir > 0 ? I.setA : I.setB; l.L = I.L - I.setA - I.setB; l.v = E.speed; l.node = dir > 0 ? E.a : E.b;
  }

  /** Chooses the road after leg `l` and builds the curve into it. Returns false where the road ends. */
  private planNext(l: Leg, o: Leg): boolean {
    const g = this.world.graph, nd = this.endNode(l.e, l.dir), I = this.info(l.e), nLanes = l.dir > 0 ? I.fwd : I.bwd;
    this.at(l.e, l.dir, l.off, l.s0 + l.L); const x0 = this.p.x, y0 = this.p.y, z0 = this.p.z, fx = this.p.fx, fz = this.p.fz;
    const back = this.outDir(l.e, l.dir < 0), ix = -back[0], iz = -back[1];
    let bestE = -1, bestDir: 1 | -1 = 1, bestA = 0, sum = 0;
    // The straightest way on, so that slip roads can be told apart from the road itself.
    let mainA = 9, mainScore = 9;
    for (const c of g.nodes[nd].edges) {
      if (c === l.e) continue; const E = g.edges[c], dir = E.a === nd ? 1 : -1; if (dir < 0 && E.oneway) continue;
      const d = this.outDir(c, dir > 0), ang = Math.atan2(-(ix * d[1] - iz * d[0]), ix * d[0] + iz * d[1]), score = Math.abs(ang) + (E.cls === g.edges[l.e].cls ? 0 : 0.35);
      if (score < mainScore) { mainScore = score; mainA = ang; }
    }
    for (let pass = 0; pass < 2 && bestE < 0; pass++) for (const c of g.nodes[nd].edges) {
      if (c === l.e) continue; const E = g.edges[c], dir: 1 | -1 = E.a === nd ? 1 : -1; if (dir < 0 && E.oneway) continue;
      const d = this.outDir(c, dir > 0), ang = Math.atan2(-(ix * d[1] - iz * d[0]), ix * d[0] + iz * d[1]); // + = left
      let w = CLASS[E.cls].draw;
      if (Math.abs(ang) > 2.4) w *= 0.001; else if (Math.abs(ang) > 0.5) w *= 0.3;
      if (this.dead[c * 2 + (dir < 0 ? 1 : 0)]) w *= 0.01;
      if (pass === 0) {                               // stay in lane: only the outer lanes peel off
        if (ang < mainA - 0.02 && l.lane !== 0) w = 0;
        if (ang > mainA + 0.02 && l.lane !== nLanes - 1) w = 0;
      }
      if (w <= 0) continue; sum += w;
      if (this.rnd() * sum <= w) { bestE = c; bestDir = dir; bestA = ang; }
    }
    if (bestE < 0) { if (this.isExit(l.e, l.dir)) return false; bestE = l.e; bestDir = -l.dir as 1 | -1; bestA = Math.PI; } // turn round
    const J = this.info(bestE), m = bestDir > 0 ? J.fwd : J.bwd; let lane = bestA > 0 ? m - 1 : 0;
    if (Math.abs(bestA) < 0.6) {                      // carry straight on: whichever lane lines up
      let bd = 1e9;
      for (let k = 0; k < m; k++) { this.setLeg(o, bestE, bestDir, k); this.at(bestE, bestDir, o.off, o.s0); const lat = Math.abs((this.p.x - x0) * -fz + (this.p.z - z0) * fx); if (lat < bd) { bd = lat; lane = k; } }
    }
    this.setLeg(o, bestE, bestDir, lane); o.fromKey = l.key; o.claimed = g.nodes[nd].edges.length <= 2;
    this.at(o.e, o.dir, o.off, o.s0);
    this.curve(o, x0, y0, z0, fx, fz, this.p.x, this.p.y, this.p.z, this.p.fx, this.p.fz);
    return true;
  }
  private curve(o: Leg, x0: number, y0: number, z0: number, fx: number, fz: number, x3: number, y3: number, z3: number, gx: number, gz: number) {
    const dx = x3 - x0, dz = z3 - z0, chord = hypot(dx, dz), det = fx * gz - fz * gx; let a = chord * 0.38, b = a;
    if (Math.abs(det) > 0.35) {                       // handles towards where the lanes would cross give near-circular corners
      const p = (dx * gz - dz * gx) / det, q = (fx * dz - fz * dx) / det;
      if (p > 0.1 && q > 0.1 && p < 60 && q < 60) { a = Math.max(p * 0.58, chord * 0.15); b = Math.max(q * 0.58, chord * 0.15); }
    } else if (fx * gx + fz * gz < 0) a = b = Math.max(6, chord * 0.7);
    const c = o.c; c[0] = x0; c[1] = z0; c[2] = x0 + fx * a; c[3] = z0 + fz * a; c[4] = x3 - gx * b; c[5] = z3 - gz * b; c[6] = x3; c[7] = z3; c[8] = y0; c[9] = y3;
    let len = 0, r = 1e4, pax = fx, paz = fz;
    for (let i = 0; i <= CN; i++) {
      const t = i / CN, m = 1 - t, A = m * m * m, B = 3 * m * m * t, C = 3 * m * t * t, D = t * t * t;
      const x = A * c[0] + B * c[2] + C * c[4] + D * c[6], z = A * c[1] + B * c[3] + C * c[5] + D * c[7]; o.px[i] = x; o.pz[i] = z;
      if (i) {
        const sx = x - o.px[i - 1], sz = z - o.pz[i - 1], l = hypot(sx, sz) || 1e-3; len += l;
        const ang = Math.abs(Math.atan2(pax * sz - paz * sx, pax * sx + paz * sz)); if (ang > 0.01) r = Math.min(r, l / ang);
        pax = sx / l; paz = sz / l;
      }
      o.cum[i] = len;
    }
    o.tl = Math.max(len, 0.01); o.vt = Math.max(4.2, Math.sqrt(TRAFFIC.cornerG * r));
  }

  // ───────────────────────────── Public API ─────────────────────────────

  /** Clear the streets and refill them around the player. */
  reset(player: PlayerCar) {
    for (const c of this.cars) c.active = false;
    const s = player.state; this.started = true; this.chain = 0; this.chainLeft = 0; this.tick = 0; this.lastX = s.pos.x; this.lastZ = s.pos.z;
    for (let k = 0, was = 0; k < 12 && was !== this.reach; k++) { was = this.reach; this.refreshPick(player); }
    this.buildLists(); this.streets = 0;
    const want = this.target(); let have = 0;
    for (let i = 0; i < want * 8 && have < want; i++) if (this.trySpawn(player, 75, 95, false)) have++;
    this.activeCount = have;
  }

  /** Empty the stretch of road where the player is about to be put down, on that level only. */
  clearAround(x: number, y: number, z: number, yaw: number, ahead: number, behind: number) {
    const fx = -Math.sin(yaw), fz = -Math.cos(yaw);
    for (const c of this.cars) {
      const dx = c.x - x, dz = c.z - z, along = dx * fx + dz * fz, side = Math.abs(dx * fz - dz * fx);
      if (c.active && along < ahead && along > -behind && side < 9 && Math.abs(c.y - y) < 4) c.active = false;
    }
  }

  step(dt: number, player: PlayerCar, emit: Emit) {
    const ps = player.state;
    if (!this.started || hypot(ps.pos.x - this.lastX, ps.pos.z - this.lastZ) > 80) this.reset(player); // first step, or a teleport
    this.lastX = ps.pos.x; this.lastZ = ps.pos.z;
    if ((this.tick += dt) >= TICK) { this.decide(player, this.tick); this.tick = 0; }
    for (const c of this.cars) if (c.active) { if (c.mode === 'drive') this.drive(c, dt); else this.tumble(c, dt); }
    this.interact(dt, player, emit);
  }

  // ───────────────────────────── Population ─────────────────────────────

  private target() { return Math.min(TRAFFIC.pool, Math.round(TRAFFIC.base * T.trafficDensity), Math.ceil(Math.max(this.capacity, this.nPick ? COUNTRY.least : 0) * T.trafficDensity)); }

  private refreshPick(player: PlayerCar) {
    const s = player.state, x = s.pos.x, z = s.pos.z, sp = s.speed, hx = sp > 6 ? s.vel.x / sp : -Math.sin(s.yaw), hz = sp > 6 ? s.vel.z / sp : -Math.cos(s.yaw), bias = clamp(sp / 30, 0, 1);
    const R = TRAFFIC.spawnMax * this.reach + 20, R2 = R * R, E = this.world.graph.edges; let n = 0, cum = 0, local = 0, through = 0, metres = 0;
    this.index.query(x - R, z - R, x + R, z + R, i => {
      const at = this.slots(i), m = at.length / 2; if (!m) return;
      const e = E[i], I = this.info(i), fast = !onStreet(e), w0 = I.L / m / CLASS[e.cls].spacing * (e.unpaved ? COUNTRY.gravel : 1);
      for (let k = 0; k < m; k++) {
        const dx = at[k * 2] - x, dz = at[k * 2 + 1] - z, d2 = dx * dx + dz * dz; if (!(d2 <= R2)) continue;
        const d = Math.sqrt(d2) || 1, cos = (dx * hx + dz * hz) / d, lat = Math.abs(dx * -hz + dz * hx); if (!fast) metres += I.L / m;
        // Cars are worth most where the player is going to be.
        const bonus = lerp(1, (cos > 0.7 ? 3 : cos > 0 ? 1 : 0.25) * (cos > 0 && lat < 30 ? 2.5 : 1), bias);
        for (let dir = 1; dir >= -1; dir -= 2) {
          const w = w0 * (dir > 0 ? I.fwd : I.bwd); if (!w || this.dead[i * 2 + (dir < 0 ? 1 : 0)] || n >= PICKS) continue;
          if (fast) through += w; else local += w;
          this.pickE[n] = i; this.pickDir[n] = dir; this.pickK[n] = k; this.pickCum[n++] = cum += w * bonus;
        }
      }
    });
    // Km of road per km2 tells town (15) from country (2): the same lane carries a tenth of the cars out there, and a freeway half.
    const town = clamp((metres / (Math.PI * R2) * 1000 - 1) / 8, 0, 1);
    this.nPick = n; local *= lerp(COUNTRY.local, 1, town ** COUNTRY.rise); this.capacity = local + through * lerp(COUNTRY.freeway, 1, town); this.room = Math.max(local, COUNTRY.least); this.pickAge = 0;
    this.reach = clamp(this.reach * (this.capacity < TRAFFIC.base * 0.7 ? 1.12 : this.capacity > TRAFFIC.base * 1.3 ? 0.9 : 1), 1, TRAFFIC.maxReach);
  }

  private trySpawn(player: PlayerCar, minSide: number, minAhead: number, fadeIn: boolean): boolean {
    if (!this.nPick) return false;
    const s = player.state, r = this.rnd() * this.pickCum[this.nPick - 1]; let lo = 0, hi = this.nPick - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (this.pickCum[m] < r) lo = m + 1; else hi = m; }
    const e = this.pickE[lo], dir = this.pickDir[lo] as 1 | -1, I = this.info(e), E = this.world.graph.edges[e], sFwd = (this.pickK[lo] + 0.5) / (I.slots!.length / 2) * I.L;
    const street = onStreet(E); if (street && this.streets >= this.room * T.trafficDensity) return false;
    const c = this.cars.find(c => !c.active); if (!c) return false;
    const lanes = dir > 0 ? I.fwd : I.bwd, l = c.legs[0]; this.setLeg(l, e, dir, Math.min(lanes - 1, (this.rnd() * lanes) | 0));
    let body: TrafficBody = 'sedan', w = this.rnd() * 100;
    for (const b of BODY_NAMES) { if (w < BODIES[b].weight) { body = b; break; } w -= BODIES[b].weight; }
    if ((body === 'bus' && E.cls !== 'primary' && E.cls !== 'secondary') || (body === 'truck' && (E.cls === 'residential' || E.cls === 'service'))) body = 'sedan';
    const B = BODIES[body], sTravel = dir > 0 ? sFwd : I.L - sFwd, u = sTravel + (this.rnd() - 0.5) * 50 - l.s0;
    if (u < B.hl + 1.1 || u > l.L - B.hl) return false;
    this.at(e, dir, l.off, l.s0 + u); const x = this.p.x, z = this.p.z, dx = x - s.pos.x, dz = z - s.pos.z, d = hypot(dx, dz);
    const sp = s.speed, ahead = sp > 6 ? (dx * s.vel.x + dz * s.vel.z) / (d * sp) : -(dx * Math.sin(s.yaw) + dz * Math.cos(s.yaw)) / d;
    if (d > TRAFFIC.spawnMax * this.reach || d < (ahead > 0.2 ? Math.max(minAhead, fadeIn ? (sp + l.v) * TRAFFIC.meet : 0) : minSide) || !this.world.loaded(x, z, 10)) return false;
    const vf = 0.92 + this.rnd() * 0.16 + (lanes > 1 ? (l.lane / (lanes - 1) - 0.5) * 0.14 : 0), v = Math.min(l.v * vf * T.trafficSpeed, this.vProfile, Math.sqrt(16 + 2 * TRAFFIC.cornerBrake * (l.L - u)));
    for (const o of this.cars) if (o.active) { const q = hypot(o.x - x, o.z - z); if (q < 14 || (q < 14 + v * 1.4 && o.mode === 'drive' && o.legs[0].key === l.key)) return false; }
    if (street) this.streets++;
    c.active = true; c.mode = 'drive'; c.id = this.nextId++; c.body = body; c.halfWidth = B.hw; c.halfLength = B.hl; c.height = B.h; c.heavy = B.heavy;
    const paints = B.heavy > 0.5 ? HEAVY_PAINTS : PAINTS; c.color = paints[(this.rnd() * paints.length) | 0];
    c.n = 1; c.u = u; l.claimed = true; l.tl = 0; l.fromKey = -1; c.prevKey = -1; c.ended = false; c.vf = vf; c.speed = v; c.acc = 0; c.wait = 0; c.stuck = 0; c.braking = false; c.brakeHold = 0; c.leaving = false;
    c.fade = fadeIn ? 0 : 1; c.noHit = 0; c.passGap = 99; c.passed = false; c.approaching = false;
    this.pose(c); this.probe(c); c.gOff = c.gOffT; c.nx = c.tnx; c.ny = c.tny; c.nz = c.tnz; this.place(c, 0);
    return true;
  }

  private populate(player: PlayerCar, dt: number) {
    const s = player.state, sp = s.speed, hx = sp > 6 ? s.vel.x / sp : -Math.sin(s.yaw), hz = sp > 6 ? s.vel.z / sp : -Math.cos(s.yaw), want = this.target(), E = this.world.graph.edges; let n = 0, spare: Car | null = null, spareD = 0; this.streets = 0;
    for (const c of this.cars) {
      if (!c.active) continue;
      const dx = c.x - s.pos.x, dz = c.z - s.pos.z, d = hypot(dx, dz), ahead = (dx * hx + dz * hz) / (d || 1);
      if (c.mode === 'drive') {
        if (d > TRAFFIC.despawn * this.reach || (ahead < -0.3 && d > TRAFFIC.despawnBehind * Math.min(this.reach, 1.5) && sp > 15) || !this.world.loaded(c.x, c.z, 10)) { c.active = false; continue; }
        c.stuck = c.speed < 0.3 ? c.stuck + dt : 0;
        // Nothing may block a street for good. Out of sight it just goes, in sight it fades after a long wait.
        if (c.stuck > 10 && (d > 160 || (ahead < 0 && d > 60))) { c.active = false; continue; }
        if (c.stuck > 30 && d > 40) c.leaving = true;
        if (!c.leaving) { n++; if (onStreet(E[c.legs[0].e])) this.streets++; if (d > spareD) { spareD = d; spare = c; } }
      }
    }
    this.activeCount = n;
    if (n > want + 1 && spare) spare.leaving = true;
    if ((this.pickAge += dt) > 0.4) this.refreshPick(player);
    for (let i = 0; i < 14 && n < want; i++) if (this.trySpawn(player, TRAFFIC.spawnSide * this.reach, TRAFFIC.spawnAhead * this.reach, true)) n++;
  }

  // ───────────────────────────── Decisions, 20 Hz ─────────────────────────────

  private buildLists() {
    for (let n = 0; n < this.nEnt; n++) this.laneHead[this.eKey[n]] = -1;
    for (let n = 0; n < this.nJ; n++) this.nodeHead[this.jNode[n]] = -1;
    this.nEnt = 0; this.nJ = 0;
    for (let i = 0; i < this.cars.length; i++) {
      const c = this.cars[i]; if (!c.active || c.mode !== 'drive') continue;
      let u = c.u;
      for (let k = 0; k < c.n; k++) {
        const l = c.legs[k]; if (k) u -= c.legs[k - 1].L + l.tl;
        if (!l.claimed) { if (c.wait > 0) this.addNode(l.node, i, k); break; }
        this.addLane(l.key, i, u);
        if (k > 0 || c.u < c.halfLength + 1) this.addNode(l.node, i, k);
      }
      // Until the tail is clear, whoever follows in the old lane still has to respect this car.
      const old = c.legs[LEGS - 1], tl = c.legs[0].tl;
      if (c.prevKey >= 0 && c.n < LEGS && c.prevL + tl + c.u < c.halfLength + 1) this.addNode(old.node, i, LEGS - 1); // long body, short block
      if (c.prevKey >= 0 && c.u < c.halfLength) this.addLane(c.prevKey, i, c.prevL + c.legs[0].tl + c.u);
    }
  }
  private addLane(key: number, car: number, u: number) { const n = this.nEnt; if (n >= ENT) return; this.eCar[n] = car; this.eKey[n] = key; this.eU[n] = u; this.eNext[n] = this.laneHead[key]; this.laneHead[key] = n; this.nEnt++; }
  private addNode(node: number, car: number, leg: number) { const n = this.nJ; if (n >= ENT) return; this.jCar[n] = car; this.jNode[n] = node; this.jLeg[n] = leg; this.jNext[n] = this.nodeHead[node]; this.nodeHead[node] = n; this.nJ++; }

  private leadGap = 0; private leadV = 0; private leadEnt = -1;
  /** Next car in front of position u on this lane. */
  private leader(key: number, me: number, u: number, hl: number): boolean {
    let best = 1e9, at = -1;
    for (let n = this.laneHead[key]; n >= 0; n = this.eNext[n]) { const o = this.eCar[n]; if (o === me) continue; const du = this.eU[n] - u; if ((du > 0 || (du === 0 && o < me)) && du < best) { best = du; at = n; } }
    if (at < 0) return false;
    const c = this.cars[this.eCar[at]]; this.leadEnt = at; this.leadGap = best - hl - c.halfLength; this.leadV = c.speed; return true;
  }

  /** May car `me` enter the junction before its leg k? Paths that never touch may share it. */
  private canClaim(c: Car, me: number, k: number, u: number): boolean {
    const l = c.legs[k], fast = l.v > 18;
    for (let n = this.nodeHead[l.node]; n >= 0; n = this.jNext[n]) {
      const oi = this.jCar[n]; if (oi === me) continue;
      const o = this.cars[oi], ol = o.legs[this.jLeg[n]]; if (!ol || ol.fromKey === l.fromKey) continue;
      if (!ol.claimed && !(o.wait > 2.5 && (o.wait > c.wait || (o.wait === c.wait && oi < me)))) continue; // it is not going, and has not waited longer than us
      if (ol.key === l.key) {                          // same destination: zip together if there is room
        if (!ol.claimed) return false;
        if (this.jLeg[n] >= o.n) continue;             // already through, the lane list has it
        let ou = o.u; for (let i = 1; i <= this.jLeg[n]; i++) ou -= o.legs[i - 1].L + o.legs[i].tl;
        const du = Math.abs(ou - u), vf = ou > u ? c.speed : o.speed, vl = ou > u ? o.speed : c.speed, dv = Math.max(0, vf - vl);
        if (du < c.halfLength + o.halfLength + 3 + vf * 0.7 + dv * dv / 7) return false;
        continue;
      }
      const r = c.halfWidth + o.halfWidth + (fast ? 0.3 : 0.6), r2 = r * r;
      for (let i = 0; i <= CN; i++) for (let j = 0; j <= CN; j++) { const dx = l.px[i] - ol.px[j], dz = l.pz[i] - ol.pz[j]; if (dx * dx + dz * dz < r2) return false; }
    }
    // Never enter without room to leave again.
    if (this.leader(l.key, me, u, c.halfLength) && this.leadV < 3 && this.eU[this.leadEnt] - this.cars[this.eCar[this.leadEnt]].halfLength < c.halfLength * 2 + 1.5) return false;
    if (l.L < c.halfLength * 2 + 3 && k + 1 < c.n && !c.legs[k + 1].claimed) return this.canClaim(c, me, k + 1, u - l.L - c.legs[k + 1].tl);
    return true;
  }

  private idm(v: number, gap: number, dv: number) {
    const s = TRAFFIC.standGap + Math.max(0, v * TRAFFIC.headway + v * dv / (2 * Math.sqrt(TRAFFIC.accel * TRAFFIC.brake))), q = s / Math.max(gap, 0.3);
    return TRAFFIC.accel * (1 - q * q);
  }

  private decide(player: PlayerCar, dt: number) {
    this.populate(player, dt);
    const cars = this.cars, ps = player.state, pc = Math.cos(ps.yaw), psn = Math.sin(ps.yaw);
    for (const c of cars) if (c.active && c.mode === 'drive') {
      const want = 60 + c.speed * 4; let d = c.legs[0].L - c.u;
      for (let k = 1; k < c.n; k++) d += c.legs[k].tl + c.legs[k].L;
      while (!c.ended && c.n < LEGS && d < want) { const l = c.legs[c.n]; if (this.planNext(c.legs[c.n - 1], l)) { d += l.tl + l.L; c.n++; } else c.ended = true; }
      if (c.ended && c.n === 1 && c.legs[0].L - c.u < Math.max(4, c.speed * 0.5)) c.leaving = true;
      this.probe(c);
    }
    this.buildLists();
    for (let i = 0; i < cars.length; i++) {
      const c = cars[i]; if (!c.active || c.mode !== 'drive') continue;
      const v = c.speed, l0 = c.legs[0]; let u = c.u, v0 = l0.v;
      // Build up speed on slip roads before joining.
      if (c.n > 1 && c.legs[1].v > v0) v0 = lerp(c.legs[1].v * 0.9, v0, clamp((l0.L - u) / 110, 0, 1));
      v0 *= c.vf * T.trafficSpeed;
      if (u >= 0) { this.at(l0.e, l0.dir, 0, l0.s0 + u); v0 = Math.min(v0, this.vProfile); } else v0 = Math.min(v0, l0.vt);
      let acc = 9, u2 = u;
      for (let k = 1; k < c.n; k++) { const d = c.legs[k - 1].L - u2; if (d > 90 && d > v * v / 5) break; v0 = Math.min(v0, Math.sqrt(c.legs[k].vt ** 2 + 2 * TRAFFIC.cornerBrake * Math.max(0, d))); u2 -= c.legs[k - 1].L + c.legs[k].tl; }
      acc = v > v0 ? Math.max(-7, (v0 - v) * 3) : TRAFFIC.accel * (1 - (v / Math.max(v0, 0.1)) ** 4);
      // Cars in front, along the route as far as we have right of way.
      const look = 20 + v * 5; let blocked = false; c.wait = Math.max(0, c.wait);
      for (let k = 0; k < c.n; k++) {
        const l = c.legs[k]; if (k) u -= c.legs[k - 1].L + l.tl;
        if (k && -u - l.tl > look) break;
        if (!l.claimed) {
          const toLine = -u - l.tl, near = 7 + v * 1.4 + v * v / 7;
          if (toLine > near) break;
          // Only the first car in the queue may ask.
          const pk = c.legs[k - 1], first = !this.leader(pk.key, i, u + l.tl + pk.L, c.halfLength) || this.queueClear(pk.key);
          if (first && this.canClaim(c, i, k, u)) {
            let uu = u;
            for (let m = k; m < c.n; m++) {
              const q = c.legs[m]; if (m > k) { if (q.claimed || c.legs[m - 1].L >= c.halfLength * 2 + 3) break; uu -= c.legs[m - 1].L + q.tl; }
              q.claimed = true; this.addLane(q.key, i, uu); this.addNode(q.node, i, m);
            }
            c.wait = 0;
          } else { if (first) c.wait += dt; blocked = true; acc = Math.min(acc, this.idm(v, toLine - c.halfLength + TRAFFIC.standGap, v)); break; }
        }
        if (this.leader(l.key, i, u, c.halfLength)) acc = Math.min(acc, this.idm(v, this.leadGap, v - this.leadV));
      }
      if (!blocked) c.wait = 0;
      acc = Math.min(acc, this.watch(c, i, player, pc, psn));
      c.acc = clamp(acc, -9, TRAFFIC.accel);
      c.brakeHold = c.acc < -1.3 || (v < 0.4 && c.acc < 0.3) ? 0.25 : Math.max(0, c.brakeHold - dt); c.braking = c.brakeHold > 0;
    }
  }
  /** True if the car found by leader() already owns its way through the junction ahead of both. */
  private queueClear(key: number) {
    const o = this.cars[this.eCar[this.leadEnt]]; if (o.legs[0].key !== key) { for (let k = 1; k < o.n; k++) if (o.legs[k].key === key) return k + 1 >= o.n || o.legs[k + 1].claimed; return true; }
    return o.n < 2 || o.legs[1].claimed;
  }

  /** Things that the lane lists do not know: the player, wrecks, and bodies that stick out of their lane. */
  private watch(c: Car, me: number, player: PlayerCar, pc: number, ps: number): number {
    let acc = 9; const P = player.state, v = c.speed;
    { // A player going our way or dawdling is an obstacle. One racing towards us is not: braking would not help and swerving would be unfair.
      const dx = P.pos.x - c.x, dz = P.pos.z - c.z, fd = dx * c.fx + dz * c.fz;
      if (fd > 0 && fd < 70 && Math.abs(P.pos.y - c.y) < 3) {
        const lat = Math.abs(dx * -c.fz + dz * c.fx), vp = P.vel.x * c.fx + P.vel.z * c.fz, dot = Math.abs(-ps * c.fx - pc * c.fz);
        const side = Math.sqrt(Math.max(0, 1 - dot * dot)), ew = dot * CAR.halfWidth + side * CAR.halfLength, el = dot * CAR.halfLength + side * CAR.halfWidth;
        if (vp > -4 && P.speed < 40 && lat < c.halfWidth + ew + 0.15) { const gap = fd - c.halfLength - el; if (gap > -1.5) acc = Math.min(acc, this.idm(v, gap, v - Math.max(0, vp))); }
      }
    }
    for (let j = 0; j < this.cars.length; j++) {
      const o = this.cars[j]; if (j === me || !o.active) continue;
      const dx = o.x - c.x, dz = o.z - c.z, d2 = dx * dx + dz * dz, wreck = o.mode === 'knocked', R = wreck ? 45 : 16; if (d2 > R * R || Math.abs(o.y - c.y) > 3.5) continue;
      const fd = dx * c.fx + dz * c.fz; if (fd <= 0) continue;
      const lat = Math.abs(dx * -c.fz + dz * c.fx);
      if (wreck) { if (lat < c.halfWidth + 1.6) acc = Math.min(acc, this.idm(v, fd - c.halfLength - 2.2, v)); continue; }
      const dot = c.fx * o.fx + c.fz * o.fz; if (dot < -0.75) continue;
      const side = Math.sqrt(Math.max(0, 1 - dot * dot)), a = Math.abs(dot), ew = a * o.halfWidth + side * o.halfLength, el = a * o.halfLength + side * o.halfWidth;
      if (lat > c.halfWidth + ew + 0.2) continue;
      const gap = fd - c.halfLength - el; if (gap > 6 || gap < -3) continue;
      // If each is in front of the other, one has to go: the one that is further into its turn.
      const back = -(dx * o.fx + dz * o.fz);
      if (back > 0 && Math.abs(dx * -o.fz + dz * o.fx) < o.halfWidth + a * c.halfWidth + side * c.halfLength + 0.2 && (fd > back || (fd === back && me < j))) continue;
      acc = Math.min(acc, this.idm(v, Math.max(gap, 0.4), v - Math.max(0, o.speed * dot)));
    }
    return acc;
  }

  // ───────────────────────────── Motion ─────────────────────────────

  private drive(c: Car, dt: number) {
    c.speed = Math.max(0, c.speed + c.acc * dt); c.u += c.speed * dt;
    while (c.u > c.legs[0].L) {
      if (c.n < 2) { if (c.ended) { c.active = false; return; } c.u = c.legs[0].L; c.speed = 0; break; } // route not planned yet, next tick will
      const old = c.legs.shift()!; c.legs.push(old); c.prevKey = old.key; c.prevL = old.L; c.n--; c.u -= old.L + c.legs[0].tl;
    }
    if (c.leaving) { c.fade -= dt * 2; if (c.fade <= 0) { c.active = false; return; } } else if (c.fade < 1) c.fade = Math.min(1, c.fade + dt * 2);
    this.pose(c);
    const k = 1 - Math.exp(-9 * dt); c.gOff += (c.gOffT - c.gOff) * k; c.nx += (c.tnx - c.nx) * k; c.ny += (c.tny - c.ny) * k; c.nz += (c.tnz - c.nz) * k;
    this.place(c, dt);
  }
  /** Position and heading from the route. */
  private pose(c: Car) {
    const l = c.legs[0];
    if (c.u >= 0) { this.at(l.e, l.dir, l.off, l.s0 + c.u); const p = this.p; c.x = p.x; c.z = p.z; c.roadY = p.y; c.fx = p.fx; c.fz = p.fz; return; }
    const d = Math.max(0, l.tl + c.u); let i = 0; while (i < CN - 1 && l.cum[i + 1] < d) i++;
    const t = clamp((i + (d - l.cum[i]) / ((l.cum[i + 1] - l.cum[i]) || 1)) / CN, 0, 1), m = 1 - t, A = m * m * m, B = 3 * m * m * t, C = 3 * m * t * t, D = t * t * t, q = l.c;
    c.x = A * q[0] + B * q[2] + C * q[4] + D * q[6]; c.z = A * q[1] + B * q[3] + C * q[5] + D * q[7]; c.roadY = q[8] + (q[9] - q[8]) * (d / l.tl);
    const e = m * m, f = 2 * m * t, g = t * t, tx = e * (q[2] - q[0]) + f * (q[4] - q[2]) + g * (q[6] - q[4]), tz = e * (q[3] - q[1]) + f * (q[5] - q[3]) + g * (q[7] - q[5]), n = hypot(tx, tz) || 1;
    c.fx = tx / n; c.fz = tz / n;
  }
  /** Sample the real ground now and then. The graph height keeps the query on the right level of a bridge. */
  private probe(c: Car) {
    const h = this.hit, ok = this.world.groundAt(c.x, c.z, c.roadY + 1.2, h) && Math.abs(h.y - c.roadY) < 1.5 && h.surface !== Surface.Ramp;
    if (ok) { c.gOffT = h.y - c.roadY; c.tnx = h.nx; c.tny = h.ny; c.tnz = h.nz; } else { c.gOffT = 0; c.tnx = 0; c.tny = 1; c.tnz = 0; }
  }
  private place(c: Car, dt: number) {
    c.y = c.roadY + c.gOff; const yaw = Math.atan2(-c.fx, -c.fz); c.yaw = dt > 0 ? dampAngle(c.yaw, yaw, 13, dt) : yaw; c.vx = c.fx * c.speed; c.vy = 0; c.vz = c.fz * c.speed;
    const dive = clamp(c.acc * 0.0045, -0.03, 0.015); // nose dips under braking, which reads well from behind
    let nx = c.nx - c.fx * dive, ny = c.ny, nz = c.nz - c.fz * dive; const n = hypot(nx, ny, nz) || 1; nx /= n; ny /= n; nz /= n;
    quatFromYawNormal(c.yaw, nx, ny, nz, c.quat);
  }

  // ───────────────────────────── Knocked cars ─────────────────────────────

  private knock(c: Car, vx: number, vy: number, vz: number, wx: number, wy: number, wz: number) {
    if (c.mode === 'drive') { c.mode = 'knocked'; const q = c.quat, hh = c.height / 2; c.cx = c.x + 2 * (q.x * q.y - q.w * q.z) * hh; c.cy = c.y + (1 - 2 * (q.x * q.x + q.z * q.z)) * hh; c.cz = c.z + 2 * (q.y * q.z + q.w * q.x) * hh; c.gy = c.y; }
    c.t = 0; c.gt = 0; c.vx = vx; c.vy = vy; c.vz = vz; c.wx = wx; c.wy = wy; c.wz = wz; c.braking = false; c.fade = 1;
  }

  private tumble(c: Car, dt: number) {
    c.t += dt; if (c.t > 3.6) { c.fade = 1 - (c.t - 3.6) / 0.9; if (c.fade <= 0) { c.active = false; return; } }
    c.vy -= T.gravity * dt; c.cx += c.vx * dt; c.cy += c.vy * dt; c.cz += c.vz * dt;
    quatIntegrate(c.quat, c.wx, c.wy, c.wz, dt);
    const q = c.quat, hw = c.halfWidth, hh = c.height / 2, hl = c.halfLength;
    // world-up expressed in the body: how far the lowest corner hangs below the centre
    const ux = 2 * (q.x * q.y + q.w * q.z), uy = 1 - 2 * (q.x * q.x + q.z * q.z), uz = 2 * (q.y * q.z - q.w * q.x), ext = Math.abs(ux) * hw + Math.abs(uy) * hh + Math.abs(uz) * hl;
    if ((c.gt -= dt) <= 0) { c.gt = 0.03; c.gy = this.world.groundAt(c.cx, c.cz, c.cy + 0.6, this.hit) ? this.hit.y : -999; if (c.gy === -999) { c.active = false; return; } }
    if (c.cy - ext < c.gy) {
      c.cy = c.gy + ext; if (c.vy < -2) { const bite = 1 - Math.min(0.3, -c.vy * 0.03); c.vx *= bite; c.vz *= bite; c.vy *= -0.32; } else if (c.vy < 0) c.vy = 0;
      const sp = hypot(c.vx, c.vz), f = Math.max(0, 1 - (13 / Math.max(sp, 0.01) + 0.3) * dt); c.vx *= f; c.vz *= f;
      // Rolling contact: a body on its side or roof picks up spin from the road, one on its wheels just slides. Heavy ones slide too.
      const k = 1 - Math.exp(-(uy > 0.75 ? 7 : 4) * dt), roll = uy > 0.75 ? 0 : clamp((sp - 6) / 14, 0, 1) * Math.min(1, 7.5 / Math.max(sp, 1)) * (1 - 0.85 * c.heavy);
      c.wx += (c.vz * roll - c.wx) * k; c.wz += (-c.vx * roll - c.wz) * k; c.wy *= Math.exp(-(uy > 0.75 ? 1.2 : 2.5) * dt);
      // The road pushes up at the lowest corner, so the body topples onto a face. Soft signs let it come to rest there.
      const bx = -clamp(ux * 8, -1, 1) * hw, by = -clamp(uy * 8, -1, 1) * hh, bz = -clamp(uz * 8, -1, 1) * hl, g = T.gravity / (0.35 * hl * hl + 0.8) * dt;
      const rx = (1 - 2 * (q.y * q.y + q.z * q.z)) * bx + 2 * (q.x * q.y - q.w * q.z) * by + 2 * (q.x * q.z + q.w * q.y) * bz, rz = 2 * (q.x * q.z - q.w * q.y) * bx + 2 * (q.y * q.z + q.w * q.x) * by + (1 - 2 * (q.x * q.x + q.y * q.y)) * bz;
      c.wx -= rz * g; c.wz += rx * g;
    }
    // Walls
    const R = 1.3; this.wallCar = c; this.world.wallsNear(c.cx - R, c.cz - R, c.cx + R, c.cz + R, this.onWall);
    c.speed = hypot(c.vx, c.vz); c.fx = -2 * (q.x * q.z + q.w * q.y); c.fz = -(1 - 2 * (q.x * q.x + q.y * q.y)); c.yaw = Math.atan2(-c.fx, -c.fz);
    c.x = c.cx - 2 * (q.x * q.y - q.w * q.z) * hh; c.y = c.cy - (1 - 2 * (q.x * q.x + q.z * q.z)) * hh; c.z = c.cz - 2 * (q.y * q.z + q.w * q.x) * hh;
  }
  private readonly onWall = (w: Wall) => {
    const c = this.wallCar!; if (c.cy > w.y1 + 0.4 || c.cy < w.y0) return;
    const dx = w.bx - w.ax, dz = w.bz - w.az, t = clamp(((c.cx - w.ax) * dx + (c.cz - w.az) * dz) / (dx * dx + dz * dz || 1), 0, 1);
    let nx = c.cx - w.ax - dx * t, nz = c.cz - w.az - dz * t; const d = hypot(nx, nz); if (d > 1.3 || d < 1e-4) return;
    nx /= d; nz /= d; c.cx += nx * (1.3 - d); c.cz += nz * (1.3 - d);
    const vn = c.vx * nx + c.vz * nz; if (vn < 0) { c.vx -= nx * vn * 1.35; c.vz -= nz * vn * 1.35; c.vx *= 0.8; c.vz *= 0.8; c.wy += (this.rnd() - 0.5) * 4; }
  };

  // ───────────────────────────── Player ─────────────────────────────

  private depLong = 0; private depLat = 0; private depSep = 0; private latSide = 1; private longSide = 1;
  /** Boxes in plan view. Sets depSep (> 0 apart, < 0 overlapping) and the overlap along and across the traffic car. */
  private boxes(c: Car, px: number, pz: number, fx: number, fz: number) {
    const dx = px - c.x, dz = pz - c.z, dot = Math.abs(fx * c.fx + fz * c.fz), sin = Math.sqrt(Math.max(0, 1 - dot * dot));
    const l = dx * c.fx + dz * c.fz, w = dx * -c.fz + dz * c.fx, l2 = dx * fx + dz * fz, w2 = dx * -fz + dz * fx;
    const a = Math.abs(l) - c.halfLength - dot * CAR.halfLength - sin * CAR.halfWidth, b = Math.abs(w) - c.halfWidth - dot * CAR.halfWidth - sin * CAR.halfLength;
    const a2 = Math.abs(l2) - CAR.halfLength - dot * c.halfLength - sin * c.halfWidth, b2 = Math.abs(w2) - CAR.halfWidth - dot * c.halfWidth - sin * c.halfLength;
    this.depSep = Math.max(a, b, a2, b2); this.depLong = -a2; this.depLat = -b2; this.latSide = w2 >= 0 ? 1 : -1; this.longSide = l2 >= 0 ? 1 : -1;
  }

  private interact(dt: number, player: PlayerCar, emit: Emit) {
    const s = player.state, px = s.pos.x, py = s.pos.y, pz = s.pos.z, fx = -Math.sin(s.yaw), fz = -Math.cos(s.yaw), cars = this.cars;
    if (this.chainLeft > 0 && (this.chainLeft -= dt) <= 0) this.chain = 0;
    let wrecks = false;
    for (const c of cars) {
      if (!c.active) continue; if (c.mode === 'knocked') wrecks = true;
      const dx = px - c.x, dz = pz - c.z, d2 = dx * dx + dz * dz; if (c.noHit > 0) c.noHit -= dt;
      if (d2 > 400) { if (d2 > 3600) c.passed = false; c.passGap = 99; c.approaching = false; continue; }
      const rvx = s.vel.x - c.vx, rvz = s.vel.z - c.vz, rel = hypot(rvx, rvz);
      // Sub-step along the relative motion so that nothing tunnels, whatever dt is.
      const steps = Math.min(8, Math.ceil(rel * dt)) || 1, dy = py > c.y ? py - c.y - c.height : c.y - py - CAR.height; let gap = 99;
      for (let k = steps - 1; k >= 0; k--) {
        const back = k / steps * dt; this.boxes(c, px - rvx * back, pz - rvz * back, fx, fz); gap = Math.min(gap, this.depSep);
        if (this.depSep < 0) break;
      }
      if (gap < 0 && dy < 0) { if (c.noHit <= 0) { this.contact(c, player, rel, emit); if (c.noHit > 0) { c.passed = true; } } continue; }
      if (c.mode !== 'drive' || c.fade < 0.5) continue;
      c.passGap = Math.min(c.passGap, dy > 0 ? hypot(Math.max(0, gap), dy) : gap);
      const closing = dx * rvx + dz * rvz < 0; if (closing) c.approaching = true;
      else if (c.approaching) {                        // the moment of passing
        if (!c.passed && c.passGap < TRAFFIC.nearGap && rel > TRAFFIC.nearRel && s.speed > TRAFFIC.nearPlayer) {
          c.passed = true; this.chain++; this.chainLeft = TRAFFIC.chainTime;
          emit({ type: 'nearMiss', x: c.x, y: c.y + 0.7, z: c.z, oncoming: c.fx * s.vel.x + c.fz * s.vel.z < -0.3 * s.speed, chain: this.chain });
        }
        c.approaching = false; c.passGap = 99;
      }
    }
    if (wrecks) this.pileUp();
  }

  private contact(c: Car, player: PlayerCar, rel: number, emit: Emit) {
    const s = player.state, vp = Math.max(s.speed, 0.01), ux = s.vel.x / vp, uz = s.vel.z / vp, fx = -Math.sin(s.yaw), fz = -Math.cos(s.yaw), rx = -fz, rz = fx;
    // depLong/depLat are in the player's frame, latSide = player is right (+1) or left of the other car along the player's right axis.
    const rvx = s.vel.x - c.vx, rvz = s.vel.z - c.vz, side = this.latSide, inFront = this.longSide < 0;
    const closeLong = Math.abs(rvx * fx + rvz * fz), closeLat = Math.abs(rvx * rx + rvz * rz), overlap = this.depLat / (2 * Math.min(CAR.halfWidth, c.halfWidth));
    const x = (s.pos.x + c.x) / 2, z = (s.pos.z + c.z) / 2, y = s.pos.y + 0.6;
    if (c.mode === 'knocked') {                        // brushing a wreck aside: plenty of noise, little cost
      if (rel < 3) return;
      player.kick(-ux * vp * 0.02, 0, -uz * vp * 0.02); c.noHit = 0.45; emit({ type: 'trafficHit', x, y, z, impact: rel * 0.3 });
      this.knock(c, ux * vp * 0.95 - rx * side * 4, 3 + this.rnd() * 2, uz * vp * 0.95 - rz * side * 4, c.wx, c.wy + (this.rnd() - 0.5) * 6, c.wz); return;
    }
    const front = this.depLong / Math.max(closeLong, 0.1) < this.depLat / Math.max(closeLat, 0.1) && overlap > 0.3;
    if (front && !inFront && c.speed > vp) {           // the other car runs into us: a shove, and it brakes
      const cl = c.speed - vp; c.speed = Math.max(0, vp * 0.7); c.acc = -6; c.noHit = 0.5; player.kick(c.fx * cl * 0.45, 0, c.fz * cl * 0.45, 0);
      if (cl > 2) emit({ type: 'trafficHit', x, y, z, impact: cl }); return;
    }
    if (rel < 5) {                                     // leaning on each other at walking pace
      const push = front ? 0 : side * 0.6, stop = front && inFront ? Math.max(0, s.forwardSpeed - c.speed) * 0.9 + 0.3 : 0;
      player.kick(rx * push - fx * stop, 0, rz * push - fz * stop); if (!front) c.speed *= 0.98; c.noHit = 0.05; return;
    }
    const dot = c.fx * ux + c.fz * uz, h = c.heavy;
    c.noHit = 0.5; emit({ type: 'trafficHit', x, y, z, impact: front ? rel : rel * 0.45 });
    if (!front) {
      const loss = TRAFFIC.lossGlance * (1 + h), out = 1.6 + Math.min(3, closeLat * 0.35) + h; // glance: both go their own way
      player.kick(-ux * vp * loss + rx * side * out, 0, -uz * vp * loss + rz * side * out, side * -0.25);
      const push = (4 + rel * 0.06) * (1 - 0.6 * h);
      this.knock(c, c.vx + ux * rel * 0.18 - rx * side * push, 2.2 * (1 - 0.6 * h) + rel * 0.02, c.vz + uz * rel * 0.18 - rz * side * push, uz * 2.5 * side * (1 - h * 0.7), side * (3 + this.rnd() * 3) * (1 - h * 0.6), -ux * 2.5 * side * (1 - h * 0.7));
      return;
    }
    // Square hit: cost runs from "traffic check" to head-on with the angle between the two directions.
    let loss = dot > 0 ? lerp(TRAFFIC.lossCross, TRAFFIC.lossSame, clamp(dot * 1.3, 0, 1)) : lerp(TRAFFIC.lossCross, TRAFFIC.lossHead, clamp(-dot * 1.3, 0, 1));
    loss *= clamp(rel / (0.6 * vp), 0.3, 1.1); loss = Math.min(0.72, loss * (1 + h * (dot > 0.3 ? 1.3 : 0.2)));
    const off = clamp(this.depLat > 0 ? 1 - overlap * 0.8 : 1, 0.15, 1), yawKick = dot < -0.3 ? side * -off * 1.5 : side * -off * 0.25;
    player.kick(-ux * vp * loss + rx * side * off * 2, 0, -uz * vp * loss + rz * side * off * 2, yawKick);
    // Thrown ahead faster than the player keeps going, up, and to the side it was struck on: out of the way.
    const after = vp * (1 - loss), light = 1 - 0.8 * h, along = after * 1.04 + 5, across = (3 + rel * 0.07 + this.rnd() * 2) * light, up = (3.5 + rel * (dot < -0.3 ? 0.075 : 0.06) + this.rnd() * 1.5) * light;
    const flip = (2.5 + rel * 0.055 + this.rnd() * 2) * light, twist = (this.rnd() - 0.5) * 3 - side * 2.5 * light;
    this.knock(c, ux * along - rx * side * across, up, uz * along - rz * side * across, uz * flip, twist, -ux * flip);
  }

  /** Flying wrecks take other cars with them. */
  private pileUp() {
    for (const k of this.cars) {
      if (!k.active || k.mode !== 'knocked' || k.speed < 7) continue;
      for (const c of this.cars) {
        if (!c.active || c.mode !== 'drive') continue;
        const dx = c.x - k.cx, dz = c.z - k.cz, r = 1.6 + c.halfWidth, l = dx * c.fx + dz * c.fz, w = dx * -c.fz + dz * c.fx;
        if (Math.abs(l) > c.halfLength + 1.6 || Math.abs(w) > r || Math.abs(c.y + c.height / 2 - k.cy) > c.height / 2 + 0.8) continue;
        const d = hypot(dx, dz) || 1, m = 0.55 * (1 - 0.6 * c.heavy), imp = k.speed;
        this.knock(c, c.vx * 0.4 + k.vx * m + dx / d * 3, 2 + imp * 0.05, c.vz * 0.4 + k.vz * m + dz / d * 3, k.vz * 0.08, (this.rnd() - 0.5) * 6, -k.vx * 0.08); c.noHit = 0.2;
        k.vx *= 0.6; k.vz *= 0.6; return;
      }
    }
  }
}
