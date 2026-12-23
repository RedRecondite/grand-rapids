/**
 * Checks for hand-placed stunts on the real map: is the run-up clear, where does the car come down, does a gate
 * really fill an opening. Used by tests/layout.test.ts and the other tools here.
 */
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { CAR, Surface, WallKind, type BillboardDef, type GameEvent, type GateDef, type GroundHit, type RampDef, type Wall, type WorldSim } from '../../src/contracts';
import { clamp, wrapAngle } from '../../src/core/math';
import { rampSlope, StuntWorld } from '../../src/sim/stunts';
import { T } from '../../src/sim/tuning';
import { Vehicle } from '../../src/sim/vehicle';
import { parseMap } from '../../src/world/mapFile';
import { MapWorldSim } from '../../src/world/worldSim';

export const MAP_FILE = new URL('../../assets/map.bin.gz', import.meta.url);
export function loadSim(file: string | URL = MAP_FILE): MapWorldSim {
  const b = gunzipSync(readFileSync(file));
  return new MapWorldSim(parseMap(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer));
}
export const newHit = (): GroundHit => ({ y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road });
export const fwd = (yaw: number) => ({ fx: -Math.sin(yaw), fz: -Math.cos(yaw) });
/** Half width of the lane a car needs, with a little air either side. */
export const LANE = CAR.halfWidth + 0.5;
export const LANDABLE = new Set([Surface.Road, Surface.Parking, Surface.Grass, Surface.Deck, Surface.Path, Surface.Sidewalk]);

const WALL_LOW = 0.35, WALL_HIGH = 1.2;         // body band the vehicle collides with
function distSegSeg(ax: number, az: number, bx: number, bz: number, cx: number, cz: number, dx: number, dz: number) {
  const o = (px: number, pz: number, qx: number, qz: number, rx: number, rz: number) => (qx - px) * (rz - pz) - (qz - pz) * (rx - px);
  if (o(ax, az, bx, bz, cx, cz) * o(ax, az, bx, bz, dx, dz) < 0 && o(cx, cz, dx, dz, ax, az) * o(cx, cz, dx, dz, bx, bz) < 0) return 0;
  const p = (px: number, pz: number, sx: number, sz: number, ex: number, ez: number) => { const ux = ex - sx, uz = ez - sz, t = clamp(((px - sx) * ux + (pz - sz) * uz) / (ux * ux + uz * uz || 1), 0, 1); return Math.hypot(px - sx - ux * t, pz - sz - uz * t); };
  return Math.min(p(ax, az, cx, cz, dx, dz), p(bx, bz, cx, cz, dx, dz), p(cx, cz, ax, az, bx, bz), p(dx, dz, ax, az, bx, bz));
}
/** First wall a car-wide body meets going a -> b at height y. */
export function wallOn(w: WorldSim, ax: number, az: number, bx: number, bz: number, y: number, half = LANE): Wall | null {
  let found: Wall | null = null;
  w.wallsNear(Math.min(ax, bx) - half, Math.min(az, bz) - half, Math.max(ax, bx) + half, Math.max(az, bz) + half, q => {
    if (found || q.y1 < y + WALL_LOW || q.y0 > y + WALL_HIGH) return;
    if (distSegSeg(ax, az, bx, bz, q.ax, q.az, q.bx, q.bz) < half) found = q;
  });
  return found;
}
/** Inside a building: count crossings of a ray with building walls. Bridge abutments share the kind but are rare. */
export function inBuilding(w: MapWorldSim, x: number, z: number): boolean {
  const I = w.map.bldInfo, P = w.map.bldXZ;
  for (let b = 0; b < I.length; b += 6) {
    const s = I[b], n = I[b + 1]; if (Math.abs(P[s * 2] - x) > 400 || Math.abs(P[s * 2 + 1] - z) > 400) continue;
    let inside = false;
    for (let i = 0, j = n - 1; i < n; j = i++) { const ax = P[(s + i) * 2], az = P[(s + i) * 2 + 1], bx = P[(s + j) * 2], bz = P[(s + j) * 2 + 1]; if (az > z !== bz > z && x < (bx - ax) * (z - az) / (bz - az) + ax) inside = !inside; }
    if (inside) return true;
  }
  return false;
}

export interface Clear { length: number; why: string; paved: number; endY: number }
/** Walks a straight, car-wide strip from (x,z) and says how far it stays drivable. */
export function straightClear(w: WorldSim, x: number, z: number, y: number, yaw: number, max: number, half = LANE, step = 1): Clear {
  const { fx, fz } = fwd(yaw), h = newHit(); let paved = 0, py = y;
  for (let s = 0; s < max; s += step) {
    const ax = x + fx * s, az = z + fz * s, bx = ax + fx * step, bz = az + fz * step, done = (why: string): Clear => ({ length: s, why, paved: paved / Math.max(s, 1), endY: py });
    if (wallOn(w, ax, az, bx, bz, py, half)) return done('wall');
    let mid = py;
    for (const u of [-half, half, 0]) {
      if (!w.groundAt(bx - fz * u, bz + fx * u, py + 0.9, h)) return done('edge of map');
      if (h.surface === Surface.Water) return done('water');
      if (Math.abs(h.y - py) > 0.55 * step + 0.12) return done(`step ${(h.y - py).toFixed(2)}`);
      if (u === 0) { mid = h.y; if (h.surface !== Surface.Grass && h.surface !== Surface.Path) paved += step; }
    }
    py = mid;
  }
  return { length: max, why: '', paved: paved / max, endY: py };
}

export interface Flight { speed: number; ok: boolean; why: string; x: number; y: number; z: number; surface: Surface; airTime: number; distance: number; drop: number; clearance: number; roll: number; over: string[]; pts: [number, number, number][] }
/** Pure ballistic flight of the car's centre from the lip of the ramp. `w` must include the ramp. */
export function fly(w: WorldSim, r: RampDef, speed: number, rollWanted = 40): Flight {
  const { fx, fz } = fwd(r.yaw), h = newHit(), dt = 1 / 120;
  let x = r.x + fx * r.length, z = r.z + fz * r.length, y = r.y;
  // the ground under the foot and under the lip decide how the ramp sits
  w.groundAt(r.x + fx * 0.01, r.z + fz * 0.01, r.y + 1.5, h); const footY = h.y;
  w.groundAt(x - fx * 0.05, z - fz * 0.05, footY + r.height + 3, h); y = h.y;
  const a = Math.atan(-(h.nx * fx + h.nz * fz) / h.ny), vh = speed * Math.cos(a); let vy = speed * Math.sin(a);
  const f: Flight = { speed, ok: false, why: '', x, y, z, surface: Surface.Ramp, airTime: 0, distance: 0, drop: 0, clearance: 0, roll: 0, over: [], pts: [[x, y, z]] };
  const lipX = x, lipZ = z, lipY = y; x += fx * 0.1; z += fz * 0.1;
  for (let k = 1; k < 120 * 8; k++) {
    const nx = x + fx * vh * dt, nz = z + fz * vh * dt; vy -= T.gravity * dt; const ny = y + vy * dt;
    const wall = wallOn(w, x, z, nx, nz, Math.min(y, ny));
    if (wall) { f.why = `hits a ${WallKind[wall.kind]} wall in the air`; break; }
    x = nx; z = nz; f.airTime = k * dt;
    if (!w.groundAt(x, z, Math.max(y, ny) + 0.6, h)) { f.why = 'leaves the map'; break; }
    y = ny; f.clearance = Math.max(f.clearance, y - h.y); if (k % 6 === 0) f.pts.push([x, y, z]);
    if (y <= h.y) {
      y = h.y; f.surface = h.surface;
      if (h.surface === Surface.Water) f.why = 'lands in water';
      else if (!LANDABLE.has(h.surface)) f.why = `lands on ${Surface[h.surface]}`;
      else { const c = straightClear(w, x, z, y, r.yaw, rollWanted, CAR.halfWidth + 0.1); f.roll = c.length; if (c.length < rollWanted) f.why = `only ${c.length} m to roll out (${c.why})`; else f.ok = true; }
      break;
    }
  }
  if (!f.ok && !f.why) f.why = 'never lands';
  f.x = x; f.y = y; f.z = z; f.distance = Math.hypot(x - lipX, z - lipZ); f.drop = lipY - y; f.pts.push([x, y, z]);
  return f;
}
/** What the car passes over: streets, highways, bridges, water. */
export function passesOver(w: WorldSim, f: Flight): string[] {
  const out: string[] = [], h = newHit();
  for (const [x, y, z] of f.pts) {
    if (!w.groundAt(x, z, y + 0.5, h)) continue;
    if (h.surface === Surface.Water && !out.includes('water')) out.push('water');
    const r = w.nearestRoad(x, h.y, z, 7); if (!r || Math.abs(r.y - h.y) > 2) continue;
    const e = w.graph.edges[r.edge], n = `${e.name || e.cls}${e.cls === 'motorway' ? '*' : ''}`; if (!out.includes(n)) out.push(n);
  }
  return out;
}

export interface Placement { footError: number; tilt: number; bump: number; surface: Surface; wall: boolean; freeLeft: number; freeRight: number; traffic: number; props: number; /** stands in the middle of a street crossing */ junction: boolean }
/** How the ramp body itself sits: level ground, nothing inside it, and room to drive past. `w` = map without ramps. */
export function sit(w: MapWorldSim, r: RampDef): Placement {
  const { fx, fz } = fwd(r.yaw), rx = -fz, rz = fx, h = newHit(), hw = r.width / 2;
  w.groundAt(r.x, r.z, r.y + 1.5, h); const footError = h.y - r.y, surface = h.surface;
  let tilt = 0, bump = 0, wall = false, prev = h.y;
  for (let s = 0; s <= r.length; s++) {
    const cx = r.x + fx * s, cz = r.z + fz * s; w.groundAt(cx, cz, prev + 1.5, h); const y = h.y; bump = Math.max(bump, Math.abs(y - prev)); prev = y;
    for (const u of [-hw, hw]) if (w.groundAt(cx + rx * u, cz + rz * u, y + 1.5, h)) tilt = Math.max(tilt, Math.abs(h.y - y));
    if (s && wallOn(w, cx - fx, cz - fz, cx, cz, y, hw + 0.2)) wall = true;
  }
  // room beside it: how far one can go sideways from its flank, at the foot, middle and lip
  const room = (side: number) => {
    let free = 12;
    for (const s of [0, r.length / 2, r.length]) for (let u = 0.5; u < free; u += 0.5) {
      const x = r.x + fx * s + rx * side * (hw + u), z = r.z + fz * s + rz * side * (hw + u);
      if (!w.groundAt(x, z, r.y + 4, h) || Math.abs(h.y - r.y) > 2.5 || h.surface === Surface.Water || h.surface === Surface.Grass || wallOn(w, x - rx * side * 0.5, z - rz * side * 0.5, x, z, h.y, 0.05)) { free = u - 0.5; break; }
    }
    return free;
  };
  let props = 0;
  for (const P of [w.map.trees, w.map.lamps, w.map.signals]) for (let i = 0; i < P.length; i += 4) {
    const dx = P[i] - r.x, dz = P[i + 2] - r.z; if (Math.abs(dx) > 260 || Math.abs(dz) > 260) continue;
    const s = dx * fx + dz * fz, u = Math.abs(dx * rx + dz * rz);
    if ((s > -120 && s < 0 && u < 1.4) || (s >= 0 && s < r.length + 1 && u < hw + 0.3) || (s > r.length && s < r.length + 25 && u < 1.4)) props++;
  }
  const junction = w.graph.nodes.some(n => {
    const dx = n.x - r.x, dz = n.z - r.z, s = dx * fx + dz * fz, u = Math.abs(dx * rx + dz * rz);
    return s > -9 && s < r.length + 9 && u < hw + 7 && Math.abs(n.y - r.y) < 4 && n.edges.filter(i => w.graph.edges[i].cls !== 'service').length > 2;
  });
  return { footError, tilt, bump, surface, wall, freeLeft: room(-1), freeRight: room(1), traffic: trafficOverlap(w, r), props, junction };
}
/** Metres by which passing traffic (which ignores ramps) would cut into the ramp. 0 = none. */
export function trafficOverlap(w: MapWorldSim, r: RampDef): number {
  const { fx, fz } = fwd(r.yaw), rx = -fz, rz = fx; let worst = 0;
  const near = w.nearestRoad(r.x + fx * r.length / 2, r.y, r.z + fz * r.length / 2, 14, e => e.cls !== 'service');
  if (!near || Math.abs(near.y - r.y) > 4) return 0;
  const e = w.graph.edges[near.edge], lw = e.width / Math.max(e.lanes, e.oneway ? 1 : 2), n = Math.round(e.width / lw);
  for (let i = 0; i < n; i++) {
    const off = -e.width / 2 + lw * (i + 0.5), x = near.x + Math.cos(near.yaw) * off, z = near.z - Math.sin(near.yaw) * off;
    const s = (x - r.x) * fx + (z - r.z) * fz, u = Math.abs((x - r.x) * rx + (z - r.z) * rz);
    if (Math.abs(Math.sin(wrapAngle(near.yaw - r.yaw))) < 0.35) worst = Math.max(worst, r.width / 2 + 1.05 - u);
    else if (s > -4 && s < r.length + 4) worst = Math.max(worst, 3);
  }
  return worst;
}

export interface RealJump { speed: number; lipSpeed: number; ok: boolean; why: string; airTime: number; distance: number; x: number; y: number; z: number; surface: Surface; hits: number; pts: [number, number, number][]; name: string }
/** The actual car: starts `run` metres back at `speed`, holds it, and takes the ramp hands-off. */
export function driveJump(w: WorldSim, r: RampDef, speed: number, run = 110, after = 1.2): RealJump {
  const { fx, fz } = fwd(r.yaw), car = new Vehicle(w), s = car.state, h = newHit(), dt = 1 / 120;
  const x0 = r.x - fx * run, z0 = r.z - fz * run; let y0 = r.y; for (let d = 0; d <= run; d += 2) if (w.groundAt(r.x - fx * d, r.z - fz * d, y0 + 1, h)) y0 = h.y;
  car.teleport(x0, y0, z0, r.yaw, speed);
  const o: RealJump = { speed, lipSpeed: 0, ok: false, why: '', airTime: 0, distance: 0, x: 0, y: 0, z: 0, surface: Surface.Road, hits: 0, pts: [], name: '' };
  let left = false, landed = -1, lx = 0, lz = 0; const ev: GameEvent[] = [];
  for (let k = 0; k < 120 * 14; k++) {
    const boost = !left && s.speed < speed - 0.5 && speed > T.topSpeed;
    car.step(dt, { steer: 0, throttle: left || s.speed < speed ? 1 : 0.05, brake: 0, handbrake: false, boost }, boost, e => ev.push(e));
    const along = (s.pos.x - r.x) * fx + (s.pos.z - r.z) * fz;
    for (const e of ev) if (e.type === 'wallHit' && e.impact > 2) { o.hits++; if (!o.why) o.why = `wall hit ${e.impact.toFixed(0)} m/s at ${along.toFixed(0)} m`; }
    ev.length = 0;
    if (!left && along > r.length - 1.5 && !s.grounded) { left = true; lx = s.pos.x; lz = s.pos.z; o.lipSpeed = s.speed; }
    if (left && landed < 0) { if (k % 6 === 0) o.pts.push([s.pos.x, s.pos.y, s.pos.z]); o.airTime += dt; if (s.grounded) { landed = k; o.x = s.pos.x; o.y = s.pos.y; o.z = s.pos.z; o.surface = s.surface; o.distance = Math.hypot(o.x - lx, o.z - lz); if (s.surface === Surface.Water) o.why ||= 'lands in water'; } }
    if (landed >= 0 && k - landed > after * 120) { if (s.surface === Surface.Water) o.why ||= 'rolls into water'; o.ok = !o.why && o.airTime > 0.5; if (!o.ok) o.why ||= `air time ${o.airTime.toFixed(2)}`; return o; }
    if (!left && along > r.length + 30) { o.why ||= 'never left the ground'; return o; }
    if (s.speed < 3) { o.why ||= 'stopped'; return o; }
  }
  o.why ||= 'timed out'; return o;
}

export interface Opening { left: number; right: number; surface: Surface; through: number; dy: number }
/** Free width either side of a gate's middle, up to 14 m, and how far one can drive through it (both ways, the shorter). */
export function opening(w: WorldSim, g: GateDef): Opening {
  const h = newHit(); w.groundAt(g.x, g.z, g.y + 1.5, h); const y = h.y, rx = Math.cos(g.yaw), rz = -Math.sin(g.yaw), surface = h.surface;
  const side = (k: number) => { for (let u = 0; u < 14; u += 0.25) { const x = g.x + rx * k * u, z = g.z + rz * k * u; if (wallOn(w, x, z, x + rx * k * 0.25, z + rz * k * 0.25, y, 0.05)) return u; } return 14; };
  const a = straightClear(w, g.x, g.z, y, g.yaw, 30), b = straightClear(w, g.x, g.z, y, g.yaw + Math.PI, 30);
  return { left: side(-1), right: side(1), surface, through: Math.min(a.length, b.length), dy: y - g.y };
}
/** Height of the car above the ground under a billboard as it passes, or null if the flight misses it. */
export function heightAtBoard(w: WorldSim, b: BillboardDef, pts: [number, number, number][]): number | null {
  const { fx, fz } = fwd(b.yaw), h = newHit(); w.groundAt(b.x, b.z, b.y + 1.5, h);
  for (let i = 1; i < pts.length; i++) {
    const p = pts[i - 1], q = pts[i], d0 = (p[0] - b.x) * fx + (p[2] - b.z) * fz, d1 = (q[0] - b.x) * fx + (q[2] - b.z) * fz;
    if (d0 > 0 === d1 > 0) continue;
    const t = d0 / (d0 - d1), x = p[0] + (q[0] - p[0]) * t, z = p[2] + (q[2] - p[2]) * t, u = (x - b.x) * -fz + (z - b.z) * fx;
    if (Math.abs(u) < b.width / 2) return p[1] + (q[1] - p[1]) * t - h.y;
  }
  return null;
}
export const withRamps = (sim: WorldSim, ramps: RampDef[]) => new StuntWorld(sim, { ramps, gates: [], billboards: [] });
export const lipAngle = (r: RampDef) => Math.atan(rampSlope(r, r.length));

/** The car running off an edge without a ramp: from (x,z) at `speed` along yaw, hands-off. Points while airborne. */
export function driveOff(w: WorldSim, x: number, y: number, z: number, yaw: number, speed: number, seconds = 6): { pts: [number, number, number][]; land: Surface | null; air: number; hit: string } {
  const car = new Vehicle(w), s = car.state, o = { pts: [] as [number, number, number][], land: null as Surface | null, air: 0, hit: '' };
  car.teleport(x, y, z, yaw, speed);
  for (let k = 0; k < seconds * 120; k++) {
    car.step(1 / 120, { steer: 0, throttle: s.speed < speed ? 1 : 0.05, brake: 0, handbrake: false, boost: false }, speed > T.topSpeed && s.speed < speed, e => { if (e.type === 'wallHit' && e.impact > 2) o.hit ||= `wall ${e.impact.toFixed(0)} m/s at ${s.pos.x.toFixed(0)}, ${s.pos.z.toFixed(0)}`; });
    if (!s.grounded) { o.air = Math.max(o.air, s.airTime); if (o.land === null) o.pts.push([s.pos.x, s.pos.y, s.pos.z]); }
    else if (o.air > 0.6 && o.land === null) { o.land = s.surface; seconds = Math.min(seconds, k / 120 + 1); }
    else if (o.land === null) o.pts.length = 0;
  }
  return o;
}

/** Smallest gap to a bridge deck overhead, from 40 m before the ramp until the landing. Decks have no underside
 *  in the simulation, so a car would pass straight through one. Infinity = open sky all the way. */
export function headroom(w: WorldSim, r: RampDef, pts: [number, number, number][]): number {
  const { fx, fz } = fwd(r.yaw), h = newHit(); let gap = Infinity, y = r.y;
  const test = (x: number, py: number, z: number) => { if (w.groundAt(x, z, 1e4, h) && h.y > py + 0.5) gap = Math.min(gap, h.y - py); };
  for (let s = 0; s >= -40; s -= 1) { const x = r.x + fx * s, z = r.z + fz * s; if (w.groundAt(x, z, y + 1, h)) y = h.y; test(x, y, z); }
  y = r.y; for (let s = 0; s <= r.length; s += 1) { const x = r.x + fx * s, z = r.z + fz * s; if (w.groundAt(x, z, y + 1.5, h)) y = h.y; test(x, y, z); }
  for (const [x, py, z] of pts) test(x, py, z);
  return gap;
}
