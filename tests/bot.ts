/** Headless driver: follows a chain of road edges with pure pursuit and reports what the car experienced. */
import type { GameEvent, RoadGraph, WorldSim } from '../src/contracts';
import { clamp, wrapAngle } from '../src/core/math';
import { Vehicle } from '../src/sim/vehicle';

export interface Trip { hits: { x: number; y: number; z: number; impact: number }[]; air: number; airAt: { x: number; y: number; z: number } | null; maxOff: number; maxStep: number; done: boolean; stuckAt: { x: number; y: number; z: number } | null; time: number; dist: number; fell: { x: number; y: number; z: number } | null }

/** Polyline (x,y,z triples) for edges driven in order; each entry is [edge, forward]. */
export function chainPoints(g: RoadGraph, chain: [number, boolean][]): number[] {
  const out: number[] = [];
  for (const [ei, fwd] of chain) { const p = g.edges[ei].pts, n = p.length / 3; for (let k = 0; k < n; k++) { const i = fwd ? k : n - 1 - k; if (out.length && k === 0) continue; out.push(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]); } }
  return out;
}
/** Shift the path to the right of travel by `off` metres (lane position). */
export function offsetPath(p: number[], off: number): number[] {
  const n = p.length / 3, o = p.slice();
  for (let i = 0; i < n; i++) { const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1), dx = p[b * 3] - p[a * 3], dz = p[b * 3 + 2] - p[a * 3 + 2], l = Math.hypot(dx, dz) || 1; o[i * 3] += -dz / l * off; o[i * 3 + 2] += dx / l * off; }
  return o;
}

export function drive(world: WorldSim, path: number[], speed: number, latAcc = 26): Trip {
  const n = path.length / 3, car = new Vehicle(world), s = car.state, dt = 1 / 120, ev: GameEvent[] = [];
  const t: Trip = { hits: [], air: 0, airAt: null, maxOff: 0, maxStep: 0, done: false, stuckAt: null, time: 0, dist: 0, fell: null };
  const cum = [0]; for (let i = 1; i < n; i++) cum.push(cum[i - 1] + Math.hypot(path[i * 3] - path[i * 3 - 3], path[i * 3 + 2] - path[i * 3 - 1]));
  const at = (d: number) => { let i = 0, j = n - 1; while (j - i > 1) { const m = (i + j) >> 1; if (cum[m] <= d) i = m; else j = m; } const f = clamp((d - cum[i]) / Math.max(cum[j] - cum[i], 1e-6), 0, 1); return [0, 1, 2].map(k => path[i * 3 + k] + (path[j * 3 + k] - path[i * 3 + k]) * f); };
  // speed limit from curvature, then a braking pass backwards
  const lim = cum.map((c, i) => { const a = at(c - 14), b = at(c), d = at(c + 14); const w = Math.abs(wrapAngle(Math.atan2(d[0] - b[0], d[2] - b[2]) - Math.atan2(b[0] - a[0], b[2] - a[2]))) / 14; return i === n - 1 ? speed : Math.min(speed, Math.sqrt(latAcc / Math.max(w, 1e-4))); });
  for (let i = n - 2; i >= 0; i--) lim[i] = Math.min(lim[i], Math.sqrt(lim[i + 1] ** 2 + 2 * 20 * (cum[i + 1] - cum[i])));
  const p0 = at(0), p1 = at(6); car.teleport(p0[0], p0[1], p0[2], Math.atan2(-(p1[0] - p0[0]), -(p1[2] - p0[2])), Math.min(lim[0], speed));
  let d = 0, still = 0; const L = cum[n - 1];
  for (let k = 0; k < 120 * Math.max(240, L / speed * 2.5); k++) {
    for (let j = 0; j < 4; j++) { const a = at(d), b = at(d + 1); const dx = b[0] - a[0], dz = b[2] - a[2]; d = clamp(d + clamp((s.pos.x - a[0]) * dx + (s.pos.z - a[2]) * dz, -1, 3), 0, L); }
    if (d >= L - 3) { t.done = true; break; }
    const c = at(d), look = at(Math.min(L, d + clamp(s.speed * 0.32, 6, 30))), want = Math.atan2(-(look[0] - s.pos.x), -(look[2] - s.pos.z));
    const err = wrapAngle(want - s.yaw), v = lim[Math.min(n - 1, Math.max(0, cum.findIndex(q => q > d)))];
    car.step(dt, { steer: clamp(-err * 5, -1, 1), throttle: s.speed < v ? 1 : 0.05, brake: s.speed > v + 2 ? 0.8 : 0, handbrake: false, boost: false }, speed > 66 && s.speed < v - 1, e => ev.push(e));
    for (const e of ev) if (e.type === 'wallHit' && e.impact > 2) t.hits.push({ x: +e.x.toFixed(1), y: +e.y.toFixed(1), z: +e.z.toFixed(1), impact: +e.impact.toFixed(1) });
    ev.length = 0;
    if (!s.grounded) { t.air += dt; t.airAt ??= { x: +s.pos.x.toFixed(1), y: +s.pos.y.toFixed(1), z: +s.pos.z.toFixed(1) }; }
    const off = Math.hypot(s.pos.x - c[0], s.pos.z - c[2]); t.maxOff = Math.max(t.maxOff, off);
    if (s.grounded && Math.abs(s.pos.y - c[1]) > 2.5 && off < 6) t.fell ??= { x: +s.pos.x.toFixed(1), y: +s.pos.y.toFixed(1), z: +s.pos.z.toFixed(1) };
    still = s.speed < 2 ? still + dt : 0; if (still > 2) { t.stuckAt = { ...s.pos }; break; }
    t.time += dt;
  }
  t.dist = d; return t;
}
