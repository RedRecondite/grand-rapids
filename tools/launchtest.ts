/** Leaves random roads in random directions at speed, ramps excluded, and reports how high the terrain throws the car.
 *  Then drops the car on roofs. node tools/level/run.mjs tools/launchtest.ts [runs] */
import { Surface, type GroundHit } from '../src/contracts';
import { Vehicle } from '../src/sim/vehicle';
import { STRIDE } from '../src/world/mapFile';
import { inBuilding, loadSim } from './level/lib';

export function main(args: string[]) {
  const w = loadSim(), map = w.map; const n = +(args[0] ?? 1500), hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };
  let seed = 5; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const high: { h: number; x: number; z: number }[] = []; let stuck = 0;
  const run = (x: number, y: number, z: number, yaw: number, v: number) => {
    const car = new Vehicle(w), s = car.state; car.teleport(x, y, z, yaw, v); let top = 0, tx = 0, tz = 0;
    for (let k = 0; k < 720; k++) { car.step(1 / 120, { steer: 0, throttle: 1, brake: 0, handbrake: false, boost: false }, false, () => {}); if (!s.grounded && w.groundAt(s.pos.x, s.pos.z, s.pos.y + 1, hit) && s.pos.y - hit.y > top) { top = s.pos.y - hit.y; tx = s.pos.x; tz = s.pos.z; } }
    return { h: top, x: tx, z: tz };
  };
  for (let i = 0; i < n; i++) { const e = w.graph.edges[Math.floor(rnd() * w.graph.edges.length)], p = Math.floor(rnd() * e.pts.length / 3) * 3; high.push(run(e.pts[p], e.pts[p + 1], e.pts[p + 2], rnd() * 6.283, 45)); }
  high.sort((a, b) => b.h - a.h);
  for (const t of [3, 5, 10, 20]) console.log(`over ${t} m: ${high.filter(q => q.h > t).length} of ${n}`);
  console.log('worst', high.slice(0, 5).map(q => `${q.h.toFixed(1)} m at ${q.x.toFixed(0)},${q.z.toFixed(0)}`).join(' | '));
  for (const v of [30, 40, 50, 70]) { const r = run(170, 190, -1000, -Math.PI / 2, v); console.log(`bluff eastwards at ${v} m/s: ${r.h.toFixed(1)} m`); }
  const B = map.bldInfo; let ok = 0, bad = 0, still = 0;
  for (let i = 0; i < 400; i++) {
    const o = Math.floor(rnd() * B.length / STRIDE.bld) * STRIDE.bld, XZ = map.bldXZ; let cx = 0, cz = 0; for (let k = 0; k < B[o + 1]; k++) { cx += XZ[(B[o] + k) * 2] / B[o + 1]; cz += XZ[(B[o] + k) * 2 + 1] / B[o + 1]; }
    const top = B[o + 2] + B[o + 3]; if (!w.groundAt(cx, cz, top + 1, hit) || Math.abs(hit.y - top) > 0.01) continue;     // L-shaped: centre lies outside
    const car = new Vehicle(w); car.teleport(cx, top, cz, 0, 0); car.state.pos.y = top + 6; car.state.grounded = false;
    let left = false; for (let k = 0; k < 1200; k++) { car.step(1 / 120, { steer: 0, throttle: 0.6, brake: 0, handbrake: false, boost: false }, false, () => {}); if (car.state.pos.y < top - 2) left = true; }
    const p = car.state.pos, on = w.groundAt(p.x, p.z, p.y + 1, hit) && Math.abs(hit.y - p.y) < 0.5, inside = inBuilding(w, p.x, p.z);
    if (left && inside && !(on && hit.surface === Surface.Parking && hit.ny === 1)) { bad++; if (bad < 6) console.log('  trapped', p.x.toFixed(1), p.y.toFixed(1), p.z.toFixed(1), 'roof', top.toFixed(1)); } else if (left) ok++; else still++;
  }
  console.log(`roofs: ${ok} came down outside, ${still} still up there, ${bad} trapped inside a building`);
}
