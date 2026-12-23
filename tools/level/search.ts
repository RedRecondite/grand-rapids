/**
 * Finds places where a launch ramp works: node tools/level/run.mjs tools/level/search.ts OUT.json [cx cz radius]
 * Tries every road (several lanes, both ways, and past its ends) plus a grid of off-road spots, and keeps those with
 * a clear 120 m run-up and valid flights at 45, 60 and 80 m/s. A human picks from the list.
 */
import { writeFileSync } from 'node:fs';
import { Surface, type RampDef } from '../../src/contracts';
import { fly, fwd, loadSim, newHit, passesOver, sit, straightClear, withRamps } from './lib';

export async function main(args: string[]) {
  const [out, cx = 0, cz = 0, rad = 1e9] = [args[0], +(args[1] ?? 0), +(args[2] ?? 0), +(args[3] ?? 1e9)];
  const w = loadSim(), h = newHit(), t0 = performance.now(), why: Record<string, number> = {}, res: object[] = [];
  const count = (k: string) => { why[k] = (why[k] ?? 0) + 1; };
  const test = (x: number, z: number, yRef: number, yaw: number, src: string) => {
    if (Math.hypot(x - cx, z - cz) > rad) return;
    count('tried');
    if (!w.groundAt(x, z, yRef, h) || h.surface === Surface.Water) return;
    const y = h.y, back = straightClear(w, x, z, y, yaw + Math.PI, 120, undefined, 3);
    if (back.length < 120) return count('run-up');
    if (back.paved < 0.6) return count('unpaved');
    const r: RampDef = { x: +x.toFixed(1), y: +y.toFixed(1), z: +z.toFixed(1), yaw: +yaw.toFixed(4), length: 15, width: 5.5, height: 3 };
    const p = sit(w, r);
    if (p.wall || p.bump > 0.35 || p.tilt > 0.6) return count('site');
    if (Math.max(p.freeLeft, p.freeRight) < 4 && (p.surface === Surface.Road || p.surface === Surface.Deck)) return count('blocks road');
    const sw = withRamps(w, [r]), fl = [45, 60, 80].map(v => fly(sw, r, v, 30)), bad = fl.find(f => !f.ok);
    if (bad) return count(`${bad.speed}: ${bad.why.replace(/[-\d.]+/g, '#')}`);
    count('ok');
    const over = passesOver(sw, fl[1]);
    res.push({ ...r, src, over, drop: fl.map(f => +f.drop.toFixed(1)), dist: fl.map(f => Math.round(f.distance)), air: fl.map(f => +f.airTime.toFixed(2)), land: fl.map(f => Surface[f.surface]), clear: +fl[1].clearance.toFixed(1), surface: Surface[p.surface], free: [p.freeLeft, p.freeRight], traffic: +p.traffic.toFixed(1), props: p.props, paved: +back.paved.toFixed(2) });
  };
  for (const e of w.graph.edges) {
    if (e.cls === 'motorway' && e.deck) continue;
    const P = e.pts, n = P.length / 3, offs = e.width > 11 ? [-e.width / 2 + 3, 0, e.width / 2 - 3, e.width / 2 + 1.5, -e.width / 2 - 1.5] : [0, e.width / 2, -e.width / 2];
    for (let k = 0; k < n; k += 1) for (const dir of [1, -1]) {
      const a = Math.max(0, k - 1) * 3, b = Math.min(n - 1, k + 1) * 3, yaw = Math.atan2(-(P[b] - P[a]) * dir, -(P[b + 2] - P[a + 2]) * dir), { fx, fz } = fwd(yaw);
      if (e.oneway && dir < 0 && e.cls !== 'service' && e.cls !== 'residential') continue;
      const end = k === (dir > 0 ? n - 1 : 0);
      for (const o of offs) for (const s of end ? [0, 8, 16, 26, 38, 50] : [0]) test(P[k * 3] - fz * o + fx * s, P[k * 3 + 2] + fx * o + fz * s, P[k * 3 + 1] + 1.5, yaw, e.name || e.cls);
    }
  }
  const nRoad = res.length;
  const b = w.bounds;
  for (let x = b.minX + 20; x < b.maxX - 20; x += 14) for (let z = b.minZ + 20; z < b.maxZ - 20; z += 14) {
    if (!w.groundAt(x, z, 400, h) || (h.surface !== Surface.Parking && h.surface !== Surface.Grass && h.surface !== Surface.Path)) continue;
    const r = w.nearestRoad(x, h.y, z, 200); if (!r) continue;
    for (let q = 0; q < 4; q++) test(x, z, h.y + 1, r.yaw + q * Math.PI / 2, 'off-road');
  }
  console.log(`${res.length} (${nRoad} road) in ${((performance.now() - t0) / 1000).toFixed(1)} s`, Object.entries(why).sort((a, b) => b[1] - a[1]).slice(0, 14));
  writeFileSync(out, JSON.stringify(res));
}
