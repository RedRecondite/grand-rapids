/** Finds gaps between buildings or bridge rails that would suit a smash gate: node tools/level/run.mjs tools/level/gates.ts OUT.json [cx cz radius] */
import { writeFileSync } from 'node:fs';
import { Surface } from '../../src/contracts';
import { fwd, loadSim, newHit, opening, straightClear } from './lib';

export async function main(args: string[]) {
  const [cx = 0, cz = 0, rad = 1100] = args.slice(1).map(Number), w = loadSim(), h = newHit(), res: { s: number; x: number; z: number; [k: string]: unknown }[] = [];
  for (let x = cx - rad; x < cx + rad; x += 4) for (let z = cz - rad; z < cz + rad; z += 4) {
    if (Math.hypot(x - cx, z - cz) > rad || !w.groundAt(x, z, 400, h) || h.surface === Surface.Water || h.surface === Surface.Road) continue;
    const y = h.y, sf = h.surface, r = w.nearestRoad(x, y, z, 120); if (!r) continue;
    let best: { s: number; x: number; z: number; [k: string]: unknown } | null = null;
    for (let q = 0; q < 12; q++) {
      const yaw = r.yaw + q * Math.PI / 12, o = opening(w, { x, y, z, yaw, width: 1 }), width = o.left + o.right;
      if (width < 4 || width > 13 || o.left > 13 || o.right > 13 || o.through < 30) continue;
      const k = (o.right - o.left) / 2, gx = x + Math.cos(yaw) * k, gz = z - Math.sin(yaw) * k, a = straightClear(w, gx, gz, y, yaw, 90), b = straightClear(w, gx, gz, y, yaw + Math.PI, 90), { fx, fz } = fwd(yaw);
      if (a.length < 30 || b.length < 30) continue;
      const e = [a.length, b.length].map((l, i) => { const m = i ? -1 : 1, n = w.nearestRoad(gx + fx * l * m * 0.8, y, gz + fz * l * m * 0.8, 40); return n ? w.graph.edges[n.edge].name || 'service' : '-'; });
      const s = a.length + b.length - width * 3 + (sf === Surface.Grass ? -25 : 0);
      if (!best || s > best.s) best = { s, x: +gx.toFixed(1), y: +y.toFixed(1), z: +gz.toFixed(1), yaw: +yaw.toFixed(3), width: +width.toFixed(1), surface: Surface[sf], a: a.length, b: b.length, e };
    }
    if (best) res.push(best);
  }
  res.sort((p, q) => q.s - p.s); const keep: typeof res = [];
  for (const r of res) if (!keep.some(k => Math.hypot(k.x - r.x, k.z - r.z) < 45)) keep.push(r);
  console.log(res.length, keep.length); for (const k of keep.slice(0, 90)) console.log(JSON.stringify(k));
  writeFileSync(args[0], JSON.stringify(keep));
}
