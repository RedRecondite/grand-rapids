/**
 * Nudges hand-picked ramps to the spot nearby that works best: node tools/level/run.mjs tools/level/tune.ts drafts.json OUT.json
 * Draft: { name, x, z, y, yaw (degrees), length?, width?, height?, slide?, shift? }. Scores ballistic flights over a small
 * fan of lines and speeds, room beside the ramp, passing traffic and props, then confirms the best with the real car.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { Surface, type RampDef } from '../../src/contracts';
import { driveJump, fly, fwd, loadSim, newHit, passesOver, sit, straightClear, withRamps } from './lib';

export async function main([inFile, outFile, only]: string[]) {
  const w = loadSim(), h = newHit(), out: object[] = [];
  for (const d of JSON.parse(readFileSync(inFile, 'utf8'))) {
    if (only && !d.name.includes(only)) continue;
    const base = d.yaw * Math.PI / 180, { fx, fz } = fwd(base), cand: { r: RampDef; s: number; note: string }[] = [], fails: Record<string, number> = {};
    const slide = d.slide ?? 10, shift = d.shift ?? 5;
    for (let a = -slide; a <= slide; a += 5) for (let u = -shift; u <= shift; u += 1) for (const turn of d.turn ? [-3, -1.5, 0, 1.5, 3] : [0]) {
      const x = +(d.x + fx * a - fz * u).toFixed(1), z = +(d.z + fz * a + fx * u).toFixed(1), yaw = +(base + turn * Math.PI / 180).toFixed(3);
      if (!w.groundAt(x, z, d.y + 2.5, h) || h.surface === Surface.Water) continue;
      const r: RampDef = { x, y: +h.y.toFixed(2), z, yaw, length: d.length ?? 15, width: d.width ?? 6, height: d.height ?? 3, name: d.name };
      const p = sit(w, r), fail = (k: string) => { fails[k] = (fails[k] ?? 0) + 1; };
      if (p.junction) { fail('junction'); continue; }
      if (p.wall || p.bump > 0.35 || p.tilt > 0.7) { fail('site'); continue; }
      if ((p.surface === Surface.Road || p.surface === Surface.Deck) && Math.max(p.freeLeft, p.freeRight) < 4) { fail('blocks road'); continue; }
      const run = straightClear(w, x, z, r.y, yaw + Math.PI, 130, undefined, 2); if (run.length < 124) { fail('run-up ' + run.why); continue; }
      const sw = withRamps(w, [r]); let good = 0, must = true, why = '';
      for (const v of [45, 60, 80]) for (const o of [0, -1.2, 1.2]) for (const t of [0, -1.5, 1.5]) {
        if (o && t && Math.sign(o) !== Math.sign(t)) continue;
        const c = fwd(yaw), rr = { ...r, x: r.x - c.fz * o, z: r.z + c.fx * o, yaw: yaw + t * Math.PI / 180 }, f = fly(sw, rr, v); if (f.ok) good++; else if (!o && !t) { must = false; why ||= `${v} ${f.why}`; }
      }
      if (!must) { fail(why); continue; }
      const s = good * 1.2 - Math.max(0, p.traffic) * 3 - p.props * 3 + run.paved * 5 + Math.min(4, Math.max(p.freeLeft, p.freeRight)) * 0.5 - Math.abs(a) * 0.03 - Math.abs(u) * 0.1 - Math.abs(turn) * 0.3 - p.tilt * 4;
      cand.push({ r, s, note: `${good}/21 traffic ${p.traffic.toFixed(1)} props ${p.props} free ${p.freeLeft}/${p.freeRight} tilt ${p.tilt.toFixed(2)} paved ${run.paved.toFixed(2)} ${Surface[p.surface]}` });
    }
    cand.sort((a, b) => b.s - a.s); let done = false;
    for (const c of cand.slice(0, 12)) {
      const sw = withRamps(w, [c.r]), real = [45, 60, 80].map(v => driveJump(sw, c.r, v)); if (real.some(j => !j.ok)) { fails[`car: ${real.find(j => !j.ok)!.why}`] = 1; continue; }
      const fl = [45, 60, 80].map(v => fly(sw, c.r, v));
      console.log(`${d.name}: (${c.r.x}, ${c.r.z}) y ${c.r.y} yaw ${c.r.yaw}  ${c.note}\n    flight ${fl.map(f => `${f.distance.toFixed(0)}m/${f.airTime.toFixed(1)}s drop ${f.drop.toFixed(0)} ${Surface[f.surface]}`).join(' | ')}\n    car    ${real.map(f => `${f.distance.toFixed(0)}m/${f.airTime.toFixed(1)}s lip ${f.lipSpeed.toFixed(0)} ${Surface[f.surface]}`).join(' | ')}\n    over ${passesOver(sw, fl[1]).join(', ')}`);
      out.push(c.r); done = true; break;
    }
    if (!done) console.log(`${d.name}: NOTHING (${cand.length} candidates)`, fails);
  }
  writeFileSync(outFile, JSON.stringify(out));
}
