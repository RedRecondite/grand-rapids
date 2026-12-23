/**
 * Fits gates into their openings and billboards into flight paths: node tools/level/run.mjs tools/level/fit.ts drafts.json OUT.json
 * drafts: { ramps, gates: [{x,y,z,yaw}], boards: [{ ramp: name } | { drop: [x,y,z,yaw], speeds }] }
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { Surface, type BillboardDef, type GateDef } from '../../src/contracts';
import { driveJump, driveOff, fly, fwd, heightAtBoard, inBuilding, loadSim, newHit, opening, withRamps } from './lib';

export async function main([inFile, outFile]: string[]) {
  const d = JSON.parse(readFileSync(inFile, 'utf8')), w = loadSim(), sw = withRamps(w, d.ramps), h = newHit(), gates: GateDef[] = [], billboards: BillboardDef[] = [];
  for (const g of d.gates) {
    let best: { g: GateDef; s: number; t: string } | null = null;
    for (let t = -20; t <= 20; t += 2) {
      const yaw = g.yaw + t * Math.PI / 180, o = opening(w, { ...g, yaw, width: 1 }), full = o.left + o.right; if (o.left > 13 || o.right > 13) continue;
      const k = (o.right - o.left) / 2, c: GateDef = { x: +(g.x + Math.cos(yaw) * k).toFixed(1), y: 0, z: +(g.z - Math.sin(yaw) * k).toFixed(1), yaw: +yaw.toFixed(3), width: +(full - 0.4).toFixed(1) };
      if (!w.groundAt(c.x, c.z, g.y + 1.5, h)) continue; c.y = +h.y.toFixed(2);
      const p = opening(w, c), s = Math.min(p.through, 30) - full * 2 - Math.abs(t) * 0.05; if (!best || s > best.s) best = { g: c, s, t: `width ${c.width} of ${(p.left + p.right).toFixed(1)}, through ${p.through}, ${Surface[p.surface]}` };
    }
    if (best) { gates.push(best.g); console.log(`gate ${g.note ?? ''} (${best.g.x}, ${best.g.z}) yaw ${best.g.yaw} ${best.t}`); } else console.log(`gate ${g.note ?? ''} (${g.x}, ${g.z}): NOT AN OPENING`);
  }
  for (const b of d.boards) {
    const r = b.ramp && d.ramps.find((q: { name: string }) => q.name === b.ramp), yaw = r ? r.yaw : b.drop[3], { fx, fz } = fwd(yaw);
    const paths: [number, number, number][][] = r ? [55, 60, 65, 70].map(v => driveJump(sw, r, v).pts).concat([60, 65, 70].map(v => fly(sw, r, v).pts)) : b.speeds.map((v: number) => driveOff(sw, b.drop[0], b.drop[1], b.drop[2], yaw, v).pts);
    const p0 = paths[0][0], far = Math.min(...paths.map(p => Math.hypot(p[p.length - 1][0] - p0[0], p[p.length - 1][2] - p0[2])));
    let best: { b: BillboardDef; s: number; t: string } | null = null;
    for (let s = 14; s < far - 3; s += 2) for (const width of [9, 10, 12, 14, 16, 18, 20, 22, 24]) for (let u = -9; u <= 9; u += 1) {
      const c: BillboardDef = { x: +(p0[0] + fx * s - fz * u).toFixed(1), y: 0, z: +(p0[2] + fz * s + fx * u).toFixed(1), yaw: +yaw.toFixed(3), width, height: 5, bottom: 0 };
      if (Math.abs(u) > width / 2 - 2.5 || !w.groundAt(c.x, c.z, 400, h)) continue; const top = h.y;
      c.y = +top.toFixed(2); const hs = paths.map(p => heightAtBoard(sw, c, p)); if (hs.some((q: number | null) => q === null)) continue;
      const lo = Math.min(...hs as number[]), hi = Math.max(...hs as number[]); if (lo < 2) continue;
      const height = Math.max(4.5, Math.min(7, +(hi - lo + 1).toFixed(1))), bottom = +Math.max(1.5, (lo + hi + 1.25) / 2 - height / 2).toFixed(1); c.height = height; c.bottom = bottom;
      if (hi > bottom + height || lo + 1.25 < bottom || hi - lo > height + 0.6) continue;
      let bad = 0; const under: string[] = [];
      for (const k of [-1, 1]) { const px = c.x + Math.cos(yaw) * k * (width / 2 + 0.14), pz = c.z - Math.sin(yaw) * k * (width / 2 + 0.14); if (!w.groundAt(px, pz, top + 3, h)) { bad += 99; continue; } under.push(Surface[h.surface]); if (h.surface === Surface.Water || inBuilding(w, px, pz)) bad += 99; if (Math.abs(h.y - top) > 3) bad += 5; if (h.surface === Surface.Road || h.surface === Surface.Deck) { const n = w.nearestRoad(px, h.y, pz, 30), e = n && w.graph.edges[n.edge]; bad += e && e.cls !== 'service' ? 8 : 3; } }
      if (inBuilding(w, c.x, c.z)) bad += 99;
      const sc = -bad - width * 0.35 + s / far * 5 - (hi - lo) * 0.4 - Math.max(0, bottom - 7) * 0.6 - Math.abs(u) * 0.3 - (bottom < 4 ? (4 - bottom) * 1.2 : 0);
      if (!best || sc > best.s) best = { b: c, s: sc, t: `at ${s} of ${far.toFixed(0)} m, car height ${lo.toFixed(1)}..${hi.toFixed(1)}, posts on ${under.join('/')}, penalty ${bad}` };
    }
    if (best) { billboards.push(best.b); console.log(`board ${b.ramp ?? b.note}: ${JSON.stringify(best.b)} ${best.t}`); } else console.log(`board ${b.ramp ?? b.note}: NO FIT`);
  }
  writeFileSync(outFile, JSON.stringify({ ramps: d.ramps, gates, billboards }));
}
