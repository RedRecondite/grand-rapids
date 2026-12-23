/** Report on src/game/layout.ts, and the JSON that overview.py draws: node tools/level/run.mjs tools/level/check.ts [OUT.json] */
import { writeFileSync } from 'node:fs';
import { Surface } from '../../src/contracts';
import { RACE, SPAWN, STUNTS } from '../../src/game/layout';
import { driveJump, fly, loadSim, passesOver, withRamps } from './lib';
import { alternatives, routeLine } from './routes';

export async function main([out]: string[]) {
  const w = loadSim(), sw = withRamps(w, STUNTS.ramps);
  const ramps = STUNTS.ramps.map(r => {
    const jumps = [45, 60, 80].map(v => driveJump(sw, r, v)), f = fly(sw, r, 60);
    console.log(`${(r.name ?? '').padEnd(22)} ${jumps.map(j => `${j.speed}: ${j.ok ? `${j.distance.toFixed(0)} m ${j.airTime.toFixed(1)} s ${Surface[j.surface]}` : j.why}`.padEnd(26)).join('')} over ${passesOver(sw, f).join(', ')}`);
    return { ...r, flights: jumps.slice(1, 2).map(j => ({ pts: j.pts.map(p => [p[0], p[2]]) })) };
  });
  const paths = alternatives(w, RACE.start, RACE.finish, RACE.start.yaw, 4).map(q => { const P = routeLine(w, q, RACE.start, RACE.finish), pts: number[][] = []; for (let i = 0; i < P.length; i += 3) pts.push([P[i], P[i + 2]]); return { pts }; });
  if (out) writeFileSync(out, JSON.stringify({ ramps, gates: STUNTS.gates, billboards: STUNTS.billboards, spawn: SPAWN, start: RACE.start, finish: RACE.finish, paths }));
}
