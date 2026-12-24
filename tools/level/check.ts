/**
 * Does every hand-placed thing in src/game/layout.ts still work on the map? One line each for ramps, gates, billboards, starts and finishes, and where something is wrong
 * the line for the file that would be right. To be run after every map build:
 *   npm run map:layout                              the map in the page
 *   PACK=x/city.pack npm run map:layout             another one; with MAP=x/out also the places outside the city
 *   npm run map:layout -- OUT.json                  also writes what overview.py draws
 *   npm run map:layout -- --also OLD.pack           new places have to work on this map as well; may be given more than once
 * Exit code 1 if anything does not work. Nothing is written to layout.ts: look at a new place in the game before taking it.
 */
import { existsSync, writeFileSync } from 'node:fs';
import type { BillboardDef, GateDef, RampDef } from '../../src/contracts';
import type { StuntWorld } from '../../src/sim/stunts';
import type { CountySim } from '../../src/world/countySim';
import { RACE, RACES, SPAWN, SPAWNS, STUNTS } from '../../src/game/layout';
import { loadAround, loadCity, loadCounty, MAP_DIR, PACK_FILE } from '../../src/world/nodeWorld';
import { driveJump, loadSim, withRamps } from './lib';
import { flights, judgeBoard, judgeGate, judgeRamp, judgeStart, moveBoard, moveGate, moveRamp, play, throughGate, type Flights, type Verdict } from './proof';
import { alternatives, routeLine } from './routes';

const RAMP = (r: RampDef) => `ramp('${r.name}', ${r.x}, ${r.y}, ${r.z}, ${r.yaw}, ${r.length}, ${r.width}, ${r.height}),`;
const GATE = (g: GateDef) => `gate(${g.x}, ${g.y}, ${g.z}, ${g.yaw}, ${g.width}),`;
const BOARD = (b: BillboardDef) => `board(${b.x}, ${b.y}, ${b.z}, ${b.yaw}, ${b.width}, ${b.height}, ${b.bottom}),`;

export async function main(args: string[]) {
  const more: { w: CountySim; sw: StuntWorld; all: Flights[] }[] = [];
  for (let n; (n = args.indexOf('--also')) >= 0;) { const w = loadCity(args.splice(n, 2)[1]), sw = withRamps(w, STUNTS.ramps); more.push({ w, sw, all: flights(sw, STUNTS.ramps) }); }
  const [out] = args, t0 = performance.now(), w = loadSim(), sw = withRamps(w, STUNTS.ramps), all = flights(sw, STUNTS.ramps), played = play(sw, STUNTS), count = { good: 0, off: 0, wrong: 0, skipped: 0 };
  /** `right` finds a place that works, `at` writes one down. */
  const tell = <D extends { y: number }>(what: string, d: D, v: Verdict, right: () => D | null, at: (d: D) => string) => {
    if (v.wrong.length) { count.wrong++; const r = right(); console.log(`WRONG  ${what}: ${v.wrong.join('; ')}\n         ${r ? `right: ${at(r)}` : 'no place nearby will do: look for another'}`); }
    else if (v.y !== null) { count.off++; console.log(`HEIGHT ${what}: works, but the ground is at ${v.y}, not ${d.y}\n         right: ${at({ ...d, y: v.y })}`); }
    else { count.good++; console.log(`ok     ${what}: ${v.proof}`); }
  };
  const also = (v: Verdict, more: string): Verdict => { if (more) v.wrong.push(more); return v; };
  STUNTS.ramps.forEach((r, i) => tell(`ramp ${r.name}`, r, also(judgeRamp(w, sw, r), played.ramps[i]), () => moveRamp(w, r, c => more.every(m => !judgeRamp(m.w, withRamps(m.w, [c]), c).wrong.length)), RAMP));
  STUNTS.gates.forEach((g, i) => tell(`gate ${i + 1} at ${g.x}, ${g.z}`, g, also(judgeGate(w, g), played.gates[i]), () => moveGate(w, g, c => STUNTS.gates.every(q => q === g || Math.hypot(q.x - c.x, q.z - c.z) > 45) && more.every(m => !judgeGate(m.w, c).wrong.length && throughGate(m.w, c) === 2)), GATE));
  STUNTS.billboards.forEach((b, i) => tell(`billboard ${i + 1} at ${b.x}, ${b.z}`, b, also(judgeBoard(w, sw, b, all), played.boards[i]), () => moveBoard(w, sw, b, all, c => more.every(m => !judgeBoard(m.w, m.sw, c, m.all).wrong.length)), BOARD));

  const far = existsSync(new URL('world.bin.gz', MAP_DIR)) ? loadCounty() : null;
  const spots = [...SPAWNS.map((s, i) => ({ what: `start ${s.name}`, p: { x: s.x, y: s.y, z: s.z, yaw: s.yaw as number | undefined }, clear: i ? 0 : 300 })), ...RACES.flatMap(r => [{ what: `race start ${r.start.label}`, p: r.start as { x: number; y: number; z: number; yaw?: number }, clear: 60 }, { what: `race finish ${r.finish.label}`, p: { x: r.finish.x, y: r.finish.y, z: r.finish.z }, clear: 0 }])];
  for (const { what, p, clear } of spots) {
    let m = w; if (!w.loaded(p.x, p.z, 60) || w.edgeDistance(p.x, p.z) < 0) { if (!far) { count.skipped++; console.log(`?      ${what}: outside the city, and there is no map in ${MAP_DIR.pathname}`); continue; } loadAround(far, p.x, p.z, 400); m = far; if (!m.loaded(p.x, p.z, 60)) { count.skipped++; console.log(`?      ${what}: ${MAP_DIR.pathname} has no tile there`); continue; } }
    tell(what, p, judgeStart(m, p, clear), () => { const r = m.nearestRoad(p.x, p.y, p.z, 60); if (!r) return null; const e = m.graph.edges[r.edge], yaw = p.yaw === undefined || Math.cos(r.yaw - p.yaw) > 0 || e.oneway ? r.yaw : r.yaw + Math.PI, off = p.yaw === undefined || e.oneway ? 0 : e.width * 0.24; return { x: +(r.x + Math.cos(yaw) * off).toFixed(1), y: +r.y.toFixed(1), z: +(r.z - Math.sin(yaw) * off).toFixed(1), ...(p.yaw === undefined ? {} : { yaw: +yaw.toFixed(3) }) }; }, q => JSON.stringify(q));
  }
  console.log(`\n${count.good} good, ${count.off} with an old height, ${count.wrong} wrong${count.skipped ? `, ${count.skipped} not looked at` : ''}, on ${PACK_FILE.pathname}, build ${w.world.build}, in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
  if (count.wrong) process.exitCode = 1;
  if (!out) return;
  const ramps = STUNTS.ramps.map(r => ({ ...r, flights: [{ pts: driveJump(sw, r, 60).pts.map(p => [p[0], p[2]]) }] }));
  const paths = alternatives(w, RACE.start, RACE.finish, RACE.start.yaw, 4).map(q => { const P = routeLine(w, q, RACE.start, RACE.finish), pts: number[][] = []; for (let i = 0; i < P.length; i += 3) pts.push([P[i], P[i + 2]]); return { pts }; });
  writeFileSync(out, JSON.stringify({ ramps, gates: STUNTS.gates, billboards: STUNTS.billboards, spawn: SPAWN, start: RACE.start, finish: RACE.finish, paths }));
}
