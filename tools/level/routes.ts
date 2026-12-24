/**
 * Genuinely different ways to run a race, with bot times: node tools/level/run.mjs tools/level/routes.ts [race id] [--map DIR]
 * A race that leaves the city needs the tiles in public/map, or in DIR.
 * Used to pick race endpoints and medal times. Also exports `alternatives` for the layout test.
 */
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import type { WorldSim } from '../../src/contracts';
import { RACE, RACES } from '../../src/game/layout';
import { RoutePlanner } from '../../src/game/route';
import { chainPoints, drive } from '../../tests/bot';
import { loadAround, loadCounty } from '../../src/world/nodeWorld';
import { loadSim } from './lib';

export interface Route { eta: number; length: number; motorway: number; decks: string[]; streets: string[]; arcs: number[] }
type Point = { x: number; y: number; z: number };
/** Repeatedly plans, making roads already used dearer, and keeps routes that share less than half their length. */
export function alternatives(w: WorldSim, from: Point, to: Point, yaw: number, want = 5): Route[] {
  const p = new RoutePlanner(w) as unknown as { cost: Float32Array; path: Int32Array; pathN: number; dep: Float32Array; arr: Float32Array; eta: number; setGoal(x: number, y: number, z: number): boolean; plan(x: number, y: number, z: number, yaw: number): boolean };
  const base = p.cost.slice(), dear = base.slice(), E = w.graph.edges, used: Set<number>[] = [], out: Route[] = [];
  for (let k = 0; k < 14 && out.length < want; k++) {
    p.cost.set(dear); p.setGoal(to.x, to.y, to.z); if (!p.plan(from.x, from.y, from.z, yaw)) break;
    const arcs = [...p.path.slice(0, p.pathN)], es = new Set(arcs.map(a => a >> 1)); let length = 0, eta = 0;
    arcs.forEach((a, i) => { length += E[a >> 1].len; eta += base[a]; if (i) { let d = Math.abs(p.dep[a] - p.arr[arcs[i - 1]]); if (d > Math.PI) d = 2 * Math.PI - d; eta += d < 0.35 ? 0 : 0.6 + (d - 0.35) * 2.2; } });
    const shared = Math.max(0, ...used.map(u => [...es].reduce((s, e) => s + (u.has(e) ? E[e].len : 0), 0) / length));
    if (shared < 0.5) {
      used.push(es); const sum = (f: (e: number) => boolean) => [...es].filter(f).reduce((s, e) => s + E[e].len, 0);
      out.push({ eta, length, motorway: sum(e => E[e].cls === 'motorway'), decks: [...new Set([...es].filter(e => E[e].deck).map(e => E[e].name || 'ramp'))], streets: [...new Set(arcs.map(a => E[a >> 1].name))].filter(Boolean), arcs });
    }
    for (const e of es) { dear[e * 2] *= 1.35; dear[e * 2 + 1] *= 1.35; }
  }
  return out;
}
/** Centreline from the race start to its finish along a route. */
export function routeLine(w: WorldSim, r: Route, from: Point, to: Point): number[] {
  const P = chainPoints(w.graph, r.arcs.map(a => [a >> 1, !(a & 1)])), n = P.length / 3;
  const near = (q: Point, a: number, b: number) => { let i = a, d = Infinity; for (let k = a; k < b; k++) { const e = Math.hypot(P[k * 3] - q.x, P[k * 3 + 2] - q.z); if (e < d) { d = e; i = k; } } return i; };
  return P.slice(near(from, 0, Math.min(n, 40)) * 3, near(to, Math.max(0, n - 70), n) * 3 + 3);
}
export async function main(args: string[]) {
  const m = args.indexOf('--map'), map = m < 0 ? undefined : pathToFileURL(resolve(args.splice(m, 2)[1]) + '/');
  const { start, finish } = RACES.find(r => r.id === args[0]) ?? RACE, city = loadSim(), far = [start, finish].some(p => city.edgeDistance(p.x, p.z) < 0), w = far ? loadCounty(map) : city;
  for (const r of alternatives(w, start, finish, start.yaw, 6)) {
    const P = routeLine(w, r, start, finish); if (far) for (let i = 0; i < P.length; i += 30) loadAround(w, P[i], P[i + 2], 200, map);
    const t = [[60, 26], [66, 30], [85, 34]].map(([v, grip]) => { const o = drive(w, P, v, grip); return `${v} m/s: ${o.time.toFixed(1)} s, avg ${(o.dist / o.time).toFixed(1)}, ${o.hits.length} hits${o.done ? '' : ' NOT FINISHED at ' + JSON.stringify(o.stuckAt)}`; });
    console.log(`${r.eta.toFixed(0)} s planned, ${r.length.toFixed(0)} m, ${r.motorway.toFixed(0)} m motorway, decks: ${r.decks.join(', ')}\n  ${r.streets.join(', ')}\n  ${t.join(' | ')}`);
  }
}
