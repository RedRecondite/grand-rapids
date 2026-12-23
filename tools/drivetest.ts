/**
 * Drives the real car model along every road chain that includes a bridge, a highway, or passes under a deck.
 * node tools/level/run.mjs tools/drivetest.ts [speed=60] [part/parts=0/1]
 */
import { loadSim } from './level/lib';
import { drive, offsetPath, chainPoints } from '../tests/bot';
import type { RoadEdge } from '../src/contracts';
import { wrapAngle } from '../src/core/math';

export function main(args: string[]) {
const [spd = '60', part = '0/1'] = args; const [pi, pn] = part.split('/').map(Number);
const sim = loadSim(); const g = sim.graph;
const dirAt = (e: RoadEdge, fwd: boolean, end: boolean) => { const p = e.pts, n = p.length / 3, i = fwd === end ? n - 1 : 0, j = fwd === end ? Math.max(0, n - 3) : Math.min(n - 1, 2); const dx = p[i * 3] - p[j * 3], dz = p[i * 3 + 2] - p[j * 3 + 2]; return end ? Math.atan2(-dx, -dz) : Math.atan2(dx, dz); };
const B = sim.bounds, nearEdge = (n: number) => { const p = g.nodes[n]; return p.x < B.minX + 90 || p.x > B.maxX - 90 || p.z < B.minZ + 90 || p.z > B.maxZ - 90; };
const next = (ei: number, fwd: boolean): [number, boolean] | null => {
  const e = g.edges[ei], node = fwd ? e.b : e.a, h = dirAt(e, fwd, true); let best: [number, boolean] | null = null, bs = 0.6;
  for (const k of g.nodes[node].edges) { if (k === ei) continue; const q = g.edges[k], f = q.a === node; if (q.oneway && !f) continue; const d = Math.abs(wrapAngle(dirAt(q, f, false) - h)) + (q.cls === e.cls ? 0 : 0.25); if (d < bs) { bs = d; best = [k, f]; } }
  return best;
};
const continuous = (c: [number, boolean][]) => c.every(([e, f], i) => i === 0 || (f ? g.edges[e].a : g.edges[e].b) === (c[i - 1][1] ? g.edges[c[i - 1][0]].b : g.edges[c[i - 1][0]].a));
const under = (e: RoadEdge) => { const o = { y: 0, nx: 0, ny: 0, nz: 0, surface: 0 }; if (e.deck) return false; for (let i = 0; i < e.pts.length; i += 3) if (sim.groundAt(e.pts[i], e.pts[i + 2], 1e4, o) && o.y > e.pts[i + 1] + 3) return true; return false; };
const jobs: { chain: [number, boolean][]; core: number }[] = []; const covered = new Set<string>();
g.edges.forEach((e, i) => {
  if (!(e.deck || e.cls === 'motorway' || e.cls === 'ramp' || under(e))) return;
  for (const f of e.oneway ? [true] : [true, false]) {
    if (covered.has(i + ':' + f)) continue;
    // run in from ~250 m before, carry on ~250 m after
    const chain: [number, boolean][] = [[i, f]]; let L = 0;
    let [ei, ef] = chain[0];
    for (L = 0; L < 250;) { let found: [number, boolean] | null = null; const node = ef ? g.edges[ei].a : g.edges[ei].b; for (const k of g.nodes[node].edges) for (const kf of [true, false]) { const q = g.edges[k]; if (k === ei || (q.oneway && !kf) || (kf ? q.b : q.a) !== node) continue; const n = next(k, kf); if (n && n[0] === ei) found = [k, kf]; } if (!found || chain.some(c => c[0] === found![0])) break; chain.unshift(found); [ei, ef] = found; L += g.edges[ei].len; }
    [ei, ef] = [i, f]; for (L = 0; L < 900;) { const n = next(ei, ef); if (!n || chain.some(c => c[0] === n[0])) break; chain.push(n); [ei, ef] = n; L += g.edges[ei].len; }
    for (const c of chain) covered.add(c[0] + ':' + c[1]);
    jobs.push({ chain, core: i });
  }
});
const tot = { trips: 0, km: 0, hits: 0, air: 0, fell: 0, stuck: 0, off: 0 }, bad: string[] = [];
jobs.forEach((j, n) => {
  if (n % pn !== pi) return;
  const e = g.edges[j.core], chain = j.chain.filter(c => !nearEdge(g.edges[c[0]].a) && !nearEdge(g.edges[c[0]].b)), base = chainPoints(g, chain); if (base.length < 12 || chain.length !== j.chain.length && !continuous(chain)) return;
  for (const side of e.oneway ? [0, 0.22, -0.22] : [0.22]) {
    const t = drive(sim, offsetPath(base, side * Math.min(...chain.map(c => g.edges[c[0]].width))), +spd);
    tot.trips++; tot.km += t.dist / 1000; const tag = `${e.name || e.cls}#${j.core} side ${side}`;
    if (t.hits.length) { tot.hits++; const h = t.hits.reduce((a, b) => (b.impact > a.impact ? b : a)); bad.push(`HIT ${h.impact} m/s at ${h.x},${h.y},${h.z} ${tag}`); }
    if (t.air > 0.12) { tot.air++; bad.push(`AIR ${t.air.toFixed(2)}s at ${JSON.stringify(t.airAt)} ${tag}`); }
    if (t.fell) { tot.fell++; bad.push(`LEVEL ${JSON.stringify(t.fell)} ${tag}`); }
    if (!t.done) { tot.stuck++; bad.push(`NOT DONE ${JSON.stringify(t.stuckAt)} ${tag}`); }
    if (t.maxOff > 9) { tot.off++; bad.push(`OFF LINE ${t.maxOff.toFixed(0)} m ${tag}`); }
  }
});
console.log(JSON.stringify(tot)); console.log(bad.sort().slice(0, 70).join('\n'));
}
