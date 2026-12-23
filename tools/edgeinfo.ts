/** Prints road edges and how they join: node tools/level/run.mjs tools/edgeinfo.ts 3907 392 ... */
import { loadSim } from './level/lib';
export function main(a: string[]) {
  const g = loadSim().graph; const show = (i: number) => { const e = g.edges[i], p = e.pts, n = p.length / 3, h = (k: number, l: number) => (Math.atan2(p[l * 3] - p[k * 3], -(p[l * 3 + 2] - p[k * 3 + 2])) * 57.3).toFixed(0); return `#${i} ${e.cls} "${e.name}" ${e.a}->${e.b}${e.oneway ? ' oneway' : ''} w${e.width.toFixed(0)} len${e.len.toFixed(0)} deck${e.deck} from ${p[0].toFixed(0)},${p[1].toFixed(1)},${p[2].toFixed(0)} to ${p[n * 3 - 3].toFixed(0)},${p[n * 3 - 2].toFixed(1)},${p[n * 3 - 1].toFixed(0)} bearing ${h(0, 1)}..${h(n - 2, n - 1)}`; };
  for (const s of a) { const e = g.edges[+s]; console.log('\n' + show(+s)); for (const n of [e.a, e.b]) for (const k of g.nodes[n].edges) if (k !== +s) console.log(`   at ${n}: ` + show(k)); }
}
