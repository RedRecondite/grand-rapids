/** The full-screen map draws the roads from lines strung together: all of them, once, and no further off than asked. */
import { existsSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { RoadClass } from '../src/contracts';
import { Look, lookOf, MapLines } from '../src/ui/mapLines';
import { loadCity, PACK_FILE } from '../src/world/nodeWorld';

const RANK: Record<RoadClass, number> = { service: 0, residential: 1, tertiary: 2, secondary: 3, primary: 4, ramp: 5, motorway: 6 };
/** Takes the drawing commands and keeps the points. */
class Pen { lines: number[][] = []; moveTo(x: number, y: number) { this.lines.push([x, y]); } lineTo(x: number, y: number) { this.lines.at(-1)!.push(x, y); } }
const far = 1e9, length = (l: number[]) => { let s = 0; for (let i = 2; i < l.length; i += 2) s += Math.hypot(l[i] - l[i - 2], l[i + 1] - l[i - 1]); return s; };

describe.skipIf(!existsSync(PACK_FILE))('roads as long lines', () => {
  const g = loadCity().graph, lines = new MapLines(g, RANK); while (!lines.work(5));
  const trace = (cls: RoadClass, look: Look, deck: boolean, tol: number, box = [-far, -far, far, far]) => { const p = new Pen(); lines.trace(p, cls, look, deck, box[0], box[1], box[2], box[3], tol); return p.lines; };

  it('has every road once, and fewer lines than roads', () => {
    let drawn = 0, n = 0; for (const cls of Object.keys(RANK) as RoadClass[]) for (const look of [Look.Outside, Look.Gravel, Look.Paved]) for (const deck of [false, true]) {
      const l = trace(cls, look, deck, 0); let want = 0, got = 0; for (const e of g.edges) if (e.cls === cls && lookOf(e) === look && e.deck === deck) for (let k = 3; k < e.pts.length; k += 3) want += Math.hypot(e.pts[k] - e.pts[k - 3], e.pts[k + 2] - e.pts[k - 1]);
      for (const q of l) got += length(q); expect(got, `${cls} ${look} ${deck}`).toBeGreaterThan(want * 0.995 - 1); expect(got).toBeLessThan(want + 1); drawn += got; n += l.length;
    }
    expect(drawn).toBeGreaterThan(1e5); expect(n).toBeLessThan(g.edges.length * 0.7);
  });
  it('stays within the tolerance with a fraction of the points, and leaves out what lies elsewhere', () => {
    const points = (l: number[][]) => l.reduce((s, q) => s + q.length / 2, 0), all = trace('residential', Look.Paved, false, 0), few = trace('residential', Look.Paved, false, 5); expect(few.length).toBe(all.length); expect(points(few)).toBeLessThan(points(all) * 0.7);
    let worst = 0; all.forEach((q, i) => { const s = few[i]; for (let k = 0; k < q.length; k += 2) { let d = far; for (let j = 2; j < s.length; j += 2) { const dx = s[j] - s[j - 2], dz = s[j + 1] - s[j - 1], t = Math.max(0, Math.min(1, ((q[k] - s[j - 2]) * dx + (q[k + 1] - s[j - 1]) * dz) / (dx * dx + dz * dz || 1))); d = Math.min(d, Math.hypot(q[k] - s[j - 2] - dx * t, q[k + 1] - s[j - 1] - dz * t)); } worst = Math.max(worst, d); } });
    expect(worst).toBeLessThan(5.2); const here = trace('residential', Look.Paved, false, 0, [600, 0, 1500, 900]); expect(here.length).toBeGreaterThan(0); expect(here.length).toBeLessThan(all.length / 3);
  });
});
