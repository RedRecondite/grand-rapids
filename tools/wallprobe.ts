/** Lists walls near points and the drivable levels there: node tools/level/run.mjs tools/wallprobe.ts x,y,z ... */
import { loadSim, newHit } from './level/lib';
export function main(a: string[]) {
  const w = loadSim(); const h = newHit();
  for (const s of a) { const [x, y, z] = s.split(',').map(Number); const lv: string[] = []; for (let r = 400; lv.length < 6 && w.groundAt(x, z, r, h); r = h.y - 0.3) { lv.push(h.y.toFixed(2) + '/' + h.surface); if (r < 100) break; }
    console.log('\n@', s, 'levels', [...new Set(lv)].join(' ')); const seen = new Set();
    w.wallsNear(x - 1.5, z - 1.5, x + 1.5, z + 1.5, q => { const k = [q.ax, q.az, q.bx, q.bz].map(v => v.toFixed(1)).join(',') + ` y ${q.y0.toFixed(2)}..${q.y1.toFixed(2)} kind ${q.kind}`; if (seen.has(k) || q.y1 < y || q.y0 > y + 1.5) return; const dx = q.bx - q.ax, dz = q.bz - q.az, t = Math.max(0, Math.min(1, ((x - q.ax) * dx + (z - q.az) * dz) / (dx * dx + dz * dz))); if (Math.hypot(q.ax + dx * t - x, q.az + dz * t - z) > 1.5) return; seen.add(k); console.log('  ', k); }); }
}
