/**
 * Drives every road of assets/map.bin.gz without a car and lists places that would feel broken: steps, holes,
 * walls across the road, terrain through decks, low bridges.   node tools/worldcheck.mjs [map file] [max per kind]
 */
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createServer } from 'vite';

const file = process.argv[2] ?? new URL('../assets/map.bin.gz', import.meta.url), MAX = +(process.argv[3] ?? 12);
const vite = await createServer({ configFile: false, server: { middlewareMode: true, watch: null, hmr: false, ws: false }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
const { parseMap } = await vite.ssrLoadModule('/src/world/mapFile.ts'), { MapWorldSim } = await vite.ssrLoadModule('/src/world/worldSim.ts');
const b = gunzipSync(readFileSync(file)), t0 = performance.now(), sim = new MapWorldSim(parseMap(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)));
console.log(`parse + index ${(performance.now() - t0).toFixed(0)} ms`);
const map = sim.map, len = a => a.length;
console.log({ bounds: map.bounds, grid: [map.grid.nx, map.grid.nz], drapes: len(map.drapes), drapeVerts: len(map.drapeXZ) / 2, drapeTris: len(map.drapeIdx) / 3, deckTris: len(map.deckIdx) / 3, deckEdges: len(map.deckEdges) / 6, piers: len(map.piers) / 5, walls: len(map.walls) / 7, buildings: len(map.bldInfo) / 6, trees: len(map.trees) / 4, lamps: len(map.lamps) / 4, signals: len(map.signals) / 4, nodes: len(map.graph.nodes), edges: len(map.graph.edges), landmarks: len(map.landmarks) });

const found = new Map(), name = e => `${e.name || '-'} (${e.cls}${e.deck ? ', deck' : ''})`;
const report = (kind, size, x, y, z, text) => { let l = found.get(kind); if (!l) found.set(kind, l = []); l.push({ size, x, y, z, text }); };
const g = { y: 0, nx: 0, ny: 0, nz: 0, surface: 0 }, h = { ...g };
let metres = 0;
for (const e of map.graph.edges) {
  const P = e.pts, half = e.width / 2 - 1.6;
  for (const off of [0, -half, half]) {
    let py = NaN, px = 0, pz = 0;
    for (let k = 0; k + 5 < P.length; k += 3) {
      const dx = P[k + 3] - P[k], dz = P[k + 5] - P[k + 2], l = Math.hypot(dx, dz), n = Math.max(1, Math.round(l)), ox = -dz / (l || 1) * off, oz = dx / (l || 1) * off;
      for (let i = 0; i < n; i++) {
        const t = i / n, x = P[k] + dx * t + ox, z = P[k + 2] + dz * t + oz, ry = P[k + 1] + (P[k + 4] - P[k + 1]) * t;
        if (!sim.groundAt(x, z, (Number.isNaN(py) ? ry : py) + 1.2, g)) { py = NaN; continue; }
        if (off === 0) {
          metres++;
          if (Math.abs(g.y - ry) > 0.6) report('road and ground disagree in height', Math.abs(g.y - ry), x, ry, z, `${name(e)} ground ${(g.y - ry).toFixed(2)}`);
          if (g.surface !== 1 && g.surface !== 5) report('centreline not on road surface', 1, x, ry, z, `${name(e)} surface ${g.surface}`);
          if (sim.groundAt(x, z, 1e9, h) && h.y - g.y > 0.3 && h.y - g.y < 5.2) report('low deck over road (clearance to its top)', 6 - (h.y - g.y), x, g.y, z, `${name(e)} ${(h.y - g.y).toFixed(2)} m`);
        }
        const step = Math.hypot(x - px, z - pz);
        if (!Number.isNaN(py) && step < 2 && Math.abs(g.y - py) > 0.2 + 0.2 * step) report(off ? 'step near road edge' : 'step on centreline', Math.abs(g.y - py), x, g.y, z, `${name(e)} ${(g.y - py).toFixed(2)} m`);
        if (!Number.isNaN(py) && step < 2) sim.wallsNear(Math.min(x, px), Math.min(z, pz), Math.max(x, px), Math.max(z, pz), w => {
          if (w.y1 < g.y + 0.3 || w.y0 > g.y + 1.1) return;
          const c = (ax, az, bx, bz, qx, qz) => (bx - ax) * (qz - az) - (bz - az) * (qx - ax);
          if (c(px, pz, x, z, w.ax, w.az) * c(px, pz, x, z, w.bx, w.bz) < 0 && c(w.ax, w.az, w.bx, w.bz, px, pz) * c(w.ax, w.az, w.bx, w.bz, x, z) < 0)
            report(`wall across ${off ? 'road edge' : 'centreline'}`, 1, x, g.y, z, `${name(e)} wall kind ${w.kind}`);
        });
        py = g.y; px = x; pz = z;
      }
    }
  }
}
const D = map.deckPos, I = map.deckIdx;
for (let t = 0; t < I.length; t += 3) for (const [u, v] of [[1 / 3, 1 / 3], [0.1, 0.1], [0.8, 0.1], [0.1, 0.8]]) {
  const w = 1 - u - v, at = k => D[I[t] * 3 + k] * w + D[I[t + 1] * 3 + k] * u + D[I[t + 2] * 3 + k] * v, x = at(0), y = at(1), z = at(2), poke = sim.terrainY(x, z) - y;
  if (poke > 0.08) report('terrain through deck', poke, x, y, z, `${poke.toFixed(2)} m`);
}
console.log(`checked ${(metres / 1000).toFixed(0)} km of road`);
for (const [kind, l] of found) {
  l.sort((a, b) => b.size - a.size);
  const shown = [];
  for (const r of l) if (shown.length < MAX && !shown.some(s => Math.hypot(s.x - r.x, s.z - r.z) < 25)) shown.push(r);
  console.log(`\n${kind}: ${l.length} samples`);
  for (const r of shown) console.log(`  ${r.x.toFixed(0)}, ${r.y.toFixed(1)}, ${r.z.toFixed(0)}  ${r.text}`);
}
await vite.close();
