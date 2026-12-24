/**
 * Drives every road without a car and lists places that would feel broken: steps, holes, walls across the road, terrain through decks, low bridges.
 *   node tools/worldcheck.mjs [city | all | x,z,radius] [max per kind] [--map DIR] [--pack FILE]
 * city = assets/city.pack (default) or FILE, the others = public/map or DIR. Tiles are loaded a few at a time, so the whole county fits in memory.
 */
import { resolve } from 'node:path'; import { pathToFileURL } from 'node:url'; import { createServer } from 'vite';

const argv = process.argv.slice(2), opt = {}; for (const k of ['map', 'pack']) { const i = argv.indexOf('--' + k); if (i >= 0) opt[k] = pathToFileURL(resolve(argv.splice(i, 2)[1]) + (k === 'map' ? '/' : '')); }
const what = argv[0] ?? 'city', MAX = +(argv[1] ?? 12);
const vite = await createServer({ configFile: false, server: { middlewareMode: true, watch: null, hmr: false, ws: false }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
const { loadCity, loadCounty, loadAround } = await vite.ssrLoadModule('/src/world/nodeWorld.ts');
let t0 = performance.now(); const city = what === 'city', sim = city ? loadCity(opt.pack) : loadCounty(opt.map), { lattice: L, tileSize } = sim.world, area = city || what === 'all' ? null : what.split(',').map(Number);
console.log(`loaded in ${(performance.now() - t0).toFixed(0)} ms: ${sim.graph.nodes.length} nodes, ${sim.graph.edges.length} edges, ${sim.world.pts.length / 3} points, ${tileSize.filter(s => s).length} tiles, build ${sim.world.build}`);

const found = new Map(), name = e => `${e.name || '-'} (${e.cls}${e.deck ? ', deck' : ''})`;
const report = (kind, size, x, y, z, text) => { let l = found.get(kind); if (!l) found.set(kind, l = { n: 0, worst: [] }); l.n++; l.worst.push({ size, x, y, z, text }); if (l.worst.length > 4000) l.worst = l.worst.sort((a, b) => b.size - a.size).slice(0, 2000); };
const g = { y: 0, nx: 0, ny: 0, nz: 0, surface: 0 }, h = { ...g }, count = { tiles: 0, buildings: 0, trees: 0, solids: 0, walls: 0, drapeTriangles: 0, deckTriangles: 0 };
let metres = 0;

function road(e) {
  const P = e.pts, half = e.width / 2 - 1.6;
  for (const off of [0, -half, half]) {
    let py = NaN, px = 0, pz = 0;
    for (let k = 0; k + 5 < P.length; k += 3) {
      const dx = P[k + 3] - P[k], dz = P[k + 5] - P[k + 2], l = Math.hypot(dx, dz), n = Math.max(1, Math.round(l)), ox = -dz / (l || 1) * off, oz = dx / (l || 1) * off;
      for (let i = 0; i < n; i++) {
        const t = i / n, x = P[k] + dx * t + ox, z = P[k + 2] + dz * t + oz, ry = P[k + 1] + (P[k + 4] - P[k + 1]) * t;
        if (sim.edgeDistance(x, z) < 10) { py = NaN; continue; }
        if (!sim.groundAt(x, z, (Number.isNaN(py) ? ry : py) + 1.2, g)) { if (!city && sim.edgeDistance(x, z) > 10) report('no ground', 1, x, ry, z, name(e)); py = NaN; continue; }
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

/** Tile by tile: the roads that start in it, with room around for the longest of them. */
const byTile = new Map(), tileOf = e => { const i = Math.floor((e.pts[0] - L.x0) / L.size), j = Math.floor((e.pts[2] - L.z0) / L.size); return j * L.nx + i; };
for (const e of sim.graph.edges) if (!area || Math.hypot(e.pts[0] - area[0], e.pts[2] - area[1]) < area[2]) { const k = tileOf(e), l = byTile.get(k); if (l) l.push(e); else byTile.set(k, [e]); }
t0 = performance.now();
for (const k of [...byTile.keys()].sort((a, b) => a - b)) {
  const i = k % L.nx, j = Math.floor(k / L.nx), cx = L.x0 + (i + 0.5) * L.size, cz = L.z0 + (j + 0.5) * L.size;
  let reach = 0; for (const e of byTile.get(k)) for (let q = 0; q < e.pts.length; q += 3) reach = Math.max(reach, Math.abs(e.pts[q] - cx), Math.abs(e.pts[q + 2] - cz));
  if (!city) { for (const t of [...sim.loadedTiles()]) if (Math.max(Math.abs(t.i - i), Math.abs(t.j - j)) > 4) sim.remove(t.i, t.j); loadAround(sim, cx, cz, reach + 300, opt.map); }
  for (const e of byTile.get(k)) road(e);
  const t = sim.tile(i, j)?.tile; if (!t) continue;
  count.tiles++; count.buildings += t.bldInfo.length / 10; count.trees += t.treeXZ.length / 2; count.solids += t.solids.length / 9; count.walls += t.walls.length / 8; count.drapeTriangles += t.drapeIdx.length / 3; count.deckTriangles += t.deckIdx.length / 3;
  const D = t.deckPos, I = t.deckIdx;
  for (let q = 0; q < I.length; q += 3) for (const [u, v] of [[1 / 3, 1 / 3], [0.1, 0.1], [0.8, 0.1], [0.1, 0.8]]) {
    const w = 1 - u - v, at = a => D[I[q] * 3 + a] * w + D[I[q + 1] * 3 + a] * u + D[I[q + 2] * 3 + a] * v, x = at(0) + t.x, y = at(1), z = at(2) + t.z, poke = sim.terrainY(x, z) - y;
    if (poke > 0.08 && Number.isFinite(poke)) report('terrain through deck', poke, x, y, z, `${poke.toFixed(2)} m`);
  }
}
console.log(`checked ${(metres / 1000).toFixed(0)} km of road in ${((performance.now() - t0) / 1000).toFixed(0)} s`, count);
for (const [kind, l] of found) {
  l.worst.sort((a, b) => b.size - a.size);
  const shown = [];
  for (const r of l.worst) if (shown.length < MAX && !shown.some(s => Math.hypot(s.x - r.x, s.z - r.z) < 25)) shown.push(r);
  console.log(`\n${kind}: ${l.n} samples`);
  for (const r of shown) console.log(`  ${r.x.toFixed(0)}, ${r.y.toFixed(1)}, ${r.z.toFixed(0)}  ${r.text}`);
}
await vite.close();
