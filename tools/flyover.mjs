/**
 * Opens the built game (npm run build) in a real browser, visits places all over the county, then drives fast and measures.
 *   node tools/flyover.mjs OUT [--at name:x,z ...] [--no-places] [--drive x,z,heading] [--speed 90] [--seconds 60] [--map DIR] [--dist DIR] [--size 1600x900] [--uncapped]
 * --at       places to visit instead of the usual ones; the car is put on the nearest road. One picture each
 * --drive    where to start and which way to go, degrees clockwise from north (default 0,0,180); --seconds 0 = do not drive.
 *            The car is carried along the roads that lead that way at --speed m/s, the whole game runs as usual; at the edge of the area it turns back
 * --map      take map/ from this folder       --uncapped   do not wait for the screen: shows how much time is left per frame
 * Prints and saves to OUT/flyover.json: frame times, script time per frame, frames without ground under the car, tiles loaded, memory, errors. Exit code 1 on page errors or a place whose tiles do not load.
 */
import { mkdirSync, writeFileSync } from 'node:fs'; import { cpus, loadavg } from 'node:os'; import { launch, listen, serve } from './browser.mjs';

const argv = process.argv.slice(2), out = argv.shift(), opt = { at: [], drive: '0,0,180', speed: 90, seconds: 60, dist: 'dist', size: '1600x900' };
if (!out || out.startsWith('--')) { console.error('usage: node tools/flyover.mjs OUT [options], see the top of the file'); process.exit(2); }
while (argv.length) { const k = argv.shift().slice(2); if (k === 'uncapped' || k === 'no-places') opt[k] = true; else if (k === 'at') opt.at.push(argv.shift()); else opt[k] = argv.shift(); }
mkdirSync(out, { recursive: true });
const PLACES = opt['no-places'] ? [] : opt.at.length ? opt.at.map(q => { const [n, p] = q.split(':'), [x, z] = p.split(',').map(Number); return [n, x, z]; })
  : [['downtown', 0, 0], ['alpine', -3000, -5400], ['walker', -9000, -4400], ['grandville', -7950, 6300], ['airport', 11900, 9700], ['kentwood', 2300, 10800], ['ada', 14600, 700], ['lowell', 26500, 3600], ['caledonia', 12700, 19700], ['rockford', 9200, -17500], ['cedar_springs', 9900, -29100], ['sparta', -3200, -22200], ['kent_city', -6500, -28700], ['cannonsburg', 16500, -10200]];

const { browser, gpu, soft } = await launch({ args: ['--enable-precise-memory-info', '--js-flags=--expose-gc', ...opt.uncapped ? ['--disable-gpu-vsync', '--disable-frame-rate-limit'] : []] });
const [width, height] = opt.size.split('x').map(Number), srv = await serve(opt.dist, { map: opt.map }), page = await browser.newPage({ viewport: { width, height } }), seen = listen(page); console.log(gpu);
const t0 = Date.now(); await page.goto(`${srv.url}?manual`); await page.waitForFunction(() => window.__game, null, { timeout: 120000 }); const loadMs = Date.now() - t0;
const about = await page.evaluate(() => { const g = window.__game, w = g.world, b = w.bounds; g.begin(); return { edges: w.graph.edges.length, bounds: b, county: g.worldView.wholeCounty ?? null }; });
console.log(`ready after ${loadMs} ms, ${about.edges} road edges, ${about.county === null ? 'game without streaming' : about.county ? 'whole county' : 'built-in tiles only'}, ${srv.log.length} requests, ${mb(srv.log)} MB`);

/** Puts the car on the road nearest to (x,z) once the ground there is loaded. heading in degrees clockwise from north. null: off the map; { failed }: the tiles do not come. */
const go = (x, z, heading) => page.evaluate(async ([x, z, heading]) => {
  const g = window.__game, w = g.world, t = performance.now(), hit = { y: 0, nx: 0, ny: 1, nz: 0, surface: 0 }, inside = w.edgeDistance ? w.edgeDistance(x, z) > 60 : x > w.bounds.minX + 60 && x < w.bounds.maxX - 60 && z > w.bounds.minZ + 60 && z < w.bounds.maxZ - 60;
  if (!inside) return null;
  await g.worldView.ensure?.(x, z); const y = w.groundAt(x, z, 1e4, hit) ? hit.y : 200, r = w.nearestRoad(x, y, z, 1500, e => !e.outside && e.cls !== 'service'); if (!r) return null;
  if (Math.hypot(r.x - x, r.z - z) > 200) await g.worldView.ensure?.(r.x, r.z);
  const want = -heading * Math.PI / 180, yaw = Math.cos(r.yaw - want) >= 0 ? r.yaw : r.yaw + Math.PI;
  g.car.teleport(r.x, r.y, r.z, yaw, 0); g.traffic.reset(g.car); g.chase.snap(); for (let i = 0; i < 30; i++) { g.tick(1 / 60, true); if (i % 5 === 4) await new Promise(f => setTimeout(f)); }
  return { ms: Math.round(performance.now() - t), street: w.graph.edges[r.edge].name, at: [r.x, r.y, r.z].map(v => Math.round(v)), sunk: w.groundAt(r.x, r.z, r.y + 1.2, hit) ? +(r.y - hit.y).toFixed(2) : 'no ground', loaded: w.loaded ? w.loaded(r.x, r.z, 150) : null };
}, [x, z, heading]).catch(e => ({ failed: e.message.split('\n')[0].replace('page.evaluate: Error: ', '') }));

let lost = 0; const places = {};
for (const [name, x, z] of PLACES) {
  const r = await go(x, z, 0); places[name] = r; if (r?.failed) { lost++; console.log(name.padEnd(14), `FAILED: ${r.failed}`); continue; }
  if (r) await page.screenshot({ path: `${out}/${name}.png` });
  console.log(name.padEnd(14), r ? `${r.ms} ms, ${r.street || 'unnamed road'} at ${r.at.join(', ')}${r.loaded === false ? ', NOT LOADED' : ''}${typeof r.sunk === 'string' || Math.abs(r.sunk) > .3 ? `, ROAD AND GROUND DIFFER: ${r.sunk}` : ''}` : 'not on this map');
}

const report = { gpu, soft, otherLoad: +loadavg()[0].toFixed(1), size: opt.size, loadMs, ...about, places };
if (+opt.seconds > 0) {
  const [x, z, heading] = opt.drive.split(',').map(Number), start = await go(x, z, heading); if (!start || start.failed) { console.error('the drive cannot start:', start?.failed ?? 'no road there'); process.exit(2); }
  const from = srv.log.length;
  const d = await page.evaluate(async ({ heading, speed, seconds }) => {
    const g = window.__game, w = g.world, G = w.graph, H = [Math.sin(heading * Math.PI / 180), -Math.cos(heading * Math.PI / 180)], s0 = g.car.state.pos; window.gc?.();
    // ── the way: at every junction the road that leads best towards the heading, never one twice ──
    const first = w.nearestRoad(s0.x, s0.y, s0.z, 100), used = new Set(), P = []; let e = first.edge, fwd = -Math.sin(first.yaw) * H[0] - Math.cos(first.yaw) * H[1] >= 0, turns = 0, total = 0;
    /** Direction of travel at the start or the end of a road driven from a to b (f) or back. */
    const dir = (q, f, end) => { const n = q.pts.length / 3, at = i => 3 * (f ? i : n - 1 - i), a = at(end ? n - 2 : 0), b = at(end ? n - 1 : 1), dx = q.pts[b] - q.pts[a], dz = q.pts[b + 2] - q.pts[a + 2], l = Math.hypot(dx, dz) || 1; return [dx / l, dz / l]; };
    const need = speed * seconds + 300;
    while (total < need) {
      const q = G.edges[e], n = q.pts.length; used.add(e); if (fwd) for (let k = 0; k < n; k += 3) P.push(q.pts[k], q.pts[k + 1], q.pts[k + 2]); else for (let k = n - 3; k >= 0; k -= 3) P.push(q.pts[k], q.pts[k + 1], q.pts[k + 2]); total += q.len;
      const node = fwd ? q.b : q.a, v = dir(q, fwd, true); let best = null;
      for (const c of G.nodes[node].edges) {
        if (used.has(c) || G.edges[c].outside) continue; const f = G.edges[c].a === node, o = dir(G.edges[c], f, false), score = (o[0] * H[0] + o[1] * H[1]) + .6 * (o[0] * v[0] + o[1] * v[1]) - (G.edges[c].oneway && !f ? .5 : 0) - (G.edges[c].cls === 'service' ? .5 : 0);
        if (!best || score > best[0]) best = [score, c, f];
      }
      if (best) { e = best[1]; fwd = best[2]; } else { H[0] *= -1; H[1] *= -1; if (++turns > 40) break; used.clear(); fwd = !fwd; }
    }
    const at = [0]; for (let k = 3; k < P.length; k += 3) at.push(at.at(-1) + Math.hypot(P[k] - P[k - 3], P[k + 2] - P[k - 1]));
    // ── the drive: the car is carried, the rest is the game's own frame loop ──
    const real = [], cpu = [], gpuMs = [], heap = [], late = [], calls = []; let s = 0, k = 0, last = performance.now(), cpuAvg = 5, yaw = null, missing = 0, nextHeap = 0; const t0 = last;
    await new Promise(done => {
      const frame = now => {
        const dt = (now - last) / 1000; last = now; if (dt <= 0) return requestAnimationFrame(frame);
        s += speed * dt; while (k + 2 < at.length && at[k + 1] < s) k++;
        const f = Math.min(1, (s - at[k]) / ((at[k + 1] - at[k]) || 1)), a = k * 3, b = a + 3, x = P[a] + (P[b] - P[a]) * f, y = P[a + 1] + (P[b + 1] - P[a + 1]) * f, z = P[a + 2] + (P[b + 2] - P[a + 2]) * f, want = Math.atan2(-(P[b] - P[a]), -(P[b + 2] - P[a + 2]));
        yaw = yaw === null ? want : yaw + Math.atan2(Math.sin(want - yaw), Math.cos(want - yaw)) * Math.min(1, dt * 12);
        if (w.loaded && !w.loaded(x, z, 150)) missing++;
        g.car.teleport(x, y, z, yaw, speed); g.quality?.frame?.(dt, g.post.gpuMs, cpuAvg); const t = performance.now(); g.tick(dt, true); const c = performance.now() - t; cpuAvg += (c - cpuAvg) * .1;
        if (now - t0 > 500) { real.push(dt * 1000); cpu.push(c); if (g.post.gpuMs > 0) gpuMs.push(g.post.gpuMs); if (dt > .04 || c > 25) late.push([Math.round(s), Math.round(x), Math.round(z), Math.round(dt * 1000), Math.round(c)]); }
        if (now > nextHeap) { nextHeap = now + 1000; heap.push(performance.memory ? performance.memory.usedJSHeapSize / 1e6 : 0); calls.push([g.renderer.info.memory.geometries, g.renderer.info.memory.textures]); }
        if (now - t0 < seconds * 1000 && s < at.at(-1)) requestAnimationFrame(frame); else done();
      };
      requestAnimationFrame(frame);
    });
    window.gc?.(); return { real, cpu, gpuMs, heap, late, calls, missing, turns, metres: Math.round(s), end: [g.car.state.pos.x, g.car.state.pos.z].map(Math.round), heapEnd: performance.memory ? performance.memory.usedJSHeapSize / 1e6 : 0, level: g.quality?.level ?? null };
  }, { heading, speed: +opt.speed, seconds: +opt.seconds });
  await page.screenshot({ path: `${out}/end_of_drive.png` });
  const pick = a => { const b = [...a].sort((p, q) => p - q), at = f => b.length ? +b[Math.min(b.length - 1, Math.floor(f * b.length))].toFixed(1) : null; return { p50: at(.5), p95: at(.95), p99: at(.99), max: b.length ? +b.at(-1).toFixed(1) : null }; }, tiles = srv.log.slice(from).filter(q => /t_\d+_\d+/.test(q.path));
  report.drive = { from: start.at, heading, speed: +opt.speed, metres: d.metres, end: d.end, turnedBack: d.turns, frames: d.real.length, frameMs: pick(d.real), scriptMs: pick(d.cpu), gpuMs: pick(d.gpuMs), over20ms: d.real.filter(v => v > 20).length, over33ms: d.real.filter(v => v > 33.4).length, over50ms: d.real.filter(v => v > 50).length, framesWithoutGround: d.missing,
    tiles: tiles.length, failedTiles: tiles.filter(q => q.status !== 200).length, tileMB: +mb(tiles), heapMB: { everyTenSeconds: d.heap.filter((_, k) => k % 10 === 9).map(Math.round), start: Math.round(d.heap[0]), max: Math.round(Math.max(...d.heap)), end: Math.round(d.heapEnd) }, geometries: [d.calls[0][0], d.calls.at(-1)[0]], textures: [d.calls[0][1], d.calls.at(-1)[1]], worst: d.late.sort((a, b) => b[3] - a[3]).slice(0, 8).map(([s, x, z, ms, c]) => ({ metre: s, x, z, ms, scriptMs: c })) };
  const r = report.drive, f = v => `p50 ${v.p50}  p95 ${v.p95}  p99 ${v.p99}  max ${v.max} ms`;
  console.log(`\ndrive      ${r.metres} m at ${r.speed} m/s from ${start.street || 'an unnamed road'}, ${r.frames} frames${r.turnedBack ? `, turned back ${r.turnedBack} times` : ''}\nframe      ${f(r.frameMs)}   over 20 ms: ${r.over20ms}, 33 ms: ${r.over33ms}, 50 ms: ${r.over50ms}\nscript     ${f(r.scriptMs)}${d.gpuMs.length ? `\ngraphics   ${f(r.gpuMs)}` : ''}\nstreaming  ${r.tiles} tiles, ${r.tileMB} MB, ${r.failedTiles} failed, ${r.framesWithoutGround} frames without ground under the car\nmemory     script ${r.heapMB.start} MB at the start, at most ${r.heapMB.max}, ${r.heapMB.end} at the end; geometries ${r.geometries.join(' -> ')}, textures ${r.textures.join(' -> ')}`);
  if (report.otherLoad > cpus().length / 4) console.log(`the machine is busy with other work (load ${report.otherLoad} on ${cpus().length} cores): these times are worse than the game alone would be`);
  for (const q of r.worst.slice(0, 5)) console.log(`  slow frame ${q.ms} ms (script ${q.scriptMs}) after ${q.metre} m at ${q.x}, ${q.z}`);
}
report.errors = seen.errors; report.warnings = seen.warnings; report.messages = seen.list; writeFileSync(`${out}/flyover.json`, JSON.stringify(report, null, 1)); console.log(`\n${seen.errors} errors, ${seen.warnings} warnings, details in ${out}/flyover.json`);
await browser.close(); srv.close(); process.exit(seen.errors || lost ? 1 : 0);

function mb(l) { return (l.reduce((s, q) => s + q.bytes, 0) / 1e6).toFixed(1); }
