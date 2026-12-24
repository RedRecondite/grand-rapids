/**
 * Plays the built game (npm run build) headlessly with a fixed clock and takes screenshots.
 *   node tools/play.mjs OUT scenario ...          title, spawn, downtown, boost, or your own in SHOTS='{"name":{"at":[x,y,z,yaw,speed],"run":seconds,"keys":["KeyW"],"js":"..."}}'
 * MAP=folder takes the tiles from there. How a browser is found: tools/browser.mjs.
 */
import { mkdirSync } from 'node:fs'; import { launch, listen, serve } from './browser.mjs';
const out = process.argv[2], want = process.argv.slice(3); mkdirSync(out, { recursive: true });
const { browser, gpu } = await launch(), srv = await serve('dist', { map: process.env.MAP }), p = await browser.newPage({ viewport: { width: 1120, height: 630 } }), seen = listen(p); console.log(gpu);
const t0 = Date.now(); await p.goto(`${srv.url}?manual`); await p.waitForFunction(() => window.__game, null, { timeout: 90000 }); console.log('loaded in', Date.now() - t0, 'ms');
/** at: [x,y,z,yaw,speed] ; run: seconds ; keys held */
const S = {
  title: { title: true },
  spawn: { run: 0.6, keys: ['KeyW'] },
  downtown: { run: 3, keys: ['KeyW'] },
  boost: { run: 4.2, keys: ['KeyW', 'ShiftLeft'] },
};
const extra = JSON.parse(process.env.SHOTS || '{}');
for (const n of want) {
  const s = { ...S, ...extra }[n]; if (!s) { console.log('no scenario', n); continue; }
  if (!s.title) await p.evaluate(async at => { const g = window.__game; g.begin(); if (at) { await g.worldView.ensure?.(at[0], at[2]); g.car.teleport(...at); } else g.respawn(false); g.chase.snap(); g.traffic.reset(g.car);
    const { pos: { x, y, z }, yaw } = structuredClone(g.car.state), v = at?.[4] ?? 0; for (let i = 0; i < 160; i++) { g.tick(1 / 60, true); if (i % 4 === 3) await new Promise(f => setTimeout(f, 25)); }      // the tiles around reach the graphics card
    g.car.teleport(x, y, z, yaw, v); g.chase.snap(); }, s.at);
  else await p.evaluate(() => { for (let i = 0; i < 20; i++) window.__game.tick(1 / 60, i > 17); });
  for (const k of s.keys || []) await p.keyboard.down(k);
  const info = await p.evaluate(({ run, js }) => { const g = window.__game; if (js) new Function('g', js)(g); const n = Math.round((run || 0) * 60); for (let i = 0; i < n; i++) g.tick(1 / 60, i > n - 3); const r = g.renderer.info.render, c = g.car.state; return { mph: Math.round(c.speed * 2.237), pos: [c.pos.x, c.pos.y, c.pos.z].map(v => +v.toFixed(1)), yaw: +c.yaw.toFixed(2), air: !c.grounded, drift: c.drifting, boost: +g.boost.state.amount.toFixed(2), calls: r.calls, tris: r.triangles }; }, s);
  await p.screenshot({ path: `${out}/${n}.png` }); for (const k of s.keys || []) await p.keyboard.up(k); console.log(n, JSON.stringify(info));
}
await browser.close(); srv.close(); process.exit(seen.errors ? 1 : 0);
