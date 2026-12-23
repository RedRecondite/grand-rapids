/** Plays the built game headlessly with a fixed clock and takes screenshots. node tools/play.mjs OUT scenario ... */
import { createServer } from 'node:http'; import { readFileSync, mkdirSync } from 'node:fs'; import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const out = process.argv[2], want = process.argv.slice(3); mkdirSync(out, { recursive: true });
const html = readFileSync('dist/index.html'); const srv = createServer((q, r) => { r.setHeader('content-type', 'text/html'); r.end(html); }).listen(0);
const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] }); const p = await b.newPage({ viewport: { width: 1120, height: 630 } });
p.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') console.log('[' + m.type() + ']', m.text().slice(0, 300)); }); p.on('pageerror', e => console.log('PAGEERROR', e.message, e.stack?.slice(0, 400)));
const t0 = Date.now(); await p.goto(`http://localhost:${srv.address().port}/?manual`); await p.waitForFunction(() => window.__game, null, { timeout: 90000 }); console.log('loaded in', Date.now() - t0, 'ms');
const shot = async n => { await p.screenshot({ path: `${out}/${n}.png` }); };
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
  if (!s.title) await p.evaluate(at => { const g = window.__game; g.begin(); if (at) g.car.teleport(...at); else g.respawn(false); g.chase.snap(); g.traffic.reset(g.car); }, s.at);
  else await p.evaluate(() => { for (let i = 0; i < 20; i++) window.__game.tick(1 / 60, i > 17); });
  for (const k of s.keys || []) await p.keyboard.down(k);
  const info = await p.evaluate(({ run, js }) => { const g = window.__game; if (js) new Function('g', js)(g); const n = Math.round((run || 0) * 60); for (let i = 0; i < n; i++) g.tick(1 / 60, i > n - 3); const r = g.renderer.info.render, c = g.car.state; return { mph: Math.round(c.speed * 2.237), pos: [c.pos.x, c.pos.y, c.pos.z].map(v => +v.toFixed(1)), yaw: +c.yaw.toFixed(2), air: !c.grounded, drift: c.drifting, boost: +g.boost.state.amount.toFixed(2), calls: r.calls, tris: r.triangles }; }, s);
  await shot(n); for (const k of s.keys || []) await p.keyboard.up(k); console.log(n, JSON.stringify(info));
}
await b.close(); srv.close();
