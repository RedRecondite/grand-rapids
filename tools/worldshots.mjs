/**
 * Screenshots of the world from given places, without the game around it.
 *   node tools/worldshots.mjs <viewer url, or - to start a dev server here> <out dir> <shots.json>
 * shots.json: [{ name, at: [x, metres above ground, z], yaw, pitch?, yRef?, fov? }]  (degrees; yaw 0 = north, 90 = west)
 */
import { mkdirSync, readFileSync } from 'node:fs'; import { launch, listen } from './browser.mjs';

const [url, out, file] = process.argv.slice(2), shots = JSON.parse(readFileSync(file, 'utf8')), rad = Math.PI / 180; mkdirSync(out, { recursive: true });
let vite, view = url;
if (url === '-') { const { createServer } = await import('vite'); vite = await createServer({ server: { host: '127.0.0.1', port: 5190, watch: null, hmr: false }, logLevel: 'error' }); await vite.listen(); view = `http://127.0.0.1:${vite.config.server.port}/tools/worldview.html`; }
const { browser, gpu } = await launch(), page = await browser.newPage({ viewport: { width: 960, height: 540 } }), seen = listen(page); console.log(gpu);
await page.goto(view + (view.includes('?') ? '&' : '?') + 'still');
await page.waitForFunction('window.ready', null, { timeout: 120000 });
console.log('load ms', Math.round(await page.evaluate('loadMs')));
for (const s of shots) {
  const r = await page.evaluate(a => window.shoot(...a), [s.at[0], s.at[1], s.at[2], (s.yaw ?? 0) * rad, (s.pitch ?? 0) * rad, s.yRef ?? 1e9, s.fov ?? 70]);
  await page.screenshot({ path: `${out}/${s.name}.png` });
  console.log(s.name, JSON.stringify(r));
}
await browser.close(); await vite?.close(); process.exit(seen.errors ? 1 : 0);
