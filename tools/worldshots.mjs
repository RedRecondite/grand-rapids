/**
 * Screenshots of the world from given places.
 *   node tools/worldshots.mjs <viewer url> <out dir> <shots.json>
 * shots.json: [{ name, at: [x, metres above ground, z], yaw, pitch?, yRef?, fov? }]  (degrees; yaw 0 = north, 90 = west)
 */
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const { chromium } = createRequire('/')('playwright');

const [url, out, file] = process.argv.slice(2), shots = JSON.parse(readFileSync(file, 'utf8')), rad = Math.PI / 180;
const browser = await chromium.launch(), page = await browser.newPage({ viewport: { width: 960, height: 540 } });
page.on('console', m => { if (m.type() !== 'debug') console.log(`[${m.type()}]`, m.text().slice(0, 1500)); });
page.on('pageerror', e => console.log('[pageerror]', e.message));
await page.goto(url + (url.includes('?') ? '&' : '?') + 'still');
await page.waitForFunction('window.ready', null, { timeout: 120000 });
console.log('load ms', Math.round(await page.evaluate('loadMs')));
for (const s of shots) {
  const r = await page.evaluate(a => window.shoot(...a), [s.at[0], s.at[1], s.at[2], (s.yaw ?? 0) * rad, (s.pitch ?? 0) * rad, s.yRef ?? 1e9, s.fov ?? 70]);
  await page.screenshot({ path: `${out}/${s.name}.png` });
  console.log(s.name, JSON.stringify(r));
}
await browser.close();
