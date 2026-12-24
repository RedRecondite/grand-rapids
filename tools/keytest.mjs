/**
 * Real-time check that every way of starting the game leads to a car that drives, inside a sandboxed iframe like the host page's. The page stands alone there: no map/ beside it.
 *   node tools/keytest.mjs [dist/index.html] [free|race|enter]
 */
import { createServer } from 'node:http'; import { readFileSync } from 'node:fs'; import { launch } from './browser.mjs';
const html = readFileSync(process.argv[2] ?? 'dist/index.html'), page = f => new Promise(ok => { const s = createServer((q, r) => { const b = q.url === '/' ? f() : null; r.writeHead(b ? 200 : 404, { 'content-type': 'text/html' }); r.end(b); }).listen(0, '127.0.0.1', () => ok(s)); });
const inner = await page(() => html), outer = await page(() => `<body style="margin:0"><button id=o>outside</button><iframe sandbox="allow-scripts" src="http://127.0.0.1:${inner.address().port}/" style="width:480px;height:270px;border:0;display:block"></iframe>`);
const { browser, gpu } = await launch(); console.log(gpu); let bad = 0; const only = process.argv[3];
for (const [name, how] of [['click start, W', 'free'], ['click race, Up arrow', 'race'], ['Enter, W', 'enter']].filter(c => !only || c[1] === only)) {
  const p = await browser.newPage({ viewport: { width: 490, height: 310 } }); p.on('pageerror', e => { bad++; console.log('PAGEERROR', e.message); });
  await p.goto(`http://localhost:${outer.address().port}/`); const f = p.frames().find(x => x !== p.mainFrame()) ?? await (await p.waitForSelector('iframe')).contentFrame();
  await f.waitForFunction(() => window.__game?.screens.open, null, { timeout: 60000 });
  if (how === 'enter') { await p.mouse.click(460, 270); await p.keyboard.press('Enter'); } else {
    const c = await f.evaluate(race => { const b = race ? [...document.querySelectorAll('.choice')].find(r => /race the clock/i.test(r.textContent))?.querySelector('button') : [...document.querySelectorAll('button')].find(b => /start driving/i.test(b.textContent)); b?.scrollIntoView({ block: 'center' }); const r = b?.getBoundingClientRect(); return r && [r.x + r.width / 2, r.y + r.height / 2]; }, how === 'race');          // in a frame this low the menu scrolls
    if (!c) { bad++; console.log('FAIL', name, '-> no such button on the title screen'); await p.close(); continue; }
    const o = await (await p.$('iframe')).boundingBox(); await p.mouse.click(o.x + c[0], o.y + c[1]);
  }
  const began = await f.waitForFunction(race => race ? window.__game.race.state.phase === 'racing' : !window.__game.screens.open, how === 'race', { timeout: 45000 }).catch(() => null); if (!began) { bad++; console.log('FAIL', name, '-> the game did not start'); await p.close(); continue; }
  await p.keyboard.down(how === 'race' ? 'ArrowUp' : 'KeyW'); await f.waitForFunction(() => window.__game.car.state.speed > 8, null, { timeout: 25000 }).catch(() => {});
  const v = await f.evaluate(() => window.__game.car.state.speed); if (!(v > 8)) bad++; console.log(v > 8 ? 'PASS' : 'FAIL', name, '->', (v * 2.237).toFixed(0), 'mph'); await p.close();
}
await browser.close(); inner.close(); outer.close(); process.exit(bad ? 1 : 0);
