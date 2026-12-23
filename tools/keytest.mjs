/** Real-time check that every way of starting the game leads to a car that drives, inside a sandboxed iframe like the host page's. node tools/keytest.mjs dist/index.html */
import { createServer } from 'node:http'; import { readFileSync } from 'node:fs'; import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const html = readFileSync(process.argv[2]);
const inner = createServer((q, r) => { r.setHeader('content-type', 'text/html'); r.end(html); }).listen(0), ip = inner.address().port;
const outer = createServer((q, r) => { r.setHeader('content-type', 'text/html'); r.end(`<body style="margin:0"><button id=o>outside</button><iframe sandbox="allow-scripts" src="http://127.0.0.1:${ip}/" style="width:480px;height:270px;border:0;display:block"></iframe>`); }).listen(0);
const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] }); let bad = 0; const only = process.argv[3];
for (const [name, how] of [['click start, W', 'free'], ['click race, Up arrow', 'race'], ['Enter, W', 'enter']].filter(c => !only || c[1] === only)) {
  const p = await b.newPage({ viewport: { width: 490, height: 310 } }); p.on('pageerror', e => console.log('PAGEERROR', e.message));
  await p.goto(`http://localhost:${outer.address().port}/`); const f = p.frames().find(x => x !== p.mainFrame()) ?? await (await p.waitForSelector('iframe')).contentFrame();
  await f.waitForFunction(() => window.__game?.screens.open, null, { timeout: 60000 });
  if (how === 'enter') { await p.mouse.click(460, 270); await p.keyboard.press('Enter'); } else { const c = await f.evaluate(re => { const r = [...document.querySelectorAll('button')].find(b => new RegExp(re, 'i').test(b.textContent)).getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }, how === 'race' ? 'race the clock' : 'start driving'); const o = await (await p.$('iframe')).boundingBox(); await p.mouse.click(o.x + c[0], o.y + c[1]); }
  if (how === 'race') await f.waitForFunction(() => window.__game.race.state.phase === 'racing', null, { timeout: 45000 }); else await f.waitForFunction(() => !window.__game.screens.open);
  await p.keyboard.down(how === 'race' ? 'ArrowUp' : 'KeyW'); await f.waitForFunction(() => window.__game.car.state.speed > 8, null, { timeout: 25000 }).catch(() => {});
  const v = await f.evaluate(() => window.__game.car.state.speed); if (!(v > 8)) bad++; console.log(v > 8 ? 'PASS' : 'FAIL', name, '->', (v * 2.237).toFixed(0), 'mph'); await p.close();
}
await b.close(); inner.close(); outer.close(); process.exit(bad ? 1 : 0);
