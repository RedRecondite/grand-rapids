/** Shared by the tools that need a browser: finds Playwright and a Chromium without extra installs, and serves the built game from disk. */
import { existsSync, readFileSync, statSync } from 'node:fs'; import { createRequire } from 'node:module'; import { createServer } from 'node:http'; import { extname, join, normalize, sep } from 'node:path'; import { homedir } from 'node:os';

const env = process.env, mac = '/Applications/', win = [env.PROGRAMFILES, env['PROGRAMFILES(X86)'], env.LOCALAPPDATA].filter(Boolean);
const PATHS = ['/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/usr/bin/chromium', '/usr/bin/chromium-browser', '/snap/bin/chromium', '/usr/bin/microsoft-edge',
  ...['Google Chrome.app/Contents/MacOS/Google Chrome', 'Chromium.app/Contents/MacOS/Chromium', 'Microsoft Edge.app/Contents/MacOS/Microsoft Edge'].flatMap(p => [mac + p, join(homedir(), 'Applications', p)]),
  ...win.flatMap(d => [join(d, 'Google/Chrome/Application/chrome.exe'), join(d, 'Chromium/Application/chrome.exe'), join(d, 'Microsoft/Edge/Application/msedge.exe')])];
const GPU = ['--ignore-gpu-blocklist', '--enable-gpu', ...process.platform === 'linux' ? ['--use-gl=angle', '--use-angle=gl-egl'] : []], SOFT = ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'];

function playwright() {
  const from = createRequire(import.meta.url), own = env.PLAYWRIGHT_CORE;
  for (const p of [own, own && join(own, 'playwright-core'), own && join(own, 'node_modules/playwright-core'), 'playwright', 'playwright-core'].filter(Boolean)) {
    try { const m = from(p); if (m.chromium) return m.chromium; } catch { /* the next one */ }
  }
}

/**
 * Starts Chromium, on the graphics card if that works, else in software (`soft` or SOFT=1 asks for that). Ends the program with an explanation if there is nothing to start.
 * Returns { browser, gpu: name of the renderer, soft }.
 */
export async function launch({ args = [], soft = !!env.SOFT } = {}) {
  const chromium = playwright(), bundled = chromium && (() => { try { return chromium.executablePath(); } catch { return ''; } })();
  const exe = env.CHROME || [bundled, ...PATHS].find(p => p && existsSync(p)), missing = [];
  if (!chromium) missing.push('  Playwright: npm i -D playwright-core, or set PLAYWRIGHT_CORE to a folder that holds the package');
  if (!exe || !existsSync(exe)) missing.push(`  a browser: install Chrome or Chromium, or set CHROME to its program file${env.CHROME ? ` (it is set to ${env.CHROME}, which does not exist)` : ''}`);
  if (missing.length) { console.error(`This tool plays the game in a real browser and needs\n${missing.join('\n')}`); process.exit(2); }
  let why;
  for (const flags of soft ? [SOFT] : [GPU, SOFT]) {
    let browser;
    try {
      browser = await chromium.launch({ executablePath: exe, args: [...flags, ...args], timeout: 30000 }); const p = await browser.newPage();
      const gpu = await p.evaluate(() => { const g = document.createElement('canvas').getContext('webgl2'), d = g?.getExtension('WEBGL_debug_renderer_info'); return g && (d ? g.getParameter(d.UNMASKED_RENDERER_WEBGL) : 'unknown'); }); await p.close();
      if (gpu) return { browser, gpu, soft: /swiftshader|llvmpipe|software/i.test(gpu) };
      why = 'no WebGL 2';
    } catch (e) { why = e.message.split('\n')[0]; }
    await browser?.close();
  }
  console.error(`${exe} does not start with WebGL 2: ${why}`); process.exit(2);
}

const TYPE = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml', '.wasm': 'application/wasm' };
/**
 * A static server for the folder `root`, as any web host would do it: .gz files as they are, without Content-Encoding. `map`: take map/ from this folder instead.
 * Returns { url, close(), log: [{ path, bytes, status, t }] } where t = ms since the start.
 */
export async function serve(root, { map } = {}) {
  const log = [], t0 = performance.now();
  const srv = createServer((q, r) => {
    if (q.url === '/favicon.ico') { r.writeHead(204); r.end(); return; }
    let path = decodeURIComponent(q.url.split('?')[0]); if (path.endsWith('/')) path += 'index.html';
    const inner = normalize(path).replace(/^[/\\]+/, ''), file = map && inner.startsWith('map' + sep) ? join(map, inner.slice(4)) : join(root, inner), ok = !inner.startsWith('..') && existsSync(file) && statSync(file).isFile(), body = ok ? readFileSync(file) : Buffer.from('not found');
    log.push({ path, bytes: ok ? body.length : 0, status: ok ? 200 : 404, t: performance.now() - t0 }); r.writeHead(ok ? 200 : 404, { 'content-type': ok ? TYPE[extname(file)] ?? 'application/octet-stream' : 'text/plain', 'content-length': body.length, 'cache-control': 'no-store' }); r.end(body);
  });
  await new Promise(f => srv.listen(0, '127.0.0.1', f)); return { url: `http://127.0.0.1:${srv.address().port}/`, close: () => { srv.closeAllConnections(); srv.close(); }, log };
}

/** Prints what goes wrong in a page and counts it. */
export function listen(page) {
  const seen = { errors: 0, warnings: 0, list: [] };
  page.on('console', m => { const t = m.type(); if (t !== 'error' && t !== 'warning' || m.location().url.endsWith('/favicon.ico')) return; seen[t + 's']++; if (seen.list.length < 40) { seen.list.push(`[${t}] ${m.text().slice(0, 300)}${/status of|net::/.test(m.text()) ? ' ' + m.location().url : ''}`); console.log(seen.list.at(-1)); } });
  page.on('pageerror', e => { seen.errors++; seen.list.push(`[pageerror] ${e.message}`); console.log(seen.list.at(-1), e.stack?.slice(0, 400)); }); return seen;
}
