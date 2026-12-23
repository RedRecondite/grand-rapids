/** Runs a TypeScript tool with Vite's transform (the sources use enums, which plain Node cannot strip).
 *  node tools/level/run.mjs tools/level/x.ts [args]  ->  calls its exported main(args) */
import { createServer } from 'vite';
const vite = await createServer({ configFile: false, server: { middlewareMode: true, watch: null, hmr: false, ws: false }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
try { await (await vite.ssrLoadModule('/' + process.argv[2].replace(/^\.?\//, ''))).main(process.argv.slice(3)); } finally { await vite.close(); }
