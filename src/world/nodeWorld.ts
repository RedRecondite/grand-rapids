/** The map for tests and tools in Node, read from disk without waiting. */
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { gunzipSync } from 'node:zlib';
import { CountySim } from './countySim';
import { openPack, parseTile, parseWorld, tileName, type WorldFile } from './mapFile';
import { TileSim } from './tileSim';

/** Another map for all of them: PACK=file.pack and MAP=folder in front of the command. */
const other = (name: string, dir = '') => { const v = process.env[name]; return v && pathToFileURL(resolve(v) + dir); };
export const PACK_FILE = other('PACK') || new URL('../../assets/city.pack', import.meta.url), MAP_DIR = other('MAP', '/') || new URL('../../public/map/', import.meta.url);
const own = (b: Uint8Array) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
const unzip = (b: Uint8Array) => own(gunzipSync(b)), read = (f: string | URL) => new Uint8Array(own(readFileSync(f)));

/** Everything in assets/city.pack, and its own graph cut down to those tiles. */
export function loadCity(file: string | URL = PACK_FILE): CountySim {
  const pack = openPack(read(file)), sim = new CountySim(parseWorld(unzip(pack.get('world.bin.gz')!)));
  for (const [name, bytes] of pack) if (name !== 'world.bin.gz') sim.add(new TileSim(parseTile(unzip(bytes))));
  return sim;
}
/** The graph of the whole county, no ground yet: see loadAround. */
export function loadCounty(dir: string | URL = MAP_DIR): CountySim { return new CountySim(countyFile(dir)); }
export function countyFile(dir: string | URL = MAP_DIR): WorldFile { return parseWorld(unzip(read(new URL('world.bin.gz', dir)))); }
/** Adds the tiles of public/map that lie within `radius` of (x,z). Returns how many are there now. */
export function loadAround(sim: CountySim, x: number, z: number, radius: number, dir: string | URL = MAP_DIR): number {
  const L = sim.world.lattice, i1 = Math.floor((x + radius - L.x0) / L.size), j1 = Math.floor((z + radius - L.z0) / L.size); let n = 0;
  for (let j = Math.floor((z - radius - L.z0) / L.size); j <= j1; j++) for (let i = Math.floor((x - radius - L.x0) / L.size); i <= i1; i++) {
    const f = new URL(tileName(i, j), dir);
    if (sim.exists(i, j) && !sim.has(i, j) && existsSync(f)) sim.add(new TileSim(parseTile(unzip(read(f)))));
    if (sim.has(i, j)) n++;
  }
  return n;
}
