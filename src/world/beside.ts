/** The county's own files in map/ beside the page: whether they are there, fit this page and fit each other. No three.js. */
import { inflate, NoSuchFile, OtherVersion, parseTile, parseWorld, QUIET, QUIET_WORLD, readBytes, tileName, type WorldFile } from './mapFile';
import { patience, pause } from './stream';

/** 'none': this is a copy of the page alone, there is no map folder. 'failed': there may well be one, but it could not be had. 'outdated': it is of another format than this page reads. */
export type Rest = 'here' | 'none' | 'failed' | 'outdated';
export const mapUrl = (base: string, name: string, build: string) => new URL(`map/${name}?v=${build}`, base).href;

/** Text that begins with a tag, perhaps after a mark of its encoding or a blank line. A world file that the browser has unpacked can begin with the same byte, but has a zero in its first four. */
const isPage = (raw: Uint8Array) => { const t = new TextDecoder().decode(raw.subarray(0, 64)); return /^\s*</.test(t) && !t.includes('\0'); };

/**
 * Asks for the world file until it is there or there is no more hope, with the same waits between two tries as for a tile. `base` = address of the page, `build` = the map that is built into it.
 * `again` is told how many tries have failed; `alone` says whether the page is locked in and cannot reach a server at all.
 */
export async function fetchCounty(base: string, build: string, again: (failed: number) => void = () => {}, alone = () => false): Promise<{ world: WorldFile | null; rest: Rest }> {
  if (base.startsWith('file:')) return { world: null, rest: 'none' };
  for (let failed = 0, t0 = performance.now(); ;) {
    try {
      const raw = await readBytes(new URL('map/world.bin.gz', base).href, { cache: 'no-cache' }, failed ? QUIET : QUIET_WORLD);
      if (isPage(raw)) return { world: null, rest: 'none' };       // some servers send a page, often this very one, for a file they do not have
      const world = parseWorld(await inflate(raw)); if (world.build === build) return { world, rest: 'here' };
      // The page and the map beside it come from different days: only good if at least the tiles agree with each other.
      const L = world.lattice, tile = parseTile(await inflate(await readBytes(mapUrl(base, tileName(Math.floor(-L.x0 / L.size), Math.floor(-L.z0 / L.size)), world.build)).catch(e => { throw new Error(e.message); })));
      if (tile.build === world.build) return { world, rest: 'here' };
      throw new Error(`tiles of build ${tile.build} beside a world file of build ${world.build}`);
    } catch (e) {
      console.info('No map of the county:', (e as Error)?.message ?? e);
      if (e instanceof OtherVersion) return { world: null, rest: 'outdated' };
      if (e instanceof NoSuchFile || alone()) return { world: null, rest: 'none' };
      if (++failed >= patience(performance.now() - t0)) return { world: null, rest: 'failed' };
      again(failed);
      await new Promise<void>(r => { const t = setTimeout(go, pause(failed) * 1000); function go() { clearTimeout(t); globalThis.removeEventListener?.('online', go); r(); } globalThis.addEventListener?.('online', go); });
      if (alone()) return { world: null, rest: 'none' };
    }
  }
}
