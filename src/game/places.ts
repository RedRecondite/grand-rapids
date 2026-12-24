/** Which town is this? Places are points, so each gets a reach in metres and the closest relative to its reach wins. Townships fill what is left. */
import type { Place } from '../contracts';

const REACH: Record<Place['kind'], number> = { city: 2000, suburb: 2200, village: 1600, hamlet: 900, township: 8000 };
/** Cities much larger than the usual one, from their real areas. */
const BIG: Record<string, number> = { 'Grand Rapids': 6800, Walker: 5700, Wyoming: 5600, Kentwood: 5200, Grandville: 3200 };

/** Without the census points that repeat a township under the name of a suburb. */
export const towns = (places: readonly Place[]) => places.filter(p => p.kind === 'township' || !p.name.endsWith('Township'));

export function placeAt(places: readonly Place[], x: number, z: number): string {
  let best = '', bd = 1.5, area = '', ad = 1.5;
  for (const p of places) {
    const d = Math.hypot(p.x - x, p.z - z) / (BIG[p.name] ?? REACH[p.kind]);
    if (p.kind === 'township') { if (d < ad) { ad = d; area = p.name; } } else if (d < bd) { bd = d; best = p.name; }
  }
  return bd < 1 || bd < ad ? best : area;
}
