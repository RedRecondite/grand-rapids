/**
 * Everything hand-placed on the real map: where the player starts, the race, ramps, smash gates and billboards.
 *
 * Conventions are in src/sim/stunts.ts (a ramp's x,z is the middle of its low end). `y` only has to be near the ground.
 * After a map rebuild or an edit run `npm run map:layout`: it plays everything and prints the line that would be right
 * for whatever does not work any more. tests/layout.test.ts asks the same. Helpers that search for new spots are in tools/level/.
 */
import type { RaceDef, StuntLayout } from '../contracts';

/** Fulton Street beside Veterans Park, westbound: downhill past the arena, first ramp 160 m ahead, then the river. */
export const SPAWN = { x: 420, y: 197.96, z: 256, yaw: 1.541 };

/** Where a drive can begin. All but the first are put on the right-hand lane of the road there, facing the way that is closest to `yaw`. */
export const SPAWNS = [
  { id: 'downtown', name: 'Downtown', ...SPAWN },
  { id: 'bristol', name: 'Bristol & 3 Mile', x: -3018, y: 236.8, z: -5440, yaw: Math.PI },
] as const;

const ramp = (name: string, x: number, y: number, z: number, yaw: number, length: number, width: number, height: number) => ({ name, x, y, z, yaw, length, width, height });
const gate = (x: number, y: number, z: number, yaw: number, width: number) => ({ x, y, z, yaw, width });
const board = (x: number, y: number, z: number, yaw: number, width: number, height: number, bottom: number) => ({ x, y, z, yaw, width, height, bottom });

export const STUNTS: StuntLayout = {
  ramps: [
    ramp('Belknap Plunge', 325, 227.62, -1239.1, 1.588, 15, 6, 3),  // off the Belknap bluff on to Newberry Street, about 40 m down
    ramp('Trowbridge Leap', 287, 228.99, -896, 1.58, 15, 6, 3),  // same bluff, one block of cliff further south
    ramp('Medical Mile High', 435.8, 220.05, -549, 1.606, 15, 5.5, 3),  // Michigan Street hill, down towards the river
    ramp('Fulton Flyer', 262, 194.82, 251, 1.571, 15, 5.5, 3),  // straight ahead of the spawn
    ramp('Heartside Hop', 325, 197.42, 748.9, 1.588, 15, 6, 3),  // parking lot on Division, down Williams Street
    ramp('Blue Bridge Hop', -525, 185.73, 98.5, -1.606, 15, 5.5, 3),  // Front Avenue, landing on the bridge deck above about 50 m/s, on the approach below that
    ramp('Ford Museum Flyover', -556, 187.03, -450, 1.536, 15, 6, 3),  // from under the northbound US-131 bridge over the southbound one, landing on Douglas Street
    ramp('S-Curve Swan Dive', -347.3, 186.46, 448.4, 2.662, 15, 6, 3),  // over US-131 where it comes off the river
    ramp('Logan Street Lob', -88, 189.91, 1265, -1.571, 15, 6, 3),  // over US-131 and the tracks beside it
    ramp('Heritage Hop', 881, 206.22, 1090.7, 1.51, 15, 6, 3),  // Wealthy Street downhill, on the race route
    ramp('Seward Siding Hop', -841.9, 184.83, -694, 1.501, 15, 6, 3),  // where 1st Street ends at the west side rail line
    ramp('Sunset Leap', -2469.2, 222.69, -340, 3.133, 15, 5.5, 3.6),  // over I-196 in its valley, wants boost
    ramp('Spring Avenue Skyway', 2302, 230.58, -971.9, -3.124, 15, 5.5, 3),  // over I-196, wants 45 m/s
    ramp('Union Hill Plunge', 1373, 231.32, -1230, -3.124, 15, 5.5, 3),  // down the grass hillside
    ramp('Black Hills Bomb', -1213.9, 204.04, 1891.9, -1.868, 15, 5.5, 3),  // off the Black Hills ridge
    ramp('Hall Street Hurl', -983, 205.72, 2647.9, 1.58, 15, 6, 3),  // off the ridge, down Hall Street
    ramp('Zoo Breakout', -2470, 189.16, 6.3, 2.967, 15, 6, 3),  // over Fulton Street into the zoo parking
    ramp('Baxter Blast', 2172, 221.58, 1382, 1.571, 15, 6, 3),  // downhill along Bemis Street
    ramp('Woodlawn Skip', 1482, 224.76, 2554, 1.571, 15, 6, 3),  // over Union Avenue
    ramp('Mount Mercy Drop', -2614.8, 220.85, -1340.4, -1.609, 15, 5.5, 3),  // off the west side hill at the end of 6th Street
  ],
  gates: [
    gate(-280, 184.31, 106.9, -1.61, 6.8),  // Blue Bridge, east end
    gate(-382, 186.33, -217.3, -1.547, 6.8),  // Gillett Bridge, west end
    gate(-87.3, 186.51, 160.7, -2.302, 15.3),  // Ethel Coe Way
    gate(140, 186.5, 490, -3.083, 7.1),  // alley behind Commerce Avenue
    gate(398.1, 196.82, 326.3, 1.617, 11.6),  // alley off Sheldon
    gate(333.9, 198.96, -270.2, 0.109, 11.8),  // Winchester Place
    gate(10, 191.75, -397.8, -1.493, 7.8),  // Calder Plaza
    gate(-125.5, 185.58, 275, 0, 3.9),  // alley between Fulton and Weston Streets
    gate(954.7, 210.72, 634.1, -0.205, 12.6),  // State Street lot
    gate(450.6, 197.23, 1020, 3.118, 7.6),  // Wealthy Street lot
    gate(51.3, 187.9, -1028, 3.158, 5.1),  // yard between Bond and Ottawa Avenues, by Fairbanks Street
    gate(623.1, 222.73, -924, -0.008, 11.3),  // Belknap yard off Trowbridge Street
    gate(1096.7, 227.23, 183.1, -2.079, 12.1),  // lot between College Avenue and Fulton Street
    gate(-776.8, 184.3, -1009.9, 3.071, 7.8),  // Broadway lot
    gate(-894.5, 185.42, -1534, 3.064, 4.1),  // west side rail corridor
    gate(-664.1, 204.32, 1916, 2.76, 7.1),  // Cesar Chavez alley
    gate(1117.9, 223.12, -1489.8, -0.105, 7.8),  // Hopson Street lot
    gate(1891.1, 227.96, 688, 0, 7.6),  // Abney alley
    gate(-373.9, 186.59, -1919, 1.492, 8.1),  // Front Avenue yard
    gate(831.9, 206.46, 1920.9, -1.694, 6.3),  // Prospect lot
  ],
  // Heights come from flights at 55 to 70 m/s
  billboards: [
    board(222.8, 192.85, 258, 1.571, 28, 4.5, 6.9),  // Fulton Flyer: spans Fulton Street, the first thing seen from the spawn
    board(376, 216.63, -549.9, 1.606, 28, 4.5, 7.1),  // Medical Mile High: spans Michigan Street
    board(-473.3, 185.98, 100.3, -1.606, 9, 4.5, 8.3),  // Blue Bridge Hop
    board(-606.6, 185.73, -451.8, 1.536, 9, 4.5, 18.8),  // Ford Museum Flyover, over US-131
    board(-360.4, 188.05, 473.5, 2.662, 9, 4.5, 4),  // S-Curve Swan Dive
    board(268.6, 195.35, 754.9, 1.588, 14, 4.5, 7.8),  // Heartside Hop
    board(847.3, 204.58, 1092.7, 1.51, 9, 4.5, 5.9),  // Heritage Hop, on the fast race route
    board(-1028, 202.81, 2648.3, 1.58, 9, 4.5, 7.8),  // Hall Street Hurl
    board(1374, 228.6, -1172.1, -3.124, 9, 4.5, 10.7),  // Union Hill Plunge
    board(-2476.7, 188.85, 44.1, 2.967, 9, 4.5, 6.9),  // Zoo Breakout
    board(256, 220.32, -1067.6, 1.591, 9, 4.5, 3.7),  // no ramp: off the end of Fairbanks Street, 31 m down the Belknap bluff
  ],
};

/**
 * Heritage Hill to the Fish Ladder. The highway line (Wealthy Street, US-131 S-curve) is the shortest and has the
 * fewest turns; Michigan Street hill is about as quick for a good driver. Downtown along Fulton and Monroe, or Division
 * and the 6th Street bridge, cost 10 to 15 s more. A perfect headless run without boost or traffic takes about 71 s
 * (tools/level/routes.ts), so gold leaves a human some room but not much.
 */
export const RACE: RaceDef = {
  id: 'heritage-fishladder', name: 'Heritage Hill to the Fish Ladder',
  start: { x: 1240, y: 214.3, z: 1088, yaw: 1.563, label: 'Heritage Hill' },
  finish: { x: -420, y: 189.9, z: -914, radius: 18, label: 'Fish Ladder' },
  gold: 78, silver: 92, bronze: 115,
};

/**
 * Rosa Parks Circle to Main Street in Rockford, 23 km: up US-131 to 10 Mile Road, or without a freeway by Division, Plainfield and Northland Drive.
 * A headless run without traffic or mistakes (tools/level/routes.ts) takes 389 s at 60 m/s, 364 s at 66 m/s, the top speed without boost, and 290 s at 85 m/s, about the same
 * by the freeway and without it. Gold leaves 10 % over the run at top speed, so it wants boost here and there, or hardly a mistake; bronze is 40 m/s on average.
 */
export const LONG_RACE: RaceDef = {
  id: 'rosaparks-rockford', name: 'Rosa Parks Circle to Rockford',
  start: { x: -58, y: 187, z: 40, yaw: 0, label: 'Rosa Parks Circle' },
  finish: { x: 9111.4, y: 214.5, z: -17165, radius: 18, label: 'Rockford' },
  gold: 400, silver: 470, bronze: 590,
};

/** The first one is the default. Races that leave the playable area are dropped where only the city is available. */
export const RACES: readonly RaceDef[] = [RACE, LONG_RACE];
