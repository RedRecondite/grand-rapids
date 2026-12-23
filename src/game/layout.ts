/**
 * Everything hand-placed on the real map: where the player starts, the race, ramps, smash gates and billboards.
 *
 * Conventions are in src/sim/stunts.ts (a ramp's x,z is the middle of its low end). `y` only has to be near the ground.
 * After a map rebuild or an edit run `npx vitest run tests/layout.test.ts`: it flies every jump. Helpers that search
 * for spots and fit gates and billboards are in tools/level/.
 */
import type { RaceDef, StuntLayout } from '../contracts';

/** Fulton Street beside Veterans Park, westbound: downhill past the arena, first ramp 160 m ahead, then the river. */
export const SPAWN = { x: 420, y: 197.96, z: 256, yaw: 1.541 };

const ramp = (name: string, x: number, y: number, z: number, yaw: number, length: number, width: number, height: number) => ({ name, x, y, z, yaw, length, width, height });
const gate = (x: number, y: number, z: number, yaw: number, width: number) => ({ x, y, z, yaw, width });
const board = (x: number, y: number, z: number, yaw: number, width: number, height: number, bottom: number) => ({ x, y, z, yaw, width, height, bottom });

export const STUNTS: StuntLayout = {
  ramps: [
    ramp('Belknap Plunge', 325, 227.62, -1239.1, 1.588, 15, 6, 3),  // off the Belknap bluff on to Newberry Street, about 40 m down
    ramp('Trowbridge Leap', 289, 228.97, -896, 1.58, 15, 6, 3),  // same bluff, one block of cliff further south
    ramp('Medical Mile High', 435.8, 219.69, -549, 1.606, 15, 5.5, 3),  // Michigan Street hill, down towards the river
    ramp('Fulton Flyer', 262, 194.78, 251, 1.571, 15, 5.5, 3),  // straight ahead of the spawn
    ramp('Heartside Hop', 325, 197.42, 748.9, 1.588, 15, 6, 3),  // parking lot on Division, down Williams Street
    ramp('Blue Bridge Hop', -525, 185.73, 98.5, -1.606, 15, 5.5, 3),  // Front Avenue, landing on the bridge deck above about 50 m/s, on the approach below that
    ramp('Ford Museum Flyover', -556, 187.03, -450, 1.536, 15, 6, 3),  // from under the northbound US-131 bridge over the southbound one, landing on Douglas Street
    ramp('S-Curve Swan Dive', -361, 186.27, 446.3, 2.618, 15, 6, 3),  // over US-131 where it comes off the river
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
    gate(-280, 184.62, 106.9, -1.61, 6.8),  // Blue Bridge, east end
    gate(-382, 186.33, -217.3, -1.547, 6.8),  // Gillett Bridge, west end
    gate(-87.7, 186.51, 161.2, -2.302, 11.3),  // Ethel Coe Way
    gate(138.9, 186.46, 484.1, -3.083, 10.6),  // alley behind Commerce Avenue
    gate(398.1, 196.82, 325.8, 1.547, 12.3),  // alley off Sheldon
    gate(334.1, 198.81, -264.2, 0.039, 12.1),  // Winchester Place
    gate(10, 191.74, -397.7, -1.563, 7.8),  // Calder Plaza
    gate(-125.9, 185.57, 275, 0, 6.3),  // alley between Fulton and Weston Streets
    gate(954, 210.51, 636, 0.039, 11.1),  // State Street lot
    gate(450.6, 197.23, 1020, 3.118, 7.6),  // Wealthy Street lot
    gate(54.8, 188.03, -880, -3.118, 4.8),  // yard between Bond and Ottawa Avenues
    gate(619.5, 223.29, -884, 0, 5.6),  // Belknap alley
    gate(1150, 227.3, 180.7, -1.555, 4.6),  // College Avenue lot
    gate(-777.2, 184.29, -1009.9, 3.071, 8.8),  // Broadway lot
    gate(-894.5, 185.42, -1534, 3.064, 4.1),  // west side rail corridor
    gate(-664.2, 204.33, 1916, 2.76, 5.3),  // Cesar Chavez alley
    gate(1116, 222.94, -1484, 0, 8.6),  // Hopson Street lot
    gate(1891.1, 227.96, 688, 0, 7.6),  // Abney alley
    gate(-373.9, 186.59, -1919, 1.492, 8.1),  // Front Avenue yard
    gate(831.9, 206.46, 1920.9, -1.694, 6.3),  // Prospect lot
  ],
  // Heights come from flights at 55 to 70 m/s
  billboards: [
    board(222.8, 192.62, 257, 1.571, 25, 4.5, 6.9),  // Fulton Flyer: spans Fulton Street, the first thing seen from the spawn
    board(376, 216.72, -550.9, 1.606, 25, 4.5, 7.1),  // Medical Mile High: spans Michigan Street
    board(-474.3, 185.98, 100.3, -1.606, 9, 4.5, 8.3),  // Blue Bridge Hop
    board(-606.6, 185.73, -451.8, 1.536, 9, 4.5, 18.8),  // Ford Museum Flyover, over US-131
    board(-375.2, 188.4, 470.8, 2.618, 9, 4.5, 4),  // S-Curve Swan Dive
    board(268.6, 195.36, 752.9, 1.588, 12.5, 4.5, 7.8),  // Heartside Hop
    board(847.5, 204.56, 1089.7, 1.51, 9, 4.5, 5.9),  // Heritage Hop, on the fast race route
    board(-1028, 202.81, 2648.3, 1.58, 9, 4.5, 7.8),  // Hall Street Hurl
    board(1374, 228.81, -1173.1, -3.124, 9, 4.5, 10.7),  // Union Hill Plunge
    board(-2476.7, 188.72, 44.1, 2.967, 9, 4.5, 6.9),  // Zoo Breakout
    board(254, 216.25, -1067.6, 1.591, 9, 4.5, 7.4),  // no ramp: off the end of Fairbanks Street, 31 m down the Belknap bluff
    board(-54.6, 196.2, 1272.9, 1.653, 9, 4.5, 14.7),  // no ramp: Logan Street westbound, thrown up by the US-131 embankment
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
