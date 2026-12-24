/** Numbers that the mesh builder (in the worker) and the shaders have to agree on. No three.js. */

/** Direction towards the sun: late afternoon, west-south-west. */
const L = Math.hypot(0.68, 0.6, 0.42);
export const SUN = { x: -0.68 / L, y: 0.6 / L, z: 0.42 / L } as const;

/** A tile is drawn in BLOCKS x BLOCKS squares: big enough for few draw calls, small enough to cull. */
export const BLOCKS = 3, BLOCK = 480;

/** Baked light field: metres per cell, the height that its half floats are counted from, and how many tiles a side the texture on the graphics card holds. */
export const FIELD_CELL = 3, FIELD_BASE = 240, FIELD_TILES = 6;

/** Style codes for the ground material (alpha byte of aCol). */
export const enum G { Terrain = 0, Water = 1, Parking = 2, Path = 3, Sidewalk = 4, Road = 5, Highway = 6, Paint = 7, Concrete = 8, Gravel = 9 }
/** Style codes for the structure material. */
export const enum S { Plain = 0, Office = 1, House = 2, Industrial = 3, Roof = 4, Barrier = 5, Leaf = 6, Stop = 7, AllWay = 8, Yield = 9 }

/**
 * Traffic signs, American ones: the faces lie in one picture of SIGN_W x SIGN_H pixels. Each face: its size on the post and the height of its middle in metres, the middle
 * of its picture and pixels per metre there. A little larger than life, like the roads: 36 inch is the size for wide roads.
 */
export const SIGN_W = 512, SIGN_H = 256;
export const FACES = { stop: { w: 1, h: 1, y: 2.2, px: 128, py: 128, k: 240 }, yield: { w: 1.12, h: 0.98, y: 2.2, px: 384, py: 96, k: 182 }, allWay: { w: 0.8, h: 0.2, y: 1.54, px: 384, py: 224, k: 270 } } as const;

/** Metres from which trees have no trunk, just a crown that reaches further down. */
export const TRUNKS_FAR = 260;
/** Kind, in the game only, of a broadleaf tree in a wood with leaves down to the ground: more than half are such, or one would look through under every wood. */
export const LEAFY = 3;
/** Trees thin out with distance: share of them that is drawn at `d` metres, 1 up close. The shader repeats this per tree. */
export const TREE_NEAR = 500, TREE_POWER = 1.25, TREE_FADE = 1.1;
export const treeShare = (d: number, far: number) => Math.min(1, Math.pow(TREE_NEAR / Math.max(d, 1), TREE_POWER)) * Math.min(1, Math.max(0, (far - d) / (far * 0.2)));
