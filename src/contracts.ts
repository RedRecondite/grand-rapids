/**
 * Shared contracts. Every module talks to the others only through these types.
 *
 * COORDINATES  metres, Y up. +X = east, -Z = north (so +Z = south). Origin = Rosa Parks Circle.
 * HEADING      yaw 0 faces -Z (north). Positive yaw = counter-clockwise from above = turning LEFT
 *              (same as three.js rotation.y).
 *              forward = (-sin yaw, 0, -cos yaw)    right = (cos yaw, 0, -sin yaw)
 * CAR ORIGIN   a car's `pos` is the point on the ground directly below its centre at rest height.
 *
 * PORTABILITY  nothing under src/sim may import three.js, the DOM or anything outside src/sim,
 *              src/core and this file. The simulation must run headless in Node and be easy to port.
 */

export interface V3 { x: number; y: number; z: number }
export interface Quat { x: number; y: number; z: number; w: number }

// ───────────────────────────── World ─────────────────────────────

export enum Surface { Grass = 0, Road = 1, Sidewalk = 2, Parking = 3, Water = 4, Deck = 5, Ramp = 6, Path = 7 }

export interface GroundHit { y: number; nx: number; ny: number; nz: number; surface: Surface }

export enum WallKind { Building = 0, Barrier = 1, Boundary = 2, Ramp = 3 }

/** Vertical wall panel standing on the 2D segment a→b, spanning y0..y1. Two-sided. */
export interface Wall {
  ax: number; az: number; bx: number; bz: number; y0: number; y1: number; kind: WallKind;
  /** which ends stand free, not continued by another wall: 1 = a, 2 = b */ ends?: number;
  /** part of a closed building outline, counter-clockwise from above: the left side of a→b is indoors */ solid?: boolean;
}

export type RoadClass = 'motorway' | 'ramp' | 'primary' | 'secondary' | 'tertiary' | 'residential' | 'service';

export interface RoadNode { x: number; y: number; z: number; edges: number[]; signal?: boolean }

export interface RoadEdge {
  a: number; b: number;            // node indices
  pts: Float32Array;               // x,y,z triples from node a to node b, both ends included, ~8 m spacing
  len: number;                     // metres along pts
  width: number;                   // full DRIVABLE width in game (already widened), metres
  lanes: number;                   // total lanes, both directions
  oneway: boolean;                 // if true traffic flows a→b only
  cls: RoadClass;
  name: string;                    // '' if unnamed
  speed: number;                   // traffic speed, m/s
  deck: boolean;                   // runs on a bridge deck
  /** beyond the edge of the playable area: scenery only. Traffic may drive there; routes, respawns and races never use it */ outside?: boolean;
  /** gravel or dirt */ unpaved?: boolean;
}

export interface RoadGraph { nodes: RoadNode[]; edges: RoadEdge[] }

export interface NearestRoad { edge: number; dist: number; s: number; x: number; y: number; z: number; /** yaw facing a→b */ yaw: number }

/**
 * What the simulation needs to know about the world. The road graph is complete from the start; ground and walls are streamed in tiles
 * around the player, so a query far away from the car may find nothing (see `loaded`).
 */
export interface WorldSim {
  /** Box around the playable area. The area itself follows the county line: use edgeDistance. */
  readonly bounds: { minX: number; maxX: number; minZ: number; maxZ: number };
  /** Metres to the nearest edge of the playable area: positive inside, negative outside. Exact near the edge; far inside it may return any value above 500. */
  edgeDistance(x: number, z: number): number;
  /** Whether ground and walls are there for everything within `radius` of (x,z). */
  loaded(x: number, z: number, radius: number): boolean;
  readonly graph: RoadGraph;
  /**
   * Highest drivable surface at (x,z) whose height is <= yRef. Callers pass yRef = own height + step-up
   * allowance (about 1.2 m) so that a car under a bridge finds the street and a car on it finds the deck.
   * Writes into `out`. Returns false only outside the map or where it is not loaded.
   */
  groundAt(x: number, z: number, yRef: number, out: GroundHit): boolean;
  /** Calls `visit` for every wall whose segment may pass within the AABB. May report a wall more than once. */
  wallsNear(minX: number, minZ: number, maxX: number, maxZ: number, visit: (w: Wall) => void): void;
  /** Nearest road centreline within maxDist (3D-aware: prefers roads near height y), or null. */
  nearestRoad(x: number, y: number, z: number, maxDist: number, filter?: (e: RoadEdge) => boolean): NearestRoad | null;
}

export interface Landmark { name: string; x: number; y: number; z: number; h: number }
/** A named town, suburb or township, for the map and the HUD. */
export interface Place { name: string; kind: 'city' | 'village' | 'township' | 'suburb' | 'hamlet'; x: number; z: number }

// ───────────────────────────── Input ─────────────────────────────

export interface DriveInput {
  steer: number;       // -1 left … +1 right, already dead-zoned, curved and (for keyboard) smoothed
  throttle: number;    // 0..1
  brake: number;       // 0..1  (also reverse when stopped)
  handbrake: boolean;
  boost: boolean;
}

/** Edge-triggered: true only on the frame the button went down. */
export interface UiInput {
  reset: boolean; start: boolean; back: boolean; confirm: boolean; cancel: boolean;
  up: boolean; down: boolean; left: boolean; right: boolean;
  toggleTuning: boolean; toggleMap: boolean; nextCamera: boolean; mute: boolean;
  /** held, for looking backwards */ lookBack: boolean;
  /** right stick, -1..1, for orbiting the camera */ lookX: number; lookY: number;
}

export type InputDevice = 'gamepad' | 'keyboard' | 'touch';

export interface InputSystem {
  /** Call once per rendered frame, before stepping the sim. */
  poll(dt: number, speed: number): { drive: DriveInput; ui: UiInput; device: InputDevice };
  /** 0..1 strong (low) and weak (high) motors. No-op when unsupported. */
  rumble(strong: number, weak: number, ms: number): void;
}

// ───────────────────────────── Vehicle ─────────────────────────────

export interface WheelState {
  /** suspension offset of the wheel relative to rest, + = compressed */ comp: number;
  spin: number;          // accumulated rolling angle, radians
  steer: number;         // visual steer angle, radians, + = left
  contact: boolean;
  /** 0..1 how much this tyre is sliding */ slip: number;
  x: number; y: number; z: number; // world contact point
  surface: Surface;
}

export interface CarState {
  pos: V3; vel: V3;
  quat: Quat;                 // full body orientation incl. ground slope and suspension pitch/roll
  yaw: number;                // heading
  yawRate: number;
  speed: number;              // |velocity|, m/s
  forwardSpeed: number;       // signed, along heading
  slipAngle: number;          // radians, signed angle from heading to velocity, + = sliding to the right
  drifting: boolean; driftTime: number;
  grounded: boolean; airTime: number;     // airTime = seconds since leaving the ground, 0 when grounded
  boosting: boolean;
  throttle: number; brake: number; steer: number;  // effective inputs this step
  gear: number; rpm: number;              // rpm normalised 0..1, fake gearbox for audio/HUD
  surface: Surface;
  wheels: WheelState[];                   // FL, FR, RL, RR
  /** seconds left of post-crash recovery during which the player has reduced control */ stun: number;
}

export const CAR = { halfWidth: 0.98, halfLength: 2.3, height: 1.25, wheelBase: 2.7, track: 1.66, wheelRadius: 0.35, mass: 1500 } as const;

/** What other systems may do to the player's car. Implemented by src/sim/vehicle.ts. */
export interface PlayerCar {
  readonly state: CarState;
  /** Instant velocity change in m/s, plus optional yaw-rate kick in rad/s. */
  kick(dvx: number, dvy: number, dvz: number, dYawRate?: number): void;
  /** Put the car down on the ground here, facing yaw, moving forward at `speed`. */
  teleport(x: number, y: number, z: number, yaw: number, speed?: number): void;
}

// ───────────────────────────── Events ─────────────────────────────

/** Pushed by the simulation, drained once per rendered frame by camera, FX, audio, HUD and rumble. */
export type GameEvent =
  | { type: 'wallHit'; x: number; y: number; z: number; /** closing speed into the wall m/s */ impact: number; scrape: boolean }
  | { type: 'trafficHit'; x: number; y: number; z: number; impact: number }
  | { type: 'land'; impact: number; airTime: number; /** 0..1, how level the car landed */ clean: number }
  | { type: 'takeoff'; speed: number }
  | { type: 'driftStart' } | { type: 'driftEnd'; time: number; distance: number }
  | { type: 'boostStart' } | { type: 'boostEnd' } | { type: 'boostEmpty' }
  | { type: 'boostChain'; count: number }                     // full bar burned in one go
  | { type: 'boostEarn'; amount: number; reason: BoostReason }
  | { type: 'nearMiss'; x: number; y: number; z: number; oncoming: boolean; chain: number }
  | { type: 'smash'; x: number; y: number; z: number; kind: 'gate' | 'billboard' | 'prop'; total: number; found: number }
  | { type: 'jump'; name: string; distance: number; airTime: number; best: boolean }  // named stunt jump landed
  | { type: 'splash'; x: number; y: number; z: number }
  | { type: 'respawn' }
  | { type: 'gearShift'; gear: number }
  | { type: 'raceState'; phase: RacePhase }
  | { type: 'raceCheckpoint'; index: number; total: number }
  | { type: 'raceFinish'; time: number; medal: Medal; best: boolean };

export type BoostReason = 'near miss' | 'oncoming' | 'drift' | 'air' | 'smash' | 'jump' | 'chain';

export type Emit = (e: GameEvent) => void;

// ───────────────────────────── Boost ─────────────────────────────

export interface BoostState {
  amount: number;      // 0..1
  active: boolean;
  chain: number;       // consecutive full burns
  /** seconds spent in the oncoming lane, for the HUD */ oncomingTime: number;
}

// ───────────────────────────── Traffic ─────────────────────────────

export type TrafficBody = 'sedan' | 'suv' | 'van' | 'truck' | 'bus';

export interface TrafficCar {
  id: number; body: TrafficBody; color: number;
  x: number; y: number; z: number; yaw: number;
  quat: Quat;                       // full orientation (slope, or tumbling after a hit)
  speed: number; braking: boolean;
  halfWidth: number; halfLength: number; height: number;
  /** 'drive' follows the road; 'knocked' is a free tumbling body after being hit */
  mode: 'drive' | 'knocked';
  active: boolean;                  // inactive slots are not drawn
}

// ───────────────────────────── Stunts ─────────────────────────────

/** Launch ramp: starts flush with the ground at its low end and rises along `yaw`. */
export interface RampDef { x: number; y: number; z: number; yaw: number; length: number; width: number; height: number; name?: string }
export interface GateDef { x: number; y: number; z: number; yaw: number; width: number }
export interface BillboardDef { x: number; y: number; z: number; yaw: number; width: number; height: number; /** clearance from ground */ bottom: number }
export interface StuntLayout { ramps: RampDef[]; gates: GateDef[]; billboards: BillboardDef[] }

// ───────────────────────────── Race ─────────────────────────────

export type RacePhase = 'free' | 'countdown' | 'racing' | 'finished';
export type Medal = 'gold' | 'silver' | 'bronze' | 'none';
export interface RaceDef {
  id: string; name: string;
  start: { x: number; y: number; z: number; yaw: number; label: string };
  finish: { x: number; y: number; z: number; radius: number; label: string };
  gold: number; silver: number; bronze: number;   // seconds
}
export interface RaceState {
  phase: RacePhase; countdown: number; time: number; best: number | null;
  def: RaceDef;
  /** straight-line and suggested-route distance left, metres */ distance: number; routeDistance: number;
  /** suggested route from the player to the finish as x,z pairs (updates while driving) */ route: Float32Array;
  /** next suggested turn, for the Burnout-style street sign prompt */
  nextTurn: { street: string; dir: 'left' | 'right' | 'straight'; distance: number } | null;
  medal: Medal;
  /** in the phase 'free': the place picked on the map, which `route`, `nextTurn` and the distances then lead to */ dest?: { x: number; y: number; z: number; label: string } | null;
}

// ───────────────────────────── Frame ─────────────────────────────

/** Everything a view / UI / audio module may read each rendered frame. `car` is already interpolated. */
export interface Frame {
  dt: number;               // real seconds since last rendered frame (clamped)
  time: number;             // sim seconds
  car: CarState;
  input: DriveInput;
  device: InputDevice;
  boost: BoostState;
  traffic: readonly TrafficCar[];
  race: RaceState;
  events: readonly GameEvent[];
  street: string;           // name of the street the player is on, '' if none
  place?: string;           // town or township around the player, '' if none
  paused: boolean;
}
