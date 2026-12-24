/**
 * What has to be true of every hand-placed thing in src/game/layout.ts, and where it would have to stand instead. For tests/layout.test.ts and check.ts.
 * `wrong` = it does not work, `off` = it works, because the game takes the ground's own height, but the number in the file is out of date.
 */
import { Surface, type BillboardDef, type GameEvent, type GateDef, type RampDef, type StuntLayout, type WorldSim } from '../../src/contracts';
import { StuntSystem, type StuntWorld } from '../../src/sim/stunts';
import { T } from '../../src/sim/tuning';
import { Vehicle } from '../../src/sim/vehicle';
import type { CountySim } from '../../src/world/countySim';
import { driveJump, driveOff, fly, fwd, headroom, heightAtBoard, inBuilding, newHit, opening, sit, straightClear, withRamps, type Placement } from './lib';

export interface Verdict { wrong: string[]; /** right height, if the one in the file is out by more than SLACK */ y: number | null; proof: string }
/** Metres of height that nobody has to correct; from ASTRAY on a stunt might pick the wrong of two levels (sim/stunts.ts looks 1.5 m up). */
export const SLACK = 0.1, ASTRAY = 1;
export const SPEEDS = [45, 60, 80];
/** Runs off a drop without a ramp, for the billboard that has none. */
export const DROPS = [{ name: 'Fairbanks Street drop', x: 324, y: 228, z: -1069, yaw: 1.591, speeds: [45, 55] }];
const h = newHit(), paved = (s: Surface) => s === Surface.Road || s === Surface.Deck, round = (v: number, n = 2) => +v.toFixed(n);
const height = (wrong: string[], dy: number, y: number) => { if (Math.abs(dy) > ASTRAY) wrong.push(`${Math.abs(dy).toFixed(2)} m ${dy > 0 ? 'under' : 'over'} the ground`); return Math.abs(dy) > SLACK ? round(y) : null; };

// ───────────────────────────── Ramps ─────────────────────────────

/** Whether the spot will do, without a jump. */
export function rampSite(w: CountySim, r: RampDef, p: Placement = sit(w, r)): string[] {
  const wrong: string[] = [], { fx, fz } = fwd(r.yaw);
  if (p.wall) wrong.push('a wall goes through it'); if (p.junction) wrong.push('stands in a junction');
  if ([0, r.length / 2, r.length].some(s => inBuilding(w, r.x + fx * s, r.z + fz * s))) wrong.push('stands in a building');
  if (paved(p.surface) && Math.max(p.freeLeft, p.freeRight) < 4) wrong.push(`only ${Math.max(p.freeLeft, p.freeRight)} m to drive past, not 4`);
  const run = straightClear(w, r.x, r.z, r.y, r.yaw + Math.PI, 120); if (run.length < 120) wrong.push(`run-up of ${run.length} m, not 120: ${run.why}`);
  return wrong;
}
/** `sw` = the world with the ramps in it. */
export function judgeRamp(w: CountySim, sw: WorldSim, r: RampDef): Verdict {
  const p = sit(w, r), wrong = rampSite(w, { ...r, y: r.y + p.footError }, p), y = height(wrong, p.footError, r.y + p.footError), proof: string[] = [];
  for (const v of SPEEDS) {
    const f = fly(sw, r, v), j = driveJump(sw, r, v), gap = Math.min(headroom(sw, r, f.pts), headroom(sw, r, j.pts));
    if (!f.ok) wrong.push(`flight at ${v} m/s: ${f.why}`); else if (inBuilding(w, f.x, f.z)) wrong.push(`lands in a building at ${v} m/s`);
    if (!j.ok) wrong.push(`car at ${v} m/s: ${j.why}`); if (gap <= 4) wrong.push(`a bridge ${gap.toFixed(1)} m overhead at ${v} m/s`);
    proof.push(`${v}: ${j.distance.toFixed(0)} m ${j.airTime.toFixed(1)} s ${Surface[j.surface]}`);
  }
  return { wrong, y, proof: proof.join(', ') };
}
/** For the search for a new place: `also` may turn one down for a reason of its own, another map for example. */
type Also<D> = (d: D) => boolean;
const fine = () => true;

/** The nearest spot that works, along and across the run-up, turned a little if need be. */
export function moveRamp(w: CountySim, r: RampDef, also: Also<RampDef> = fine): RampDef | null {
  const list: { r: RampDef; cost: number }[] = [];
  for (let a = -24; a <= 24; a += 2) for (let u = -8; u <= 8; u++) for (const t of [0, -1.5, 1.5, -3, 3]) {
    const yaw = r.yaw + t * Math.PI / 180, { fx, fz } = fwd(yaw); list.push({ r: { ...r, x: round(r.x + fx * a - fz * u, 1), z: round(r.z + fz * a + fx * u, 1), yaw: round(yaw, 3) }, cost: Math.abs(a) + Math.abs(u) * 2 + Math.abs(t) * 2 });
  }
  for (const { r: c } of list.sort((p, q) => p.cost - q.cost)) {
    if (!w.groundAt(c.x, c.z, r.y + 2.5, h) || h.surface === Surface.Water) continue; c.y = round(h.y);
    const p = sit(w, c); if (p.bump > 0.35 || p.tilt > 0.7 || rampSite(w, c, p).length) continue;
    if (!judgeRamp(w, withRamps(w, [c]), c).wrong.length && also(c)) return c;
  }
  return null;
}

// ───────────────────────────── Gates ─────────────────────────────

export function judgeGate(w: CountySim, g: GateDef): Verdict {
  const wrong: string[] = [], o = opening(w, g), free = o.left + o.right, y = height(wrong, o.dy, g.y + o.dy);
  if (inBuilding(w, g.x, g.z)) wrong.push('stands in a building'); if (o.surface === Surface.Water) wrong.push('stands in water');
  if (o.left >= 14 || o.right >= 14) wrong.push(`open to the ${o.left >= 14 ? 'left' : 'right'}`);
  else if (g.width > free + 0.1) wrong.push(`${g.width} m wide in a gap of ${free} m`); else if (g.width <= free - 1.4) wrong.push(`can be driven around: ${g.width} m wide in a gap of ${free} m`);
  if (o.through < 27) wrong.push(`blocked after ${o.through} m`);
  return { wrong, y, proof: `gap ${free} m, ${o.through} m clear both ways` };
}
/** How many of the two ways through a gate a car makes at 20 m/s, without a scratch and with the gate counted. */
export function throughGate(w: WorldSim, g: GateDef): number {
  let n = 0; const layout = { ramps: [], gates: [g], billboards: [] };
  for (const yaw of [g.yaw, g.yaw + Math.PI]) {
    const { fx, fz } = fwd(yaw), sys = new StuntSystem(layout, w), car = new Vehicle(w), s = car.state; let hit = false; car.teleport(g.x - fx * 20, g.y, g.z - fz * 20, yaw, 20);
    for (let k = 0; k < 200; k++) { const emit = (e: GameEvent) => { if (e.type === 'wallHit' && e.impact > 2) hit = true; }; car.step(1 / 120, { steer: 0, throttle: s.speed < 20 ? 1 : 0.05, brake: 0, handbrake: false, boost: false }, false, emit); sys.step(1 / 120, car, emit); }
    if (sys.gatesDown[0] && !hit) n++;
  }
  return n;
}
/** Metres: how wide a gate may get, and how far away a new place may be when there is none at the old one. */
const WIDEST = 13, AWAY = 160;
/** The opening nearest to where the gate was meant to be, closed from side to side. If there is none left, the next one off the road further away. */
export function moveGate(w: CountySim, g: GateDef, also: Also<GateDef> = fine): GateDef | null {
  /** The gate that closes the opening around a point, looking along `yaw`. */
  const fit = (x: number, y: number, z: number, yaw: number): GateDef | null => {
    if (!w.groundAt(x, z, y + 1.5, h) || inBuilding(w, x, z)) return null; const o = opening(w, { x, y: h.y, z, yaw, width: 1 }); if (o.left >= 14 || o.right >= 14 || o.left + o.right > WIDEST + 0.4 || o.left + o.right < 4) return null;
    const { fx, fz } = fwd(yaw), k = (o.right - o.left) / 2, c = { x: round(x - fz * k, 1), y: 0, z: round(z + fx * k, 1), yaw: round(yaw, 3), width: 0 };
    if (!w.groundAt(c.x, c.z, y + 1.5, h)) return null; c.y = round(h.y); const q = opening(w, c); c.width = round(q.left + q.right - 0.4, 1); return c;
  };
  const good = (c: GateDef) => !judgeGate(w, c).wrong.length && throughGate(w, c) === 2 && also(c); let best: GateDef | null = null, least = Infinity;
  for (let a = -20; a <= 20; a += 2) for (let u = -6; u <= 6; u += 2) for (let t = -20; t <= 20; t += 2) {
    const yaw = g.yaw + t * Math.PI / 180, { fx, fz } = fwd(yaw), cost0 = Math.abs(a) + Math.abs(t) * 0.3, c = cost0 < least && fit(g.x + fx * a - fz * u, g.y, g.z + fz * a + fx * u, yaw); if (!c) continue;
    const cost = cost0 + Math.hypot(c.x - g.x, c.z - g.z) * 0.5 + Math.abs(c.width - g.width); if (cost < least && good(c)) { best = c; least = cost; }
  }
  if (best) return best;
  const spots: [number, number, number][] = []; for (let x = -AWAY; x <= AWAY; x += 4) for (let z = -AWAY; z <= AWAY; z += 4) { const d = Math.hypot(x, z); if (d <= AWAY) spots.push([x, z, d]); }
  for (const [x, z] of spots.sort((p, q) => p[2] - q[2])) {
    if (!w.groundAt(g.x + x, g.z + z, 400, h) || paved(h.surface) || h.surface === Surface.Water) continue; const y = h.y, r = w.nearestRoad(g.x + x, y, g.z + z, 120); if (!r) continue;
    // Of all ways through this spot the narrowest: that is the one straight through the opening.
    for (let q = 0; q < 12; q++) { const c = fit(g.x + x, y, g.z + z, r.yaw + q * Math.PI / 12); if (c && (!best || c.width < best.width) && good(c)) best = c; }
    if (best) return best;
  }
  return null;
}

// ───────────────────────────── Billboards ─────────────────────────────

type Path = [number, number, number][];
/** Every flight that can take a car through a billboard: from which ramp, how fast. */
export interface Flights { from: string; ramp: RampDef | null; yaw: number; paths: Path[]; speeds: number[] }
export function flights(sw: WorldSim, ramps: readonly RampDef[]): Flights[] {
  const V = [55, 58, 62, 66, 70];
  return [...ramps.map(r => ({ from: r.name ?? '', ramp: r, yaw: r.yaw, speeds: V, paths: V.map(v => driveJump(sw, r, v).pts) })),
    ...DROPS.map(d => ({ from: d.name, ramp: null, yaw: d.yaw, speeds: d.speeds, paths: d.speeds.map(v => driveOff(sw, d.x, d.y, d.z, d.yaw, v).pts) }))];
}
const smashed = (y: number | null, b: BillboardDef) => y !== null && y + 1.25 > b.bottom && y < b.bottom + b.height;
const through = (sw: WorldSim, b: BillboardDef, f: Flights) => f.speeds.filter((_, i) => smashed(heightAtBoard(sw, b, f.paths[i]), b));
/** What is under a billboard and its two posts. */
export function boardSite(w: CountySim, b: BillboardDef): string[] {
  const wrong: string[] = [], known = w.groundAt(b.x, b.z, b.y + 1.5, h); if (!known) return ['beyond the map'];
  if (h.surface === Surface.Water) wrong.push('stands in water'); if (paved(h.surface) && b.bottom <= 3.8) wrong.push(`trucks do not fit under ${b.bottom} m`);
  for (const k of [-1, 0, 1]) {
    const x = b.x + Math.cos(b.yaw) * k * b.width / 2, z = b.z - Math.sin(b.yaw) * k * b.width / 2, what = k ? `${k < 0 ? 'left' : 'right'} post` : 'middle'; if (inBuilding(w, x, z)) wrong.push(`${what} in a building`);
    if (k) { w.groundAt(x, z, b.y + 4, h); if (paved(h.surface) || h.surface === Surface.Water) wrong.push(`${what} on ${Surface[h.surface]}`); }
  }
  return wrong;
}
export function judgeBoard(w: CountySim, sw: WorldSim, b: BillboardDef, all: Flights[]): Verdict {
  const wrong = boardSite(w, b); w.groundAt(b.x, b.z, b.y + 1.5, h); const y = height(wrong, h.y - b.y, h.y), hit = all.map(f => [f.from, through(sw, b, f)] as const).filter(q => q[1].length);
  if (!hit.length) wrong.push('no flight goes through it');
  return { wrong, y, proof: hit.map(([n, v]) => `${n} at ${v.join(', ')} m/s`).join('; ') };
}
/** The flight a billboard belongs to is the one that passes nearest to its middle in its own direction. */
function flightOf(b: BillboardDef, all: Flights[]): Flights | null {
  let best: Flights | null = null, least = 25;
  for (const f of all) if (Math.cos(f.yaw - b.yaw) > 0.98) for (const p of f.paths) for (const [x, , z] of p) { const d = Math.hypot(x - b.x, z - b.z); if (d < least) { least = d; best = f; } }
  return best;
}
/** Metres that the posts of a new place may be off without standing in the road. */
const POSTS = [0, -1, 1];
/** The nearest place in the same flight where it stands well, as wide as it has to be, at the height the cars come at. */
export function moveBoard(w: CountySim, sw: WorldSim, b: BillboardDef, all: Flights[], also: Also<BillboardDef> = fine): BillboardDef | null {
  const f = flightOf(b, all); if (!f) return null; const { fx, fz } = fwd(b.yaw); let best: BillboardDef | null = null, least = Infinity;
  for (let a = -30; a <= 30; a++) for (let u = -8; u <= 8; u++) for (const width of [b.width, 9, 10, 12.5, 14, 16, 18, 20, 22, 25, 28]) {
    const cost0 = Math.abs(a) * 0.5 + Math.abs(u) + Math.max(0, width - 9) * 0.35 + (width === b.width ? 0 : 1); if (cost0 >= least) continue;
    const c = { ...b, x: round(b.x + fx * a - fz * u, 1), z: round(b.z + fz * a + fx * u, 1), width }; if (!w.groundAt(c.x, c.z, 400, h)) continue; c.y = round(h.y); if (POSTS.some(d => boardSite(w, { ...c, width: width + d, bottom: 9 }).length)) continue;
    const H = f.paths.map(p => heightAtBoard(sw, c, p)); if (H.some(y => y === null)) continue; const lo = Math.min(...H as number[]), hi = Math.max(...H as number[]);
    c.bottom = through(sw, c, f).length === f.speeds.length && !boardSite(w, c).length ? b.bottom : round(Math.max(1.5, (lo + hi + 1.25 - c.height) / 2), 1);
    const cost = cost0 + (f.speeds.length - through(sw, c, f).length) * 4 + Math.max(0, c.bottom - 9) * 0.5; if (cost < least && !judgeBoard(w, sw, c, [f]).wrong.length && also(c)) { best = c; least = cost; }
  }
  return best;
}

// ───────────────────────────── Starts and finishes ─────────────────────────────

export interface Spot { x: number; y: number; z: number; /** none = only a place to arrive at */ yaw?: number }
/** On a road, along it, and with `clear` metres to drive off. */
export function judgeStart(w: CountySim, p: Spot, clear = 0): Verdict {
  const wrong: string[] = [], known = w.groundAt(p.x, p.z, p.y + 1.5, h); if (!known) return { wrong: ['beyond the map'], y: null, proof: '' };
  const y = height(wrong, h.y - p.y, h.y), r = w.nearestRoad(p.x, h.y, p.z, 16), e = r && w.graph.edges[r.edge]; if (!paved(h.surface)) wrong.push(`stands on ${Surface[h.surface]}`); if (!r || !e) return { wrong: [...wrong, 'no road near'], y, proof: '' };
  if (p.yaw !== undefined && Math.abs(Math.sin(r.yaw - p.yaw)) > 0.1) wrong.push(`${(Math.asin(Math.min(1, Math.abs(Math.sin(r.yaw - p.yaw)))) * 180 / Math.PI).toFixed(0)} degrees off the road`);
  if (p.yaw !== undefined && clear) { const c = straightClear(w, p.x, p.z, h.y, p.yaw, clear); if (c.length < clear) wrong.push(`only ${c.length} m of ${clear} to drive off: ${c.why}`); }
  return { wrong, y, proof: `${e.name || e.cls}${clear ? `, ${clear} m clear` : ''}` };
}

// ───────────────────────────── The game itself ─────────────────────────────

/** Plays every stunt with the real car and the real rules: jumps every ramp, drives through every gate both ways. What did not count, by kind and number. */
export function play(sw: StuntWorld, layout: StuntLayout): { ramps: string[]; gates: string[]; boards: string[] } {
  const jumped = new Set<number>(), smashed = new Set<number>(), notes = new Map<number, string>();
  const ride = (x: number, y: number, z: number, yaw: number, v: number, seconds: number, over: (ev: GameEvent[]) => boolean) => {
    const sys = new StuntSystem(layout, sw), car = new Vehicle(sw), s = car.state, ev: GameEvent[] = []; car.teleport(x, y, z, yaw, v);
    for (let k = 0; k < 120 * seconds && !over(ev); k++) { const boost = v > T.topSpeed && s.speed < v; car.step(1 / 120, { steer: 0, throttle: s.speed < v ? 1 : 0.05, brake: 0, handbrake: false, boost }, boost, e => ev.push(e)); sys.step(1 / 120, car, e => ev.push(e)); }
    sys.billboardsDown.forEach((d, i) => { if (d) smashed.add(i); }); return ev;
  };
  layout.ramps.forEach((r, i) => {
    const { fx, fz } = fwd(r.yaw); let ok = true;
    for (const v of [55, 58, 62, 66, 70]) { const j = ride(r.x - fx * 60, r.y, r.z - fz * 60, r.yaw, v, 7, ev => ev.some(e => e.type === 'jump')).find(e => e.type === 'jump'); if (!j || !('name' in j) || j.name !== r.name) { ok = false; notes.set(i, `no jump of that name at ${v} m/s`); } }
    if (ok) jumped.add(i);
  });
  for (const d of DROPS) for (const v of d.speeds) ride(d.x, d.y, d.z, d.yaw, v, 7, () => false);
  return { ramps: layout.ramps.map((_, i) => jumped.has(i) ? '' : notes.get(i)!), gates: layout.gates.map(g => { const n = throughGate(sw, g); return n === 2 ? '' : `the car gets through ${n} of 2 ways`; }), boards: layout.billboards.map((_, i) => smashed.has(i) ? '' : 'no car hits it') };
}
