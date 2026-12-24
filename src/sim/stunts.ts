/**
 * Stunts: launch ramps (part of the ground), smash gates, billboards and named jumps.
 *
 * Placement: RampDef x,z = middle of the LOW end (the foot); the ramp extends `length` metres along `yaw`.
 * GateDef / BillboardDef x,z = middle of the panel; it spans `width` across `yaw` and works from both sides.
 * `y` only has to be within ~1.5 m of the right surface (it picks street or deck); everything snaps to the ground.
 * The ground is streamed, so each piece is settled on it, and starts to exist, once the ground around it is there.
 */
import {
  CAR, Surface, WallKind,
  type BillboardDef, type Emit, type GateDef, type GroundHit, type NearestRoad, type PlayerCar, type RampDef,
  type RoadEdge, type RoadGraph, type StuntLayout, type Wall, type WorldSim,
} from '../contracts';
import { clamp } from '../core/math';

// ───────────────────────────── Ramp shape ─────────────────────────────

/** Curved run-in, then a straight last quarter so the suspension has settled when the car leaves the lip. */
const POWER = 1.6, STRAIGHT = 0.75;
const A = 1 / (STRAIGHT ** POWER + POWER * STRAIGHT ** (POWER - 1) * (1 - STRAIGHT));
const LIP = A * POWER * STRAIGHT ** (POWER - 1);

/** Height above the ground at `s` metres from the foot. Starts tangent to the ground, reaches `height` at the lip. */
export function rampRise(def: RampDef, s: number): number {
  const t = clamp(s / def.length, 0, 1);
  return def.height * (t < STRAIGHT ? A * t ** POWER : 1 - LIP * (1 - t));
}
/** d(rise)/ds */
export function rampSlope(def: RampDef, s: number): number {
  const t = clamp(s / def.length, 0, 1);
  return def.height / def.length * (t < STRAIGHT ? A * POWER * t ** (POWER - 1) : LIP);
}
/** Level-design helper: ideal flight over flat ground. `drop` = how far the landing is below the foot of the ramp. */
export function rampLaunch(def: RampDef, speed: number, gravity: number, drop = 0) {
  const a = Math.atan(rampSlope(def, def.length)), vy = speed * Math.sin(a);
  const airTime = (vy + Math.sqrt(Math.max(0, vy * vy + 2 * gravity * (def.height + drop)))) / gravity;
  return { angle: a, airTime, distance: speed * Math.cos(a) * airTime, apex: def.height + vy * vy / (2 * gravity) };
}

// Vehicle wall band starts 0.35 m above car.y. A car on the ramp touches side walls up to ~2.6 m ahead of its centre,
// where the surface is already higher, so walls stop short of the surface by that much.
const REACH = 2.6, WALL_LIFT = 0.17, WALL_SEG = 1;
// Side walls overlap like fish scales, front ends tucked under the ramp: clipping its flank at speed glances the car
// outwards instead of stopping it dead on the blunt end of a wall.
const SCALE = 7, TUCK = 1;
/** The ramp's own ground is looked up this far above its centreline, so bridges overhead are ignored. */
const FOOT_REF = 1.5;

export class Ramp {
  readonly fx: number; readonly fz: number; readonly rx: number; readonly rz: number;
  readonly minX: number; readonly maxX: number; readonly minZ: number; readonly maxZ: number;
  readonly walls: Wall[] = [];
  /** stands on the ground; before that nothing can touch it */ ready = false;
  /** ground height under the centreline, one sample per metre */
  private readonly line: Float64Array;
  private readonly hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };

  constructor(readonly def: RampDef, readonly index: number, private readonly base: WorldSim) {
    this.fx = -Math.sin(def.yaw); this.fz = -Math.cos(def.yaw); this.rx = -this.fz; this.rz = this.fx;
    const hw = def.width / 2, ex = def.x + this.fx * def.length, ez = def.z + this.fz * def.length, wx = Math.abs(this.rx) * hw, wz = Math.abs(this.rz) * hw;
    this.minX = Math.min(def.x, ex) - wx; this.maxX = Math.max(def.x, ex) + wx;
    this.minZ = Math.min(def.z, ez) - wz; this.maxZ = Math.max(def.z, ez) + wz;

    this.line = new Float64Array(Math.ceil(def.length) + 1).fill(def.y);
    this.settle();
  }
  /** Take the ground heights, if they are there by now. */
  settle(): boolean {
    const { def, base, line } = this;
    if (this.ready || !base.loaded(def.x, def.z, def.length + def.width)) return this.ready;
    for (let i = 0, y = def.y; i < line.length; i++) {
      const s = Math.min(i, def.length);
      if (base.groundAt(def.x + this.fx * s, def.z + this.fz * s, y + FOOT_REF, this.hit)) y = this.hit.y;
      line[i] = y;
    }
    this.buildWalls();
    return this.ready = true;
  }

  /** metres along the ramp from its foot */
  along(x: number, z: number) { return (x - this.def.x) * this.fx + (z - this.def.z) * this.fz; }
  /** metres to the right of the centreline */
  across(x: number, z: number) { return (x - this.def.x) * this.rx + (z - this.def.z) * this.rz; }
  contains(x: number, z: number) {
    if (x < this.minX || x > this.maxX || z < this.minZ || z > this.maxZ) return false;
    const s = this.along(x, z);
    return s >= 0 && s <= this.def.length && Math.abs(this.across(x, z)) <= this.def.width / 2;
  }
  /** On the ramp or lined up right at its foot: the side walls do not apply. */
  shelters(x: number, z: number) {
    const s = this.along(x, z);
    return s >= -2 && s <= this.def.length && Math.abs(this.across(x, z)) <= this.def.width / 2;
  }
  /** Ground the ramp stands on, whatever is above or below it. */
  footing(x: number, z: number, out: GroundHit) {
    const f = clamp(this.along(x, z), 0, this.def.length), i = Math.min(Math.floor(f), this.line.length - 2);
    const y = this.line[i] + (this.line[i + 1] - this.line[i]) * Math.min(1, f - i);
    if (!this.base.groundAt(x, z, y + FOOT_REF, out)) { out.y = y; out.nx = 0; out.ny = 1; out.nz = 0; }
    return out.y;
  }
  /** Ramp surface: ground plus rise. The two gradients simply add, which gives the exact normal. */
  surface(x: number, z: number, out: GroundHit) {
    this.footing(x, z, out);
    const s = this.along(x, z), k = rampSlope(this.def, s);
    const gx = -out.nx / out.ny + k * this.fx, gz = -out.nz / out.ny + k * this.fz, l = Math.hypot(gx, 1, gz);
    out.y += rampRise(this.def, s); out.nx = -gx / l; out.ny = 1 / l; out.nz = -gz / l; out.surface = Surface.Ramp;
    return out.y;
  }
  private yAt(s: number, u: number, top: boolean) {
    const x = this.def.x + this.fx * s + this.rx * u, z = this.def.z + this.fz * s + this.rz * u;
    return top ? this.surface(x, z, this.hit) : this.footing(x, z, this.hit);
  }
  /** Wall standing on (s0,u0)-(s1,u1); `tuck` pulls its front end back and under the ramp. */
  private wall(s0: number, u0: number, s1: number, u1: number, tuck = false) {
    const { x, z, length } = this.def, lo = Math.max(0, Math.min(s0, s1) - REACH), hi = Math.min(length, Math.max(s0, s1) + REACH);
    let top = Infinity, bottom = Infinity;
    for (let i = 0; i <= 6; i++) { const s = lo + (hi - lo) * i / 6; top = Math.min(top, this.yAt(s, u0, true), this.yAt(s, u1, true)); }
    for (let i = 0; i <= 2; i++) bottom = Math.min(bottom, this.yAt(s0 + (s1 - s0) * i / 2, u0 + (u1 - u0) * i / 2, false));
    top += WALL_LIFT;
    if (top - bottom < 0.35) return; // low enough to drive onto from the side
    if (tuck) { s0 = Math.max(0, s1 - SCALE); u0 -= Math.sign(u0) * TUCK; }
    this.walls.push({
      ax: x + this.fx * s0 + this.rx * u0, az: z + this.fz * s0 + this.rz * u0,
      bx: x + this.fx * s1 + this.rx * u1, bz: z + this.fz * s1 + this.rz * u1, y0: bottom - 0.5, y1: top, kind: WallKind.Ramp,
    });
  }
  private buildWalls() {
    const L = this.def.length, hw = this.def.width / 2, n = Math.ceil(L / WALL_SEG);
    for (let i = 0; i < n; i++) for (const u of [-hw, hw]) this.wall(L * i / n, u, L * (i + 1) / n, u, true);
    this.wall(L, -hw, L, hw);
  }
}

// ───────────────────────────── World with ramps ─────────────────────────────

const CELL = 32;
const cellKey = (i: number, j: number) => i * 65536 + j;

export class StuntWorld implements WorldSim {
  readonly ramps: Ramp[];
  /** ramps by 32 m cell, only for the cells that have any */
  private readonly cells = new Map<number, Ramp[]>();
  private readonly tmp: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };

  constructor(readonly base: WorldSim, readonly layout: StuntLayout) {
    this.ramps = layout.ramps.map((d, i) => new Ramp(d, i, base));
    for (const r of this.ramps) for (let x = Math.floor(r.minX / CELL); x <= Math.floor(r.maxX / CELL); x++) for (let z = Math.floor(r.minZ / CELL); z <= Math.floor(r.maxZ / CELL); z++) {
      const k = cellKey(x, z), c = this.cells.get(k); if (c) c.push(r); else this.cells.set(k, [r]);
    }
  }
  get bounds() { return this.base.bounds; }
  get graph(): RoadGraph { return this.base.graph; }
  edgeDistance(x: number, z: number): number { return this.base.edgeDistance(x, z); }
  loaded(x: number, z: number, radius: number): boolean { return this.base.loaded(x, z, radius); }

  private cell(x: number, z: number) { return this.cells.get(cellKey(Math.floor(x / CELL), Math.floor(z / CELL))); }
  groundAt(x: number, z: number, yRef: number, out: GroundHit): boolean {
    let ok = this.base.groundAt(x, z, yRef, out);
    const near = this.cell(x, z);
    if (near) for (const r of near) {
      if (!r.ready || !r.contains(x, z)) continue;
      const t = this.tmp, y = r.surface(x, z, t);
      if (y > yRef || (ok && y <= out.y)) continue;
      out.y = y; out.nx = t.nx; out.ny = t.ny; out.nz = t.nz; out.surface = t.surface; ok = true;
    }
    return ok;
  }
  wallsNear(minX: number, minZ: number, maxX: number, maxZ: number, visit: (w: Wall) => void): void {
    this.base.wallsNear(minX, minZ, maxX, maxZ, visit);
    for (const r of this.ramps) {
      if (!r.ready || r.minX > maxX || r.maxX < minX || r.minZ > maxZ || r.maxZ < minZ) continue;
      // One-sided: whatever is standing on the ramp passes its own walls, so creeping off the lip never snags.
      if (r.shelters((minX + maxX) / 2, (minZ + maxZ) / 2)) continue;
      for (const w of r.walls) if (Math.max(w.ax, w.bx) >= minX && Math.min(w.ax, w.bx) <= maxX && Math.max(w.az, w.bz) >= minZ && Math.min(w.az, w.bz) <= maxZ) visit(w);
    }
  }
  nearestRoad(x: number, y: number, z: number, maxDist: number, filter?: (e: RoadEdge) => boolean): NearestRoad | null {
    return this.base.nearestRoad(x, y, z, maxDist, filter);
  }
  /** The ramp a car at this position is standing on, or null. */
  rampUnder(x: number, y: number, z: number): Ramp | null {
    const near = this.cell(x, z);
    if (near) for (const r of near) if (r.ready && r.contains(x, z) && Math.abs(r.surface(x, z, this.tmp) - y) < 0.7) return r;
    return null;
  }
}

// ───────────────────────────── Persistence ─────────────────────────────

/** Where found gates, billboards and jump records live between sessions. The browser side injects localStorage. */
export interface StuntStorage { load(): string | null; save(data: string): void }
let storage: StuntStorage | null = null;
/** May be called before or after a StuntSystem is created. */
export function setStuntStorage(s: StuntStorage | null) { storage = s; }

// ───────────────────────────── Gates, billboards, jumps ─────────────────────────────

/** Vertical rectangle that breaks when the car's box passes through it. */
interface Panel { x: number; z: number; fx: number; fz: number; half: number; y0: number; y1: number; key: string }

export const GATE_HEIGHT = 1.35;
const GATE_MIN_SPEED = 5, GATE_SLOWDOWN = 0.02;
const JUMP_MIN_AIR = 0.5, JUMP_MIN_SPEED = 8;
/** Landing leeway, so a billboard that looks clipped counts as clipped. */
const BOARD_SLACK = 0.25;

const placeKey = (d: { x: number; z: number }) => `${Math.round(d.x)},${Math.round(d.z)}`;

export class StuntSystem {
  readonly gatesDown: boolean[];
  readonly billboardsDown: boolean[];
  /** ground height under each gate / billboard, for the view */
  readonly gateY: number[]; readonly billboardY: number[];
  /** goes up whenever a ramp, gate or billboard has been settled on ground that arrived */ settled = 0;
  readonly world: StuntWorld;
  private readonly gates: Panel[]; private readonly boards: Panel[];
  private readonly foundGates = new Set<string>(); private readonly foundBoards = new Set<string>();
  private readonly bests = new Map<string, number>();
  private loadedFrom: StuntStorage | null = null;
  /** gates and billboards whose ground is not there yet, and the time until the next look */
  private waiting: { panel: Panel; def: GateDef | BillboardDef; y: number[]; i: number; bottom: number; top: number }[]; private nextLook = 0;

  private hasPrev = false; private px = 0; private py = 0; private pz = 0;
  private wasGrounded = true; private air = 0;
  private onRamp: Ramp | null = null; private sinceRamp = Infinity;
  private jumping: Ramp | null = null; private jx = 0; private jz = 0;
  private hitT = 0;

  constructor(readonly layout: StuntLayout, world: WorldSim) {
    this.world = world instanceof StuntWorld ? world : new StuntWorld(world, layout);
    this.gateY = layout.gates.map(d => d.y); this.billboardY = layout.billboards.map(d => d.y);
    const panel = (d: GateDef | BillboardDef): Panel => ({ x: d.x, z: d.z, fx: -Math.sin(d.yaw), fz: -Math.cos(d.yaw), half: d.width / 2, y0: Infinity, y1: -Infinity, key: placeKey(d) });
    this.gates = layout.gates.map(panel); this.boards = layout.billboards.map(panel);
    this.waiting = [...this.gates.map((p, i) => ({ panel: p, def: layout.gates[i], y: this.gateY, i, bottom: -1, top: GATE_HEIGHT })),
      ...this.boards.map((p, i) => { const def = layout.billboards[i]; return { panel: p, def, y: this.billboardY, i, bottom: def.bottom - BOARD_SLACK, top: def.bottom + def.height + BOARD_SLACK }; })];
    this.settle();
    this.gatesDown = this.gates.map(() => false); this.billboardsDown = this.boards.map(() => false);
    this.load();
  }

  /** Puts whatever stands on newly loaded ground down on it. */
  private settle() {
    const base = this.world.base, hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };
    for (const r of this.world.ramps) if (!r.ready && r.settle()) this.settled++;
    this.waiting = this.waiting.filter(w => {
      const { def, panel } = w; if (!base.loaded(def.x, def.z, def.width)) return true;
      const y = w.y[w.i] = base.groundAt(def.x, def.z, def.y + FOOT_REF, hit) ? hit.y : def.y;
      panel.y0 = y + w.bottom; panel.y1 = y + w.top; this.settled++; return false;
    });
  }

  get gatesFound() { return this.foundGates.size; }
  get billboardsFound() { return this.foundBoards.size; }
  bestJump(ramp: number) { return this.bests.get(this.rampKey(ramp)) ?? 0; }

  /** Stands every gate and billboard back up. What was found, and the jump records, stay. */
  reset() { this.gatesDown.fill(false); this.billboardsDown.fill(false); this.forgetMotion(); }
  /** Also wipes the collection and records. */
  clearProgress() { this.reset(); this.foundGates.clear(); this.foundBoards.clear(); this.bests.clear(); this.save(); }

  /** Call once per sim step, after the vehicle has moved. */
  step(dt: number, player: PlayerCar, emit: Emit) {
    if (this.loadedFrom !== storage) this.load();
    if ((this.nextLook -= dt) <= 0) { this.nextLook = 0.25; this.settle(); }
    const s = player.state, p = s.pos;
    // A respawn must not sweep through everything between the two places, nor count as a jump.
    if (this.hasPrev && Math.hypot(p.x - this.px, p.y - this.py, p.z - this.pz) > s.speed * dt * 2 + 2) this.forgetMotion();
    if (this.hasPrev) { this.smash(player, emit); this.jumps(dt, player, emit); }
    this.px = p.x; this.py = p.y; this.pz = p.z; this.hasPrev = true;
  }

  private forgetMotion() { this.hasPrev = false; this.wasGrounded = true; this.air = 0; this.onRamp = null; this.sinceRamp = Infinity; this.jumping = null; }

  private smash(player: PlayerCar, emit: Emit) {
    const s = player.state, p = s.pos;
    for (let i = 0; i < this.gates.length; i++) {
      if (this.gatesDown[i] || !this.touches(this.gates[i], player)) continue;
      const g = this.gates[i];
      // Creeping cars nudge through the planks; only once the centre is across do they give way without speed.
      const crossed = ((this.px - g.x) * g.fx + (this.pz - g.z) * g.fz > 0) !== ((p.x - g.x) * g.fx + (p.z - g.z) * g.fz > 0);
      if (s.speed <= GATE_MIN_SPEED && !crossed) continue;
      this.gatesDown[i] = true; this.foundGates.add(g.key); this.save();
      this.emitSmash('gate', this.gates.length, this.foundGates.size, player, emit);
      player.kick(-s.vel.x * GATE_SLOWDOWN, 0, -s.vel.z * GATE_SLOWDOWN);
    }
    for (let i = 0; i < this.boards.length; i++) {
      if (this.billboardsDown[i] || !this.touches(this.boards[i], player)) continue;
      this.billboardsDown[i] = true; this.foundBoards.add(this.boards[i].key); this.save();
      this.emitSmash('billboard', this.boards.length, this.foundBoards.size, player, emit);
    }
  }
  private emitSmash(kind: 'gate' | 'billboard', total: number, found: number, player: PlayerCar, emit: Emit) {
    const p = player.state.pos, t = this.hitT;
    emit({ type: 'smash', x: this.px + (p.x - this.px) * t, y: this.py + (p.y - this.py) * t + CAR.height / 2, z: this.pz + (p.z - this.pz) * t, kind, total, found });
  }

  /** Did the car's box, swept from last step's position to this one, pass through the panel? Sets hitT (0..1). */
  private touches(g: Panel, player: PlayerCar): boolean {
    const p = player.state.pos, far = g.half + 8;
    if (Math.abs(p.x - g.x) > far || Math.abs(p.z - g.z) > far) return false;
    const { fx, fz } = g, yaw = player.state.yaw, c = Math.abs(-Math.sin(yaw) * fx - Math.cos(yaw) * fz), k = Math.sqrt(Math.max(0, 1 - c * c));
    const deep = CAR.halfLength * c + CAR.halfWidth * k, wide = CAR.halfLength * k + CAR.halfWidth * c;
    const d0 = (this.px - g.x) * fx + (this.pz - g.z) * fz, d1 = (p.x - g.x) * fx + (p.z - g.z) * fz;
    // time span within the step during which the box straddles the panel's plane
    let t0 = 0, t1 = 1;
    if (Math.abs(d1 - d0) < 1e-9) { if (Math.abs(d1) > deep) return false; }
    else {
      const a = (-deep - d0) / (d1 - d0), b = (deep - d0) / (d1 - d0);
      t0 = Math.max(0, Math.min(a, b)); t1 = Math.min(1, Math.max(a, b));
      if (t0 > t1) return false;
    }
    const u0 = (this.px - g.x) * -fz + (this.pz - g.z) * fx, du = (p.x - this.px) * -fz + (p.z - this.pz) * fx;
    const ua = u0 + du * t0, ub = u0 + du * t1;
    if (Math.min(ua, ub) - wide > g.half || Math.max(ua, ub) + wide < -g.half) return false;
    const ya = this.py + (p.y - this.py) * t0, yb = this.py + (p.y - this.py) * t1;
    if (Math.min(ya, yb) > g.y1 || Math.max(ya, yb) + CAR.height < g.y0) return false;
    this.hitT = t0;
    return true;
  }

  private jumps(dt: number, player: PlayerCar, emit: Emit) {
    const s = player.state, p = s.pos;
    if (s.grounded) {
      if (!this.wasGrounded && this.jumping && this.air > JUMP_MIN_AIR) {
        const r = this.jumping, key = this.rampKey(r.index), distance = Math.hypot(p.x - this.jx, p.z - this.jz), best = distance > (this.bests.get(key) ?? 0);
        if (best) { this.bests.set(key, distance); this.save(); }
        emit({ type: 'jump', name: r.def.name ?? 'Ramp jump', distance, airTime: this.air, best });
      }
      this.jumping = null; this.air = 0;
      const r = this.world.rampUnder(p.x, p.y, p.z);
      if (r) { this.onRamp = r; this.sinceRamp = 0; } else this.sinceRamp += dt;
    } else {
      // The rear wheels can keep the car "grounded" a little past the lip.
      if (this.wasGrounded && this.onRamp && this.sinceRamp < 0.2 && s.vel.x * this.onRamp.fx + s.vel.z * this.onRamp.fz > JUMP_MIN_SPEED) {
        this.jumping = this.onRamp; this.jx = this.px; this.jz = this.pz;
      }
      this.sinceRamp = Infinity;
      this.air = Math.max(this.air + dt, s.airTime);
    }
    this.wasGrounded = s.grounded;
  }

  private rampKey(i: number) { const d = this.layout.ramps[i]; return d.name ?? placeKey(d); }

  private load() {
    this.loadedFrom = storage;
    if (!storage) return;
    try {
      const d = JSON.parse(storage.load() ?? '{}') as { gates?: string[]; billboards?: string[]; jumps?: Record<string, number> };
      // keyed by place, so finds from an older layout drop out instead of inflating the count
      for (const g of this.gates) if (d.gates?.includes(g.key)) this.foundGates.add(g.key);
      for (const b of this.boards) if (d.billboards?.includes(b.key)) this.foundBoards.add(b.key);
      for (const [k, v] of Object.entries(d.jumps ?? {})) if (typeof v === 'number') this.bests.set(k, Math.max(v, this.bests.get(k) ?? 0));
    } catch { /* unreadable save: start fresh */ }
  }
  private save() {
    try { storage?.save(JSON.stringify({ gates: [...this.foundGates], billboards: [...this.foundBoards], jumps: Object.fromEntries(this.bests) })); } catch { /* storage full or blocked: progress just is not kept */ }
  }
}
