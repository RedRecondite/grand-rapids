import * as THREE from 'three';
import { CAR, Surface, type CarState, type Frame } from '../contracts';
import { damp, quatRotate, smoothstep, v3 } from '../core/math';
import { PAL } from './palette';
import { Flames } from './fxFlame';
import { chunkPool, FXU, newOrigin, ORIGIN, S, smokePool, sparkPool, Streaks } from './fxParticles';
import { SkidMarks } from './fxSkid';
import { smokeAtlas } from './fxTextures';

const rand = (a: number, b: number) => a + Math.random() * (b - a);
type RGB = readonly [number, number, number];
const lin = (hex: number): RGB => { const c = new THREE.Color(hex); return [c.r, c.g, c.b]; };
const SMOKE: RGB = [0.72, 0.72, 0.74], DUST: RGB = [0.5, 0.44, 0.34], CONCRETE: RGB = [0.55, 0.54, 0.51], SPRAY: RGB = [0.72, 0.82, 0.88];
const TURF: readonly RGB[] = [lin(0x6b7d45), lin(0x55663a), lin(0x6d573d)];
const PANEL: readonly RGB[] = [lin(PAL.player), lin(0x1c1d20), lin(0x9fa3a8), lin(0xb8cdd6)];
const OTHER: readonly RGB[] = [lin(0xb9bcc0), lin(0x1c1d20), lin(0x8b8f95), lin(0xb8cdd6)];
const GATE: readonly RGB[] = [lin(PAL.gate), lin(0x3a3a3c), lin(PAL.gate)], BOARD: readonly RGB[] = [lin(PAL.billboard), lin(0xe8e6e0), lin(0x4a4b4e)];
const GRIP_SLIP = 0.22;

/** Every transient effect around the player. Emission happens here; motion happens on the GPU (see fxParticles). */
export class Fx {
  readonly group = new THREE.Group();
  readonly smoke = smokePool(1000, smokeAtlas());
  readonly sparks = sparkPool(700);
  readonly chunks = chunkPool(420);
  readonly skids = new SkidMarks(4000);
  readonly flames = new Flames();
  readonly streaks = new Streaks();

  private readonly prev = Array.from({ length: 4 }, () => v3());   // wheel contacts last frame
  private readonly owed = new Float32Array(4);                      // fractional puffs carried between frames
  private readonly owedTurf = new Float32Array(4);
  private fresh = true; private clock = 0;
  private scrape = 0; private readonly scrapeAt = v3(); private scrapeOwed = 0;   // wall contact point relative to the car
  private power = 0; private ignite = 0; private brake = 0; private streak = 0; private boostTint = 0;
  private readonly up = v3(); private readonly tmp = v3();

  /** what is placed relative to ORIGIN */ private readonly near = new THREE.Group();

  constructor() {
    this.near.add(this.skids.mesh, this.chunks.mesh, this.smoke.mesh, this.sparks.mesh, this.streaks.mesh); this.group.add(this.near, this.flames.group);
  }

  private follow(x: number, z: number) {
    const o = newOrigin(x, z); if (!o) return;
    for (const p of [this.skids, this.chunks, this.smoke, this.sparks]) p.shift(o.x - ORIGIN.x, o.z - ORIGIN.z);
    Object.assign(ORIGIN, o); this.near.position.set(o.x, 0, o.z);
  }

  update(frame: Frame, camera: THREE.Camera): void {
    // the sim clock, not wall time: smoke must slow down with hit-stop and slow motion, and freeze when paused
    const c = frame.car, dt = Math.min(Math.max(frame.time - this.clock, 0), 0.2); this.clock = frame.time;
    FXU.uTime.value += dt; FXU.uCamVel.value.set(c.vel.x, c.vel.y, c.vel.z);
    quatRotate(c.quat, UP, this.up); this.follow(c.pos.x, c.pos.z);
    for (const e of frame.events) switch (e.type) {
      case 'wallHit': 
        // scrape events come in pulses: remember where, and stream sparks between them
        if (e.scrape) { this.scrape = 0.09; this.scrapeAt.x = e.x - c.pos.x; this.scrapeAt.y = e.y - c.pos.y; this.scrapeAt.z = e.z - c.pos.z; }
        else this.wallHit(c, e.x, e.y, e.z, e.impact);
        break;
      case 'trafficHit': this.crash(c, e.x, e.y, e.z, e.impact, OTHER); break;
      case 'smash': this.burst(c, e.x, e.y, e.z, 22, 0.16, e.kind === 'billboard' ? BOARD : GATE, 0.55); break;
      case 'land': this.land(c, e.impact); break;
      case 'splash': this.splash(c, e.x, e.y, e.z); break;
      case 'boostStart': this.ignite = 1; break;
      case 'respawn': this.fresh = true; break;
    }
    if (dt > 0) { this.tyres(c, dt); this.grind(c, dt); }
    this.jets(frame, c, dt);

    const fast = smoothstep(38, 88, c.speed) * (0.5 + 0.5 * this.boostTint);
    this.streak = damp(this.streak, fast * 0.27, 6, dt);
    this.streaks.update(this.streak, this.boostTint, c.vel.x, c.vel.y, c.vel.z, camera);
    this.smoke.flush(); this.sparks.flush(); this.chunks.flush(); this.skids.flush();
  }

  private jets(frame: Frame, c: CarState, dt: number) {
    const on = c.boosting || frame.boost.active;
    this.power = damp(this.power, on ? 1 : 0, on ? 22 : 11, dt); this.ignite = damp(this.ignite, 0, 7, dt); this.brake = damp(this.brake, c.brake > 0.05 ? 1 : 0, 25, dt);
    this.boostTint = damp(this.boostTint, on ? 1 : 0, 5, dt);
    this.flames.group.position.set(c.pos.x, c.pos.y, c.pos.z); this.flames.group.quaternion.set(c.quat.x, c.quat.y, c.quat.z, c.quat.w);
    this.flames.update(this.power, this.ignite, this.brake);
  }

  /** Smoke, rubber and turf from each wheel, spread along the path the wheel took since last frame. */
  private tyres(c: CarState, dt: number) {
    // Slow donuts would bury the car in its own smoke. Fewer puffs, not fainter ones: thirty faint layers over the whole
    // screen look the same as ten and stop an integrated graphics card.
    const clear = 0.3 + 0.7 * smoothstep(4, 18, c.speed);
    for (let i = 0; i < 4; i++) {
      const w = c.wheels[i], p = this.prev[i], dx = w.x - p.x, dy = w.y - p.y, dz = w.z - p.z, jump = this.fresh || dx * dx + dy * dy + dz * dz > 81;
      const soft = w.surface === Surface.Grass || w.surface === Surface.Path, wet = w.surface === Surface.Water, rear = i > 1;
      const slip = w.contact && !jump ? w.slip : 0, bite = smoothstep(GRIP_SLIP, 0.8, slip);
      this.skids.wheel(i, w.x, w.y, w.z, this.up.x, this.up.y, this.up.z, jump || !w.contact || wet || (soft ? c.speed < 6 : bite <= 0.02) ? 0 : soft ? 0.35 : 0.3 + 0.5 * bite, rear ? 0.27 : 0.2, soft ? 1 : 0);

      if (bite > 0.02 && !soft && !wet) {
        // a stationary burnout still smokes, just less
        this.owed[i] += dt * bite * (rear ? 72 : 30) * (0.6 + 0.4 * smoothstep(2, 14, c.speed)) * clear;
        for (; this.owed[i] >= 1; this.owed[i]--) {
          const f = Math.random();
          S.x = p.x + dx * f + rand(-0.1, 0.1); S.y = w.y + 0.16; S.z = p.z + dz * f + rand(-0.1, 0.1); S.age = (1 - f) * dt; S.ground = w.y;
          S.vx = c.vel.x * 0.22 + rand(-1.3, 1.3); S.vy = rand(0.5, 1.9); S.vz = c.vel.z * 0.22 + rand(-1.3, 1.3);
          S.life = rand(0.8, 1.7); S.size0 = rand(0.22, 0.4); S.size1 = rand(1.7, 3.3) * (0.7 + 0.3 * bite); S.gravity = -0.25; S.drag = 2.4; S.spin = rand(0.2, 1.1);
          rgb(SMOKE, rand(0.94, 1.06)); S.a = (rear ? 0.62 : 0.36) * (0.45 + 0.55 * bite); this.smoke.spawn();
        }
      } else this.owed[i] = 0;

      if (soft && w.contact && !jump && c.speed > 5) {
        const k = smoothstep(5, 30, c.speed) * (rear ? 1 : 0.5) * (1 + slip);
        this.owedTurf[i] += dt * k * 95;
        for (; this.owedTurf[i] >= 1; this.owedTurf[i]--) {
          const f = Math.random(); S.x = p.x + dx * f; S.y = w.y + 0.08; S.z = p.z + dz * f; S.age = (1 - f) * dt; S.ground = w.y;
          if (Math.random() < 0.6) {
            S.vx = c.vel.x * rand(0.15, 0.5) + rand(-1.6, 1.6); S.vy = rand(1.8, 5.5); S.vz = c.vel.z * rand(0.15, 0.5) + rand(-1.6, 1.6);
            S.life = rand(0.6, 1.2); S.size0 = rand(0.04, 0.11); S.gravity = 15; S.drag = 0.8; S.spin = rand(6, 18); rgb(pick(TURF), rand(0.8, 1.15)); this.chunks.spawn();
          } else {
            S.vx = c.vel.x * 0.12 + rand(-1, 1); S.vy = rand(0.4, 1.4); S.vz = c.vel.z * 0.12 + rand(-1, 1);
            S.life = rand(0.7, 1.4); S.size0 = 0.3; S.size1 = rand(1.4, 2.6); S.gravity = 0; S.drag = 2.2; S.spin = 0.6; rgb(DUST, 1); S.a = 0.5; this.smoke.spawn();
          }
        }
      }
      if (wet && w.contact && !jump && c.speed > 3) this.owedTurf[i] += dt * 40;
      if (wet) for (; this.owedTurf[i] >= 1; this.owedTurf[i]--) this.drop(c, w.x, w.y, w.z, 0.5);
      p.x = w.x; p.y = w.y; p.z = w.z;
    }
    this.fresh = false;
  }

  /** Unit vector from the hit point back towards the car, flat. Good enough as a wall normal. */
  private away(c: CarState, x: number, z: number) {
    // remove the along-travel part: a scrape at the front corner should still throw sparks sideways
    let ax = c.pos.x - x, az = c.pos.z - z; const l = Math.hypot(c.vel.x, c.vel.z);
    if (l > 4) { const ux = c.vel.x / l, uz = c.vel.z / l, d = ax * ux + az * uz; ax -= ux * d * 0.85; az -= uz * d * 0.85; }
    const n = Math.hypot(ax, az) || 1; this.tmp.x = ax / n; this.tmp.y = 0; this.tmp.z = az / n; return this.tmp;
  }

  private spark(c: CarState, x: number, y: number, z: number, n: number, ax: number, az: number, keep: number, spread: number, hot: number) {
    for (let i = 0; i < n; i++) {
      const k = rand(keep * 0.55, keep * 1.05), out = rand(0.5, 1) * spread;
      S.x = x + rand(-0.15, 0.15); S.y = y + rand(-0.15, 0.2); S.z = z + rand(-0.15, 0.15); S.age = Math.random() * 0.016; S.ground = c.pos.y + 0.02;
      S.vx = c.vel.x * k + ax * out + rand(-1, 1) * spread * 0.45; S.vy = rand(0.1, 1) * spread * 0.95; S.vz = c.vel.z * k + az * out + rand(-1, 1) * spread * 0.45;
      S.life = rand(0.25, 0.85); S.size0 = rand(0.004, 0.011); S.gravity = 17; S.drag = 0.9; S.r = S.g = S.b = 1; S.a = rand(1.5, 3.4) * hot; this.sparks.spawn();
    }
  }

  /** Continuous spark stream while rubbing along a wall. */
  private grind(c: CarState, dt: number) {
    if (this.scrape <= 0) return;
    this.scrape -= dt; const o = this.scrapeAt, x = c.pos.x + o.x, y = c.pos.y + o.y, z = c.pos.z + o.z, a = this.away(c, x, z), ax = a.x, az = a.z;
    this.scrapeOwed += 380 * dt * smoothstep(3, 40, c.speed); const n = Math.min(16, Math.floor(this.scrapeOwed)); this.scrapeOwed -= Math.floor(this.scrapeOwed);
    // spread over the metre or so covered this frame, down the flank that is touching
    for (let i = 0; i < n; i++) { const f = Math.random() * dt; this.spark(c, x - c.vel.x * f, y + rand(-0.25, 0.2), z - c.vel.z * f, 1, ax, az, 0.75, 4.2, 1); }
    if (Math.random() < dt * 18) this.puff(c, x, y, z, 0.5, 0.22, CONCRETE);
  }

  private wallHit(c: CarState, x: number, y: number, z: number, impact: number) {
    const a = this.away(c, x, z), ax = a.x, az = a.z;
    const k = smoothstep(1, 26, impact); if (k <= 0) return;
    this.spark(c, x, y, z, Math.round(12 + 75 * k), ax, az, 0.5, 4 + 7 * k, 1.2);
    for (let i = 0; i < 2 + 9 * k; i++) this.puff(c, x, y, z, 0.8 + k, 0.38, CONCRETE);
    if (k > 0.2) this.bits(c, x, y, z, Math.round(26 * k), 0.13, PANEL, ax, az, 0.45, 3 + 5 * k);
  }

  private crash(c: CarState, x: number, y: number, z: number, impact: number, colours: readonly RGB[]) {
    const k = smoothstep(1, 35, impact), a = this.away(c, x, z), ax = a.x, az = a.z;
    this.spark(c, x, y, z, Math.round(14 + 60 * k), ax * 0.3, az * 0.3, 0.7, 5 + 6 * k, 1.2);
    this.bits(c, x, y, z, Math.round(8 + 38 * k), 0.15, colours, 0, 0, 0.75, 4 + 5 * k); this.bits(c, x, y, z, Math.round(3 + 8 * k), 0.12, PANEL, ax, az, 0.65, 4 + 4 * k);
    for (let i = 0; i < 2 + 6 * k; i++) this.puff(c, x, y, z, 1 + k, 0.3, SMOKE);
  }

  private burst(c: CarState, x: number, y: number, z: number, n: number, size: number, colours: readonly RGB[], keep: number) { this.bits(c, x, y + 0.6, z, n, size, colours, 0, 0, keep, 6); }

  private bits(c: CarState, x: number, y: number, z: number, n: number, size: number, colours: readonly RGB[], ax: number, az: number, keep: number, spread: number) {
    for (let i = 0; i < n; i++) {
      const k = keep * rand(0.4, 1.1);
      S.x = x + rand(-0.5, 0.5); S.y = y + rand(-0.2, 0.5); S.z = z + rand(-0.5, 0.5); S.age = 0; S.ground = c.pos.y;
      S.vx = c.vel.x * k + (ax * rand(0.2, 1) + rand(-0.7, 0.7)) * spread; S.vy = rand(0.25, 1) * spread; S.vz = c.vel.z * k + (az * rand(0.2, 1) + rand(-0.7, 0.7)) * spread;
      S.life = rand(1.4, 3.2); S.size0 = size * rand(0.4, 1.7); S.gravity = 18; S.drag = 1; S.spin = rand(8, 26); rgb(pick(colours), rand(0.85, 1.1)); this.chunks.spawn();
    }
  }

  private puff(c: CarState, x: number, y: number, z: number, scale: number, alpha: number, col: RGB) {
    S.x = x + rand(-0.3, 0.3); S.y = y + rand(-0.2, 0.3); S.z = z + rand(-0.3, 0.3); S.age = 0; S.ground = c.pos.y; S.vx = c.vel.x * 0.25 + rand(-2.5, 2.5); S.vy = rand(0.2, 2); S.vz = c.vel.z * 0.25 + rand(-2.5, 2.5);
    S.life = rand(0.6, 1.4); S.size0 = 0.35 * scale; S.size1 = rand(1.3, 2.4) * scale; S.gravity = 0; S.drag = 2.6; S.spin = rand(0.2, 1); rgb(col, rand(0.9, 1.08)); S.a = alpha; this.smoke.spawn();
  }

  private land(c: CarState, impact: number) {
    const k = smoothstep(2.5, 16, impact); if (k <= 0) return;
    const soft = c.surface === Surface.Grass, n = Math.round(10 + 26 * k);
    for (let i = 0; i < n; i++) {                                   // ring pushed out along the ground
      const a = (i + Math.random()) / n * Math.PI * 2, sx = Math.sin(a), sz = Math.cos(a), v = rand(3, 6.5) * (0.6 + 0.6 * k);
      S.x = c.pos.x + sx * 1.3; S.y = c.pos.y + 0.2; S.z = c.pos.z + sz * 1.3; S.age = 0; S.ground = c.pos.y; S.vx = c.vel.x * 0.4 + sx * v; S.vy = rand(0.2, 1.1); S.vz = c.vel.z * 0.4 + sz * v;
      S.life = rand(0.6, 1.3); S.size0 = 0.4; S.size1 = rand(1.4, 2.4) * (0.7 + 0.5 * k); S.gravity = 0; S.drag = 2.8; S.spin = 0.6; rgb(soft ? DUST : CONCRETE, rand(0.95, 1.1)); S.a = 0.22 + 0.26 * k; this.smoke.spawn();
    }
    const h = smoothstep(7, 18, impact);
    if (h > 0) for (const s of [-1, 1]) for (const e of [-1, 1]) {   // floor pan kisses the road
      this.tmp.x = s * 0.7; this.tmp.y = 0.05; this.tmp.z = e * CAR.halfLength * 0.85; const p = quatRotate(c.quat, this.tmp, this.tmp);
      this.spark(c, c.pos.x + p.x, c.pos.y + 0.08, c.pos.z + p.z, Math.round(8 + 14 * h), 0, 0, 0.72, 3.2, 1);
    }
  }

  private drop(c: CarState, x: number, y: number, z: number, k: number) {
    S.x = x + rand(-0.8, 0.8) * k; S.y = y + 0.15; S.z = z + rand(-0.8, 0.8) * k; S.age = 0; S.ground = y - 0.1; S.vx = c.vel.x * 0.3 + rand(-4.5, 4.5) * k; S.vy = rand(3, 10.5) * k; S.vz = c.vel.z * 0.3 + rand(-4.5, 4.5) * k;
    S.life = rand(0.8, 1.6); S.size0 = 0.3 * k; S.size1 = rand(1.2, 2.8) * k; S.gravity = 9; S.drag = 0.6; S.spin = 0.6; rgb(SPRAY, rand(0.95, 1.15)); S.a = 0.5; this.smoke.spawn();
  }
  private splash(c: CarState, x: number, y: number, z: number) {
    for (let i = 0; i < 70; i++) this.drop(c, x, y, z, 1.15);
    for (let i = 0; i < 40; i++) {
      S.x = x; S.y = y + 0.2; S.z = z; S.age = 0; S.ground = y - 0.4; S.vx = c.vel.x * 0.35 + rand(-6, 6); S.vy = rand(4, 12); S.vz = c.vel.z * 0.35 + rand(-6, 6);
      S.life = rand(0.9, 1.6); S.size0 = rand(0.04, 0.1); S.gravity = 16; S.drag = 0.3; S.spin = 4; rgb(SPRAY, 1.3); this.chunks.spawn();
    }
  }
}

const UP = v3(0, 1, 0);
const pick = <X>(a: readonly X[]): X => a[Math.random() * a.length | 0];
function rgb(c: RGB, k: number) { S.r = c[0] * k; S.g = c[1] * k; S.b = c[2] * k; S.a = 1; }
