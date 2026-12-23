/**
 * Chase camera. Low and close; it follows the direction of TRAVEL more than the nose, so a drift shows the side of
 * the car, and it lags in yaw so the car swings across the screen. Speed widens the lens while the camera moves in,
 * which stretches the road without shrinking the car.
 */
import * as THREE from 'three';
import { WallKind, type Frame, type GroundHit, type UiInput, type Wall, type WorldSim } from '../contracts';
import { clamp, damp, dampAngle, lerp, smoothstep, wrapAngle } from '../core/math';
import { T } from '../sim/tuning';

type Mode = 'chase' | 'far' | 'hood';
const MODES: Mode[] = ['chase', 'far', 'hood'];
const hash = (n: number) => { const s = Math.sin(n * 127.1) * 43758.5453; return s - Math.floor(s); };
const noise = (t: number, seed: number) => { const i = Math.floor(t), f = t - i, u = f * f * (3 - 2 * f); return lerp(hash(i + seed * 57), hash(i + 1 + seed * 57), u) * 2 - 1; };

export class ChaseCamera {
  readonly camera = new THREE.PerspectiveCamera(62, 1, 0.3, 4500);
  mode: Mode = 'chase';
  /** 0..1 smoothed boost amount, shared with the post effect */ boostMix = 0;
  private yaw = 0; private y = 0; private slope = 0; private pull = 0; private side = 0; private block = 1; private fov = 62;
  private trauma = 0; private dip = 0; private dipV = 0; private roll = 0; private t = 0; private orbX = 0; private orbY = 0; private init = false;
  private look = new THREE.Vector3(); private hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: 0 };
  private ray = { ax: 0, az: 0, bx: 0, bz: 0, y: 0, t: 1 };
  private lift = 0; private lastSpeed = 0; private accel = 0;

  /** Cut straight behind the car (after respawns). */
  snap() { this.init = false; }
  addTrauma(a: number) { this.trauma = clamp(this.trauma + a, 0, 1); }

  update(frame: Frame, ui: UiInput, world: WorldSim) {
    const { car } = frame, dt = Math.max(frame.dt, 1e-4), cam = this.camera;
    if (ui.nextCamera) this.mode = MODES[(MODES.indexOf(this.mode) + 1) % MODES.length];
    if (!this.init) { this.yaw = car.yaw; this.y = car.pos.y; this.slope = 0; this.side = this.pull = this.dip = this.dipV = this.trauma = 0; this.block = 1; this.lastSpeed = car.forwardSpeed; this.init = true; }
    this.t += dt;
    for (const e of frame.events) {
      if (e.type === 'wallHit') this.addTrauma(e.scrape ? 0.035 : clamp(e.impact / 45, 0.06, 0.75));
      else if (e.type === 'trafficHit') this.addTrauma(clamp(e.impact / 50, 0.15, 0.8));
      else if (e.type === 'land') { this.addTrauma(clamp(e.impact / 60, 0, 0.55)); this.dipV -= clamp(e.impact * 0.12, 0, 3.2); }
      else if (e.type === 'boostStart') this.addTrauma(0.22);
      else if (e.type === 'smash') this.addTrauma(e.kind === 'billboard' ? 0.45 : 0.2);
    }

    const sp = car.speed, ratio = clamp(sp / T.topSpeed, 0, 1.4);
    this.boostMix = damp(this.boostMix, car.boosting ? 1 : 0, car.boosting ? 5 : 2.2, dt);
    this.accel = damp(this.accel, (car.forwardSpeed - this.lastSpeed) / dt, 6, dt); this.lastSpeed = car.forwardSpeed;

    // ── heading: blend of nose and travel, lagged ──
    const slipView = car.forwardSpeed > 5 ? wrapAngle(Math.atan2(-car.vel.x, -car.vel.z) - car.yaw) : 0;
    const want = car.yaw + slipView * (car.grounded ? T.camVelBlend : 0.85) * smoothstep(5, 16, car.forwardSpeed);
    this.yaw = dampAngle(this.yaw, want, T.camYawLag * (car.grounded ? 1 : 0.6), dt);
    this.orbX = damp(this.orbX, ui.lookX, 7, dt); this.orbY = damp(this.orbY, ui.lookY, 7, dt);
    const yaw = this.yaw - this.orbX * 2.4 + (ui.lookBack ? Math.PI : 0);
    // look a little into the corner so the exit is visible early
    this.side = damp(this.side, clamp(wrapAngle(want - this.yaw), -0.5, 0.5), 5, dt);

    // ── height: follow the car, but let it move on screen over crests and jumps ──
    this.y = damp(this.y, car.pos.y, car.grounded ? 13 : 9, dt);
    this.y = clamp(this.y, car.pos.y - 2.2, car.pos.y + 2.2);
    const climb = sp > 6 ? clamp(car.vel.y / sp, -0.4, 0.4) : 0;
    this.slope = damp(this.slope, car.grounded ? climb : climb * 0.5, 3.2, dt);
    this.dipV += (-this.dip * 160 - this.dipV * 15) * dt; this.dip = clamp(this.dip + this.dipV * dt, -0.6, 0.4);

    // ── lens ──
    const fovT = T.fovBase + T.fovSpeed * Math.pow(Math.min(ratio, 1.2), 1.4) + T.fovBoost * this.boostMix;
    this.fov = damp(this.fov, Math.min(fovT, 115), 5, dt);
    const zoomIn = Math.pow(Math.tan(T.fovBase * Math.PI / 360) / Math.tan(this.fov * Math.PI / 360), 0.62);
    this.pull = damp(this.pull, clamp(this.accel / 30, -0.6, 1) * T.camPull, 4, dt);

    // ── shake ──
    this.trauma = Math.max(0, this.trauma - 1.5 * dt);
    const rumble = T.shake * (0.0035 * ratio * ratio + 0.008 * this.boostMix * ratio) * (car.grounded ? 1 : 0.25);
    const hitS = T.shake * this.trauma * this.trauma * 0.13, f = this.t * 24;
    const sx = noise(f, 1) * (rumble + hitS), sy = noise(f, 2) * (rumble + hitS), sr = noise(f * 0.8, 3) * (rumble * 0.5 + hitS * 0.5);
    this.roll = damp(this.roll, clamp(car.yawRate * ratio * 0.03, -0.05, 0.05), 4, dt);

    const fx = -Math.sin(yaw), fz = -Math.cos(yaw);
    if (this.mode === 'hood') {
      const hx = -Math.sin(car.yaw), hz = -Math.cos(car.yaw), hy = this.orbX * -1.6 + (ui.lookBack ? Math.PI : 0);
      cam.position.set(car.pos.x + hx * 0.5, car.pos.y + 1.18 + this.dip * 0.3, car.pos.z + hz * 0.5);
      cam.quaternion.set(car.quat.x, car.quat.y, car.quat.z, car.quat.w);
      cam.rotateY(hy);
    } else {
      const far = this.mode === 'far', dist0 = (far ? T.camDist * 1.65 : T.camDist) * zoomIn + this.pull;
      const h = (far ? T.camHeight * 1.7 : T.camHeight) * lerp(1, zoomIn, 0.7);
      this.probeWalls(world, car.pos.x, car.pos.z, car.pos.x - fx * (dist0 + 0.6), car.pos.z - fz * (dist0 + 0.6), car.pos.y + h * 0.7);
      const free = this.ray.t; this.block = free < this.block ? damp(this.block, free, 30, dt) : damp(this.block, free, 3, dt);
      const dist = Math.max(1.6, dist0 * this.block);
      const sl = this.slope * 0.75 * (ui.lookBack ? -1 : 1);
      cam.position.set(car.pos.x - fx * dist, this.y + h - sl * dist + this.dip + this.orbY * -1.6, car.pos.z - fz * dist);
      // never below ground or inside the deck the car is under
      const need = world.groundAt(cam.position.x, cam.position.z, car.pos.y + 2.5, this.hit) ? Math.max(0, this.hit.y + 0.55 - cam.position.y) : 0;
      this.lift = damp(this.lift, need, need > this.lift ? 14 : 5, dt); cam.position.y += Math.max(this.lift, Math.min(need, 0.3));
      const ahead = 7, ly = yaw + this.side * 0.16 * (ui.lookBack ? 0 : 1);
      this.look.set(car.pos.x - Math.sin(ly) * ahead, lerp(this.y, car.pos.y, 0.35) + T.camPitch + sl * ahead * 0.8 + this.dip * 0.4, car.pos.z - Math.cos(ly) * ahead);
      cam.lookAt(this.look);
    }
    cam.rotateX(sy); cam.rotateY(sx); cam.rotateZ(sr + this.roll);
    if (Math.abs(cam.fov - this.fov) > 0.01) { cam.fov = this.fov; cam.updateProjectionMatrix(); }
  }

  /** Fraction of the way from the car to the camera that is free of buildings. */
  private probeWalls(world: WorldSim, ax: number, az: number, bx: number, bz: number, y: number) {
    const r = this.ray; r.ax = ax; r.az = az; r.bx = bx; r.bz = bz; r.y = y; r.t = 1;
    world.wallsNear(Math.min(ax, bx), Math.min(az, bz), Math.max(ax, bx), Math.max(az, bz), this.onWall);
  }
  private onWall = (w: Wall) => {
    const r = this.ray; if (w.kind !== WallKind.Building || w.y1 < r.y || w.y0 > r.y) return;
    const dx = r.bx - r.ax, dz = r.bz - r.az, ex = w.bx - w.ax, ez = w.bz - w.az, d = dx * ez - dz * ex; if (Math.abs(d) < 1e-9) return;
    const qx = w.ax - r.ax, qz = w.az - r.az, t = (qx * ez - qz * ex) / d, u = (qx * dz - qz * dx) / d;
    if (t >= 0 && t < r.t && u >= 0 && u <= 1) r.t = t;
  };
}
