/**
 * Player car. Deliberately NOT a tyre simulation: it is a small set of rules in the car's own frame, each tied
 * to a knob in tuning.ts, so that feel can be tuned directly.
 *
 *   grip    The nose turns at a speed-dependent rate; sideways velocity is bled off quickly and fed back forward.
 *   drift   The travel direction bends at a chosen rate and the nose holds a chosen angle to it. The stick picks
 *           both, so a slide is always controllable and never a spin-out.
 *   ride    One heave spring for the body over the averaged height of four wheel probes. When the ground drops
 *           away faster than the spring can follow, the car is airborne and purely ballistic.
 *   walls   Three circles along the body. Glancing hits redirect the car along the wall and cost little.
 */
import { CAR, Surface, WallKind, type CarState, type DriveInput, type Emit, type GroundHit, type PlayerCar, type Wall, type WheelState, type WorldSim } from '../contracts';
import { clamp, damp, lerp, smoothstep, wrapAngle } from '../core/math';
import { T } from './tuning';

const GEAR_TOP = [0.17, 0.32, 0.48, 0.65, 0.83, 1.0];
const DROOP = 0.32;          // how far the wheels reach down before the car counts as airborne
const BUMP = 0.17;           // suspension travel before the hard stop
const STEP_UP = 0.9;         // tallest ledge the wheels climb
const TURN_RADIUS = 5.6;     // tightest circle at crawling speed
const CIRCLES = [1.32, 0, -1.32];
const NATURAL_LAUNCH = 8;    // most upward speed a hill crest or river bank can give, m/s
const CORNER_R = 0.55;       // collision radius against wall corners
const wheel = (): WheelState => ({ comp: 0, spin: 0, steer: 0, contact: true, slip: 0, x: 0, y: 0, z: 0, surface: Surface.Road });

export function makeCarState(): CarState {
  return {
    pos: { x: 0, y: 0, z: 0 }, vel: { x: 0, y: 0, z: 0 }, quat: { x: 0, y: 0, z: 0, w: 1 }, yaw: 0, yawRate: 0,
    speed: 0, forwardSpeed: 0, slipAngle: 0, drifting: false, driftTime: 0, grounded: true, airTime: 0, boosting: false,
    throttle: 0, brake: 0, steer: 0, gear: 1, rpm: 0.1, surface: Surface.Road, wheels: [wheel(), wheel(), wheel(), wheel()], stun: 0,
  };
}

export class Vehicle implements PlayerCar {
  readonly state = makeCarState();
  /** longitudinal and lateral acceleration felt by the body, m/s² (camera and telemetry) */
  accelF = 0; accelR = 0;

  private hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };
  private hitB: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };
  private gy = 0; private slopeF = 0; private slopeR = 0;   // ground under the car: height, grade ahead, grade to the right
  private pitch = 0; private roll = 0; private pitchV = 0; private rollV = 0;     // attitude of the body
  private leanP = 0; private leanR = 0; private leanPV = 0; private leanRV = 0;   // weight transfer on top of it
  private driftDir = 0; private beta = 0; private betaV = 0; private driftDist = 0; private driftIdle = 0;
  private bend = 0; private onRamp = 0; private brakeHeld = 0; private hbSign = 0; private wt = 0; private gripMul = 1; private wasBoost = false; private shiftDip = 0;
  private deflect = 0; private deflectYaw = 0; private hitCool = 0; private scrapeCool = 0;
  private wallTouch = false; private emit: Emit = () => {};
  private cx = 0; private cz = 0;   // circle under test in the wall visitor

  constructor(private world: WorldSim) {}

  kick(dvx: number, dvy: number, dvz: number, dYawRate = 0) {
    const s = this.state; s.vel.x += dvx; s.vel.y += dvy; s.vel.z += dvz; s.yawRate += dYawRate;
    this.gripMul = Math.min(this.gripMul, 0.35);
  }

  teleport(x: number, y: number, z: number, yaw: number, speed = 0) {
    const s = this.state;
    s.pos.x = x; s.pos.z = z; s.yaw = yaw; s.yawRate = 0;
    s.pos.y = this.world.groundAt(x, z, y + 1.5, this.hit) ? this.hit.y : y;
    s.vel.x = -Math.sin(yaw) * speed; s.vel.z = -Math.cos(yaw) * speed; s.vel.y = 0;
    this.pitch = this.roll = this.pitchV = this.rollV = this.leanP = this.leanR = this.leanPV = this.leanRV = 0;
    this.driftDir = this.beta = this.betaV = this.driftDist = this.driftIdle = this.bend = this.wt = 0; this.gripMul = 1; this.deflect = this.deflectYaw = 0; this.accelF = this.accelR = 0;
    this.brakeHeld = this.hbSign = this.onRamp = this.shiftDip = 0; s.rpm = 0.15; for (const w of s.wheels) w.spin = 0;
    s.drifting = false; s.driftTime = 0; s.grounded = true; s.airTime = 0; s.stun = 0; s.boosting = false; this.wasBoost = false;
    this.probe(); this.pitch = Math.atan(this.slopeF); this.roll = Math.atan(this.slopeR);
    this.derive(0);
  }

  step(dt: number, input: DriveInput, boosting: boolean, emit: Emit) {
    this.emit = emit;
    // keep every sub-step shorter than the collision radius so nothing tunnels
    const n = Math.max(1, Math.ceil(this.state.speed * dt / 0.7));
    for (let i = 0; i < n; i++) this.sub(dt / n, input, boosting);
  }

  private sub(dt: number, input: DriveInput, boosting: boolean) {
    const s = this.state, v = s.vel;
    s.stun = Math.max(0, s.stun - dt); this.hitCool -= dt; this.scrapeCool -= dt; this.shiftDip = Math.max(0, this.shiftDip - dt);
    const control = s.stun > 0 ? 0.35 : 1;
    const steer = clamp(input.steer, -1, 1) * control, throttle = clamp(input.throttle, 0, 1) * control, brake = clamp(input.brake, 0, 1);
    s.steer = steer; s.throttle = throttle; s.brake = brake; s.boosting = boosting;

    const sin = Math.sin(s.yaw), cos = Math.cos(s.yaw);
    let vf = -v.x * sin - v.z * cos, vr = v.x * cos - v.z * sin;
    const vf0 = vf, vr0 = vr;
    const ratio = clamp(Math.abs(vf) / T.topSpeed, 0, 1.4);

    if (boosting && !this.wasBoost) vf += T.boostKick * clamp(1 - vf / T.boostSpeed, 0, 1);
    this.wasBoost = boosting;

    if (s.grounded) {
      // ── engine, brakes, drag ──
      const top = boosting ? T.boostSpeed : T.topSpeed;
      let a = 0;
      const gas = boosting ? 1 : throttle;
      if (gas > 0.02 && vf < top) {
        const push = T.accel * gas + (boosting ? T.boostAccel : 0);
        a += push * (1 - Math.pow(Math.max(vf, 0) / top, 1.7)) * (this.shiftDip > 0 ? 0.55 : 1);
      } else if (vf > top) a -= (vf - top) * 0.45;      // long, satisfying run-out after boost
      if (throttle < 0.05 && !boosting && brake < 0.05) a -= Math.sign(vf) * Math.min(T.coast, Math.abs(vf) / dt);
      this.brakeHeld = brake > 0.25 ? this.brakeHeld + dt : 0; const drivingBrake = s.drifting ? brake * lerp(0.35, 0.85, smoothstep(0.2, 0.5, this.brakeHeld)) : brake;  // brake in a drift trims the line, it does not anchor the car
      if (brake > 0.02) {
        if (vf > 0.6) a -= T.brake * drivingBrake;
        else if (vf > -16) a -= T.accel * 0.75 * brake * (1 + vf / 16);
      }
      if (vf < 0 && throttle > 0.05) a += T.brake * 0.8 * throttle;
      if (s.surface === Surface.Grass && vf > 14) a -= T.grassDrag * clamp((vf - 14) / 20, 0, 1) * (boosting ? 0.5 : 1);
      // Streets: hills matter a little but never stall the car. Banks and bluffs: climbing costs its full price.
      this.onRamp = s.surface === Surface.Ramp ? 0.3 : Math.max(0, this.onRamp - dt);
      const steep = this.onRamp > 0 ? 0 : smoothstep(0.2, 0.4, this.slopeF);
      a -= T.gravity * this.slopeF * lerp(0.35, 1.3, steep);
      vf += a * dt;

      // ── steering ──
      this.updateDrift(dt, vf, vr, steer, throttle, brake, input.handbrake, boosting);
      if (s.drifting) { this.beta = wrapAngle(s.yaw - Math.atan2(-v.x, -v.z)) * this.driftDir; if (Math.abs(this.beta) > 1.35) this.endDrift(); }
      if (s.drifting) {
        const speed = Math.hypot(vf, vr), into = -steer * this.driftDir;  // +1 = steering into the slide
        const hb = input.handbrake ? 1 : 0;
        const angTarget = T.driftAngle * (into >= 0 ? 0.42 + 0.58 * into : 0.42 * (1 + into)) * (1 + 0.45 * hb) * (this.driftIdle > 0.3 ? 0 : 1);
        // critically damped follow: smooth catch and release of the tail
        const w = T.driftResponse;
        this.betaV += ((angTarget - this.beta) * w * w - 2 * w * this.betaV) * dt;
        this.beta += this.betaV * dt;
        let bend = T.driftTurn * (into >= 0 ? 0.42 + 0.58 * into : 0.42 + 0.58 * T.driftCounter * into) * clamp(Math.pow(42 / Math.max(speed, 8), 0.55), 0.62, 1.5) * (1 + 0.2 * hb + 0.15 * brake);
        bend = clamp(bend, -T.gripLimit * 1.15 / Math.max(speed, 1), T.gripLimit * 1.15 / Math.max(speed, 1));
        this.bend = damp(this.bend, bend, 14, dt);
        const travel = Math.atan2(-v.x, -v.z) + this.driftDir * this.bend * dt;
        const spd = Math.max(0, speed - (T.driftDrag * (this.beta / Math.max(T.driftAngle, 0.1)) * (boosting ? 0.4 : 1) + T.handbrakeDecel * hb) * dt);
        const yaw = travel + this.driftDir * this.beta;
        s.yawRate = damp(s.yawRate, wrapAngle(yaw - s.yaw) / dt, 60, dt);
        s.yaw = yaw;
        v.x = -Math.sin(travel) * spd; v.z = -Math.cos(travel) * spd;
        this.driftDist += spd * dt; s.driftTime += dt;
      } else {
        this.wt = this.wallTouch ? 0.2 : Math.max(0, this.wt - dt); const av = Math.abs(vf), geo = Math.max(av / TURN_RADIUS, this.wt > 0 && throttle > 0.3 && av < 6 ? 1.4 : 0);
        let rate = Math.min(geo, lerp(T.turnLow, T.turnHigh, Math.pow(clamp((av - 13) / Math.max(T.topSpeed - 13, 1), 0, 1.25), 0.62)));
        rate = Math.min(rate * (1 + 0.3 * brake), T.gripLimit / Math.max(av, 1));
        let grip = T.grip * this.gripMul, resp = Math.abs(steer) > Math.abs(s.yawRate) / Math.max(rate, 0.01) ? T.turnResponse : T.turnReturn;
        if (!input.handbrake) this.hbSign = 0;
        if (input.handbrake && Math.hypot(vf, vr) > 3) {
          const hs = Math.hypot(vf, vr); if (!this.hbSign) this.hbSign = Math.sign(vf || 1);
          rate = T.handbrakeTurn * clamp(hs / 6, 0, 1) * clamp(32 / hs, 0.5, 1); grip = 0.6; resp = 9;
          const f = Math.max(0, 1 - T.handbrakeDecel * dt / Math.max(hs, 0.1)); vf *= f; vr *= f; this.gripMul = 0.25;
        }
        s.yawRate = damp(s.yawRate, -steer * rate * (this.hbSign || Math.sign(vf || 1)), resp, dt);
        if (this.deflect > 0) {                          // wall assist: swing the nose parallel to the wall
          this.deflect -= dt; const d = wrapAngle(this.deflectYaw - s.yaw);
          s.yaw += clamp(d * (1 - Math.exp(-16 * T.wallAssist * dt)), -7 * dt, 7 * dt); s.yawRate *= Math.exp(-10 * dt);
        }
        // sideways velocity bleeds off, limited by the grip budget; part of it returns as forward speed
        const speed0 = Math.hypot(vf, vr);
        const cut = Math.min(Math.abs(vr) * (1 - Math.exp(-grip * dt)), T.gripLimit * 1.35 * this.gripMul * dt + 0.002);
        vr -= Math.sign(vr) * cut;
        if (speed0 > 4 && !input.handbrake) { const f = Math.sqrt(Math.max(0, speed0 * speed0 - vr * vr)); vf = Math.sign(vf || 1) * lerp(Math.abs(vf), f, T.slideKeep); }
        this.gripMul = Math.min(1, this.gripMul + T.driftExit * 0.55 * dt);
        v.x = -vf * sin + vr * cos; v.z = -vf * cos - vr * sin;
        s.yaw += s.yawRate * dt;
      }
    } else {
      // ── airborne ──
      if (boosting && vf < T.boostSpeed) vf += T.boostAccel * 0.5 * dt;
      s.yawRate = damp(s.yawRate, -steer * T.airSteer, 3, dt);
      s.yaw += s.yawRate * dt;
      vr += steer * 5 * dt;                               // a touch of drift in the air to line up landings
      v.x = -vf * sin + vr * cos; v.z = -vf * cos - vr * sin;
    }

    // ── move ──
    s.pos.x += v.x * dt; s.pos.z += v.z * dt;
    this.collideWalls(dt);
    const wasGrounded = s.grounded;
    const known = this.probe();
    const climb = vf * this.slopeF + vr * this.slopeR;    // vertical speed of the ground passing under the car
    if (known) this.ride(dt, climb, wasGrounded); else { s.vel.y = 0; }

    // ── felt acceleration, attitude ──
    const nsin = Math.sin(s.yaw), ncos = Math.cos(s.yaw);
    const nvf = -v.x * nsin - v.z * ncos;
    this.accelF = damp(this.accelF, s.grounded ? (nvf - vf0) / dt : 0, 14, dt);
    this.accelR = damp(this.accelR, s.grounded ? -(Math.hypot(v.x, v.z)) * wrapAngle(Math.atan2(-v.x, -v.z) - Math.atan2(vf0 * sin - vr0 * cos, vf0 * cos + vr0 * sin)) / dt * (s.speed > 3 ? 1 : 0) : 0, 14, dt);
    this.attitude(dt, wasGrounded);
    if (s.drifting && (!s.grounded || s.speed < 11)) this.endDrift();
    this.gearbox(nvf, ratio);
    this.derive(dt, input.handbrake);
  }

  private updateDrift(dt: number, vf: number, vr: number, steer: number, throttle: number, brake: number, handbrake: boolean, boosting: boolean) {
    const s = this.state;
    if (!s.drifting) {
      const tap = brake > 0.25 || handbrake;     // order does not matter: brake then steer, or steer then brake. Feather it to trail-brake
      if (tap && Math.abs(steer) > (this.brakeHeld > 0.35 && !handbrake ? Math.max(T.driftEntry, 0.85) : T.driftEntry) && vf > (handbrake ? 24 : 17)) {
        s.drifting = true; s.driftTime = 0; this.driftDist = 0; this.driftIdle = 0;
        this.driftDir = -Math.sign(steer);
        this.beta = wrapAngle(s.yaw - Math.atan2(-s.vel.x, -s.vel.z)) * this.driftDir;
        this.bend = s.yawRate * this.driftDir; this.betaV = 0.6;  // immediate, visible break-away
        this.deflect = 0; this.emit({ type: 'driftStart' });
      }
      return;
    }
    const into = -steer * this.driftDir;
    // flick: stick clearly to the other side plus brake/handbrake swings the tail across into the opposite slide
    if (into < -T.driftEntry && (brake > 0.25 && this.brakeHeld < 0.35 || handbrake)) {
      this.driftDir = -this.driftDir; this.beta = -this.beta; this.betaV = -this.betaV + 0.6; this.bend = -this.bend; this.driftIdle = 0; return;
    }
    const idle = (into < 0.12 && !handbrake) || (throttle < 0.1 && !boosting && brake < 0.1 && !handbrake);
    this.driftIdle = idle ? this.driftIdle + dt * (into < -0.3 ? 2 : 1) : 0;
    if (this.driftIdle > 0.3 && this.beta < 0.16) this.endDrift();
  }

  private endDrift() {
    const s = this.state; if (!s.drifting) return;
    s.drifting = false; this.gripMul = 0.3;
    s.yawRate = clamp(s.yawRate, -T.turnLow, T.turnLow);
    this.emit({ type: 'driftEnd', time: s.driftTime, distance: this.driftDist }); s.driftTime = 0;
  }

  /** Samples the ground under the four wheels. */
  private probe(): boolean {
    const s = this.state, sin = Math.sin(s.yaw), cos = Math.cos(s.yaw), hb = CAR.wheelBase / 2, ht = CAR.track / 2;
    let sum = 0, n = 0, f = 0, r = 0;
    for (let i = 0; i < 4; i++) {
      const fo = i < 2 ? hb : -hb, ri = i % 2 ? ht : -ht, w = s.wheels[i];
      w.x = s.pos.x - sin * fo + cos * ri; w.z = s.pos.z - cos * fo - sin * ri;
      const ref = s.pos.y + STEP_UP + Math.max(0, fo * this.slopeF);
      if (this.world.groundAt(w.x, w.z, ref, this.hit)) {
        w.y = this.hit.y; w.surface = this.hit.surface; sum += w.y; n++; f += i < 2 ? w.y : -w.y; r += i % 2 ? w.y : -w.y;
      }
    }
    if (n < 4) return false;
    this.gy = sum / 4;
    // one wheel over an edge (kerb, deck side, ramp lip) must not read as a cliff: clamp to drivable grades
    this.slopeF = clamp(f / 2 / CAR.wheelBase, -0.55, 0.55); this.slopeR = clamp(r / 2 / CAR.track, -0.45, 0.45);
    if (this.world.groundAt(s.pos.x, s.pos.z, s.pos.y + STEP_UP, this.hitB)) s.surface = this.hitB.surface;
    return true;
  }

  private ride(dt: number, climb: number, wasGrounded: boolean) {
    const s = this.state, v = s.vel, w = 2 * Math.PI * T.springFreq, k = w * w, c = 2 * T.springDamp * w;
    const gap = s.pos.y - this.gy;
    if (wasGrounded || gap < 0.02) {
      const rel = v.y - climb;
      if (!wasGrounded) {
        const impact = Math.max(0, -rel);
        if (s.airTime > 0.22) {
          const clean = 1 - clamp(Math.abs(this.pitch - Math.atan(this.slopeF)) * 1.6 + Math.abs(this.roll) * 1.5, 0, 1);
          this.emit({ type: 'land', impact, airTime: s.airTime, clean });
          this.leanPV -= clamp(impact * 0.05, 0, 0.9);
        }
        s.grounded = true; s.airTime = 0; this.gripMul = Math.min(this.gripMul, 0.45);
      }
      if (gap > DROOP) { this.takeoff(); }
      else {
        // spring + damper around ride height, plus downforce that keeps the car glued over small crests
        const glue = gap > 0 ? T.gravity * (0.4 + 0.5 * clamp(s.speed / T.topSpeed, 0, 1)) * smoothstep(0, 0.06, gap) : 0;
        const lift = Math.max(0, T.gravity - k * gap - c * rel);
        v.y += (lift - T.gravity - glue) * dt;
        s.pos.y += v.y * dt;
        if (s.pos.y < this.gy - BUMP) { s.pos.y = this.gy - BUMP; v.y = Math.max(v.y, climb); }
      }
    }
    if (!s.grounded) {
      v.y -= T.gravity * dt; s.pos.y += v.y * dt; s.airTime += dt;
      if (s.pos.y < this.gy - BUMP) { s.pos.y = this.gy - BUMP; }
    }
  }
  private takeoff() {
    const s = this.state;
    if (this.onRamp <= 0) s.vel.y = Math.min(s.vel.y, NATURAL_LAUNCH);     // only built ramps throw the car high
    s.grounded = false; s.airTime = 0; this.emit({ type: 'takeoff', speed: s.speed });
  }

  private attitude(dt: number, wasGrounded: boolean) {
    const s = this.state;
    const w = 2 * Math.PI * T.springFreq;
    if (s.grounded) {
      const wp = w * 1.6, z = 0.85;
      this.pitchV += ((Math.atan(this.slopeF) - this.pitch) * wp * wp - 2 * z * wp * this.pitchV) * dt;
      this.rollV += ((Math.atan(this.slopeR) - this.roll) * wp * wp - 2 * z * wp * this.rollV) * dt;
    } else {
      if (wasGrounded) { this.pitchV = clamp(this.pitchV, -0.5, 0.5); this.rollV *= 0.3; }
      // the nose gently follows the arc so that landings are flat; roll levels out
      const hs = Math.hypot(s.vel.x, s.vel.z), fall = s.pos.y - this.gy, vd = -s.vel.y, tti = (-vd + Math.sqrt(Math.max(0, vd * vd + 2 * T.gravity * Math.max(fall, 0)))) / T.gravity,
        arc = lerp(Math.atan(this.slopeF), clamp(Math.atan2(s.vel.y, Math.max(hs, 6)) * 0.6, -0.35, 0.5), smoothstep(0.15, 0.75, tti));
      this.pitchV += ((arc - this.pitch) * 36 - 11 * this.pitchV) * dt;
      this.rollV += (-this.roll * 10 - 5 * this.rollV) * dt;
    }
    this.pitch += this.pitchV * dt; this.roll += this.rollV * dt;
    const wl = w * 0.8, zl = T.springDamp * 0.85;
    const pT = clamp(this.accelF * 0.0021 * T.bodyPitch, -0.13, 0.1), rT = clamp(this.accelR * 0.0024 * T.bodyRoll, -0.16, 0.16);
    this.leanPV += ((pT - this.leanP) * wl * wl - 2 * zl * wl * this.leanPV) * dt;
    this.leanRV += ((rT - this.leanR) * wl * wl - 2 * zl * wl * this.leanRV) * dt;
    this.leanP += this.leanPV * dt; this.leanR += this.leanRV * dt;
  }

  private gearbox(vf: number, ratio: number) {
    const s = this.state, r = Math.abs(vf) / T.topSpeed;
    let g = s.gear;
    if (vf < -0.5) g = 0; else {
      if (g < 1) g = 1;
      while (g < 6 && r > GEAR_TOP[g - 1]) g++;
      while (g > 1 && r < GEAR_TOP[g - 2] * 0.88) g--;
    }
    if (g !== s.gear) { if (g > s.gear && s.gear > 0) this.shiftDip = 0.09; s.gear = g; this.emit({ type: 'gearShift', gear: g }); }
    const lo = g > 1 ? GEAR_TOP[g - 2] * 0.62 : 0, hi = GEAR_TOP[Math.max(g, 1) - 1];
    const target = clamp((r - lo) / (hi - lo), 0, 1.12) * 0.88 + 0.12;
    const spin = s.grounded ? 0 : s.throttle * 0.2;
    s.rpm = lerp(s.rpm, clamp(target + spin, 0.08, 1.15), 0.16);
    void ratio;
  }

  /** Everything the views read, computed from the integrated state. */
  private derive(dt: number, handbrake = false) {
    const s = this.state, v = s.vel, sin = Math.sin(s.yaw), cos = Math.cos(s.yaw);
    s.yaw = wrapAngle(s.yaw);
    const vf = -v.x * sin - v.z * cos, vr = v.x * cos - v.z * sin;
    s.forwardSpeed = vf; s.speed = Math.hypot(vf, vr);     // over the ground, so the speedometer does not jump on landing
    s.slipAngle = Math.hypot(vf, vr) > 3 ? Math.atan2(vr, Math.abs(vf)) : 0;
    // yaw · pitch · roll
    const p = (this.pitch + this.leanP) / 2, r = (this.roll + this.leanR) / 2, y = s.yaw / 2;
    const cy = Math.cos(y), sy = Math.sin(y), cp = Math.cos(p), sp = Math.sin(p), cr = Math.cos(r), sr = Math.sin(r);
    s.quat.w = cy * cp * cr + sy * sp * sr; s.quat.x = cy * sp * cr + sy * cp * sr;
    s.quat.y = sy * cp * cr - cy * sp * sr; s.quat.z = cy * cp * sr - sy * sp * cr;
    const tp = Math.tan(this.pitch + this.leanP), tr = Math.tan(this.roll + this.leanR);
    const steerVis = s.drifting ? clamp(-this.driftDir * this.beta * 0.7 - s.steer * 0.25, -0.6, 0.6) : -s.steer * lerp(0.55, 0.16, clamp(s.speed / 60, 0, 1));
    const spinning = s.grounded && s.throttle > 0.85 && vf < 15 && vf > -1 ? 0.75 * (1 - vf / 17) : 0;
    for (let i = 0; i < 4; i++) {
      const w = s.wheels[i], front = i < 2, body = s.pos.y + tp * (front ? 1 : -1) * CAR.wheelBase / 2 + tr * (i % 2 ? 1 : -1) * CAR.track / 2;
      w.comp = clamp(w.y - body, -0.16, 0.13); w.contact = s.grounded && w.y - body > -0.22;
      w.steer = front ? steerVis : 0;
      const locked = !front && handbrake && Math.abs(vf) > 2;
      w.spin += (locked ? 0 : (vf + (front ? 0 : spinning * 25)) / CAR.wheelRadius) * dt;
      const lat = Math.abs(vr + (front ? -1 : 1) * s.yawRate * 0.6);
      const sl = clamp((lat - 2.6) / 8, 0, 1) * (front ? 0.55 : 1);
      w.slip = w.contact ? Math.max(sl, front ? 0 : spinning, locked ? 0.8 : 0, s.brake > 0.7 && vf > 12 && !s.drifting ? 0.35 * s.brake : 0) : 0;
    }
  }

  // ── walls ──
  private collideWalls(dt: number) {
    const s = this.state; this.wallTouch = false;
    for (let pass = 0; pass < 2; pass++) {
      for (const o of CIRCLES) {
        this.cx = s.pos.x - Math.sin(s.yaw) * o; this.cz = s.pos.z - Math.cos(s.yaw) * o;
        const R = CAR.halfWidth;
        this.world.wallsNear(this.cx - R, this.cz - R, this.cx + R, this.cz + R, this.onWall);
      }
      if (!this.wallTouch) return;
    }
    // rubbing along a wall costs a little speed all the time
    const v = s.vel, sp = Math.hypot(v.x, v.z), f = Math.max(0, 1 - 5 * dt / Math.max(sp, 5)); v.x *= f; v.z *= f;
  }

  private onWall = (w: Wall) => {
    const s = this.state, v = s.vel;
    if (w.y1 < s.pos.y + 0.35 || w.y0 > s.pos.y + 1.2) return;
    const dx = w.bx - w.ax, dz = w.bz - w.az, L = dx * dx + dz * dz;
    const raw = L > 0 ? ((this.cx - w.ax) * dx + (this.cz - w.az) * dz) / L : 0, t = clamp(raw, 0, 1);
    let nx = this.cx - (w.ax + dx * t), nz = this.cz - (w.az + dz * t); const d = Math.hypot(nx, nz);
    // Corners count only when hit fairly squarely. Otherwise every small notch in a rail or facade would stop a car
    // that is just sliding along it; the flat of the next piece moves the car over instead.
    const corner = raw < 0 || raw > 1, R = corner ? CORNER_R : CAR.halfWidth;
    if (d >= R) return;
    let deep = R - d;
    if (d > 1e-4) { nx /= d; nz /= d; } else { const l = Math.sqrt(L) || 1; nx = -dz / l; nz = dx / l; if (nx * v.x + nz * v.z > 0) { nx = -nx; nz = -nz; } }
    if (corner && w.kind === WallKind.Barrier && (w.ends ?? 0) & (raw < 0 ? 1 : 2)) {
      // the bare end of a guard rail: slip past on the nearer side instead of being speared by it
      const sp = Math.hypot(v.x, v.z);
      if (sp > 4) { const rx = -v.z / sp, rz = v.x / sp, side = nx * rx + nz * rz >= 0 ? 1 : -1; nx = rx * side; nz = rz * side; v.x *= 0.985; v.z *= 0.985; }
    }
    // The far side of a building's wall is indoors: a car that rolled off the roof edge is moved out, never in.
    if (w.solid && !corner) { const l = Math.sqrt(L), ox = -dz / l, oz = dx / l; if (nx * ox + nz * oz < 0) { nx = ox; nz = oz; deep = R + d; } }
    const push = Math.min(deep, 0.05 + deep * 0.25); s.pos.x += nx * push; s.pos.z += nz * push; this.cx += nx * push; this.cz += nz * push;
    this.wallTouch = true;
    const vn = v.x * nx + v.z * nz; if (vn >= 0) return;
    const impact = -vn, sp = Math.hypot(v.x, v.z), head = impact / Math.max(sp, 0.1);
    v.x += nx * impact * (1 + T.wallBounce); v.z += nz * impact * (1 + T.wallBounce);
    // the squarer the hit, the more of the remaining speed is lost
    const keep = 1 - T.wallScrub * smoothstep(0.2, 0.85, head); v.x *= keep; v.z *= keep;
    const tx = v.x, tz = v.z, tl = Math.hypot(tx, tz);
    if (head < 0.8 && tl > 6 && impact > 0.8 && s.forwardSpeed > 0) { this.deflectYaw = Math.atan2(-tx, -tz); this.deflect = 0.3; }
    this.gripMul = Math.min(this.gripMul, 0.12);   // or the tyres would steer the car straight back into the wall
    const x = this.cx - nx * R, z = this.cz - nz * R, y = s.pos.y + 0.5;
    if (impact > 3.5 && this.hitCool <= 0) {
      this.hitCool = 0.15; this.emit({ type: 'wallHit', x, y, z, impact, scrape: false });
      if (impact > 9 && s.drifting) this.endDrift();
      if (impact > 22 && head > 0.7) { s.stun = 0.45; s.yawRate *= 0.3; }
    } else if (sp > 6 && this.scrapeCool <= 0) { this.scrapeCool = 0.05; this.emit({ type: 'wallHit', x, y, z, impact, scrape: true }); }
  };
}
