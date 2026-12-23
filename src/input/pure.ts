/** Input maths with no DOM access, so tests can run it directly. */
import { clamp, lerp, smoothstep } from '../core/math';

/** Axial dead zone, rescaled so output starts at 0 on the edge of the zone and reaches 1 at `full`. */
export function deadzone(v: number, dead = 0.12, full = 0.95): number {
  const a = Math.abs(v);
  if (!(a > dead)) return 0; // also catches NaN
  return Math.sign(v) * Math.min(1, (a - dead) / (full - dead));
}
/** Radial version for two-axis sticks (camera look): direction is preserved. */
export function radialDeadzone(x: number, y: number, out: { x: number; y: number }, dead = 0.14, full = 0.95) {
  const m = Math.hypot(x, y);
  if (!(m > dead)) { out.x = 0; out.y = 0; return out; }
  const k = Math.min(1, (m - dead) / (full - dead)) / m;
  out.x = x * k; out.y = y * k; return out;
}
/** Small stick movements give proportionally less steering: calm on the highway, full lock still at the edge. */
export const curve = (v: number, exp = 1.5) => Math.sign(v) * Math.pow(Math.abs(v), exp);
export const stickSteer = (raw: number) => curve(deadzone(raw));
export const trigger = (raw: number) => clamp((raw - 0.04) / 0.9, 0, 1);

/** Most steering a held key asks for. Full lock at 80 m/s from an on/off key is unmanageable. */
export const keySteerLimit = (speed: number) => lerp(1, 0.8, smoothstep(25, 80, Math.abs(speed)));

/**
 * Turns on/off keys into something like a thumbstick: a tap is a nudge, holding builds up, letting go
 * centres faster than it went in, and swapping direction does not wait to unwind the old side.
 */
export function keySteer(cur: number, dir: number, dt: number, speed: number): number {
  const f = smoothstep(8, 75, Math.abs(speed));
  const target = Math.sign(dir) * keySteerLimit(speed);
  if (target !== 0 && cur * target < 0) cur = 0;
  const rate = target === 0 || Math.abs(cur) > Math.abs(target) ? lerp(11, 7.5, f) : lerp(7.5, 3.4, f);
  return cur + clamp(target - cur, -rate * dt, rate * dt);
}

/** Fires on press, then repeats while held. For menus. */
export class Repeater {
  private t = -1;
  constructor(private delay = 0.42, private every = 0.12) {}
  update(held: boolean, dt: number): boolean {
    if (!held) { this.t = -1; return false; }
    if (this.t < 0) { this.t = 0; return true; }
    const before = this.t; this.t += dt;
    if (this.t < this.delay) return false;
    return before < this.delay || Math.floor((this.t - this.delay) / this.every) > Math.floor((before - this.delay) / this.every);
  }
}

// ── Gamepad layouts ──

export interface PadLike { readonly mapping: string; readonly id: string; readonly axes: readonly number[]; readonly buttons: readonly { readonly pressed: boolean; readonly value: number }[] }

export interface PadState {
  lx: number; ly: number; rx: number; ry: number; lt: number; rt: number;
  a: boolean; b: boolean; x: boolean; y: boolean; lb: boolean; rb: boolean; back: boolean; start: boolean; /** right stick click */ r3: boolean;
  up: boolean; down: boolean; left: boolean; right: boolean;
}
export const emptyPad = (): PadState => ({ lx: 0, ly: 0, rx: 0, ry: 0, lt: 0, rt: 0, a: false, b: false, x: false, y: false, lb: false, rb: false, back: false, start: false, r3: false, up: false, down: false, left: false, right: false });

/** Trigger axes rest at -1 but browsers report 0 until the first movement, so ignore them until they have moved. */
export interface TriggerMemo { lt: boolean; rt: boolean }

const btn = (p: PadLike, i: number) => { const b = p.buttons[i]; return !!b && (b.pressed || b.value > 0.5); };
const ax = (p: PadLike, i: number) => { const v = p.axes[i]; return v !== undefined && Number.isFinite(v) ? v : 0; };

export function readPad(p: PadLike, memo: TriggerMemo, o: PadState): PadState {
  o.lx = ax(p, 0); o.ly = ax(p, 1);
  o.a = btn(p, 0); o.b = btn(p, 1); o.lb = btn(p, 4); o.rb = btn(p, 5);
  const n = p.axes.length;
  if (p.mapping === 'standard' || n < 6) {
    o.x = btn(p, 2); o.y = btn(p, 3);
    o.rx = ax(p, 2); o.ry = ax(p, 3);
    o.lt = trigger(value(p, 6)); o.rt = trigger(value(p, 7));
    o.back = btn(p, 8); o.start = btn(p, 9); o.r3 = btn(p, 11);
    o.up = btn(p, 12); o.down = btn(p, 13); o.left = btn(p, 14); o.right = btn(p, 15);
    return o;
  }
  // Raw HID order (10 axes, hat on axis 9) or Linux evdev order (6-8 axes, hat on 6/7).
  const hid = n >= 10, li = hid ? 3 : 2, ri = hid ? 4 : 5;
  o.rx = ax(p, hid ? 2 : 3); o.ry = ax(p, hid ? 5 : 4);
  const l = ax(p, li), r = ax(p, ri);
  if (l !== 0) memo.lt = true; if (r !== 0) memo.rt = true;
  o.lt = memo.lt ? trigger((l + 1) / 2) : 0; o.rt = memo.rt ? trigger((r + 1) / 2) : 0;
  // PlayStation pads carry the triggers as buttons 6/7 as well, which pushes Share/Options to 8/9.
  const sony = /054c|playstation|dualshock|dualsense/i.test(p.id);
  const longLayout = sony || p.buttons.length > 11;
  if (sony && hid) { o.x = btn(p, 0); o.a = btn(p, 1); o.b = btn(p, 2); o.y = btn(p, 3); }
  else if (sony) { o.y = btn(p, 2); o.x = btn(p, 3); }
  else { o.x = btn(p, 2); o.y = btn(p, 3); }
  o.back = btn(p, longLayout ? 8 : 6); o.start = btn(p, longLayout ? 9 : 7); o.r3 = btn(p, longLayout ? 11 : 10);
  if (hid) {
    // One axis encodes eight directions clockwise from up (-1) in steps of 2/7; anything above 1 is centred.
    const h = ax(p, 9), d = h > 1.05 || h === 0 ? -1 : Math.round((h + 1) * 3.5);
    o.up = d === 7 || d === 0 || d === 1; o.right = d >= 1 && d <= 3; o.down = d >= 3 && d <= 5; o.left = d >= 5 && d <= 7;
  } else {
    const hx = ax(p, 6), hy = ax(p, 7);
    o.left = hx < -0.5; o.right = hx > 0.5; o.up = hy < -0.5; o.down = hy > 0.5;
  }
  return o;
}
function value(p: PadLike, i: number) { const b = p.buttons[i]; return b ? Math.max(b.value, b.pressed && b.value === 0 ? 1 : 0) : 0; }
