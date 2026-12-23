import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { curve, deadzone, emptyPad, keySteer, keySteerLimit, radialDeadzone, readPad, Repeater, stickSteer, trigger } from '../src/input/pure';
import { GameInput } from '../src/input/input';

const DT = 1 / 60;

describe('stick shaping', () => {
  it('is zero inside the dead zone, continuous at its edge, full lock at 0.95', () => {
    expect(deadzone(0.119)).toBe(0);
    expect(deadzone(0.125)).toBeLessThan(0.01);
    expect(deadzone(0.95)).toBe(1); expect(deadzone(1)).toBe(1); expect(deadzone(-1)).toBe(-1);
    expect(deadzone(NaN)).toBe(0);
  });
  it('is odd, monotonic, and gentler than linear near centre', () => {
    let last = -1.1;
    for (let v = -1; v <= 1; v += 0.01) { const s = stickSteer(v); expect(s).toBeGreaterThanOrEqual(last - 1e-9); expect(s).toBeCloseTo(-stickSteer(-v), 9); last = s; }
    expect(stickSteer(0.4)).toBeLessThan(deadzone(0.4) * 0.65);
    expect(curve(-0.25)).toBeCloseTo(-0.125, 9);
  });
  it('radial dead zone keeps direction', () => {
    const o = radialDeadzone(0.5, -0.5, { x: 0, y: 0 });
    expect(o.x).toBeCloseTo(-o.y, 9); expect(Math.hypot(o.x, o.y)).toBeLessThan(0.71);
    radialDeadzone(0.05, 0.05, o); expect(o).toEqual({ x: 0, y: 0 });
  });
});

describe('keyboard steering', () => {
  const run = (cur: number, dir: number, secs: number, speed: number) => { for (let t = 0; t < secs - 1e-9; t += DT) cur = keySteer(cur, dir, DT, speed); return cur; };
  it('a tap at speed is a nudge, holding reaches the limit', () => {
    expect(run(0, 1, 0.05, 75)).toBeLessThan(0.25);
    expect(run(0, 1, 0.2, 10)).toBe(1);
    expect(run(0, -1, 1, 85)).toBeCloseTo(-keySteerLimit(85), 9);
    expect(keySteerLimit(85)).toBeLessThan(keySteerLimit(20));
  });
  it('centres faster than it turns in, without overshoot', () => {
    let up = 0, t1 = 0; while (up < 0.5) { up = keySteer(up, 1, DT, 60); t1 += DT; }
    let dn = 0.5, t2 = 0; while (dn > 0) { dn = keySteer(dn, 0, DT, 60); t2 += DT; }
    expect(t2).toBeLessThan(t1); expect(dn).toBe(0);
  });
  it('swapping direction crosses zero on the next frame', () => expect(keySteer(0.8, -1, DT, 60)).toBeLessThan(0));
  it('gives the same result at 30 and 120 fps', () => {
    let a = 0, b = 0; for (let i = 0; i < 6; i++) a = keySteer(a, 1, 1 / 30, 60); for (let i = 0; i < 24; i++) b = keySteer(b, 1, 1 / 120, 60);
    expect(a).toBeCloseTo(b, 6);
  });
});

it('Repeater fires once, waits, then repeats', () => {
  const r = new Repeater(0.4, 0.1), hits: number[] = [];
  for (let i = 0; i < 60; i++) if (r.update(true, 0.0125)) hits.push(i * 0.0125);
  expect(hits[0]).toBe(0); expect(hits[1]).toBeGreaterThanOrEqual(0.39); expect(hits.length).toBe(5);
  r.update(false, 0.01); expect(r.update(true, 0.01)).toBe(true);
});

// ── A fake pad and just enough browser to run GameInput ──
const pad = (over: { axes?: number[]; down?: Record<number, number>; mapping?: string; id?: string; n?: number; index?: number } = {}) => ({
  id: over.id ?? 'Xbox', index: over.index ?? 0, connected: true, mapping: over.mapping ?? 'standard', axes: over.axes ?? [0, 0, 0, 0],
  buttons: Array.from({ length: over.n ?? 17 }, (_, i) => ({ value: over.down?.[i] ?? 0, pressed: (over.down?.[i] ?? 0) > 0.5, touched: false })),
  vibrationActuator: { playEffect: vi.fn(() => Promise.reject(new Error('nope'))) },
});

describe('gamepad layouts', () => {
  const memo = () => ({ lt: false, rt: false });
  it('standard', () => {
    const s = readPad(pad({ axes: [0.5, 0, 0, -1], down: { 7: 1, 6: 0.02, 5: 1, 12: 1 } }), memo(), emptyPad());
    expect(s).toMatchObject({ lx: 0.5, ry: -1, rt: 1, lt: 0, rb: true, up: true, lb: false });
    expect(trigger(0.5)).toBeCloseTo(0.511, 2);
  });
  it('evdev axis triggers: untouched 0 is not half throttle, -1 is released, 1 is floored', () => {
    const m = memo(), g = (lt: number, rt: number, hy = 0) => pad({ mapping: '', n: 11, axes: [0, 0, lt, 0, 0, rt, 0, hy], down: { 7: 1 } });
    expect(readPad(g(0, 0), m, emptyPad())).toMatchObject({ lt: 0, rt: 0, start: true });
    expect(readPad(g(-1, 1, -1), m, emptyPad())).toMatchObject({ lt: 0, rt: 1, up: true });
    expect(readPad(g(-1, 0), m, emptyPad()).rt).toBeCloseTo(trigger(0.5), 9);
  });
  it('raw HID hat on axis 9', () => {
    const g = (h: number) => readPad(pad({ mapping: '', n: 14, axes: [0, 0, 0, -1, -1, 0, 0, 0, 0, h] }), memo(), emptyPad());
    expect(g(-1)).toMatchObject({ up: true, down: false, left: false, right: false });
    expect(g(1 / 7)).toMatchObject({ up: false, down: true, left: false, right: false });
    expect(g(5 / 7)).toMatchObject({ left: true, up: false });
    expect(g(9 / 7)).toMatchObject({ up: false, down: false, left: false, right: false });
  });
});

describe('GameInput', () => {
  let pads: unknown[]; let win: EventTarget; let activeElement: unknown; let input: GameInput;
  const key = (type: string, code: string, extra = {}) => { const e = new Event(type, { cancelable: true }); Object.assign(e, { code, key: code, repeat: false, ...extra }); win.dispatchEvent(e); return e; };
  const make = () => new GameInput(new EventTarget() as unknown as HTMLElement);
  const poll = (speed = 0) => input.poll(DT, speed);
  beforeEach(() => {
    pads = []; win = new EventTarget(); activeElement = null;
    const doc = Object.assign(new EventTarget(), { hidden: false, body: {} }); Object.defineProperty(doc, 'activeElement', { get: () => activeElement });
    vi.stubGlobal('window', win); vi.stubGlobal('document', doc); vi.stubGlobal('navigator', { getGamepads: () => pads });
    input = make();
  });
  afterEach(() => vi.unstubAllGlobals());

  it('drives from the gamepad, and buttons are edge triggered', () => {
    pads = [pad({ axes: [-1, 0, 0, 0], down: { 7: 1, 0: 1, 2: 1 } })];
    let r = poll(); expect(r.device).toBe('gamepad'); expect(r.drive).toEqual({ steer: -1, throttle: 1, brake: 0, handbrake: true, boost: true });
    expect(r.ui.confirm).toBe(true); r = poll(); expect(r.ui.confirm).toBe(false); expect(r.drive.boost).toBe(true);
    pads = [pad({ down: { 1: 1, 8: 1, 9: 1, 3: 1, 12: 1, 4: 1 } })];
    r = poll(); expect(r.ui).toMatchObject({ back: true, cancel: true, reset: true, start: true, nextCamera: true, toggleMap: true, up: true, lookBack: true, confirm: false });
    r = poll(); expect(r.ui).toMatchObject({ back: false, reset: false, toggleMap: false, lookBack: true });
  });
  it('uses the pad touched last and ignores one with a stuck axis', () => {
    const stuck = pad({ id: 'wheel', index: 0, axes: [-1, -1, -1, -1] });
    pads = [stuck, pad({ id: 'A', index: 1 }), pad({ id: 'B', index: 2 })]; poll(); expect(input.padName).toBe('');
    pads = [stuck, pad({ id: 'A', index: 1, down: { 7: 1 } }), pad({ id: 'B', index: 2 })]; poll(); expect(input.padName).toBe('A');
    pads = [stuck, pad({ id: 'A', index: 1 }), pad({ id: 'B', index: 2, axes: [0.9, 0, 0, 0] })]; const r = poll(); expect(input.padName).toBe('B'); expect(r.drive.steer).toBeGreaterThan(0.8);
  });
  it('switches device both ways; T in passing does not take the wheel from a pad player', () => {
    pads = [pad({ down: { 7: 1 } })]; expect(poll().device).toBe('gamepad');
    key('keydown', 'KeyT'); let r = poll(); expect(r.ui.toggleTuning).toBe(true); expect(r.device).toBe('gamepad'); expect(r.drive.throttle).toBe(1);
    pads = [pad()]; key('keydown', 'ArrowLeft'); r = poll(); expect(r.device).toBe('keyboard'); expect(r.drive.steer).toBeLessThan(0);
    pads = [pad({ axes: [0.05, 0, 0, 0] })]; expect(poll().device).toBe('keyboard');
    key('keyup', 'ArrowLeft'); pads = [pad({ axes: [0.8, 0, 0, 0] })]; expect(poll().device).toBe('gamepad');
  });
  it('unplugging the pad in use releases everything', () => {
    pads = [pad({ down: { 7: 1 } })]; poll(); pads = [null];
    const r = poll(); expect(r.device).toBe('keyboard'); expect(r.drive.throttle).toBe(0);
  });
  it('keyboard: last direction wins, short taps register, blur releases, scrolling is prevented', () => {
    expect(key('keydown', 'ArrowUp').defaultPrevented).toBe(true); key('keydown', 'KeyA'); key('keydown', 'KeyD');
    let r = poll(); expect(r.drive.throttle).toBe(1); expect(r.drive.steer).toBeGreaterThan(0);
    win.dispatchEvent(new Event('blur')); r = poll(); expect(r.drive.throttle).toBe(0);
    key('keydown', 'Escape'); key('keyup', 'Escape'); r = poll(); expect(r.ui).toMatchObject({ start: true, back: true, cancel: true }); expect(poll().ui.start).toBe(false);
    expect(key('keydown', 'KeyR', { ctrlKey: true }).defaultPrevented).toBe(false); expect(poll().ui.reset).toBe(false);
  });
  it('focused fields keep their keys', () => {
    activeElement = { tagName: 'INPUT', type: 'number', closest: () => null }; key('keydown', 'KeyT'); key('keydown', 'ArrowLeft');
    let r = poll(); expect(r.ui.toggleTuning).toBe(false); expect(r.drive.steer).toBe(0);
    activeElement = { tagName: 'INPUT', type: 'range', closest: () => null };
    expect(key('keydown', 'ArrowLeft').defaultPrevented).toBe(false); key('keydown', 'KeyT'); r = poll(); expect(r.drive.steer).toBe(0); expect(r.ui.toggleTuning).toBe(true);
  });
  it('reports a blocked gamepad API and recovers', () => {
    vi.stubGlobal('navigator', { getGamepads: () => { throw new DOMException('blocked', 'SecurityError'); } });
    poll(); expect(input.gamepadBlocked).toBe(true);
    vi.stubGlobal('navigator', {}); input = make(); poll(); expect(input.gamepadBlocked).toBe(true);
    vi.stubGlobal('navigator', { getGamepads: () => pads }); input = make(); poll(); expect(input.gamepadBlocked).toBe(false);
  });
  it('rumble: only on a pad, rate limited, strong beats weak, rejection is swallowed', async () => {
    input.rumble(1, 1, 100); const g = pad({ down: { 0: 1 } }); pads = [g]; poll();
    for (let i = 0; i < 10; i++) input.rumble(0.3, 0.2, 100);
    expect(g.vibrationActuator.playEffect).toHaveBeenCalledTimes(1);
    input.rumble(1, 1, 300); input.rumble(0.2, 0.2, 50); expect(g.vibrationActuator.playEffect).toHaveBeenCalledTimes(2);
    await new Promise(r => setTimeout(r, 5));
  });
});
