import { beforeEach, describe, expect, it } from 'vitest';
import { CAR, Surface, type CarState, type GameEvent, type GroundHit, type PlayerCar, type RampDef, type StuntLayout, type Wall, type WorldSim } from '../src/contracts';
import { StuntSystem, StuntWorld, rampLaunch, rampRise, rampSlope, setStuntStorage } from '../src/sim/stunts';
import { Vehicle } from '../src/sim/vehicle';
import { TestWorld } from '../src/sim/testWorld';
import { quatIdentity, v3 } from '../src/core/math';

const DT = 1 / 120;
const base = new TestWorld();
const hit = (): GroundHit => ({ y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road });
const layout = (l: Partial<StuntLayout>): StuntLayout => ({ ramps: [], gates: [], billboards: [], ...l });
const FLAT: RampDef = { x: 10, y: 0, z: 20, yaw: 0.7, length: 14, width: 7, height: 2.5, name: 'Flat one' };
const HILL: RampDef = { ...FLAT, x: 0, z: 330, y: base.h(0, 330), yaw: Math.PI, name: 'Hill one' }; // climbs a slope
const at = (d: RampDef, s: number, u = 0) => { const fx = -Math.sin(d.yaw), fz = -Math.cos(d.yaw); return [d.x + fx * s - fz * u, d.z + fz * s + fx * u] as const; };

class FakeCar implements PlayerCar {
  state: CarState;
  constructor(x: number, y: number, z: number, yaw: number, speed: number, vy = 0) {
    this.state = { pos: v3(x, y, z), vel: v3(-Math.sin(yaw) * speed, vy, -Math.cos(yaw) * speed), quat: quatIdentity(), yaw, yawRate: 0, speed, forwardSpeed: speed, slipAngle: 0, drifting: false, driftTime: 0, grounded: true, airTime: 0, boosting: false, throttle: 1, brake: 0, steer: 0, gear: 1, rpm: 0, surface: Surface.Road, wheels: [], stun: 0 };
  }
  kick(x: number, y: number, z: number) { const v = this.state.vel; v.x += x; v.y += y; v.z += z; this.state.speed = Math.hypot(v.x, v.y, v.z); }
  teleport(x: number, y: number, z: number) { Object.assign(this.state.pos, { x, y, z }); }
  glide() { const { pos: p, vel: v } = this.state; p.x += v.x * DT; p.y += v.y * DT; p.z += v.z * DT; }
  /** minimal ground follower: rides the surface, flies when it falls away */
  drive(w: WorldSim, g = 21) {
    const s = this.state, p = s.pos, v = s.vel, h = hit(), oldY = p.y;
    if (!s.grounded) v.y -= g * DT;
    this.glide(); w.groundAt(p.x, p.z, Math.max(p.y, oldY) + 1.2, h);
    if (s.grounded ? p.y - h.y < 0.25 : p.y <= h.y) { p.y = h.y; v.y = -(v.x * h.nx + v.z * h.nz) / h.ny; s.grounded = true; s.airTime = 0; }
    else { s.grounded = false; s.airTime += DT; }
    s.speed = Math.hypot(v.x, v.y, v.z);
  }
}
beforeEach(() => setStuntStorage(null));

describe('ramp shape', () => {
  it('starts tangent, ends at full height, never jumps', () => {
    expect(rampRise(FLAT, 0)).toBe(0); expect(rampSlope(FLAT, 0)).toBe(0);
    expect(rampRise(FLAT, FLAT.length)).toBeCloseTo(FLAT.height, 9);
    let slope = 0;
    for (let s = 0.05; s <= FLAT.length; s += 0.05) {
      expect((rampRise(FLAT, s) - rampRise(FLAT, s - 0.05)) / 0.05).toBeCloseTo(rampSlope(FLAT, s - 0.025), 2);
      expect(rampSlope(FLAT, s)).toBeGreaterThanOrEqual(slope - 1e-9); slope = rampSlope(FLAT, s);
    }
    expect(slope).toBeGreaterThan(FLAT.height / FLAT.length); // lip steeper than the average
  });
  for (const d of [FLAT, HILL]) it(`${d.name}: surface is continuous and the normal matches the height field`, () => {
    const w = new StuntWorld(base, layout({ ramps: [d] })), h = hit(), a = hit(), b = hit(), g = hit();
    let last = NaN, stepMax = 0;
    for (let s = -3; s < d.length; s += 0.1) {
      const [x, z] = at(d, s, 1.3); w.groundAt(x, z, 50, h); base.groundAt(x, z, 50, g);
      expect(h.y - g.y).toBeCloseTo(rampRise(d, s), 6);
      if (!Number.isNaN(last)) stepMax = Math.max(stepMax, Math.abs(h.y - last)); last = h.y;
      if (s > 0.2 && s < d.length - 0.2) {
        const e = 0.01;
        w.groundAt(x + e, z, 50, a); w.groundAt(x - e, z, 50, b); expect(-h.nx / h.ny).toBeCloseTo((a.y - b.y) / (2 * e), 2);
        w.groundAt(x, z + e, 50, a); w.groundAt(x, z - e, 50, b); expect(-h.nz / h.ny).toBeCloseTo((a.y - b.y) / (2 * e), 2);
        expect(Math.hypot(h.nx, h.ny, h.nz)).toBeCloseTo(1, 9); expect(h.surface).toBe(Surface.Ramp);
      }
    }
    expect(stepMax).toBeLessThan(0.06);
  });
  it('is found from above only, and the ground returns just past the lip and sides', () => {
    const w = new StuntWorld(base, layout({ ramps: [FLAT] })), h = hit(), top = at(FLAT, 13);
    expect(w.groundAt(...top, 3.4, h)).toBe(true); expect(h.surface).toBe(Surface.Ramp); expect(h.y).toBeGreaterThan(2);
    w.groundAt(...top, 1.2, h); expect(h.y).toBe(0); expect(h.surface).not.toBe(Surface.Ramp);
    w.groundAt(...at(FLAT, 14.05), 9, h); expect(h.y).toBe(0);
    w.groundAt(...at(FLAT, 13, 3.6), 9, h); expect(h.y).toBe(0);
    expect(w.groundAt(99999, 0, 5, h)).toBe(false);
  });
  it('stands on whichever level its y points at', () => {
    const deck = Object.assign(Object.create(base) as TestWorld, { groundAt: (x: number, z: number, yRef: number, o: GroundHit) => { base.groundAt(x, z, yRef, o); if (yRef >= 7) { o.y = 7; o.surface = Surface.Deck; } return true; } });
    const h = hit(), [x, z] = at(FLAT, 13);
    const over = new StuntWorld(deck, layout({ ramps: [{ ...FLAT, y: 7 }] }));
    over.groundAt(x, z, 11, h); expect(h.y).toBeCloseTo(7 + rampRise(FLAT, 13), 6);
    over.groundAt(x, z, 1.2, h); expect(h.y).toBe(0);
    const under = new StuntWorld(deck, layout({ ramps: [FLAT] }));
    under.groundAt(x, z, 11, h); expect(h.y).toBe(7);
    under.groundAt(x, z, 4, h); expect(h.y).toBeCloseTo(rampRise(FLAT, 13), 6);
  });
});

describe('ramp walls', () => {
  // same rule as the vehicle: overlap with [y+0.35, y+1.2]
  const blocks = (w: Wall, y: number) => w.y1 > y + 0.35 && w.y0 < y + 1.2;
  for (const d of [FLAT, HILL]) it(`${d.name}: never block a car on the ramp, always one beside or behind`, () => {
    const w = new StuntWorld(base, layout({ ramps: [d] })), h = hit(), walls = w.ramps[0].walls, hw = d.width / 2;
    const alongOf = (wall: Wall) => [w.ramps[0].along(wall.ax, wall.az), w.ramps[0].along(wall.bx, wall.bz)];
    // collide the way the vehicle does: three circles along the body, for every place and small yaw on the ramp
    for (let s = -4; s <= d.length + 1.3; s += 0.1) for (const u of [-hw + 0.3, -hw / 2, 0, hw - 0.3]) for (const yaw of [-0.1, 0, 0.1]) {
      const on = Math.min(s, d.length - 1e-6); w.groundAt(...at(d, on, u), 50, h);
      for (const o of [1.32, 0, -1.32]) {
        const [x, z] = at(d, s + o * Math.cos(yaw), u + o * Math.sin(yaw)), R = CAR.halfWidth;
        w.wallsNear(x - R, z - R, x + R, z + R, q => {
          if (!walls.includes(q) || !blocks(q, h.y)) return;
          const dx = q.bx - q.ax, dz = q.bz - q.az, t = Math.max(0, Math.min(1, ((x - q.ax) * dx + (z - q.az) * dz) / (dx * dx + dz * dz)));
          expect(Math.hypot(x - q.ax - dx * t, z - q.az - dz * t), `s ${s.toFixed(1)} u ${u} yaw ${yaw} circle ${o}`).toBeGreaterThanOrEqual(R);
        });
      }
    }
    for (const u of [-hw, hw]) for (let s = d === HILL ? 8 : 6.5; s < d.length; s += 0.5) {
      const [x, z] = at(d, s, u * 1.2), g = base.h(x, z), seen: Wall[] = [];
      w.wallsNear(x - 3, z - 3, x + 3, z + 3, q => { if (walls.includes(q)) seen.push(q); });
      expect(seen.some(q => { const [a, b] = alongOf(q); return a <= s + 1e-6 && b >= s - 1e-6 && blocks(q, g); })).toBe(true);
    }
    const [bx, bz] = at(d, d.length + 1); expect(blocks(walls[walls.length - 1], base.h(bx, bz))).toBe(true);
    // what is not walled is a step the suspension can take
    const first = Math.min(...walls.map(q => Math.max(...alongOf(q)))) - 1; expect(rampRise(d, first)).toBeLessThan(0.9);
  });
});

describe('gates and billboards', () => {
  const G = { x: 5, y: 0, z: -40, yaw: 0.3, width: 8 };
  const B = { x: 5, y: 0, z: -40, yaw: 0.3, width: 8, height: 4, bottom: 5 };
  const run = (sys: StuntSystem, car: FakeCar, steps = 60) => { const ev: GameEvent[] = []; for (let i = 0; i < steps; i++) { car.glide(); sys.step(DT, car, e => ev.push(e)); } return ev; };
  const aim = (d: { x: number; z: number; yaw: number }, back: number, side: number, y: number, speed: number, off = 0) => {
    const fx = -Math.sin(d.yaw), fz = -Math.cos(d.yaw); return new FakeCar(d.x - fx * back - fz * side, y, d.z - fz * back + fx * side, d.yaw + off, speed);
  };
  it('gate breaks at 90 m/s whatever the step phase, once, costing 2 percent', () => {
    for (let i = 0; i < 40; i++) {
      const sys = new StuntSystem(layout({ gates: [G, { ...G, x: 300 }] }), base), car = aim(G, 20 + i * 0.75 / 40, (i % 9) - 4, 0, 90, i % 2 ? Math.PI : 0);
      if (i % 2) car.kick(-2 * car.state.vel.x, 0, -2 * car.state.vel.z); // facing backwards, still travelling at the gate
      const ev = run(sys, car); expect(ev.length).toBe(1);
      expect(ev[0]).toMatchObject({ type: 'smash', kind: 'gate', total: 2, found: 1 });
      expect(sys.gatesDown).toEqual([true, false]); expect(car.state.speed).toBeCloseTo(88.2, 5);
      const e = ev[0] as { x: number; z: number }; expect(Math.abs((e.x - G.x) * -Math.sin(G.yaw) - (e.z - G.z) * Math.cos(G.yaw))).toBeCloseTo(CAR.halfLength, 1);
    }
  });
  it('gate ignores a miss, a car on a bridge above, and a slow nudge', () => {
    const sys = new StuntSystem(layout({ gates: [G] }), base);
    expect(run(sys, aim(G, 20, 6, 0, 90))).toEqual([]);
    sys.reset(); expect(run(sys, aim(G, 20, 0, 5, 90))).toEqual([]);
    sys.reset(); expect(run(sys, aim(G, 3, 0, 0, 3), 90)).toEqual([]);           // nose through, centre not
    expect(run(sys, aim(G, 1, 0, 0, 3), 90).length).toBe(1);                      // driven all the way through
  });
  it('billboard needs the right height, at 90 m/s with any phase', () => {
    for (let i = 0; i < 40; i++) for (const [y, side, want] of [[6, 0, 1], [4.2, 3, 1], [8.8, -3, 1], [0, 0, 0], [3, 0, 0], [10, 0, 0], [6, 6, 0]] as const) {
      const sys = new StuntSystem(layout({ billboards: [B] }), base);
      const ev = run(sys, aim(B, 20 + i * 0.75 / 40, side, y, 90)); expect(ev.length, `y ${y} side ${side} phase ${i}`).toBe(want);
      if (want) expect(ev[0]).toMatchObject({ kind: 'billboard', total: 1, found: 1 });
    }
  });
  it('is hit by a steeply falling car between two steps', () => {
    const sys = new StuntSystem(layout({ billboards: [{ ...B, height: 0.3 }] }), base), car = aim(B, 1, 0, 30, 0.1); car.state.vel.y = -90; car.state.speed = 90;
    expect(run(sys, car, 40).length).toBe(1);
  });
  it('a respawn does not smash what lies between, reset stands things up, finds persist', () => {
    let data: string | null = null; const store = { load: () => data, save: (s: string) => { data = s; } };
    setStuntStorage(store);
    const sys = new StuntSystem(layout({ gates: [G, { ...G, x: 300 }] }), base), car = aim(G, 20, 0, 0, 0);
    sys.step(DT, car, () => { throw new Error('nothing yet'); });
    const over = aim(G, -20, 0, 0, 0).state.pos; car.teleport(over.x, over.y, over.z);
    sys.step(DT, car, () => { throw new Error('swept a teleport'); });
    sys.reset(); expect(run(sys, aim(G, 20, 0, 0, 60)).length).toBe(1);
    sys.reset(); expect(sys.gatesDown).toEqual([false, false]);
    expect(run(sys, aim(G, 20, 0, 0, 60))[0]).toMatchObject({ found: 1 });
    expect(new StuntSystem(sys.layout, base).gatesFound).toBe(1);
    data = 'garbage'; expect(new StuntSystem(sys.layout, base).gatesFound).toBe(0);
  });
});

describe('named jumps', () => {
  const run = (d: RampDef, speed: number, from = -20, side = 0, yaw = d.yaw) => {
    const w = new StuntWorld(base, layout({ ramps: [d] })), sys = new StuntSystem(w.layout, w), ev: GameEvent[] = [];
    const go = (v: number) => { const [x, z] = at(d, from, side), car = new FakeCar(x, base.h(x, z), z, yaw, v); sys.reset(); for (let i = 0; i < 500; i++) { car.drive(w); sys.step(DT, car, e => ev.push(e)); } };
    go(speed); return { ev, go, sys };
  };
  it('reports name, distance and air time close to the ideal flight', () => {
    for (const v of [40, 67, 90]) {
      const { ev } = run(FLAT, v), ideal = rampLaunch(FLAT, v / Math.cos(Math.atan(rampSlope(FLAT, 14))), 21);
      expect(ev.length).toBe(1); const e = ev[0] as Extract<GameEvent, { type: 'jump' }>;
      expect(e).toMatchObject({ type: 'jump', name: 'Flat one', best: true });
      expect(e.airTime).toBeGreaterThan(0.5); expect(Math.abs(e.airTime - ideal.airTime)).toBeLessThan(0.05); expect(Math.abs(e.distance - ideal.distance)).toBeLessThan(4);
    }
  });
  it('tracks the best per ramp', () => {
    const { ev, go, sys } = run(FLAT, 50); go(40); go(60);
    expect(ev.map(e => (e as { best: boolean }).best)).toEqual([true, false, true]);
    expect(sys.bestJump(0)).toBeCloseTo((ev[2] as { distance: number }).distance, 9);
  });
  it('works on sloping ground, and stays quiet for slow, sideways and missed runs', () => {
    expect(run(HILL, 60).ev.length).toBe(1);
    expect(run(FLAT, 6).ev).toEqual([]);
    expect(run(FLAT, 60, -20, 8).ev).toEqual([]);
    expect(run(FLAT, 60, 34, 0, FLAT.yaw + Math.PI).ev).toEqual([]);
  });
});

describe('with the real vehicle', () => {
  const run = (speed: number, side: number, from = 25, turn = 0) => {
    const d: RampDef = { ...FLAT, x: 0, z: 0, yaw: 0 }, w = new StuntWorld(base, layout({ ramps: [d] })), sys = new StuntSystem(w.layout, w), car = new Vehicle(w), ev: GameEvent[] = [];
    car.teleport(side, 0, from, turn, speed);
    for (let i = 0; i < 600; i++) { const n = { steer: 0, throttle: car.state.speed < speed ? 0.6 : 0, brake: 0, handbrake: false, boost: false }; car.step(DT, n, false, e => ev.push(e)); sys.step(DT, car, e => ev.push(e)); }
    return { hits: ev.filter(e => e.type === 'wallHit'), jumps: ev.filter(e => e.type === 'jump'), car };
  };
  it('launches without touching the ramp walls', () => {
    for (const v of [40, 67, 90]) for (const side of [0, 2.4]) { const r = run(v, side); expect(r.hits).toEqual([]); expect(r.jumps.length, `${v} m/s`).toBe(1); }
    expect(run(4, 0).hits).toEqual([]); // creeping off the lip
  });
  it('glances off the flank, stops against the back', () => {
    for (const side of [3.7, 4, 4.4]) { const r = run(67, side); expect(r.hits.length).toBeGreaterThan(0); expect(r.hits.every(e => (e as { impact: number }).impact < 15)).toBe(true); expect(r.car.state.pos.z).toBeLessThan(-150); }
    const b = run(40, 0, -60, Math.PI); expect(b.hits.length).toBeGreaterThan(0); expect(b.car.state.pos.z).toBeLessThan(-FLAT.length);
  });
});
