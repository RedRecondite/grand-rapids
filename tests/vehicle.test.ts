import { describe, expect, it } from 'vitest';
import { Surface, WallKind, type DriveInput, type GameEvent, type GroundHit, type Wall, type WorldSim } from '../src/contracts';
import { MPH, quatRotate, v3, wrapAngle } from '../src/core/math';
import { Vehicle } from '../src/sim/vehicle';

const DT = 1 / 120;
class Flat implements WorldSim {
  bounds = { minX: -1e5, maxX: 1e5, minZ: -1e5, maxZ: 1e5 }; graph = { nodes: [], edges: [] }; walls: Wall[] = []; edgeDistance() { return 1000; } loaded() { return true; }
  constructor(public h: (x: number, z: number) => number = () => 0) {}
  groundAt(x: number, z: number, yRef: number, o: GroundHit) { const y = this.h(x, z); o.y = y > yRef ? 0 : y; o.nx = 0; o.ny = 1; o.nz = 0; o.surface = Surface.Road; return true; }
  wallsNear(a: number, b: number, c: number, d: number, f: (w: Wall) => void) { for (const w of this.walls) if (Math.max(w.ax, w.bx) >= a && Math.min(w.ax, w.bx) <= c && Math.max(w.az, w.bz) >= b && Math.min(w.az, w.bz) <= d) f(w); }
  nearestRoad() { return null; }
}
const inp = (p: Partial<DriveInput> = {}): DriveInput => ({ steer: 0, throttle: 0, brake: 0, handbrake: false, boost: false, ...p });
function rig(world = new Flat(), speed = 0) {
  const car = new Vehicle(world), ev: GameEvent[] = []; car.teleport(0, world.h(0, 0), 0, 0, speed);
  const run = (sec: number, i: Partial<DriveInput> | ((t: number) => Partial<DriveInput>), boost = false, each?: (t: number) => void) => {
    for (let k = 0, n = Math.round(sec / DT); k < n; k++) { car.step(DT, inp(typeof i === 'function' ? i(k * DT) : i), boost, e => ev.push(e)); each?.(k * DT); }
  };
  return { car, s: car.state, ev, run };
}
const heading = (s: Vehicle['state']) => Math.atan2(-s.vel.x, -s.vel.z);

describe('feel metrics', () => {
  it('straight line', () => {
    const { s, run } = rig(); const t: Record<string, number> = {};
    run(25, { throttle: 1 }, false, k => { for (const m of [60, 100, 130]) if (!t[m] && s.speed * MPH >= m) t[m] = +k.toFixed(2); });
    const top = s.speed * MPH; let tb = 0; run(8, { throttle: 1 }, true, k => { if (!tb && s.speed * MPH > 190) tb = k; });
    console.log('0-60/100/130 mph', t, 'top', top.toFixed(0), 'boost top', (s.speed * MPH).toFixed(0), 'to 190 in', tb.toFixed(2));
    const z = s.pos.z; let ts = 0; run(6, { brake: 1 }, false, k => { if (!ts && s.speed < 1) ts = k; });
    console.log('brake from boost top: s', ts.toFixed(2)); void z;
    expect(top).toBeGreaterThan(135); expect(t[60]).toBeLessThan(2.6); expect(s.gear).toBe(0);
  });
  it('cornering by speed', () => {
    for (const mph of [30, 60, 100, 140, 190]) {
      const { s, run } = rig(new Flat(), mph / MPH); run(1.2, { throttle: 1, steer: 1 }, mph > 150); const h = heading(s), sp0 = s.speed; run(0.25, { throttle: 1, steer: 1 }, mph > 150);
      const w = Math.abs(wrapAngle(heading(s) - h)) / 0.25;
      console.log(`${mph} mph full lock: ${(w * 57.3).toFixed(0)} deg/s, radius ${(sp0 / w).toFixed(0)} m, slip ${(s.slipAngle * 57.3).toFixed(1)}, speed after ${(s.speed * MPH).toFixed(0)}`);
      expect(s.drifting).toBe(false); expect(s.pos.x).toBeGreaterThan(0); expect(s.yaw).not.toBeNaN();
    }
  });
  it('drift through a 90 degree corner and recover', () => {
    for (const mph of [60, 90, 130, 180]) {
      const { s, run, ev } = rig(new Flat(), mph / MPH); let t90 = 0, maxSlip = 0;
      run(4, t => t90 ? { throttle: 1, steer: 0 } : { throttle: 1, steer: 1, brake: t < 0.15 ? 1 : 0 }, false, t => { maxSlip = Math.max(maxSlip, Math.abs(s.slipAngle)); if (!t90 && heading(s) < -Math.PI / 2 * 0.86) t90 = t; });
      console.log(`${mph} mph: 90 deg in ${t90.toFixed(2)}s, max slip ${(maxSlip * 57.3).toFixed(0)}, exit ${(s.speed * MPH).toFixed(0)} mph, final heading ${(heading(s) * 57.3).toFixed(0)}, at x=${s.pos.x.toFixed(0)} z=${s.pos.z.toFixed(0)}`);
      expect(ev.some(e => e.type === 'driftStart')).toBe(true); expect(s.drifting).toBe(false); expect(Math.abs(s.slipAngle)).toBeLessThan(0.06); expect(maxSlip).toBeLessThan(1);
    }
  });
  it('can hold and modulate a long drift', () => {
    const { s, run } = rig(new Flat(), 50); run(0.2, { steer: 1, brake: 1, throttle: 1 }); const log: string[] = [];
    for (const st of [1, 0.5, 0.15, 1]) { const h = heading(s); run(1.2, { steer: st, throttle: 1 }); log.push(`steer ${st}: ${(wrapAngle(heading(s) - h) / 1.2 * -57.3).toFixed(0)} deg/s slip ${(s.slipAngle * 57.3).toFixed(0)} ${(s.speed * MPH).toFixed(0)}mph ${s.drifting}`); }
    console.log(log.join(' | ')); expect(s.drifting).toBe(true);
  });
  it('sign conventions: orientation quaternion, slip', () => {
    const { s, run } = rig(new Flat((_x, z) => -z * 0.1), 20); run(0.8, { throttle: 0.6 });
    const f = quatRotate(s.quat, v3(0, 0, -1), v3()); expect(f.y).toBeGreaterThan(0.06); expect(f.z).toBeLessThan(-0.9);
    const b = rig(new Flat(), 40); b.run(0.5, { steer: -1, throttle: 1 }); const r = quatRotate(b.s.quat, v3(1, 0, 0), v3());
    expect(b.s.pos.x).toBeLessThan(0); expect(r.y).toBeLessThan(-0.01); // turning left leans the right side down
    expect(b.s.slipAngle).toBeGreaterThan(0);
    const c = rig(new Flat((x) => x * 0.1), 10); c.run(1, {}); expect(quatRotate(c.s.quat, v3(1, 0, 0), v3()).y).toBeGreaterThan(0.05);
  });
  it('stays glued over gentle crests, flies off ramps, lands clean', () => {
    const wave = rig(new Flat((_x, z) => Math.cos(z / 45) * 3), 40); let air = 0; wave.run(6, { throttle: 0.6 }, false, () => { air += wave.s.grounded ? 0 : DT; });
    console.log('crest: air', air.toFixed(2)); expect(air).toBeLessThan(0.05);
    const ramp = new Flat((_x, z) => (z < -50 && z > -65 ? 3 * ((-50 - z) / 15) ** 1.6 : 0));
    for (const v of [30, 60, 85]) {
      const r = rig(ramp, v); let maxY = 0, x0 = 0, d = 0; r.run(4, { throttle: 1 }, v > 70, () => { maxY = Math.max(maxY, r.s.pos.y); if (!r.s.grounded && !x0) x0 = r.s.pos.z; if (x0 && r.s.grounded && !d) d = x0 - r.s.pos.z; });
      const land = r.ev.find(e => e.type === 'land'); console.log(`ramp at ${(v * MPH).toFixed(0)} mph: peak ${maxY.toFixed(1)} m, distance ${d.toFixed(0)} m`, JSON.stringify(land));
      expect(r.s.grounded).toBe(true); expect(Math.abs(r.s.pos.y)).toBeLessThan(0.05); expect(d).toBeGreaterThan(15);
    }
  });
  it('walls: glancing is cheap, head-on is not, nothing tunnels', () => {
    for (const deg of [8, 15, 30, 50, 90]) {
      const w = new Flat(); w.walls.push({ ax: -2000, az: -30, bx: 2000, bz: -30, y0: -5, y1: 20, kind: WallKind.Building });
      const r = rig(w, 70); r.car.teleport(0, 0, 0, -(Math.PI / 2 - deg / 57.3), 70); const sp = r.s.speed;
      let after = 0; r.run(12, {}, false, () => { if (!after && r.ev.some(e => e.type === 'wallHit' && !e.scrape)) after = 1; else if (after && after < 24) after++; if (after === 24) { after = 25; console.log(`${deg} deg: keeps ${(r.s.speed / sp * 100).toFixed(0)}%, nose off wall ${((r.s.yaw + Math.PI / 2) * 57.3).toFixed(0)} deg`); } expect(r.s.pos.z).toBeGreaterThan(-30); });
    }
  });
  it('is whole again after a teleport, whatever has become no number', () => {
    for (const f of ['x', 'y', 'z', 'vx', 'vy', 'vz', 'yaw', 'yawRate', 'rpm'] as const) {
      const r = rig(new Flat(), 30), s = r.s; r.run(0.5, { throttle: 1, steer: 0.4 }); if (f.length === 1) s.pos[f as 'x'] = NaN; else if (f.length === 2) s.vel[f[1] as 'x'] = NaN; else s[f as 'yaw'] = NaN; r.run(0.05, { throttle: 1 });
      r.car.teleport(0, 0, 0, 0, 0); r.run(1, { throttle: 1 }); const all = JSON.stringify(s); expect(all.includes('null'), `${f}: ${all}`).toBe(false); expect(s.speed).toBeGreaterThan(5);
    }
  });
});
