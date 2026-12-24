import { beforeEach, describe, expect, it } from 'vitest';
import { CAR, type GameEvent, type PlayerCar } from '../src/contracts';
import { quatFromYawNormal, quatIdentity, v3 } from '../src/core/math';
import { TestWorld } from '../src/sim/testWorld';
import { BigWorld } from './bigWorld';
import { TrafficSystem } from '../src/sim/traffic';
import { applyPreset, T } from '../src/sim/tuning';

const DT = 1 / 120;

/** Kinematic stand-in for the player: goes where it is told, records kicks. */
class Fake implements PlayerCar {
  kicks: { x: number; y: number; z: number; r: number }[] = []; applyKicks = true;
  state = { pos: v3(), vel: v3(), quat: quatIdentity(), yaw: 0, yawRate: 0, speed: 0, forwardSpeed: 0, slipAngle: 0, drifting: false, driftTime: 0, grounded: true, airTime: 0, boosting: false, throttle: 1, brake: 0, steer: 0, gear: 1, rpm: 0, surface: 1, wheels: [], stun: 0 };
  kick(x: number, y: number, z: number, r = 0) { this.kicks.push({ x, y, z, r }); if (this.applyKicks) { this.state.vel.x += x; this.state.vel.y += y; this.state.vel.z += z; this.sync(); } }
  teleport(x: number, y: number, z: number, yaw: number, speed = 0) { const s = this.state; s.pos.x = x; s.pos.y = y; s.pos.z = z; s.yaw = yaw; s.vel.x = -Math.sin(yaw) * speed; s.vel.y = 0; s.vel.z = -Math.cos(yaw) * speed; this.sync(); }
  sync() { const s = this.state; s.speed = Math.hypot(s.vel.x, s.vel.y, s.vel.z); s.forwardSpeed = -Math.sin(s.yaw) * s.vel.x - Math.cos(s.yaw) * s.vel.z; }
  move(dt: number) { const s = this.state; s.pos.x += s.vel.x * dt; s.pos.z += s.vel.z * dt; }
}
type Car = TrafficSystem['cars'][number];

/** Deepest overlap of two boxes in plan view, <= 0 when apart. */
function overlap(a: Car, b: Car) {
  if (Math.hypot(a.x - b.x, a.z - b.z) > a.halfLength + b.halfLength + 3 || Math.abs(a.y - b.y) > 3) return 0;
  let best = 1e9; const dx = b.x - a.x, dz = b.z - a.z, ax = [-Math.sin(a.yaw), -Math.cos(a.yaw)], bx = [-Math.sin(b.yaw), -Math.cos(b.yaw)];
  for (const [x, z] of [ax, [-ax[1], ax[0]], bx, [-bx[1], bx[0]]]) {
    const r = (c: Car, f: number[]) => c.halfLength * Math.abs(f[0] * x + f[1] * z) + c.halfWidth * Math.abs(-f[1] * x + f[0] * z);
    best = Math.min(best, r(a, ax) + r(b, bx) - Math.abs(dx * x + dz * z));
  }
  return best;
}

beforeEach(() => applyPreset('paradise'));

describe('traffic flow', () => {
  for (const density of [1, 3]) it(`three minutes around a 60 m/s player, density ${density}`, () => {
    T.trafficDensity = density;
    const w = new TestWorld(), tr = new TrafficSystem(w, 7), p = new Fake(); p.applyKicks = false;
    // laps of a 960 m square on the middle avenues, two metres right of the centreline
    let leg = 0; const C = 480, dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]]; p.teleport(-C, 0, -C, -Math.PI / 2, 60);
    let hits = 0, near = 0, bad = 0, badN = 0, samples = 0, sumV = 0, stopped = 0, count = 0, countN = 0, worstLane = 0, maxStuck = 0, ms = 0, worst = 0, steps = 0, jump = 0, maxTurn = 0;
    const last = new Map<number, [number, number, number]>(); const long: string[] = [];
    for (let i = 0; i < 180 * 120; i++) {
      const s = p.state, [dx, dz] = dirs[leg]; p.move(DT);
      if ((s.pos.x * dx + s.pos.z * dz) > C) { leg = (leg + 1) % 4; const [ex, ez] = dirs[leg]; p.teleport(-ex * C - ez * 2 * 0 + (leg % 2 ? s.pos.x : 0), 0, -ez * C + (leg % 2 ? 0 : s.pos.z), Math.atan2(-ex, -ez), 60); }
      const t0 = performance.now(); tr.step(DT, p, e => { if (e.type === 'trafficHit') hits++; if (e.type === 'nearMiss') near++; }); const t = performance.now() - t0; ms += t; steps++; if (i > 2000) worst = Math.max(worst, t);
      const drive = tr.cars.filter(c => c.active && c.mode === 'drive');
      for (const c of drive) {
        const l = last.get(c.id); if (l) { jump = Math.max(jump, Math.hypot(c.x - l[0], c.z - l[1]) - c.speed * DT); if (c.speed > 1) maxTurn = Math.max(maxTurn, Math.abs(Math.atan2(Math.sin(c.yaw - l[2]), Math.cos(c.yaw - l[2]))) / DT); }
        last.set(c.id, [c.x, c.z, c.yaw]);
      }
      if (i % 30) continue;
      countN++; count += drive.length;
      for (const c of drive) {
        expect(Number.isFinite(c.x + c.y + c.z + c.yaw + c.speed + c.quat.w)).toBe(true);
        samples++; sumV += c.speed; if (c.speed < 0.5) stopped++; maxStuck = Math.max(maxStuck, c.stuck);
        const r = w.nearestRoad(c.x, c.y, c.z, 99)!; worstLane = Math.max(worstLane, r.dist); expect(Math.abs(c.y - w.h(c.x, c.z))).toBeLessThan(0.4);
        const E = w.graph.edges[r.edge], along = Math.cos(c.yaw - r.yaw), mid = r.s > 30 && r.s < E.len - 30;
        if (mid && E.oneway) expect(along).toBeGreaterThan(0.9);                                            // never the wrong way
        if (mid && !E.oneway) { const right = (c.x - r.x) * Math.cos(r.yaw) - (c.z - r.z) * Math.sin(r.yaw); expect(right * along).toBeGreaterThan(1.5); } // keeps right
      }
      for (let a = 0; a < drive.length; a++) for (let b = a + 1; b < drive.length; b++) { const o = overlap(drive[a], drive[b]); if (o > 0.15) { bad++; badN = Math.max(badN, o); if (long.length < 6) long.push(`${i / 120}s ${drive[a].body}/${drive[b].body} ${o.toFixed(2)} v${drive[a].speed.toFixed(1)}/${drive[b].speed.toFixed(1)}`); } }
    }
    const avg = sumV / samples, avgN = count / countN;
    console.log(`density ${density}: cars ${avgN.toFixed(0)}, avg speed ${avg.toFixed(1)} m/s, stopped ${(100 * stopped / samples).toFixed(1)}%, longest stop ${maxStuck.toFixed(1)}s, overlaps ${bad}/${samples} (deepest ${badN.toFixed(2)} m), max from centreline ${worstLane.toFixed(1)} m, pose jump ${jump.toFixed(3)} m, yaw rate ${maxTurn.toFixed(1)} rad/s, hits ${hits}, near ${near}, step ${(ms / steps).toFixed(3)} ms avg ${worst.toFixed(2)} max`, long);
    expect(avgN).toBeGreaterThan(density === 1 ? 60 : 160);
    expect(avg).toBeGreaterThan(6); expect(avg).toBeLessThan(15);
    expect(stopped / samples).toBeLessThan(0.2); expect(maxStuck).toBeLessThan(32);
    expect(bad / samples).toBeLessThan(0.002);
    expect(worstLane).toBeLessThan(13.5); expect(jump).toBeLessThan(0.05);
    expect(ms / steps).toBeLessThan(0.6);
  });
});

/** Finds a lone light car on a straight and drives at it: `angle` is our heading relative to its own, `lat` our offset to its right. */
function drivenAt(angle: number, lat: number, speed: number, opts: { heavy?: boolean; seconds?: number; seed?: number } = {}) {
  for (let seed = opts.seed ?? 1; seed < 80; seed++) {
    T.trafficDensity = 1; const w = new TestWorld(), tr = new TrafficSystem(w, seed), p = new Fake(), events: GameEvent[] = [];
    p.teleport(30, 0, 60, 0); tr.reset(p);
    const c = tr.cars.find(c => c.active && c.speed > 8 && c.u > 25 && c.legs[0].L - c.u > 45 && (opts.heavy ? c.heavy > 0.5 : c.heavy === 0) && Math.abs(c.z) < 150
      && !tr.cars.some(o => o !== c && o.active && Math.hypot(o.x - c.x, o.z - c.z) < 30));
    if (!c) continue;
    const yaw = c.yaw + angle, d = 14, fx = -Math.sin(yaw), fz = -Math.cos(yaw), rx = -c.fz, rz = c.fx;
    for (const o of tr.cars) if (o !== c) o.active = false; T.trafficDensity = 0;
    p.teleport(c.x - fx * d + rx * lat, 0, c.z - fz * d + rz * lat, yaw, speed); Object.assign(tr, { lastX: p.state.pos.x, lastZ: p.state.pos.z });
    const f0 = { x: c.fx, z: c.fz }; let minCar = 0;
    for (let i = 0; i < (opts.seconds ?? 0.6) * 120; i++) { p.move(DT); tr.step(DT, p, e => events.push(e)); minCar = Math.max(minCar, c.y); expect(Number.isFinite(c.x + c.y + c.z + c.quat.w)).toBe(true); }
    return { w, tr, p, c, events, f0, right: { x: rx, z: rz }, keep: p.state.speed / speed, apex: minCar, fwd: { x: fx, z: fz } };
  }
  throw new Error('no candidate car');
}

describe('hitting traffic', () => {
  it('rear-ending a light car costs 10-15 % and throws it ahead', () => {
    const r = drivenAt(0, 0.2, 65);
    console.log(`traffic check keeps ${(r.keep * 100).toFixed(0)}%`);
    expect(r.events.filter(e => e.type === 'trafficHit')).toHaveLength(1);
    expect(r.keep).toBeGreaterThan(0.84); expect(r.keep).toBeLessThan(0.91);
    expect(r.c.mode).toBe('knocked'); expect(r.apex).toBeGreaterThan(0.7);
    // it leaves faster than we follow, so we do not plough into it again
    expect(r.c.vx * r.fwd.x + r.c.vz * r.fwd.z).toBeGreaterThan(20);
    expect((r.c.x - r.p.state.pos.x) * r.fwd.x + (r.c.z - r.p.state.pos.z) * r.fwd.z).toBeGreaterThan(0);
  });
  it('a head-on costs 55-65 % and kicks the nose round, still rolling forward', () => {
    const r = drivenAt(Math.PI, 0.3, 65), k = r.p.kicks[0];
    console.log(`head-on keeps ${(r.keep * 100).toFixed(0)}%, yaw kick ${k.r.toFixed(2)}`);
    expect(r.keep).toBeGreaterThan(0.33); expect(r.keep).toBeLessThan(0.46);
    expect(Math.abs(k.r)).toBeGreaterThan(0.2); expect(k.x * r.fwd.x + k.z * r.fwd.z).toBeLessThan(0);
    expect(r.p.state.forwardSpeed).toBeGreaterThan(15);
  });
  it('trucks cost more than cars', () => { const a = drivenAt(0, 0, 65), b = drivenAt(0, 0, 65, { heavy: true }); console.log(`truck check keeps ${(b.keep * 100).toFixed(0)}%`); expect(b.keep).toBeLessThan(a.keep - 0.08); });
  it('a side-swipe glances: pushed apart, almost no speed lost', () => {
    for (const side of [1, -1]) {
      const r = drivenAt(0, side * 1.7, 65); // 0.2 m of overlap
      expect(r.events.filter(e => e.type === 'trafficHit')).toHaveLength(1); expect(r.keep).toBeGreaterThan(0.94);
      const k = r.p.kicks[0]; expect((k.x * r.right.x + k.z * r.right.z) * side).toBeGreaterThan(1); // away from the other car
      expect((r.c.vx * r.right.x + r.c.vz * r.right.z) * side).toBeLessThan(0);
    }
  });
  it('never tunnels at 90 m/s against oncoming traffic, whatever the phase', () => {
    for (let i = 0; i < 12; i++) expect(drivenAt(Math.PI, 0.4 + i * 0.01, 90 + i * 0.37, { seconds: 0.3 }).events.some(e => e.type === 'trafficHit')).toBe(true);
  });
  it('wrecks land, settle on the ground and disappear', () => {
    const r = drivenAt(0.05, 0.4, 70, { seconds: 3 }); expect(r.c.speed).toBeLessThan(25);
    console.log(`wreck after 3 s: ${r.c.speed.toFixed(1)} m/s, y ${r.c.y.toFixed(2)}, apex ${r.apex.toFixed(1)} m`); expect(r.c.cy).toBeLessThan(3); expect(r.c.cy).toBeGreaterThan(0.3);
    for (let i = 0; i < 2 * 120; i++) r.tr.step(DT, r.p, () => {}); expect(r.c.active).toBe(false);
  });
  it('a stationary player gets a queue, not a pile-up', () => {
    const r = drivenAt(Math.PI, 0, 0.001, { seconds: 8 });
    expect(r.c.mode).toBe('drive'); expect(r.c.speed).toBeLessThan(0.5); expect(r.events.filter(e => e.type === 'trafficHit')).toHaveLength(0);
  });
});

describe('near misses', () => {
  it('fires exactly once per pass, and knows oncoming from overtaking', () => {
    const over = drivenAt(0, 2.9, 60, { seconds: 1.5 }), on = drivenAt(Math.PI, 2.9, 60, { seconds: 1.5 });
    const a = over.events.filter(e => e.type === 'nearMiss'), b = on.events.filter(e => e.type === 'nearMiss');
    expect(a).toHaveLength(1); expect(b).toHaveLength(1); expect(a[0]).toMatchObject({ oncoming: false, chain: 1 }); expect(b[0]).toMatchObject({ oncoming: true });
    expect(over.p.kicks).toHaveLength(0);
  });
  it('ignores wide, slow and touching passes', () => {
    expect(drivenAt(0, 3.7, 60, { seconds: 1.5 }).events).toHaveLength(0);
    expect(drivenAt(0, 2.9, 24, { seconds: 1.5 }).events).toHaveLength(0);
    expect(drivenAt(0, 1.6, 60, { seconds: 1.5 }).events.filter(e => e.type === 'nearMiss')).toHaveLength(0);
  });
});

describe('a whole county', () => {
  const w = new BigWorld();
  /** Straight drive from (x,z) along (dx,dz). Counts everybody who comes the other way on the same road, and measures the cost of a step. */
  function cruise(x: number, z: number, dx: number, dz: number, speed: number, seconds: number, seed = 3) {
    const t0 = performance.now(), tr = new TrafficSystem(w, seed), made = performance.now() - t0, p = new Fake(); p.applyKicks = false; p.teleport(x, 0, z, Math.atan2(-dx, -dz), speed);
    const seen = new Map<number, number>(), met = new Set<number>(); let ms = 0, worst = 0, n = 0, soonest = 1e9, steps = 0;
    for (let i = 0; i < seconds * 120; i++) {
      p.move(DT); const t1 = performance.now(); tr.step(DT, p, () => {}); const t = performance.now() - t1; if (i > 240) { ms += t; steps++; worst = Math.max(worst, t); }
      const s = p.state; n += tr.activeCount;
      for (const c of tr.cars) {
        if (!c.active) continue;
        const ahead = (c.x - s.pos.x) * dx + (c.z - s.pos.z) * dz, side = Math.abs((c.x - s.pos.x) * dz - (c.z - s.pos.z) * dx), against = c.fx * dx + c.fz * dz < -0.8;
        if (side > 10 || !against) continue;
        if (!seen.has(c.id)) { seen.set(c.id, ahead); if (i > 240 && ahead > 0 && c.fade < 0.2) soonest = Math.min(soonest, ahead / (speed + c.speed)); }
        if (Math.abs(ahead) < 5) met.add(c.id);
      }
    }
    return { made, ms: ms / steps, worst, cars: n / seconds / 120, every: seconds / Math.max(1, met.size), soonest };
  }
  // This grid is emptier than the real country, where it was 12 to 27 s at 25 m/s, by kind of road.
  for (const [name, x, z, dx, dz, speed, lo, hi, seconds] of [['gravel road', -8000 - 1600, -34000, 0, 1, 25, 15, 45, 600], ['gravel road, flat out', -8000 - 1600, -34000, 0, 1, 60, 5, 45, 180], ['country road', -12800, -34000, 0, 1, 25, 12, 35, 600], ['country road beside a freeway', 0, -34000, 0, 1, 25, 12, 40, 600], ['country road, flat out', -12800, -34000, 0, 1, 80, 4, 30, 180], ['town', -440, 9000, 0, -1, 60, 0.3, 6, 60]] as const)
    it(`${name}: people come the other way, not too often, and a step stays cheap`, () => {
      const r = cruise(x, z, dx, dz, speed, seconds);
      console.log(`${name}: ${r.cars.toFixed(0)} cars, one oncoming every ${r.every.toFixed(1)} s, first seen ${r.soonest.toFixed(1)} s ahead, step ${r.ms.toFixed(3)} ms (worst ${r.worst.toFixed(1)}), built in ${r.made.toFixed(0)} ms`);
      expect(r.every).toBeGreaterThan(lo); expect(r.every).toBeLessThan(hi); expect(r.soonest).toBeGreaterThan(1.8); expect(r.ms).toBeLessThan(0.5);
    });
});
