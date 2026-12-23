import { beforeEach, describe, expect, it } from 'vitest';
import type { DriveInput, GameEvent, PlayerCar } from '../src/contracts';
import { quatIdentity, v3 } from '../src/core/math';
import { BOOST, BoostSystem } from '../src/sim/boost';
import { TestWorld } from '../src/sim/testWorld';
import { applyPreset, T } from '../src/sim/tuning';

const DT = 1 / 120, world = new TestWorld();
const input = (boost: boolean): DriveInput => ({ steer: 0, throttle: 1, brake: 0, handbrake: false, boost });
const NEAR = (oncoming = false): GameEvent => ({ type: 'nearMiss', x: 0, y: 0, z: 0, oncoming, chain: 1 });

/** Drives a kinematic car in a straight line; `events(i)` injects sim events at step i. */
function rig(x = 400, z = 400, yaw = 0, speed = 60) {
  const state = { pos: v3(x, 0, z), vel: v3(-Math.sin(yaw) * speed, 0, -Math.cos(yaw) * speed), quat: quatIdentity(), yaw, yawRate: 0, speed, forwardSpeed: speed, slipAngle: 0, drifting: false, driftTime: 0, grounded: true, airTime: 0, boosting: false, throttle: 1, brake: 0, steer: 0, gear: 1, rpm: 0, surface: 1, wheels: [], stun: 0 };
  const player: PlayerCar = { state, kick() {}, teleport() {} }, b = new BoostSystem(), log: (GameEvent & { t: number })[] = []; let t = 0;
  const run = (seconds: number, hold: boolean, events: (i: number) => GameEvent[] = () => []) => {
    let burned = 0;
    for (let i = 0, n = Math.round(seconds / DT); i < n; i++) { state.pos.x += state.vel.x * DT; state.pos.z += state.vel.z * DT; t += DT; const ev = events(i); if (b.step(DT, player, input(hold), world, ev, e => log.push({ ...e, t }))) burned++; }
    return burned * DT;
  };
  const count = (type: GameEvent['type']) => log.filter(e => e.type === type).length;
  return { state, b, log, run, count };
}
const blockCentre = 60; // mid-block: no road within reach

beforeEach(() => applyPreset('paradise'));

describe('boost burn', () => {
  it('starts half full and lasts half of the full-bar time', () => {
    const r = rig(blockCentre, blockCentre, 0, 60); r.state.vel.x = r.state.vel.z = 0; expect(r.b.state.amount).toBe(0.5);
    const s = r.run(10, true); expect(s).toBeCloseTo(T.boostDuration / 2, 1); expect(r.count('boostStart')).toBe(1); expect(r.count('boostEmpty')).toBe(1); expect(r.count('boostEnd')).toBe(1); expect(r.b.state.active).toBe(false);
  });
  it('needs 0.08 and some forward speed to light, but works in the air', () => {
    const r = rig(blockCentre, blockCentre); r.b.state.amount = 0.05; expect(r.run(0.1, true)).toBe(0);
    r.b.state.amount = 0.3; r.state.forwardSpeed = 1; expect(r.run(0.1, true)).toBe(0);
    r.state.forwardSpeed = 40; r.state.grounded = false; expect(r.run(0.1, true)).toBeGreaterThan(0.09);
  });
  it('does not sputter when held on empty', () => {
    const r = rig(blockCentre, blockCentre, 0); r.state.vel.x = r.state.vel.z = 0; r.b.state.amount = 0.1; r.run(6, true, i => i % 120 === 60 ? [NEAR()] : []);
    expect(r.count('boostStart')).toBeLessThanOrEqual(2);
  });
});

describe('supercharge chain', () => {
  const full = (every: number, seconds: number) => { const r = rig(blockCentre, blockCentre); r.state.vel.x = r.state.vel.z = 0; r.b.state.amount = 1; const burned = r.run(seconds, true, i => every && i % Math.round(every / DT) === 1 ? [NEAR(true)] : []); return { r, burned }; };
  it('an idle full burn just runs out', () => { const { r, burned } = full(0, 12); expect(burned).toBeCloseTo(T.boostDuration, 1); expect(r.count('boostChain')).toBe(0); });
  it('refills in proportion to what was earned, at least 0.35', () => {
    const { r } = full(2.5, T.boostDuration + 0.05); // 3 oncoming near misses = 0.33
    expect(r.count('boostChain')).toBe(1); expect(r.b.state.chain).toBe(1); expect(r.b.state.active).toBe(true); expect(r.b.state.amount).toBeGreaterThan(0.33); expect(r.b.state.amount).toBeLessThan(0.6);
  });
  it('is endless while the driving is good', () => { const { r, burned } = full(1, 60); console.log(`near miss every second: ${burned.toFixed(0)} of 60 s lit, ${r.count('boostChain')} chains`); expect(burned).toBeCloseTo(60, 0); expect(r.count('boostChain')).toBeGreaterThan(5); });
  it('letting go cashes in the bank', () => { const { r } = full(1, 3); const left = r.b.state.amount, bank = r.b.bank; expect(bank).toBeGreaterThan(0.3); r.run(DT, false); expect(r.b.state.amount).toBeCloseTo(Math.min(1, left + bank), 2); expect(r.b.state.chain).toBe(0); });
});

describe('boost earning', () => {
  it('near misses, stunts and landings', () => {
    const gain = (e: GameEvent) => { const r = rig(blockCentre, blockCentre); r.state.vel.x = r.state.vel.z = 0; r.b.state.amount = 0; r.run(DT, false, () => [e]); expect(r.count('boostEarn')).toBeLessThanOrEqual(1); return r.b.state.amount; };
    expect(gain(NEAR())).toBeCloseTo(0.07); expect(gain(NEAR(true))).toBeCloseTo(0.11);
    expect(gain({ type: 'land', impact: 3, airTime: 0.4, clean: 1 })).toBe(0); expect(gain({ type: 'land', impact: 3, airTime: 1.5, clean: 1 })).toBeCloseTo(0.135);
    expect(gain({ type: 'smash', x: 0, y: 0, z: 0, kind: 'billboard', total: 1, found: 1 })).toBeCloseTo(BOOST.billboard);
    T.boostEarn = 2; expect(gain(NEAR())).toBeCloseTo(0.14); T.boostEarn = 1;
  });
  /** South along Avenue 5 (x = -120, two-way): our half is x < -120 when heading south. */
  const lane = (x: number, z: number, yaw: number) => { const r = rig(x, z, yaw); r.b.state.amount = 0; r.run(5, false); return r; };
  it('oncoming lane pays, our own lane does not, in readable lumps', () => {
    const own = lane(-124, -300, Math.PI), wrong = lane(-116, -300, Math.PI);
    expect(own.b.state.amount).toBe(0); expect(own.b.state.oncomingTime).toBe(0);
    console.log(`5 s of oncoming at 60 m/s earns ${wrong.b.state.amount.toFixed(2)}, HUD clock ${wrong.b.state.oncomingTime.toFixed(1)} s, ${wrong.count('boostEarn')} lumps`);
    expect(wrong.b.state.amount).toBeGreaterThan(0.18); expect(wrong.b.state.amount).toBeLessThan(0.4); expect(wrong.count('boostEarn')).toBeLessThanOrEqual(10);
    expect(wrong.b.state.oncomingTime).toBeGreaterThan(4.5); // junctions do not reset the clock
  });
  it('the wrong way down a one-way street counts anywhere on it', () => { // row 1 runs west only, z = -600
    expect(lane(-300, -597, Math.PI / 2).b.state.amount).toBe(0); expect(lane(-300, -597, -Math.PI / 2).b.state.amount).toBeGreaterThan(0.18);
  });
  it('drifting pays by the second', () => {
    const r = rig(blockCentre, blockCentre, 0, 45); r.state.vel.x = r.state.vel.z = 0; r.b.state.amount = 0; r.state.drifting = true; r.run(2, false); r.state.drifting = false; r.run(DT, false, () => [{ type: 'driftEnd', time: 2, distance: 90 }]);
    console.log(`2 s drift at 45 m/s earns ${r.b.state.amount.toFixed(3)}`); expect(r.b.state.amount).toBeGreaterThan(0.09); expect(r.b.state.amount).toBeLessThan(0.15); expect(r.count('boostEarn')).toBeLessThanOrEqual(5);
  });
  it('asks the world for the road at most ten times a second', () => {
    let n = 0; const r = rig(-116, -300, Math.PI), near = world.nearestRoad; world.nearestRoad = (...a) => { n++; return near.apply(world, a); }; r.run(3, false); world.nearestRoad = near; expect(n).toBeLessThanOrEqual(31);
  });
});
