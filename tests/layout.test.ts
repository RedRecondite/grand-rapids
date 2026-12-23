/** Flies every ramp on the real map and checks that gates, billboards, race and spawn sit where they make sense. */
import { existsSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Surface, type GameEvent } from '../src/contracts';
import { wrapAngle } from '../src/core/math';
import { RACE, SPAWN, STUNTS } from '../src/game/layout';
import { StuntSystem, StuntWorld } from '../src/sim/stunts';
import { Vehicle } from '../src/sim/vehicle';
import { driveJump, driveOff, fly, fwd, headroom, heightAtBoard, inBuilding, loadSim, MAP_FILE, newHit, opening, sit, straightClear } from '../tools/level/lib';
import { alternatives } from '../tools/level/routes';

const SPEEDS = [45, 60, 80];

describe.skipIf(!existsSync(MAP_FILE))('layout on the real map', () => {
  const w = loadSim(), sw = new StuntWorld(w, STUNTS), h = newHit();
  const { ramps, gates, billboards } = STUNTS;

  it('has the intended number of things, spread over the map', () => {
    expect(ramps.length).toBeGreaterThanOrEqual(14); expect(ramps.length).toBeLessThanOrEqual(20);
    expect(gates.length).toBeGreaterThanOrEqual(12); expect(gates.length).toBeLessThanOrEqual(20);
    expect(billboards.length).toBeGreaterThanOrEqual(8); expect(billboards.length).toBeLessThanOrEqual(12);
    expect(new Set(ramps.map(r => r.name)).size).toBe(ramps.length);
    const c = { x: (w.bounds.minX + w.bounds.maxX) / 2, z: (w.bounds.minZ + w.bounds.maxZ) / 2 };
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) expect(ramps.some(r => (r.x - c.x) * sx > 0 && (r.z - c.z) * sz > 0)).toBe(true);
    expect(ramps.filter(r => Math.hypot(r.x, r.z) < 1300).length).toBeGreaterThanOrEqual(6);
  });

  describe('ramps', () => {
    for (const r of ramps) it(r.name!, () => {
      const p = sit(w, r), { fx, fz } = fwd(r.yaw);
      expect(Math.abs(p.footError), 'height of the foot').toBeLessThan(0.3);
      expect(p.wall, 'wall through the ramp').toBe(false);
      expect(p.junction, 'stands in a junction').toBe(false);
      for (const s of [0, r.length / 2, r.length]) expect(inBuilding(w, r.x + fx * s, r.z + fz * s)).toBe(false);
      if (p.surface === Surface.Road || p.surface === Surface.Deck) expect(Math.max(p.freeLeft, p.freeRight), 'room to drive past').toBeGreaterThanOrEqual(4);
      const run = straightClear(w, r.x, r.z, r.y, r.yaw + Math.PI, 120);
      expect(run.length, `run-up: ${run.why}`).toBeGreaterThanOrEqual(120);
      for (const v of SPEEDS) {
        const f = fly(sw, r, v); expect(f.ok, `ballistic at ${v}: ${f.why}`).toBe(true);
        expect(inBuilding(w, f.x, f.z), `lands in a building at ${v}`).toBe(false);
        const j = driveJump(sw, r, v); expect(j.ok, `car at ${v}: ${j.why}`).toBe(true);
        expect(headroom(sw, r, f.pts), 'under a bridge').toBeGreaterThan(4); expect(headroom(sw, r, j.pts), 'under a bridge').toBeGreaterThan(4);
      }
    });
  });

  it('gates fill a real opening one can drive through', () => {
    for (const g of gates) {
      const at = `gate at ${g.x}, ${g.z}`, o = opening(w, g), free = o.left + o.right;
      expect(Math.abs(o.dy), at).toBeLessThan(0.3); expect(inBuilding(w, g.x, g.z), at).toBe(false);
      expect(o.left, `${at}: open to the left`).toBeLessThan(14); expect(o.right, `${at}: open to the right`).toBeLessThan(14);
      expect(g.width, `${at}: wider than the gap`).toBeLessThanOrEqual(free + 0.1); expect(g.width, `${at}: can be driven around`).toBeGreaterThan(free - 1.4);
      expect(o.through, `${at}: blocked`).toBeGreaterThanOrEqual(27);
      expect(o.surface, at).not.toBe(Surface.Water);
    }
  });

  it('billboards stand on dry land, clear of buildings and above traffic', () => {
    for (const b of billboards) {
      const at = `billboard at ${b.x}, ${b.z}`; w.groundAt(b.x, b.z, b.y + 1.5, h);
      expect(Math.abs(h.y - b.y), at).toBeLessThan(0.3); expect(h.surface, at).not.toBe(Surface.Water);
      if (h.surface === Surface.Road || h.surface === Surface.Deck) expect(b.bottom, `${at}: trucks`).toBeGreaterThan(3.8);
      for (const k of [-1, 0, 1]) { const x = b.x + Math.cos(b.yaw) * k * b.width / 2, z = b.z - Math.sin(b.yaw) * k * b.width / 2; expect(inBuilding(w, x, z), at).toBe(false); if (k) { w.groundAt(x, z, b.y + 4, h); expect([Surface.Road, Surface.Deck, Surface.Water], `${at}: post in the road`).not.toContain(h.surface); } }
    }
  });

  it('every billboard can be smashed, and every ramp reports its named jump', () => {
    const smashed = new Set<number>();
    for (const r of ramps) for (const v of [58, 66]) {
      const sys = new StuntSystem(STUNTS, sw), car = new Vehicle(sw), s = car.state, { fx, fz } = fwd(r.yaw), ev: GameEvent[] = [];
      car.teleport(r.x - fx * 60, r.y, r.z - fz * 60, r.yaw, v);
      for (let k = 0; k < 120 * 7 && !ev.some(e => e.type === 'jump'); k++) { car.step(1 / 120, { steer: 0, throttle: s.speed < v ? 1 : 0.05, brake: 0, handbrake: false, boost: false }, false, e => ev.push(e)); sys.step(1 / 120, car, e => ev.push(e)); }
      expect(ev.find(e => e.type === 'jump'), `${r.name} at ${v}`).toMatchObject({ name: r.name });
      sys.billboardsDown.forEach((d, i) => { if (d) smashed.add(i); });
    }
    // the two that need no ramp: dead ends that run off a drop
    const drops = [{ x: 324, y: 228, z: -1069, yaw: 1.591 }, { x: 65, y: 190, z: 1263, yaw: 1.653 }];
    for (const d of drops) for (const v of [45, 55]) {
      const o = driveOff(sw, d.x, d.y, d.z, d.yaw, v); expect(o.hit).toBe(''); expect(o.land).not.toBeNull(); expect(o.land).not.toBe(Surface.Water);
      billboards.forEach((b, i) => { const y = heightAtBoard(sw, b, o.pts); if (y !== null && y + 1.25 > b.bottom && y < b.bottom + b.height) smashed.add(i); });
    }
    expect(billboards.map((b, i) => smashed.has(i) ? '' : `${b.x}, ${b.z}`).filter(Boolean)).toEqual([]);
  });

  it('spawn is on a straight street, facing along it', () => {
    const n = w.nearestRoad(SPAWN.x, SPAWN.y, SPAWN.z, 12)!, e = w.graph.edges[n.edge];
    w.groundAt(SPAWN.x, SPAWN.z, SPAWN.y + 1.5, h); expect(Math.abs(h.y - SPAWN.y)).toBeLessThan(0.3); expect(h.surface).toBe(Surface.Road);
    expect(e.width).toBeGreaterThan(18); expect(Math.abs(Math.sin(n.yaw - SPAWN.yaw))).toBeLessThan(0.1);
    expect(straightClear(w, SPAWN.x, SPAWN.z, SPAWN.y, SPAWN.yaw, 300).length).toBe(300);
  });

  it('race offers at least three different ways, one of them the highway', () => {
    for (const p of [RACE.start, RACE.finish]) { w.groundAt(p.x, p.z, p.y + 1.5, h); expect(Math.abs(h.y - p.y), p.label).toBeLessThan(0.3); expect(h.surface, p.label).toBe(Surface.Road); }
    const n = w.nearestRoad(RACE.start.x, RACE.start.y, RACE.start.z, 12)!; expect(Math.abs(Math.sin(wrapAngle(n.yaw - RACE.start.yaw)))).toBeLessThan(0.1);
    const all = alternatives(w, RACE.start, RACE.finish, RACE.start.yaw, 5), close = all.filter(r => r.eta < all[0].eta * 1.31);
    expect(close.length).toBeGreaterThanOrEqual(3);
    for (const r of close) { expect(r.length).toBeGreaterThan(3000); expect(r.length).toBeLessThan(4600); }
    expect(close.some(r => r.streets.includes('US-131') && r.motorway > 700)).toBe(true); expect(close.some(r => r.motorway === 0)).toBe(true);
    expect(new Set(close.flatMap(r => r.decks).filter(d => /Bridge Street|6th Street|US-131/.test(d))).size).toBeGreaterThanOrEqual(3);
    const avg = all[0].length / RACE.gold; expect(avg).toBeGreaterThan(43); expect(avg).toBeLessThan(50);
    expect(RACE.gold).toBeLessThan(RACE.silver); expect(RACE.silver).toBeLessThan(RACE.bronze);
  });
});
