/** Flies every ramp on the real map and checks that gates, billboards, race and spawn sit where they make sense. */
import { existsSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Surface } from '../src/contracts';
import { wrapAngle } from '../src/core/math';
import { LONG_RACE, RACE, RACES, SPAWN, SPAWNS, STUNTS } from '../src/game/layout';
import { RaceSystem } from '../src/game/race';
import { StuntWorld } from '../src/sim/stunts';
import { loadSim, MAP_FILE, newHit, straightClear } from '../tools/level/lib';
import { flights, judgeBoard, judgeGate, judgeRamp, moveBoard, moveGate, play } from '../tools/level/proof';
import { alternatives } from '../tools/level/routes';

describe.skipIf(!existsSync(MAP_FILE))('layout on the real map', () => {
  const w = loadSim(), sw = new StuntWorld(w, STUNTS), h = newHit();
  const { ramps, gates, billboards } = STUNTS;

  it('has the intended number of things, spread over the map', () => {
    expect(ramps.length).toBeGreaterThanOrEqual(14); expect(ramps.length).toBeLessThanOrEqual(20);
    expect(gates.length).toBeGreaterThanOrEqual(12); expect(gates.length).toBeLessThanOrEqual(20);
    expect(billboards.length).toBeGreaterThanOrEqual(8); expect(billboards.length).toBeLessThanOrEqual(12);
    expect(new Set(ramps.map(r => r.name)).size).toBe(ramps.length);
    const c = { x: 0, z: 200 };       // of the city, whatever else the map covers
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) expect(ramps.some(r => (r.x - c.x) * sx > 0 && (r.z - c.z) * sz > 0)).toBe(true);
    expect(ramps.filter(r => Math.hypot(r.x, r.z) < 1300).length).toBeGreaterThanOrEqual(6);
  });

  // What makes each of them work is in tools/level/proof.ts, which `npm run map:layout` uses as well.
  const flown = flights(sw, ramps), played = play(sw, STUNTS);
  for (const [i, r] of ramps.entries()) it(`ramp ${r.name}`, () => { expect([...judgeRamp(w, sw, r).wrong, played.ramps[i]].filter(Boolean)).toEqual([]); });
  for (const [i, g] of gates.entries()) it(`gate at ${g.x}, ${g.z}`, () => { expect([...judgeGate(w, g).wrong, played.gates[i]].filter(Boolean)).toEqual([]); });
  for (const [i, b] of billboards.entries()) it(`billboard at ${b.x}, ${b.z}`, () => { expect([...judgeBoard(w, sw, b, flown).wrong, played.boards[i]].filter(Boolean)).toEqual([]); });

  it('tells what is wrong, and finds a place nearby that works', () => {
    const g = { ...gates[1], x: gates[1].x + 3, width: gates[1].width + 4 }, b = { ...billboards[3], bottom: 1 }, r = { ...ramps[3], y: ramps[3].y - 1.2 };
    expect(judgeGate(w, g).wrong).not.toEqual([]); const q = moveGate(w, g)!; expect(judgeGate(w, q).wrong).toEqual([]); expect(Math.hypot(q.x - g.x, q.z - g.z)).toBeLessThan(12);
    expect(judgeBoard(w, sw, b, flown).wrong).toEqual(['no flight goes through it']); expect(judgeBoard(w, sw, moveBoard(w, sw, b, flown)!, flown).wrong).toEqual([]);
    const v = judgeRamp(w, sw, r); expect(v.wrong.join()).toMatch(/^1\.\d\d m under the ground$/); expect(v.y).toBeCloseTo(ramps[3].y, 0);
  });

  it('spawn is on a straight street, facing along it', () => {
    const n = w.nearestRoad(SPAWN.x, SPAWN.y, SPAWN.z, 12)!, e = w.graph.edges[n.edge];
    w.groundAt(SPAWN.x, SPAWN.z, SPAWN.y + 1.5, h); expect(Math.abs(h.y - SPAWN.y)).toBeLessThan(0.5); expect(h.surface).toBe(Surface.Road);
    expect(e.width).toBeGreaterThan(18); expect(Math.abs(Math.sin(n.yaw - SPAWN.yaw))).toBeLessThan(0.1);
    expect(straightClear(w, SPAWN.x, SPAWN.z, SPAWN.y, SPAWN.yaw, 300).length).toBe(300);
  });

  it('other starting points and races stand on a road, where the map reaches that far', () => {
    const inside = (p: { x: number; z: number }) => w.edgeDistance(p.x, p.z) > 0, road = (p: { x: number; z: number }) => w.nearestRoad(p.x, 200, p.z, 16);
    expect(new Set(SPAWNS.map(s => s.id)).size).toBe(SPAWNS.length); expect(inside(SPAWNS[0])).toBe(true);
    for (const s of SPAWNS) if (inside(s)) { const r = road(s)!; expect(r, s.name).toBeTruthy(); expect(Math.abs(Math.cos(r.yaw - s.yaw)), s.name).toBeGreaterThan(0.95); }
    for (const p of RACES.flatMap(r => [r.start, r.finish])) if (inside(p)) expect(road(p), p.label).toBeTruthy();
    const s = LONG_RACE.start, r = road(s)!; expect(Math.abs(Math.sin(wrapAngle(r.yaw - s.yaw)))).toBeLessThan(0.1);      // right-hand side of Monroe Avenue, going north
    expect((s.x - r.x) * Math.cos(s.yaw)).toBeGreaterThan(1); expect(straightClear(w, s.x, s.z, s.y, s.yaw, 60).length).toBe(60);
    expect(new RaceSystem(w, RACES, { get: () => null, set() {} }).races.map(q => q.id)).toEqual(RACES.filter(q => inside(q.start) && inside(q.finish)).map(q => q.id));
  });

  it('race offers at least three different ways, one of them the highway', () => {
    for (const p of [RACE.start, RACE.finish]) { w.groundAt(p.x, p.z, p.y + 1.5, h); expect(Math.abs(h.y - p.y), p.label).toBeLessThan(0.5); expect(h.surface, p.label).toBe(Surface.Road); }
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
