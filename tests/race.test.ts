import { describe, expect, it } from 'vitest';
import { Surface, type CarState, type GameEvent, type NearestRoad, type PlayerCar, type RaceDef, type RoadClass, type RoadEdge, type RoadNode, type WorldSim } from '../src/contracts';
import { TestWorld } from '../src/sim/testWorld';
import { RoutePlanner } from '../src/game/route';
import { COUNTDOWN, RaceSystem, medalFor, type BestStore } from '../src/game/race';
import { placeAt, towns } from '../src/game/places';
import { BigWorld } from './bigWorld';

const memory = (init: number | null = null): BestStore & { v: number | null } => ({ v: init, get() { return this.v; }, set(_i, s) { this.v = s; } });

/** Follows whatever it is told to, at a fixed speed: enough to exercise the race without the real vehicle. */
class Puppet implements PlayerCar {
  teleports = 0;
  state: CarState = {
    pos: { x: 0, y: 0, z: 0 }, vel: { x: 0, y: 0, z: 0 }, quat: { x: 0, y: 0, z: 0, w: 1 }, yaw: 0, yawRate: 0, speed: 0, forwardSpeed: 0, slipAngle: 0,
    drifting: false, driftTime: 0, grounded: true, airTime: 0, boosting: false, throttle: 0, brake: 0, steer: 0, gear: 1, rpm: 0, surface: Surface.Road, wheels: [], stun: 0,
  };
  kick(x: number, _y: number, z: number) { this.state.vel.x += x; this.state.vel.z += z; }
  teleport(x: number, y: number, z: number, yaw: number) { Object.assign(this.state.pos, { x, y, z }); this.state.yaw = yaw; this.state.vel.x = this.state.vel.z = 0; this.state.speed = 0; this.teleports++; }
  drive(tx: number, tz: number, v: number, dt: number) {
    const s = this.state, dx = tx - s.pos.x, dz = tz - s.pos.z, l = Math.hypot(dx, dz) || 1;
    s.vel.x = dx / l * v; s.vel.z = dz / l * v; s.speed = v; s.yaw = Math.atan2(-dx, -dz); s.pos.x += s.vel.x * dt; s.pos.z += s.vel.z * dt;
  }
}
const world = new TestWorld();
const def: RaceDef = { id: 't', name: 'T', start: { x: 0, y: 0, z: 0, yaw: 0, label: 'A' }, finish: { x: 480, y: 0, z: -480, radius: 14, label: 'B' }, gold: 26, silver: 30, bronze: 40 };
const DT = 1 / 120;

/** Small hand-made world: straight edges between nodes, brute-force nearest road. */
function custom(nodes: [number, number, number?][], edges: [number, number, string, RoadClass?, boolean?][]): WorldSim {
  const N: RoadNode[] = nodes.map(([x, z, y = 0]) => ({ x, y, z, edges: [] }));
  const E: RoadEdge[] = edges.map(([a, b, name, cls = 'secondary', oneway = false], i) => {
    const A = N[a], B = N[b], len = Math.hypot(B.x - A.x, B.y - A.y, B.z - A.z), n = Math.max(1, Math.round(len / 8)), pts = new Float32Array((n + 1) * 3);
    for (let k = 0; k <= n; k++) pts.set([A.x + (B.x - A.x) * k / n, A.y + (B.y - A.y) * k / n, A.z + (B.z - A.z) * k / n], k * 3);
    A.edges.push(i); B.edges.push(i);
    return { a, b, pts, len, width: 16, lanes: 2, oneway, cls, name, speed: 13, deck: false };
  });
  return {
    bounds: { minX: -2000, maxX: 2000, minZ: -2000, maxZ: 2000 }, graph: { nodes: N, edges: E }, edgeDistance: () => 1000, loaded: () => true, groundAt: () => false, wallsNear() {},
    nearestRoad(x, y, z, max) {
      let best: NearestRoad | null = null, bd = max;
      E.forEach((e, edge) => { const A = N[e.a], B = N[e.b], dx = B.x - A.x, dz = B.z - A.z, t = Math.max(0, Math.min(1, ((x - A.x) * dx + (z - A.z) * dz) / (dx * dx + dz * dz))); const px = A.x + dx * t, pz = A.z + dz * t, d = Math.hypot(x - px, z - pz); if (d < bd) { bd = d; best = { edge, dist: d, s: t * e.len, x: px, y: 0, z: pz, yaw: Math.atan2(-dx, -dz) }; } });
      return best;
    },
  };
}
const plan = (w: WorldSim, from: [number, number], to: [number, number], yaw: number) => { const p = new RoutePlanner(w); p.setGoal(to[0], 0, to[1]); p.plan(from[0], 0, from[1], yaw); return p; };

describe('route', () => {
  it('finds the shortest grid route and ends at the goal', () => {
    const p = plan(world, [0, -5], [480, -480], 0);
    expect(p.length).toBeCloseTo(955, 0);
    expect(p.pts[(p.count - 1) * 3]).toBeCloseTo(480); expect(p.pts[(p.count - 1) * 3 + 2]).toBeCloseTo(-480);
    expect(p.maneuvers.filter(m => m.dir !== 'straight').length).toBe(1);    // turns cost time, so one is enough
    expect(p.maneuvers[0].dir).toBe('right');
  });
  it('starts the way the car faces unless that is far longer', () => {
    const p = plan(world, [0, 110], [360, -240], Math.PI);
    expect(p.pts[5]).toBeGreaterThan(110);
    expect(plan(world, [0, -10], [0, 400], 0).pts[5]).toBeGreaterThan(-10);  // goal straight behind: turn round
  });
  it('handles goal and car on the same road, ahead or behind', () => {
    expect(plan(world, [10, 0], [100, 0], -Math.PI / 2).length).toBeCloseTo(90, 0);
    const back = plan(world, [100, 0], [10, 0], Math.PI / 2); expect(back.length).toBeCloseTo(90, 0);
  });
  it('avoids a one-way against traffic when the detour is mild, uses it when not', () => {
    const w = (detour: number) => custom([[0, 0], [600, 0], [0, detour], [600, detour], [-100, 0], [700, 0]],
      [[1, 0, 'One Way', 'secondary', true], [0, 2, 'Side'], [2, 3, 'Loop'], [3, 1, 'Side'], [4, 0, 'Main'], [1, 5, 'Main']]);
    expect(plan(w(60), [-80, 0], [680, 0], -Math.PI / 2).length).toBeCloseTo(880, 0);
    expect(plan(w(600), [-80, 0], [680, 0], -Math.PI / 2).length).toBeCloseTo(760, 0);
  });
  it('names turns, ignores plain bends and same-street suffix changes', () => {
    const w = custom([[0, 0], [0, -200], [0, -400], [-200, -400], [200, -400], [-400, -300], [-150, -200]],
      [[0, 1, 'Division Avenue South'], [1, 2, 'Division Avenue North'], [2, 3, 'Fulton Street West'], [2, 4, 'Fulton Street East'], [3, 5, 'Fulton Street West'], [1, 6, 'Side Street']]);
    const p = plan(w, [0, -5], [-390, -305], 0);
    expect(p.maneuvers).toHaveLength(1);
    expect(p.maneuvers[0]).toMatchObject({ dir: 'left', street: 'Fulton Street West' }); expect(p.maneuvers[0].at).toBeCloseTo(395, 0);
  });
  it('announces a gentle freeway exit on the correct side, named after where it leads', () => {
    const w = custom([[0, 0], [0, -500], [0, -1000], [30, -650], [40, -800], [300, -800]],
      [[0, 1, 'US 131', 'motorway', true], [1, 2, 'US 131', 'motorway', true], [1, 3, '', 'ramp', true], [3, 4, '', 'ramp', true], [4, 5, 'Wealthy Street Southwest']]);
    const m = plan(w, [0, -10], [280, -800], 0).maneuvers;
    expect(m[0]).toMatchObject({ dir: 'right', street: 'Wealthy Street Southwest' });
    expect(m[1].dir).toBe('right');
  });
  it('reads the two junctions of a divided road as one turn', () => {
    const w = custom([[0, 0], [0, -200], [0, -215], [-200, -215], [200, -200], [0, -400], [-200, -200], [200, -215]],
      [[0, 1, 'A Street'], [1, 2, 'A Street'], [2, 3, 'B Avenue', 'primary', true], [4, 1, 'B Avenue', 'primary', false], [2, 5, 'A Street'], [6, 1, 'B Avenue', 'primary', true], [7, 2, 'B Avenue', 'primary', true]]);
    const m = plan(w, [0, -5], [-190, -215], 0).maneuvers;
    expect(m).toHaveLength(1); expect(m[0]).toMatchObject({ dir: 'left', street: 'B Avenue' });
  });
  it('is fast on a 4000 edge graph', () => {
    const n = 45, nodes: [number, number][] = [], edges: [number, number, string][] = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { nodes.push([i * 100, j * 100]); if (i) edges.push([j * n + i - 1, j * n + i, `S${j}`]); if (j) edges.push([(j - 1) * n + i, j * n + i, `A${i}`]); }
    const w = custom(nodes, edges), p = new RoutePlanner(w);
    for (let k = 0; k < 8; k++) p.setGoal(4300, 0, 4300);
    let t = performance.now(); for (let k = 0; k < 10; k++) p.setGoal(4300, 0, 4300 - k); const solve = (performance.now() - t) / 10;
    w.nearestRoad = () => ({ edge: 0, dist: 0, s: 50, x: 50, y: 0, z: 0, yaw: -Math.PI / 2 });
    t = performance.now(); for (let k = 0; k < 200; k++) p.plan(50, 0, 0, 0); const re = (performance.now() - t) / 200;
    console.log(`edges ${edges.length}: solve ${solve.toFixed(2)} ms once, re-route ${re.toFixed(3)} ms`);
    expect(p.length).toBeGreaterThan(8000); expect(re).toBeLessThan(3); expect(solve).toBeLessThan(40);
  });
  it('crosses a county of 59,000 edges without a hitch', () => {
    const w = new BigWorld(), p = new RoutePlanner(w), b = w.bounds, times: number[] = [];
    for (let k = 0; k < 12; k++) { const t = performance.now(); p.setGoal(b.maxX - 900, 0, b.minZ + 900 + k); times.push(performance.now() - t); }
    let t = performance.now(); for (let k = 0; k < 50; k++) p.plan(b.minX + 900, 0, b.maxZ - 900, 0); const re = (performance.now() - t) / 50, solve = Math.min(...times);
    console.log(`edges ${w.graph.edges.length}: solve ${solve.toFixed(1)} ms once, re-route ${re.toFixed(2)} ms over ${(p.length / 1000).toFixed(0)} km`);
    expect(p.length).toBeGreaterThan(50_000); expect(re).toBeLessThan(8); expect(solve).toBeLessThan(60);
  });
  it('never uses roads beyond the edge of the map', () => {
    const w = custom([[0, 0], [600, 0], [0, 300], [600, 300]], [[0, 1, 'Direct'], [0, 2, 'Side'], [2, 3, 'Loop'], [3, 1, 'Side']]); w.graph.edges[0].outside = true;
    const p = plan(w, [0, 150], [600, 150], Math.PI); expect(p.length).toBeCloseTo(900, 0);
  });
});

describe('race', () => {
  const run = (sys: RaceSystem, car: Puppet, seconds: number, ev: GameEvent[], drive?: () => void) => { for (let i = 0; i < seconds * 120 && sys.state.phase !== 'finished'; i++) { drive?.(); sys.step(DT, car, e => ev.push(e)); } };
  it('runs free, countdown, racing, finished with events, medal and best time', () => {
    const store = memory(), sys = new RaceSystem(world, [def], store), car = new Puppet(), ev: GameEvent[] = [];
    run(sys, car, 0.5, ev); expect(sys.state.phase).toBe('free'); expect(ev).toHaveLength(0); expect(sys.canStart(car)).toBe(true);
    car.state.pos.x = 100; expect(sys.canStart(car)).toBe(false);
    sys.start(car); expect(car.state.pos.x).toBe(0); expect(sys.controlsLocked).toBe(true); expect(sys.state.route.length).toBeGreaterThan(20);
    run(sys, car, COUNTDOWN - 0.05, ev, () => { car.state.vel.x += 0.05; car.state.pos.x += car.state.vel.x * DT; });
    expect(sys.controlsLocked).toBe(true); expect(Math.abs(car.state.pos.x)).toBeLessThan(0.3);     // held in place on a slope
    run(sys, car, 0.1, ev); expect(sys.state.phase).toBe('racing');
    let turns = 0, wasRight = false, last = Infinity;
    run(sys, car, 40, ev, () => {
      const r = sys.state.route; let i = 2; while (i < r.length - 2 && Math.hypot(r[i] - car.state.pos.x, r[i + 1] - car.state.pos.z) < 8) i += 2;
      car.drive(r[i], r[i + 1], 40, DT);
      const right = sys.state.nextTurn?.dir === 'right'; if (right && !wasRight) turns++; wasRight = right;
      expect(sys.state.routeDistance).toBeLessThan(last + 5); last = sys.state.routeDistance;
    });
    expect(sys.state.phase).toBe('finished'); expect(turns).toBe(1);
    expect(sys.state.time).toBeGreaterThan(20); expect(sys.state.time).toBeLessThan(26); expect(sys.state.medal).toBe('gold');
    expect(ev.filter(e => e.type === 'raceState').map(e => (e as { phase: string }).phase)).toEqual(['countdown', 'racing', 'finished']);
    expect(ev.at(-1)).toMatchObject({ type: 'raceFinish', medal: 'gold', best: true }); expect(store.v).toBeCloseTo(sys.state.time);
    sys.cancel(); expect(sys.state.phase).toBe('free');
  });
  it('keeps the old best when slower', () => {
    const store = memory(5), sys = new RaceSystem(world, [def], store), car = new Puppet(), ev: GameEvent[] = [];
    sys.start(car); run(sys, car, 3.1, ev); run(sys, car, 60, ev, () => car.drive(480, -480, 30, DT));
    expect(ev.at(-1)).toMatchObject({ best: false }); expect(store.v).toBe(5); expect(sys.state.best).toBe(5);
  });
  it('re-routes after leaving the route, no more than twice a second', () => {
    const sys = new RaceSystem(world, [def], memory()), car = new Puppet(), ev: GameEvent[] = [];
    sys.start(car); run(sys, car, 3.1, ev);
    let plans = 0; const orig = sys.planner.plan.bind(sys.planner); sys.planner.plan = (...a) => { plans++; return orig(...a); };
    run(sys, car, 8, ev, () => car.drive(-600, 5, 40, DT));   // drive off to the west instead
    expect(plans).toBeGreaterThanOrEqual(1); expect(plans).toBeLessThanOrEqual(16);
    expect(Math.hypot(sys.state.route[0] - car.state.pos.x, sys.state.route[1] - car.state.pos.z)).toBeLessThan(15);
    expect(sys.state.routeDistance).toBeGreaterThan(1200);
  });
  it('leads to a destination picked on the map and says so until the car is there', () => {
    const sys = new RaceSystem(world, [def], memory()), car = new Puppet(), ev: GameEvent[] = [];
    expect(sys.setDestination(car, 480, 40000)).toBe(false); expect(sys.setDestination(car, 484, -470, 'There')).toBe(true);
    expect(sys.state.dest).toMatchObject({ x: 480, label: 'There' }); expect(sys.state.phase).toBe('free'); expect(sys.state.routeDistance).toBeGreaterThan(900);
    let seconds = 0; run(sys, car, 40, ev, () => { if (!sys.state.dest) return; seconds += DT; const r = sys.state.route; let i = 2; while (i < r.length - 2 && Math.hypot(r[i] - car.state.pos.x, r[i + 1] - car.state.pos.z) < 8) i += 2; car.drive(r[i], r[i + 1], 40, DT); });
    expect(sys.state.dest).toBeNull(); expect(sys.state.route.length).toBe(0); expect(seconds).toBeGreaterThan(15); expect(seconds).toBeLessThan(30);
    sys.setDestination(car, 0, 0); sys.start(car); expect(sys.state.dest).toBeNull(); expect(sys.setDestination(car, 100, 0)).toBe(false);
  });
  it('offers the race that starts nearest, and only those inside the map', () => {
    const far: RaceDef = { ...def, id: 'far', start: { ...def.start, x: 480, z: 480 } }, out: RaceDef = { ...def, id: 'out', finish: { ...def.finish, x: 90000 } };
    const w = Object.create(world) as TestWorld; w.edgeDistance = x => (x > 5000 ? -100 : 1000);
    const sys = new RaceSystem(w, [def, far, out], memory()), car = new Puppet(), ev: GameEvent[] = []; expect(sys.races.map(r => r.id)).toEqual(['t', 'far']);
    car.state.pos.x = 460; car.state.pos.z = 470; run(sys, car, 0.6, ev); expect(sys.state.def.id).toBe('far'); expect(sys.canStart(car)).toBe(false); car.state.pos.x = 475; expect(sys.canStart(car)).toBe(true);
    sys.start(car, def); expect(sys.state.def).toMatchObject({ id: 't' });
  });
  it('knows which town a street is in', () => {
    const P = [{ name: 'Grand Rapids', kind: 'city', x: 288, z: 256 }, { name: 'Walker', kind: 'city', x: -8373, z: -4451 }, { name: 'Belmont', kind: 'village', x: 5067, z: -12228 }, { name: 'Plainfield Township', kind: 'township', x: 5064, z: -11000 }] as const;
    expect([[0, 0], [-3018, -5440], [5000, -12000], [7000, -9000], [30000, 0]].map(([x, z]) => placeAt(P, x, z))).toEqual(['Grand Rapids', 'Walker', 'Belmont', 'Plainfield Township', '']);
    expect(placeAt(P, 11000, -17500)).toBe('Plainfield Township'); // a little out of reach of everything: the closest
    expect(towns([...P, { name: 'Plainfield Charter Township', kind: 'suburb', x: 5000, z: -9000 }])).toEqual(P);
  });
  it('awards medals by time', () => {
    expect([20, 26, 28, 39, 41].map(t => medalFor(def, t))).toEqual(['gold', 'gold', 'silver', 'bronze', 'none']);
  });
});
