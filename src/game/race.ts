/**
 * Solo runs against the clock from one landmark to another. Any way there counts: there are no checkpoints.
 * Between races the same route planner leads to a destination picked on the map.
 */
import type { CarState, Emit, Medal, PlayerCar, RaceDef, RacePhase, RaceState, RoadEdge, WorldSim } from '../contracts';
import { roadIndex } from '../sim/roadIndex';
import { RoutePlanner } from './route';

export const COUNTDOWN = 3;
export const START_RADIUS = 20;
export const ARRIVED = 30;                                          // metres from a destination that count as there
const TRACK_EVERY = 0.05, REPLAN_EVERY = 0.5, PUBLISH_EVERY = 0.1, LOOK_EVERY = 0.5;  // seconds
const OFF_ROUTE = 24;                                              // metres from the line before looking for a new way

/** Where best times live. The default uses the browser and quietly forgets when that is unavailable. */
export interface BestStore { get(id: string): number | null; set(id: string, seconds: number): void }
export const browserStore: BestStore = {
  get(id) { try { const v = parseFloat(localStorage.getItem(`gr-best-${id}`) ?? ''); return v > 0 && isFinite(v) ? v : null; } catch { return null; } },
  set(id, s) { try { localStorage.setItem(`gr-best-${id}`, s.toFixed(3)); } catch { /* private mode, file:// or sandboxed page */ } },
};

export const medalFor = (def: RaceDef, t: number): Medal => t <= def.gold ? 'gold' : t <= def.silver ? 'silver' : t <= def.bronze ? 'bronze' : 'none';

/** Is the car at the race's start marker? The HUD uses this for its prompt. */
export const nearStart = (race: RaceState, car: CarState) =>
  race.phase === 'free' && Math.hypot(car.pos.x - race.def.start.x, car.pos.z - race.def.start.z) < START_RADIUS && Math.abs(car.pos.y - race.def.start.y) < 8;

const NO_ROUTE = new Float32Array(0);

export class RaceSystem {
  /** While driving freely `state.def` is the race that starts nearest to the player. */
  state: RaceState;
  readonly planner: RoutePlanner;
  /** those that lie in the playable area, which is smaller without the hosted map */ readonly races: readonly RaceDef[];
  private buf = new Float32Array(4096);
  private turn = { street: '', dir: 'straight' as 'left' | 'right' | 'straight', distance: 0 };
  private sinceTrack = 0; private sincePlan = 0; private sincePublish = 0; private sinceLook = 0;

  constructor(private readonly world: WorldSim, races: readonly RaceDef[], private readonly store: BestStore = browserStore) {
    this.planner = new RoutePlanner(world);
    // heights follow the road, whatever the last map build made of it
    const onRoad = <P extends { x: number; y: number; z: number }>(p: P): P => ({ ...p, y: world.nearestRoad(p.x, p.y, p.z, 40)?.y ?? p.y });
    this.races = races.filter(r => world.edgeDistance(r.start.x, r.start.z) > 0 && world.edgeDistance(r.finish.x, r.finish.z) > 0).map(r => ({ ...r, start: onRoad(r.start), finish: onRoad(r.finish) }));
    const def = this.races[0];
    this.state = { phase: 'free', countdown: 0, time: 0, best: store.get(def.id), def, distance: 0, routeDistance: 0, route: NO_ROUTE, nextTurn: null, medal: 'none', dest: null };
  }

  /** While true, feed the car zero input (revving the engine is fine). */
  get controlsLocked() { return this.state.phase === 'countdown'; }

  /** True when a press of the confirm button should start the race: parked at the start marker. */
  canStart(player: PlayerCar) { return nearStart(this.state, player.state) && player.state.speed < 6; }

  /** Puts the car on the start line of a race, by default the nearest one. */
  start(player: PlayerCar, def: RaceDef = this.state.def) {
    const s = this.state, p = def.start; this.choose(def);
    player.teleport(p.x, p.y, p.z, p.yaw, 0);
    s.time = 0; s.countdown = COUNTDOWN; s.medal = 'none'; s.phase = 'countdown'; s.dest = null;
    this.announce = true;
    this.planner.setGoal(def.finish.x, def.finish.y, def.finish.z); this.replan(player); this.publish();
  }
  cancel() {
    const s = this.state; if (s.phase === 'free') return;
    s.phase = 'free'; s.countdown = 0; s.time = 0; this.clearRoute(); this.announce = true;
  }
  /** Lead the player to the road nearest to this spot. Returns false where there is none, or during a race. */
  setDestination(player: PlayerCar, x: number, z: number, label = ''): boolean {
    const s = this.state, r = s.phase === 'free' ? roadIndex(this.world.graph).nearest(x, z, 3000, (e: RoadEdge) => !e.outside) : null; if (!r) return false;
    s.dest = { x: r.x, y: r.y, z: r.z, label: label || this.world.graph.edges[r.edge].name };
    this.planner.setGoal(r.x, r.y, r.z); this.replan(player); this.publish(); return true;
  }
  clearDestination() { if (this.state.dest) { this.state.dest = null; this.clearRoute(); } }
  private clearRoute() { const s = this.state; s.route = NO_ROUTE; s.nextTurn = null; s.routeDistance = 0; }
  private choose(def: RaceDef) { const s = this.state; if (s.def !== def) { s.def = def; s.best = this.store.get(def.id); } }
  /** start() and cancel() have no emitter, so the phase change goes out with the next step. */
  private announce = false;

  step(dt: number, player: PlayerCar, emit: Emit) {
    const s = this.state, c = player.state;
    if (this.announce) { this.announce = false; emit({ type: 'raceState', phase: s.phase }); }
    if (s.phase === 'free' && (this.sinceLook += dt) >= LOOK_EVERY) {
      this.sinceLook = 0; const far = (r: RaceDef) => Math.hypot(r.start.x - c.pos.x, r.start.z - c.pos.z);
      this.choose(this.races.reduce((a, b) => (far(b) < far(a) ? b : a)));
    }
    const f = s.dest ?? s.def.finish; s.distance = Math.hypot(f.x - c.pos.x, f.z - c.pos.z);
    if (s.phase === 'countdown') {
      this.hold(player);
      s.countdown -= dt;
      if (s.countdown > 0) return;
      s.countdown = 0; s.time = 0; this.setPhase('racing', emit);
    } else if (s.phase === 'racing') {
      s.time += dt;
      if (s.distance < s.def.finish.radius && Math.abs(c.pos.y - f.y) < 10) { this.finish(emit); return; }
      this.guide(dt, player);
    } else if (s.phase === 'free' && s.dest) { if (s.distance < ARRIVED) this.clearDestination(); else this.guide(dt, player); }
  }
  private guide(dt: number, player: PlayerCar) {
    this.sincePlan += dt; this.sinceTrack += dt; this.sincePublish += dt;
    if (this.sinceTrack >= TRACK_EVERY) { this.sinceTrack = 0; this.follow(player); }
  }

  private follow(player: PlayerCar) {
    const p = player.state.pos, off = this.planner.track(p.x, p.y, p.z);
    // Mid-jump the car is far above the road but still on course
    if (off > OFF_ROUTE && player.state.grounded && this.sincePlan >= REPLAN_EVERY) { this.replan(player); this.publish(); return; }
    this.updateTurn();
    if (this.sincePublish >= PUBLISH_EVERY) this.publish();
  }
  private replan(player: PlayerCar) {
    const c = player.state, v = c.vel;
    // Use the direction of travel, so that a drift does not read as a turn
    const yaw = c.speed > 6 ? Math.atan2(-v.x, -v.z) : c.yaw;
    this.sincePlan = 0;
    this.planner.plan(c.pos.x, c.pos.y, c.pos.z, yaw);
    this.planner.track(c.pos.x, c.pos.y, c.pos.z);
  }
  private publish() {
    const r = this.planner; this.sincePublish = 0;
    if (this.buf.length < r.count * 2) this.buf = new Float32Array(r.count * 3);
    this.state.route = this.buf.subarray(0, r.remaining(this.buf) * 2);
    this.updateTurn();
  }
  private updateTurn() {
    const r = this.planner, s = this.state, M = r.maneuvers;
    s.routeDistance = Math.max(0, r.length - r.along);
    let k = 0; while (k < M.length && M[k].at < r.along + 2) k++;
    // A street that merely changes its name must not hide a real turn just behind it
    if (k + 1 < M.length && M[k].dir === 'straight' && M[k + 1].dir !== 'straight' && M[k + 1].at - r.along < 350) k++;
    if (k >= M.length) { s.nextTurn = null; return; }
    const t = this.turn; t.street = M[k].street; t.dir = M[k].dir; t.distance = M[k].at - r.along; s.nextTurn = t;
  }

  /** Keep the car on its mark during the countdown, even on a hill. */
  private hold(player: PlayerCar) {
    const c = player.state, p = this.state.def.start;
    if (Math.hypot(c.pos.x - p.x, c.pos.z - p.z) > 1) player.teleport(p.x, p.y, p.z, p.yaw, 0);
    else if (Math.abs(c.vel.x) + Math.abs(c.vel.z) > 0.02) player.kick(-c.vel.x, 0, -c.vel.z);
  }
  private setPhase(phase: RacePhase, emit: Emit) { this.state.phase = phase; emit({ type: 'raceState', phase }); }
  private finish(emit: Emit) {
    const s = this.state, best = s.best === null || s.time < s.best;
    s.medal = medalFor(s.def, s.time); this.clearRoute();
    if (best) { s.best = s.time; this.store.set(s.def.id, s.time); }
    this.setPhase('finished', emit);
    emit({ type: 'raceFinish', time: s.time, medal: s.medal, best });
  }
}
