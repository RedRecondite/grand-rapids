/** Solo run against the clock from one landmark to another. Any way there counts: there are no checkpoints. */
import type { CarState, Emit, Medal, PlayerCar, RaceDef, RacePhase, RaceState, WorldSim } from '../contracts';
import { RoutePlanner } from './route';

export const COUNTDOWN = 3;
export const START_RADIUS = 20;
const TRACK_EVERY = 0.05, REPLAN_EVERY = 0.5, PUBLISH_EVERY = 0.1;  // seconds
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
  state: RaceState;
  readonly planner: RoutePlanner;
  private buf = new Float32Array(4096);
  private turn = { street: '', dir: 'straight' as 'left' | 'right' | 'straight', distance: 0 };
  private sinceTrack = 0; private sincePlan = 0; private sincePublish = 0;

  constructor(world: WorldSim, readonly def: RaceDef, private readonly store: BestStore = browserStore) {
    this.planner = new RoutePlanner(world);
    this.planner.setGoal(def.finish.x, def.finish.y, def.finish.z);
    this.state = { phase: 'free', countdown: 0, time: 0, best: store.get(def.id), def, distance: 0, routeDistance: 0, route: NO_ROUTE, nextTurn: null, medal: 'none' };
  }

  /** While true, feed the car zero input (revving the engine is fine). */
  get controlsLocked() { return this.state.phase === 'countdown'; }

  /** True when a press of the confirm button should start the race: parked at the start marker. */
  canStart(player: PlayerCar) { return nearStart(this.state, player.state) && player.state.speed < 6; }

  start(player: PlayerCar) {
    const s = this.state, p = this.def.start;
    player.teleport(p.x, p.y, p.z, p.yaw, 0);
    s.time = 0; s.countdown = COUNTDOWN; s.medal = 'none'; s.phase = 'countdown';
    this.announce = true;
    this.replan(player); this.publish();
  }
  cancel() {
    const s = this.state; if (s.phase === 'free') return;
    s.phase = 'free'; s.countdown = 0; s.time = 0; s.route = NO_ROUTE; s.nextTurn = null; this.announce = true;
  }
  /** start() and cancel() have no emitter, so the phase change goes out with the next step. */
  private announce = false;

  step(dt: number, player: PlayerCar, emit: Emit) {
    const s = this.state, c = player.state, f = this.def.finish;
    if (this.announce) { this.announce = false; emit({ type: 'raceState', phase: s.phase }); }
    s.distance = Math.hypot(f.x - c.pos.x, f.z - c.pos.z);
    if (s.phase === 'countdown') {
      this.hold(player);
      s.countdown -= dt;
      if (s.countdown > 0) return;
      s.countdown = 0; s.time = 0; this.setPhase('racing', emit);
    } else if (s.phase === 'racing') {
      s.time += dt;
      if (s.distance < f.radius && Math.abs(c.pos.y - f.y) < 10) { this.finish(emit); return; }
      this.sincePlan += dt; this.sinceTrack += dt; this.sincePublish += dt;
      if (this.sinceTrack >= TRACK_EVERY) { this.sinceTrack = 0; this.follow(player); }
    }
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
    const c = player.state, p = this.def.start;
    if (Math.hypot(c.pos.x - p.x, c.pos.z - p.z) > 1) player.teleport(p.x, p.y, p.z, p.yaw, 0);
    else if (Math.abs(c.vel.x) + Math.abs(c.vel.z) > 0.02) player.kick(-c.vel.x, 0, -c.vel.z);
  }
  private setPhase(phase: RacePhase, emit: Emit) { this.state.phase = phase; emit({ type: 'raceState', phase }); }
  private finish(emit: Emit) {
    const s = this.state, best = s.best === null || s.time < s.best;
    s.medal = medalFor(this.def, s.time); s.routeDistance = 0; s.route = NO_ROUTE; s.nextTurn = null;
    if (best) { s.best = s.time; this.store.set(this.def.id, s.time); }
    this.setPhase('finished', emit);
    emit({ type: 'raceFinish', time: s.time, medal: s.medal, best });
  }
}
