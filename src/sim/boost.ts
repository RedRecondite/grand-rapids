/**
 * The boost bar. Driving dangerously fills it, holding the button burns it.
 *
 * Supercharge rule: a burn that starts on a full bar is a "chain burn". While it lasts, everything earned goes
 * into a bank instead of the bar. If the bar runs dry without letting go, the bank becomes the next bar and the
 * burn carries on, so good driving can keep boost lit for as long as it stays good.
 */
import type { BoostReason, BoostState, DriveInput, Emit, GameEvent, PlayerCar, WorldSim } from '../contracts';
import { clamp } from '../core/math';
import { T } from './tuning';

/** Shares of a full bar, before T.boostEarn. */
export const BOOST = {
  start: 0.5, igniteMin: 0.08, relightMin: 0.25, minSpeed: 3, full: 0.985,
  nearMiss: 0.07, nearMissOncoming: 0.11,
  /** per second at `refSpeed`, scaled with speed */ oncoming: 0.07, drift: 0.075, refSpeed: 60,
  /** per second in the air, paid on landing */ air: 0.09, airMin: 0.6,
  gate: 0.08, billboard: 0.2, prop: 0.02, jump: 0.15,
  /** a chain needs this much earned during the burn, and pays at least chainRefill */ chainNeed: 0.25, chainRefill: 0.35, chainGain: 1.4,
  lump: 0.5,
} as const;

const CONT = ['oncoming', 'drift'] as const;

export class BoostSystem {
  state: BoostState = { amount: BOOST.start, active: false, chain: 0, oncomingTime: 0 };
  /** what the current chain burn has earned so far, 0 when the burn is an ordinary one */ bank = 0;

  private chainBurn = false; private spent = false;
  private roadAge = 9; private wrongSide = false; private against = false; private grace = 0;
  private readonly acc = { oncoming: 0, drift: 0 }; private readonly age = { oncoming: 0, drift: 0 };

  reset() {
    const s = this.state; s.amount = BOOST.start; s.active = false; s.chain = 0; s.oncomingTime = 0;
    this.bank = 0; this.chainBurn = this.spent = this.wrongSide = false; this.grace = 0; this.acc.oncoming = this.acc.drift = 0;
  }

  /** Returns whether boost burns this step. */
  step(dt: number, player: PlayerCar, input: DriveInput, world: WorldSim, stepEvents: readonly GameEvent[], emit: Emit): boolean {
    const s = this.state, car = player.state;

    for (let i = 0, n = stepEvents.length; i < n; i++) { // n first: emit() may append to the same array
      const e = stepEvents[i];
      if (e.type === 'nearMiss') this.earn(e.oncoming ? BOOST.nearMissOncoming : BOOST.nearMiss, 'near miss', emit);
      else if (e.type === 'smash') this.earn(e.kind === 'billboard' ? BOOST.billboard : e.kind === 'gate' ? BOOST.gate : BOOST.prop, 'smash', emit);
      else if (e.type === 'jump') this.earn(BOOST.jump + clamp(e.distance / 400, 0, 0.15), 'jump', emit);
      else if (e.type === 'land' && e.airTime > BOOST.airMin) this.earn(Math.min(0.3, e.airTime * BOOST.air), 'air', emit);
      else if (e.type === 'driftEnd') this.flush('drift', emit);
    }

    // Oncoming lane
    if ((this.roadAge += dt) >= 0.1) {
      this.roadAge = 0; const r = this.side(car, world); this.against = r > 0;
      // Crossing a junction pauses the count rather than ending it.
      if (r !== 0) { this.wrongSide = r > 0; this.grace = 0.8; } else if ((this.grace -= 0.1) <= 0) this.wrongSide = false;
    }
    if (this.wrongSide && car.speed > 12) {
      s.oncomingTime += dt; if (this.against) this.trickle('oncoming', BOOST.oncoming * Math.min(1.5, car.speed / BOOST.refSpeed) * dt, dt, emit);
    } else if (s.oncomingTime > 0) { s.oncomingTime = 0; this.flush('oncoming', emit); }

    if (car.drifting && car.grounded && car.speed > 8) this.trickle('drift', BOOST.drift * Math.min(1.5, car.speed / BOOST.refSpeed) * dt, dt, emit);
    else if (this.acc.drift > 0) this.flush('drift', emit);

    // Burn
    if (!input.boost) this.spent = false;
    if (s.active) {
      if (!input.boost || car.forwardSpeed < 1) this.stop(emit);
      else {
        s.amount -= dt / Math.max(0.1, T.boostDuration);
        if (s.amount <= 0) this.empty(emit);
      }
    } else if (input.boost && car.forwardSpeed > BOOST.minSpeed && s.amount >= (this.spent ? BOOST.relightMin : BOOST.igniteMin)) {
      s.active = true; s.chain = 0; this.bank = 0; this.chainBurn = s.amount >= BOOST.full; emit({ type: 'boostStart' });
    }
    return s.active;
  }

  private empty(emit: Emit) {
    const s = this.state; s.amount = 0;
    if (this.chainBurn && this.bank > 0) {
      const chained = this.bank >= BOOST.chainNeed;
      if (chained) { s.chain++; emit({ type: 'boostChain', count: s.chain }); }
      s.amount = chained ? clamp(this.bank * BOOST.chainGain, BOOST.chainRefill, 1) : this.bank; this.bank = 0;
      if (chained) { emit({ type: 'boostEarn', amount: s.amount, reason: 'chain' }); return; }
      this.chainBurn = false; if (s.amount >= BOOST.igniteMin) return; // the bank is an ordinary top-up, burn on
    }
    emit({ type: 'boostEmpty' }); this.stop(emit); this.spent = true; // holding on must not sputter back to life on every crumb
  }
  private stop(emit: Emit) {
    const s = this.state; s.active = false; s.chain = 0; this.chainBurn = false;
    s.amount = Math.min(1, s.amount + this.bank); this.bank = 0;       // letting go early cashes the bank in, nothing is lost
    emit({ type: 'boostEnd' });
  }

  private earn(share: number, reason: BoostReason, emit: Emit) {
    const a = share * T.boostEarn; if (a <= 0) return; const s = this.state;
    if (s.active && this.chainBurn) this.bank += a; else s.amount = Math.min(1, s.amount + a);
    emit({ type: 'boostEarn', amount: a, reason });
  }
  /** Continuous sources reach the bar in lumps that a HUD can show. */
  private trickle(k: (typeof CONT)[number], share: number, dt: number, emit: Emit) { this.acc[k] += share; if ((this.age[k] += dt) >= BOOST.lump) this.flush(k, emit); }
  private flush(k: (typeof CONT)[number], emit: Emit) { const a = this.acc[k]; this.acc[k] = 0; this.age[k] = 0; if (a > 1e-4) this.earn(a, k, emit); }

  /** +1 against the traffic, -1 with it, 0 can't tell (junction, off the road, driving across). */
  private side(car: PlayerCar['state'], world: WorldSim): number {
    if (car.speed < 8 || !car.grounded) return 0;
    const p = car.pos, r = world.nearestRoad(p.x, p.y, p.z, 20); if (!r) return 0;
    const e = world.graph.edges[r.edge]; if (r.dist > e.width / 2 + 1) return 0;
    const fx = -Math.sin(r.yaw), fz = -Math.cos(r.yaw), dot = (car.vel.x * fx + car.vel.z * fz) / car.speed;
    if (Math.abs(dot) < 0.75) return 0;
    if (e.oneway) return dot < 0 ? 1 : -1;
    const N = world.graph.nodes, end = r.s < e.len / 2 ? r.s : e.len - r.s, node = N[r.s < e.len / 2 ? e.a : e.b];
    if (node.edges.length > 2 && end < Math.min(12, e.len * 0.3)) return 0;
    const right = (p.x - r.x) * -fz + (p.z - r.z) * fx, lat = dot > 0 ? right : -right;      // > 0 = our own half
    const dead = e.lanes % 2 && e.lanes > 1 ? e.width / e.lanes / 2 : 0.6;                    // turn lane, or straddling the line
    return lat < -dead ? 1 : lat > dead ? -1 : 0;
  }
}
