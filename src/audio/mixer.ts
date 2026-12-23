/** Turns game frames into sound: decides what plays and how loud. The nodes themselves live in graph.ts. */
import { Surface, type Frame, type GameEvent } from '../contracts';
import { clamp, damp, smoothstep } from '../core/math';
import { restLoops, type SoundGraph } from './graph';
import type { SoundName } from './sounds';

const isSoft = (s: Surface) => s === Surface.Grass || s === Surface.Path || s === Surface.Water;

export class Mixer {
  private s = restLoops();
  private lastTime = NaN; private lastT = 0; private simAvg = 1; private count = -1; private wasDeck = false; private lifted = true;
  private earned = 0; private until: Partial<Record<string, number>> = {};
  muted = false;
  constructor(private g: SoundGraph) {}

  frame(f: Frame, t: number) {
    // Paced by the audio clock: frame.dt may be scaled or zero in slow motion and pauses.
    const s = this.s, c = f.car, dt = clamp(t - this.lastT, 0.001, 0.1); this.lastT = t;
    // Slow motion shows up as sim time lagging the clock. Both are averaged, since the audio clock moves in coarse steps.
    const simDt = f.time - this.lastTime; this.lastTime = f.time;
    if (!f.paused && simDt >= 0 && simDt < 0.2) { this.simAvg = damp(this.simAvg, simDt / dt, 10, dt); s.rate = this.simAvg > 0.9 ? 1 : Math.max(0.1, this.simAvg); }
    s.paused = f.paused; s.muted = this.muted;

    let hardMax = 0, hardSum = 0, soft = 0, contact = 0;
    for (const w of c.wheels) { if (!w.contact) continue; contact++; if (isSoft(w.surface)) soft = Math.max(soft, w.slip); else { hardMax = Math.max(hardMax, w.slip); hardSum += w.slip; } }
    const moving = smoothstep(3, 14, c.speed);
    s.contact = c.wheels.length ? contact / c.wheels.length : c.grounded ? 1 : 0;
    s.squeal = damp(s.squeal, smoothstep(0.15, 0.95, 0.6 * hardMax + 0.1 * hardSum) * moving, 16, dt);
    s.dirt = damp(s.dirt, clamp(soft, 0, 1) * moving, 16, dt);
    if (s.squeal < 0.002) s.squeal = 0; if (s.dirt < 0.002) s.dirt = 0;
    s.surface = c.surface; s.speed = c.speed; s.rpm = c.rpm; s.gear = c.gear;
    const load = c.boosting ? 1 : c.throttle;
    s.load = damp(s.load, load, 14, dt);
    s.boostTime = c.boosting ? s.boostTime + dt : 0; s.boost = c.boosting ? 1 : 0;
    s.scrape = damp(s.scrape, 0, 11, dt); if (s.scrape < 0.004) s.scrape = 0;

    // Overrun crackle after lifting off at high revs
    if (load > 0.6) this.lifted = false;
    else if (load < 0.1 && !this.lifted) { this.lifted = true; if (c.rpm > 0.5 && !f.paused) for (let i = 0, d = 0.06; i < 3; i++) { this.g.play('pop', t, { gain: 0.1 + Math.random() * 0.12, rate: 0.8 + Math.random() * 0.5, delay: d }); d += 0.05 + Math.random() * 0.13; } }

    // Bridges: the expansion joint at each end
    const deck = c.surface === Surface.Deck;
    if (deck !== this.wasDeck) { if (c.grounded && c.speed > 5 && this.free('joint', t, 0.5)) this.g.play('joint', t, { gain: 0.35 * smoothstep(5, 50, c.speed) + 0.1, rate: 0.9 + c.speed / 200 }); this.wasDeck = deck; }

    for (const e of f.events) this.event(e, f, t);

    const n = f.race.phase === 'countdown' ? Math.ceil(f.race.countdown) : -1;
    if (n !== this.count) { if (n > 0 && n <= 3) this.g.play('beep', t, { gain: 0.4, ui: true }); this.count = n; }
    this.g.set(s, t);
  }

  /** True at most once per `gap` seconds for each key. */
  private free(key: string, t: number, gap: number) { if (t < (this.until[key] ?? -1)) return false; this.until[key] = t + gap; return true; }
  /** -1 left .. 1 right of the car. */
  private side(e: { x: number; z: number }, f: Frame) { const c = f.car, dx = e.x - c.pos.x, dz = e.z - c.pos.z, d = Math.hypot(dx, dz); return d < 0.05 ? 0 : (dx * Math.cos(c.yaw) - dz * Math.sin(c.yaw)) / d; }

  private event(e: GameEvent, f: Frame, t: number) {
    const g = this.g, vary = 0.94 + Math.random() * 0.12, ui = true;
    switch (e.type) {
      case 'wallHit': {
        if (e.scrape) this.s.scrape = Math.max(this.s.scrape, clamp(0.3 + e.impact / 14, 0, 1) * smoothstep(2, 25, f.car.speed));
        const k = clamp(e.impact / 28, 0, 1);
        if (k > (e.scrape ? 0.14 : 0.03) && this.free('hit', t, 0.11)) { g.play('hit', t, { gain: 0.25 + 0.75 * Math.sqrt(k), rate: vary * (1.15 - 0.3 * k), pan: this.side(e, f) * 0.6 }); if (k > 0.3) { g.duck(t, 0.55 * k); if (k > 0.55) g.play('crunchA', t, { gain: k * 0.6, rate: vary * 0.85 }); } }
        break;
      }
      case 'trafficHit': {
        const k = clamp(e.impact / 30, 0.1, 1);
        if (this.free('crunch', t, 0.09)) { g.play(Math.random() < 0.5 ? 'crunchA' : 'crunchB', t, { gain: 0.45 + 0.6 * k, rate: vary * (1.12 - 0.24 * k), pan: this.side(e, f) * 0.6 }); g.duck(t, 0.3 + 0.4 * k, 0.3); }
        break;
      }
      case 'land': { const k = clamp(e.impact / 14, 0, 1); if (k > 0.08 && this.free('land', t, 0.12)) { g.play('land', t, { gain: 0.25 + 0.8 * k, rate: vary * (1.2 - 0.35 * k) }); if (k > 0.6) g.duck(t, 0.35 * k); } break; }
      case 'gearShift': if (this.free('shift', t, 0.12)) { g.gearDip(t, 0.35 + 0.35 * this.s.load); g.play('shift', t, { gain: 0.12 + 0.18 * this.s.load, rate: vary }); } break;
      case 'boostStart': if (this.free('ignite', t, 0.12)) g.play('whoomp', t, { gain: 0.85, rate: vary }); break;
      case 'boostEnd': if (this.s.boostTime > 0.15 && this.free('boostOut', t, 0.2)) g.play('boostOut', t, { gain: 0.22, rate: vary }); break;
      case 'boostEmpty': g.play('boostOut', t, { gain: 0.3, rate: 0.75 }); break;
      case 'boostChain': g.play('chain', t, { gain: 0.3, rate: Math.min(1.6, 0.94 + 0.08 * e.count), ui }); break;
      case 'boostEarn': // drift and oncoming earn a little every step: gather it up and tick at a readable pace
        this.earned += e.amount;
        if (this.earned > 0.012 && this.free('tick', t, 0.1)) { g.play('tick', t, { gain: clamp(0.05 + this.earned * 0.6, 0.05, 0.15), rate: 0.8 + 0.7 * clamp(f.boost.amount, 0, 1), ui }); this.earned = 0; }
        break;
      case 'nearMiss': {
        if (!this.free('whoosh', t, 0.07)) break;
        const side = Math.sign(this.side(e, f)) || 1, k = smoothstep(12, 70, f.car.speed);
        // Pitch and pan both sweep past the ear: high and ahead, then low and behind
        g.play('whoosh', t, { gain: 0.8 + 0.6 * k, rate: (e.oncoming ? 1.3 : 1.05) + 0.25 * k, rateTo: e.oncoming ? 0.72 : 0.85, pan: side * 0.35, panTo: side, glide: 0.28 });
        g.duck(t, 0.3, 0.15);
        if (e.oncoming && Math.random() < 0.4 && this.free('horn', t, 1.6)) g.play('horn', t, { gain: 0.16, rate: 1.16 * vary, rateTo: 0.84 * vary, pan: side * 0.2, panTo: side * 0.9, glide: 0.4 });
        break;
      }
      case 'smash': {
        const pan = this.side(e, f) * 0.3;
        if (e.kind === 'billboard') { g.play('billboard', t, { gain: 1, rate: vary, pan }); g.play('jingle', t, { gain: 0.24, delay: 0.22, ui }); g.duck(t, 0.4, 0.3); }
        else if (e.kind === 'gate') { g.play('gate', t, { gain: 0.75, rate: vary, pan }); g.play('jingle', t, { gain: 0.15, rate: 0.84, delay: 0.12, ui }); }
        else if (this.free('prop', t, 0.05)) g.play('prop', t, { gain: 0.5, rate: vary * (0.85 + Math.random() * 0.3), pan });
        break;
      }
      case 'jump': g.play('jingle', t, { gain: e.best ? 0.28 : 0.18, rate: e.best ? 1.12 : 1, delay: 0.1, ui }); break;
      case 'splash': g.play('splash', t, { gain: 1 }); g.duck(t, 0.75, 0.6); break;
      case 'respawn': g.play('respawn', t, { gain: 0.3 }); break;
      case 'raceState': if (e.phase === 'racing') g.play('go', t, { gain: 0.42, ui }); break;
      case 'raceCheckpoint': g.play('checkpoint', t, { gain: 0.35, ui }); break;
      case 'raceFinish': { const m: SoundName = e.medal === 'none' ? 'nomedal' : e.medal; g.play(m, t, { gain: 0.5, ui }); g.duck(t, 0.45, 1); break; }
    }
  }
}
