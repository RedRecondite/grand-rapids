/** Dev page: renders scripted scenarios offline to listen to and to measure. Open /src/audio/audition.html on the dev server. */
import { Surface, type Frame, type GameEvent } from '../contracts';
import { SoundGraph } from './graph';
import { Mixer } from './mixer';

interface Beat { rpm?: number; gear?: number; throttle?: number; speed?: number; boosting?: boolean; slip?: number; surface?: Surface; contact?: boolean; rate?: number; paused?: boolean; countdown?: number; events?: GameEvent[]; muted?: boolean }
interface Scenario { len: number; at: (t: number, once: (time: number) => boolean) => Beat }
const P = { x: 1.5, y: 0, z: -0.5 };
const cruise = { rpm: 0.62, gear: 4, throttle: 1, speed: 45 };
const rpmHold = (rpm: number, throttle: number): Scenario => ({ len: 1.5, at: () => ({ rpm, gear: 3, throttle, speed: 0.01 }) });
const shot = (events: GameEvent[], base: Beat = cruise): Scenario => ({ len: 2.2, at: (_t, once) => ({ ...base, events: once(0.5) ? events : [] }) });

export const SCENARIOS: Record<string, Scenario> = {
  silence: { len: 1, at: () => ({ rpm: 0.05, speed: 0, paused: true }) },
  idle: rpmHold(0.05, 0), rpm25: rpmHold(0.25, 1), rpm50: rpmHold(0.5, 1), rpm75: rpmHold(0.75, 1), rpm100: rpmHold(1, 1), rpm75coast: rpmHold(0.75, 0),
  pullAway: { len: 9, at: (t, once) => { const v = 67 * (1 - Math.exp(-t / 3)), g = Math.min(5, 1 + Math.floor(v / 14)), r = 0.3 + 0.65 * ((v - (g - 1) * 14) / 14); return { speed: v, gear: g, rpm: Math.min(1, r), throttle: t < 8 ? 1 : 0, events: [14, 28, 42, 56].map((s, i) => (once(-3 * Math.log(1 - s / 67)) ? { type: 'gearShift' as const, gear: i + 2 } : null)).filter(e => e !== null) }; } },
  boost: { len: 6, at: (t, once) => ({ ...cruise, rpm: 0.7 + 0.05 * Math.min(t, 5), speed: 60 + 5 * Math.min(t, 5), boosting: t > 1 && t < 5, events: once(1) ? [{ type: 'boostStart' }] : once(5) ? [{ type: 'boostEnd' }] : [] }) },
  drift: { len: 4, at: t => ({ ...cruise, slip: t > 0.8 && t < 3 ? 0.5 + 0.4 * Math.sin((t - 0.8) * 1.4) : 0 }) },
  grass: { len: 3, at: () => ({ ...cruise, speed: 30, surface: Surface.Grass, slip: 0.4 }) },
  bridge: { len: 4, at: t => ({ ...cruise, surface: t > 1 && t < 3 ? Surface.Deck : Surface.Road }) },
  coast70: { len: 2, at: () => ({ rpm: 0.6, gear: 5, throttle: 0, speed: 70 }) },
  jump: { len: 4, at: (t, once) => ({ ...cruise, contact: t < 1 || t > 2.4, events: once(2.4) ? [{ type: 'land', impact: 11, airTime: 1.4, clean: 1 }, { type: 'jump', name: 'x', distance: 60, airTime: 1.4, best: true }] : [] }) },
  scrape: { len: 3, at: t => ({ ...cruise, events: t > 0.5 && t < 2 ? [{ type: 'wallHit', ...P, impact: 4, scrape: true }] : [] }) },
  wallHit: shot([{ type: 'wallHit', ...P, impact: 24, scrape: false }]), trafficHit: shot([{ type: 'trafficHit', ...P, impact: 32 }]),
  nearMiss: shot([{ type: 'nearMiss', ...P, oncoming: true, chain: 1 }]),
  billboard: shot([{ type: 'smash', ...P, kind: 'billboard', total: 9, found: 1 }]), gate: shot([{ type: 'smash', ...P, kind: 'gate', total: 9, found: 1 }]), splash: shot([{ type: 'splash', ...P }]),
  countdown: { len: 5, at: (t, once) => ({ rpm: 0.1, speed: 0, countdown: Math.max(0, 3 - t), events: once(3) ? [{ type: 'raceState', phase: 'racing' }] : [] }) },
  gold: shot([{ type: 'raceFinish', time: 90, medal: 'gold', best: true }], { rpm: 0.2, speed: 10 }),
  slowmo: { len: 3, at: t => ({ ...cruise, rate: t > 1 ? 0.25 : 1 }) },
  mayhem: { len: 4, at: (t, once) => ({ ...cruise, rpm: 0.95, speed: 85, boosting: true, slip: 0.9, events: once(0.5) ? [{ type: 'boostStart' }] : once(1) || once(1.2) || once(1.4) ? [{ type: 'trafficHit', ...P, impact: 40 }, { type: 'wallHit', ...P, impact: 30, scrape: true }, { type: 'land', impact: 14, airTime: 1, clean: 0 }, { type: 'smash', ...P, kind: 'billboard', total: 1, found: 1 }] : [] }) },
};

export async function render(name: string, sr = 44100): Promise<AudioBuffer> {
  const sc = SCENARIOS[name], ctx = new OfflineAudioContext(2, Math.ceil(sc.len * sr), sr), mix = new Mixer(new SoundGraph(ctx)), dt = 1 / 60; let sim = 0;
  const race = { phase: 'free', countdown: 0 } as Frame['race'];
  for (let t = 0; t < sc.len; t += dt) {
    const b = sc.at(t, time => t >= time && t - dt < time), on = b.contact ?? true, surface = b.surface ?? Surface.Road;
    if (!b.paused) sim += dt * (b.rate ?? 1);
    race.phase = b.countdown ? 'countdown' : 'free'; race.countdown = b.countdown ?? 0;
    const car = { pos: { x: 0, y: 0, z: 0 }, vel: { x: 0, y: 0, z: 0 }, yaw: 0, speed: b.speed ?? 0, grounded: on, boosting: !!b.boosting, throttle: b.throttle ?? 0, gear: b.gear ?? 1, rpm: b.rpm ?? 0.05, surface, wheels: [0, 1, 2, 3].map(() => ({ contact: on, slip: b.slip ?? 0, surface })) };
    mix.frame({ dt, time: sim, car, boost: { amount: 0.5 }, race, events: b.events ?? [], paused: !!b.paused } as unknown as Frame, t);
  }
  return ctx.startRendering();
}

/** Level and brightness over a window. Centroid from a plain DFT on log-spaced bands is close enough here. */
export function measure(buf: AudioBuffer, from = 0.3, to = buf.duration) {
  const l = buf.getChannelData(0), r = buf.getChannelData(1), a = Math.floor(from * buf.sampleRate), b = Math.min(l.length, Math.floor(to * buf.sampleRate));
  let peak = 0, sum = 0, sl = 0, sr = 0, jump = 0; for (let i = a; i < b; i++) { const p = Math.max(Math.abs(l[i]), Math.abs(r[i])); if (p > peak) peak = p; sum += (l[i] ** 2 + r[i] ** 2) / 2; sl += l[i] ** 2; sr += r[i] ** 2; if (i > a) jump = Math.max(jump, Math.abs(l[i] - l[i - 1])); }
  let num = 0, den = 0, best = 0, bestF = 0; const N = Math.min(16384, b - a), w = 2 * Math.PI / buf.sampleRate;
  for (let f = 30; f < 14000; f *= 1.025) { let re = 0, im = 0; for (let i = 0; i < N; i++) { const x = (l[a + i] + r[a + i]) * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / N)); re += x * Math.cos(w * f * i); im += x * Math.sin(w * f * i); } const p = re * re + im * im; num += f * p * f; den += p * f; if (p > best) { best = p; bestF = f; } }
  const db = (x: number) => Math.round(200 * Math.log10(Math.max(x, 1e-9))) / 10;
  return { peakDb: db(peak), rmsDb: db(Math.sqrt(sum / (b - a))), balance: Math.round(100 * (sr - sl) / (sr + sl || 1)) / 100, centroid: Math.round(den ? num / den : 0), top: Math.round(bestF), jump: Math.round(jump * 100) / 100, nan: Number.isNaN(sum) };
}

Object.assign(window, { SCENARIOS, render, measure });
const out = document.getElementById('o')!, ctx = new AudioContext();
for (const name of Object.keys(SCENARIOS)) { const b = document.createElement('button'); b.textContent = name; b.onclick = async () => { const buf = await render(name); out.textContent = `${name} ${JSON.stringify(measure(buf))}`; void ctx.resume(); const s = ctx.createBufferSource(); s.buffer = buf; s.connect(ctx.destination); s.start(); }; document.getElementById('b')!.append(b); }
