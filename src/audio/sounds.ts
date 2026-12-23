/** One-shot sounds, rendered once into sample arrays with plain maths. No Web Audio here, so it runs in Node too. */
import { clamp, lerp, mulberry32, smoothstep } from '../core/math';

export type SoundName = 'whoomp' | 'boostOut' | 'shift' | 'hit' | 'crunchA' | 'crunchB' | 'land' | 'whoosh' | 'horn' | 'gate' | 'billboard' | 'prop' | 'splash'
  | 'tick' | 'beep' | 'go' | 'checkpoint' | 'gold' | 'silver' | 'bronze' | 'nomedal' | 'jingle' | 'chain' | 'pop' | 'respawn' | 'joint';

const TAU = Math.PI * 2;
/** State-variable filter, stable while its frequency is swept every sample. */
class Svf {
  lp = 0; bp = 0; hp = 0; private a = 0; private b = 0;
  constructor(private sr: number) {}
  run(x: number, f: number, q: number) {
    const g = Math.tan(Math.PI * Math.min(f, this.sr * 0.45) / this.sr), k = 1 / q, d = 1 / (1 + g * (g + k));
    const v3 = x - this.b, v1 = d * (this.a + g * v3), v2 = this.b + g * v1;
    this.a = 2 * v1 - this.a; this.b = 2 * v2 - this.b;
    this.lp = v2; this.bp = v1 * k; this.hp = x - k * v1 - v2; return this;
  }
}
/** Percussive envelope: `a` seconds up, then exponential decay with time constant `d`. */
const env = (t: number, a: number, d: number) => (t < 0 ? 0 : t < a ? t / a : Math.exp(-(t - a) / d));

export function renderSounds(sr: number): Record<SoundName, Float32Array> {
  const rnd = mulberry32(616), noise = () => rnd() * 2 - 1;
  /** `fat` > 0 saturates the result: impacts need body, not just a tall first spike the limiter would eat. */
  const make = (dur: number, f: (t: number) => number, fat = 0) => {
    const n = Math.floor(dur * sr), o = new Float32Array(n); let peak = 1e-6;
    for (let i = 0; i < n; i++) { const v = f(i / sr); o[i] = fat ? Math.tanh(v * fat) : v; peak = Math.max(peak, Math.abs(o[i])); }
    const inN = Math.floor(0.0015 * sr), outN = Math.floor(Math.min(0.03, dur * 0.2) * sr);
    for (let i = 0; i < n; i++) o[i] *= 0.9 / peak * Math.min(1, i / inN, (n - 1 - i) / outN);
    return o;
  };
  const svf = () => new Svf(sr);
  /** Sine whose pitch falls from f0 to f1. */
  const drop = (f0: number, f1: number, tau: number) => { let p = 0; return (t: number) => { p += TAU * (f1 + (f0 - f1) * Math.exp(-t / tau)) / sr; return Math.sin(p); }; };
  /** Struck metal: inharmonic partials with their own decays. */
  const ring = (fs: number[], decay: number) => { const ph = fs.map(() => rnd() * TAU); return (t: number) => { let s = 0; for (let i = 0; i < fs.length; i++) s += Math.sin(ph[i] + TAU * fs[i] * t) * Math.exp(-t / (decay / (1 + i * 0.35))) / (1 + i * 0.4); return s; }; };
  /** Random little impacts: glass, splinters, debris. */
  const grains = (count: number, t0: number, t1: number, fLo: number, fHi: number, decay: number) => {
    const g = Array.from({ length: count }, () => { const u = rnd(); return { t: lerp(t0, t1, u * u), f: lerp(fLo, fHi, rnd()), a: (0.3 + rnd() * 0.7) * (1 - 0.6 * u), d: decay * (0.5 + rnd()) }; });
    return (t: number) => { let s = 0; for (const x of g) { const k = t - x.t; if (k > 0 && k < x.d * 7) s += Math.sin(TAU * x.f * k) * x.a * Math.exp(-k / x.d); } return s; };
  };
  /** Noise whose loudness jumps around, like sheet metal folding. */
  const crumple = (rate: number) => { let a = 1, next = 0; return (t: number) => { if (t >= next) { a = 0.15 + rnd() * 0.85; next = t + (0.4 + rnd()) / rate; } return noise() * a; }; };
  const note = (f: number, t: number, d: number) => (t < 0 ? 0 : (Math.sin(TAU * f * t) + 0.35 * Math.sin(TAU * 2 * f * t) * Math.exp(-t / (d * 0.5)) + 0.18 * Math.sin(TAU * 3.01 * f * t) * Math.exp(-t / (d * 0.25))) * env(t, 0.004, d));
  const tune = (dur: number, notes: [f: number, at: number, d: number][]) => make(dur, t => { let s = 0; for (const [f, at, d] of notes) s += note(f, t - at, d); return s; });

  const crash = (seed: number) => {
    const body = drop(120, 42, 0.05), f1 = svf(), f2 = svf(), c1 = crumple(70), c2 = crumple(38), metal = ring([310 * seed, 517, 843 * seed, 1310, 2105, 3170 * seed], 0.16), glass = grains(46, 0.03, 0.75, 2800, 7200, 0.018), bits = grains(16, 0.12, 0.8, 500, 1700, 0.02);
    return make(1.05, t => 0.85 * body(t) * env(t, 0.002, 0.16) + 2.3 * f1.run(c1(t), 900 * seed + 1400 * Math.exp(-t / 0.06), 0.8).bp * env(t, 0.001, 0.16)
      + 1.5 * f2.run(c2(t), 2600, 0.7).bp * env(t, 0.003, 0.26) + 0.28 * metal(t) + 0.13 * glass(t) + 0.14 * bits(t), 2.6);
  };

  const R = {} as Record<SoundName, Float32Array>;
  { const s = drop(170, 40, 0.09), f = svf(), g = svf();
    R.whoomp = make(1, t => 1.1 * s(t) * env(t, 0.012, 0.2) + 1.0 * f.run(noise(), 350 + 2100 * Math.exp(-((t - 0.07) ** 2) / 0.004) + 500 * Math.exp(-t / 0.3), 0.9).lp * env(t, 0.03, 0.17) + 0.15 * g.run(noise(), 5200, 0.8).bp * env(t, 0.004, 0.05), 1.6); }
  { const f = svf(); R.boostOut = make(0.55, t => f.run(noise(), 380 + 2600 * Math.exp(-t / 0.11), 1.6).bp * env(t, 0.008, 0.13)); }
  { const s = drop(180, 75, 0.02), f = svf(), g = svf(); R.shift = make(0.26, t => s(t) * env(t, 0.001, 0.025) + 0.5 * f.run(noise(), 1500, 0.8).bp * env(t, 0.001, 0.008) + 0.38 * g.run(noise(), 3600 - 5000 * t, 1.2).bp * env(t - 0.03, 0.012, 0.05)); }
  { const s = drop(135, 50, 0.035), f = svf(), c = crumple(90), m = ring([392, 701, 1187, 1810, 2640], 0.13);
    R.hit = make(0.6, t => 0.9 * s(t) * env(t, 0.001, 0.075) + 1.9 * f.run(c(t), 1500 + 1500 * Math.exp(-t / 0.03), 0.8).bp * env(t, 0.001, 0.065) + 0.3 * m(t), 2.2); }
  R.crunchA = crash(1); R.crunchB = crash(1.22);
  { const s = drop(105, 40, 0.05), f = svf(), b = grains(9, 0.02, 0.2, 240, 900, 0.014); R.land = make(0.5, t => 1.4 * s(t) * env(t, 0.003, 0.1) + 0.9 * f.run(noise(), 260 + 900 * Math.exp(-t / 0.02), 0.8).lp * env(t, 0.002, 0.05) + 0.14 * b(t), 2); }
  { const f = svf(), g = svf(); // loudest at 0.16 s, which is when the other car is level with the player's ear
    R.whoosh = make(0.62, t => { const k = t - 0.16, a = k < 0 ? Math.exp(-(k * k) / 0.0034) : Math.exp(-k / 0.15), sweep = 1 - smoothstep(-0.05, 0.16, k); return a * (1.3 * f.run(noise(), lerp(380, 1500, sweep), 1.3).bp + 0.8 * g.run(noise(), lerp(130, 330, sweep), 1.1).bp); }, 2.2); }
  { const f = svf(); let p = 0, q = 0; const saw = (x: number) => 2 * (x - Math.floor(x)) - 1; R.horn = make(0.85, t => { p += 392 / sr; q += 494 / sr; return f.run(saw(p) + saw(q), 1500, 0.9).lp * smoothstep(0, 0.02, t) * (1 - smoothstep(0.55, 0.82, t)); }); }
  { const f = svf(), s = drop(260, 110, 0.02), w = grains(22, 0, 0.16, 600, 2300, 0.008), j = grains(26, 0.03, 0.5, 2300, 5200, 0.035); R.gate = make(0.7, t => 0.9 * s(t) * env(t, 0.001, 0.04) + 1.1 * f.run(noise(), 1700, 0.7).bp * env(t, 0.001, 0.03) + 0.5 * w(t) + 0.16 * j(t)); }
  { const s = drop(110, 44, 0.06), f = svf(), g = svf(), w = grains(40, 0, 0.35, 350, 1900, 0.01), late = grains(30, 0.25, 1.1, 500, 3000, 0.01), c = crumple(45);
    R.billboard = make(1.35, t => 0.9 * s(t) * env(t, 0.002, 0.16) + 2 * f.run(noise(), 1300 + 2500 * Math.exp(-t / 0.03), 0.7).bp * env(t, 0.001, 0.05) + 1.7 * g.run(c(t), 1900 - 900 * clamp(t, 0, 1), 0.9).bp * env(t - 0.03, 0.03, 0.22) + 0.5 * w(t) + 0.22 * late(t), 2); }
  { const s = drop(420, 190, 0.02), f = svf(); R.prop = make(0.28, t => s(t) * env(t, 0.001, 0.04) + 0.7 * f.run(noise(), 1400, 0.8).bp * env(t, 0.001, 0.025)); }
  { const s = drop(90, 45, 0.08), f = svf(), g = svf(), b = Array.from({ length: 26 }, () => ({ t: 0.2 + rnd() * 1.1, f: 300 + rnd() * 700, a: rnd() })); R.splash = make(1.6, t => { let bub = 0; for (const x of b) { const k = t - x.t; if (k > 0 && k < 0.06) bub += Math.sin(TAU * x.f * k * (1 + 9 * k)) * x.a * Math.sin(Math.PI * k / 0.06); } return 1.1 * s(t) * env(t, 0.004, 0.14) + 1.3 * f.run(noise(), 450 + 3800 * Math.exp(-t / 0.25), 0.7).lp * env(t, 0.012, 0.2) + 0.5 * g.run(noise(), 2600, 0.6).bp * env(t - 0.1, 0.08, 0.35) + 0.14 * bub; }, 1.8); }
  R.tick = make(0.09, t => (Math.sin(TAU * 1250 * t) + 0.4 * Math.sin(TAU * 2500 * t)) * env(t, 0.002, 0.018));
  R.beep = make(0.24, t => (Math.sin(TAU * 660 * t) + 0.3 * Math.sin(TAU * 1980 * t)) * smoothstep(0, 0.006, t) * (1 - smoothstep(0.13, 0.22, t)));
  R.go = make(0.75, t => (Math.sin(TAU * 1320 * t) + 0.3 * Math.sin(TAU * 1980 * t) + 0.5 * Math.sin(TAU * 660 * t)) * smoothstep(0, 0.006, t) * Math.exp(-t / 0.35));
  R.checkpoint = tune(0.8, [[784, 0, 0.12], [1175, 0.09, 0.25]]);
  R.jingle = tune(0.9, [[659, 0, 0.1], [880, 0.07, 0.12], [1319, 0.14, 0.28]]);
  R.gold = tune(2.1, [[523, 0, 0.2], [659, 0.12, 0.2], [784, 0.24, 0.25], [1047, 0.38, 0.7], [1319, 0.38, 0.6], [784, 0.38, 0.6], [262, 0.38, 0.6]]);
  R.silver = tune(1.7, [[523, 0, 0.2], [659, 0.12, 0.2], [784, 0.26, 0.55], [1047, 0.26, 0.5], [262, 0.26, 0.5]]);
  R.bronze = tune(1.4, [[523, 0, 0.2], [698, 0.14, 0.5], [880, 0.14, 0.4], [349, 0.14, 0.4]]);
  R.nomedal = tune(1.2, [[440, 0, 0.2], [349, 0.18, 0.45], [175, 0.18, 0.4]]);
  { let p = 0; const f = svf(); R.chain = make(0.75, t => { p += (300 + 900 * smoothstep(0, 0.45, t)) / sr; const saw = 2 * (p % 1) - 1; return f.run(saw + 0.5 * noise() * t, 700 + 3600 * smoothstep(0, 0.45, t), 1.8).lp * smoothstep(0, 0.05, t) * (1 - smoothstep(0.42, 0.72, t)); }); }
  { const s = drop(190, 80, 0.012), f = svf(); R.pop = make(0.14, t => s(t) * env(t, 0.001, 0.018) + 1.4 * f.run(noise(), 900, 0.8).bp * env(t, 0.001, 0.02)); }
  { const f = svf(); R.respawn = make(0.6, t => f.run(noise(), 300 + 2600 * (t / 0.6) ** 2, 2.2).bp * (t / 0.45) ** 2 * (1 - smoothstep(0.45, 0.6, t))); }
  { const s = drop(120, 62, 0.02), s2 = drop(120, 62, 0.02), f = svf(); R.joint = make(0.24, t => s(t) * env(t, 0.001, 0.025) + (t > 0.055 ? 0.8 * s2(t - 0.055) * env(t - 0.055, 0.001, 0.025) : 0) + 0.3 * f.run(noise(), 700, 0.8).bp * (env(t, 0.001, 0.012) + env(t - 0.055, 0.001, 0.012))); }
  return R;
}

/** Slow random drift in -1..1, looped, for pitch wobble. */
export function renderWobble(sr: number, seconds: number, hz: number): Float32Array {
  const rnd = mulberry32(49503), n = Math.floor(sr * seconds), k = Math.max(4, Math.round(seconds * hz)), p = Array.from({ length: k }, () => rnd() * 2 - 1), o = new Float32Array(n);
  for (let i = 0; i < n; i++) { const u = (i / n) * k, a = Math.floor(u), f = u - a; o[i] = lerp(p[a % k], p[(a + 1) % k], f * f * (3 - 2 * f)); }
  return o;
}
export function renderNoise(n: number, seed: number): Float32Array { const rnd = mulberry32(seed), o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = rnd() * 2 - 1; return o; }

/**
 * Fourier terms of one V8 engine cycle: eight pulses, deliberately unequal, because the two exhaust banks of a
 * cross-plane V8 do not fire evenly. The inequality is what gives the burble below the firing note.
 */
export function v8Harmonics(terms: number, uneven: number): { real: Float32Array; imag: Float32Array } {
  const amp = [1, 0.35, 0.55, 0.95, 0.3, 1, 0.8, 0.45], late = [0, 0.1, 0.05, -0.04, 0.12, 0, -0.05, 0.08];
  const real = new Float32Array(terms), imag = new Float32Array(terms);
  for (let k = 1; k < terms; k++) {
    const shape = 1 / (1 + (k / 14) ** 1.35) * (k < 3 ? 0.5 : 1);
    for (let i = 0; i < 8; i++) { const a = lerp(0.68, amp[i], uneven), ph = TAU * k * (i + late[i] * uneven) / 8 - k * 0.12; real[k] += a * Math.cos(ph) * shape; imag[k] += a * Math.sin(ph) * shape; }
  }
  return { real, imag };
}

/** Sample rate of everything rendered here. Web Audio resamples; 32 kHz keeps the hiss and saves a third of the work. */
export const SAMPLE_RATE = 32000;
let cache: { shots: Record<SoundName, Float32Array>; noise: Float32Array[]; wobble: Float32Array } | null = null;
/** Takes a few hundred ms the first time, so the game calls it while loading rather than on the first click. */
export const samples = () => (cache ??= { shots: renderSounds(SAMPLE_RATE), noise: [renderNoise(SAMPLE_RATE * 3, 1), renderNoise(SAMPLE_RATE * 3, 2)], wobble: renderWobble(SAMPLE_RATE, 4, 11) });
