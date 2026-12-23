/** All Web Audio nodes. Takes any BaseAudioContext and explicit times, so scenarios can be rendered offline. */
import { Surface } from '../contracts';
import { clamp, lerp, smoothstep } from '../core/math';
import { SAMPLE_RATE, samples, v8Harmonics, type SoundName } from './sounds';

/** Smoothed parameter that skips redundant writes, which would otherwise pile up in the automation timeline. */
class Param {
  private last = NaN;
  constructor(private p: AudioParam, private tau: number) {}
  to(v: number, t: number) {
    if (!Number.isFinite(v) || Math.abs(v - this.last) <= Math.abs(this.last) * 0.004 + 1e-5) return;
    this.last = v; this.p.setTargetAtTime(v, t, this.tau);
  }
}

/** Everything continuous, 0..1 unless noted. */
export interface LoopState {
  rpm: number; gear: number; load: number;
  boost: number; /** seconds since ignition */ boostTime: number;
  speed: number; // m/s
  squeal: number; /** sliding on soft ground */ dirt: number;
  surface: Surface; /** share of wheels on the ground */ contact: number;
  scrape: number;
  /** simulation speed, 1 = normal */ rate: number;
  paused: boolean; muted: boolean;
}
export const restLoops = (): LoopState => ({ rpm: 0.05, gear: 1, load: 0, boost: 0, boostTime: 0, speed: 0, squeal: 0, dirt: 0, surface: Surface.Road, contact: 1, scrape: 0, rate: 1, paused: false, muted: false });

export interface PlayOpts { gain?: number; rate?: number; /** glide the pitch to this... */ rateTo?: number; pan?: number; panTo?: number; /** ...over this many seconds */ glide?: number; ui?: boolean; delay?: number }

const MAX_VOICES = 18;

export class SoundGraph {
  private buffers = new Map<SoundName, AudioBuffer>();
  private voices: number[] = []; // end times
  private world: GainNode; private loops: GainNode; private ui: GainNode; private shift: GainNode;
  private p: Record<string, Param> = {};

  constructor(readonly ctx: BaseAudioContext, dest: AudioNode = ctx.destination) {
    const c = ctx, sr = SAMPLE_RATE, now = c.currentTime;
    const gain = (v: number, to?: AudioNode | AudioParam) => { const g = c.createGain(); g.gain.value = v; if (to instanceof AudioParam) g.connect(to); else if (to) g.connect(to); return g; };
    const filt = (type: BiquadFilterType, f: number, q: number, to?: AudioNode, db = 0) => { const n = c.createBiquadFilter(); n.type = type; n.frequency.value = f; n.Q.value = q; n.gain.value = db; if (to) n.connect(to); return n; };
    const osc = (type: OscillatorType | PeriodicWave, f: number, to: AudioNode) => { const o = c.createOscillator(); if (type instanceof PeriodicWave) o.setPeriodicWave(type); else o.type = type; o.frequency.value = f; o.connect(to); o.start(now); return o; };
    const loop = (chs: Float32Array[]) => { const b = c.createBuffer(chs.length, chs[0].length, sr); chs.forEach((d, i) => b.getChannelData(i).set(d)); const s = c.createBufferSource(); s.buffer = b; s.loop = true; s.start(now); return s; };
    const P = (name: string, param: AudioParam, tau: number) => { this.p[name] = new Param(param, tau); };

    // ── Output: buses -> slow-motion filter -> limiter ──
    const limiter = c.createDynamicsCompressor(); limiter.threshold.value = -10; limiter.knee.value = 6; limiter.ratio.value = 16; limiter.attack.value = 0.002; limiter.release.value = 0.16;
    // Browsers add make-up gain to this node (about +5 dB at these settings). Taken back out here, then a soft clip for stray peaks.
    const clip = c.createWaveShaper(); clip.curve = shaper(x => (Math.abs(x) < 0.75 ? x : Math.sign(x) * (0.75 + 0.22 * Math.tanh((Math.abs(x) - 0.75) / 0.22))));
    const master = gain(0.8, clip); clip.connect(dest); limiter.connect(master); P('master', master.gain, 0.03);
    this.ui = gain(1, limiter);
    const slow = filt('lowpass', 20000, 0.5, limiter); P('slowHz', slow.frequency, 0.08);
    this.world = gain(1, slow); P('world', this.world.gain, 0.06);
    this.loops = gain(1, this.world);

    const data = samples(), white = loop(data.noise), wobble = loop([data.wobble]);

    // ── Engine: two slightly detuned V8 cycles -> saturation -> load filter -> fixed body resonances ──
    this.shift = gain(1, this.loops);
    const eng = gain(0, this.shift); P('engGain', eng.gain, 0.05);
    const body3 = filt('peaking', 1150, 1.4, eng, 5), body2 = filt('peaking', 390, 1.6, body3, 6), body1 = filt('peaking', 118, 1.3, body2, 7);
    const hp = filt('highpass', 38, 0.7, body1), lp = filt('lowpass', 800, 0.8, hp); P('engHz', lp.frequency, 0.05);
    const sat = c.createWaveShaper(); sat.curve = shaper(x => Math.tanh(x * 3.2 + 0.25) - 0.245); sat.connect(lp);
    const drive = gain(0.4, sat); P('engDrive', drive.gain, 0.05);
    const wave = (u: number) => { const h = v8Harmonics(96, u); return c.createPeriodicWave(h.real, h.imag); };
    const e1 = osc(wave(1), 8, gain(0.95, drive)), e2 = osc(wave(0.55), 8, gain(0.36, drive)); e2.detune.value = 9;
    P('eng1', e1.frequency, 0.028); P('eng2', e2.frequency, 0.028);
    const drift = gain(7); wobble.connect(drift); drift.connect(e1.detune); // cents. A perfectly steady pitch sounds electronic
    // Combustion noise: hiss that opens with every firing pulse. Intake: a resonance that climbs with revs.
    const comb = gain(0, drive), combAm = gain(0); white.connect(filt('bandpass', 1700, 0.5, comb)); e2.connect(combAm); combAm.connect(comb.gain); P('comb', combAm.gain, 0.05);
    const intake = gain(0, this.shift), inBp = filt('bandpass', 300, 2.6, intake); lp.connect(inBp); white.connect(gain(0.35, inBp)); P('intake', intake.gain, 0.06); P('intakeHz', inBp.frequency, 0.05);

    // ── Boost: roar, hiss, sub, whistle ──
    const roar = gain(0, this.loops), roarBp = filt('bandpass', 420, 0.55, roar), hiss = gain(0, this.loops); white.connect(roarBp); white.connect(filt('highpass', 3800, 0.6, hiss));
    P('roar', roar.gain, 0.05); P('roarHz', roarBp.frequency, 0.1); P('hiss', hiss.gain, 0.06);
    const flutter = gain(0.0, roar.gain); wobble.connect(flutter); P('flutter', flutter.gain, 0.05);
    const sub = gain(0, this.loops); osc('sine', 47, sub); P('sub', sub.gain, 0.06);
    const whistle = gain(0, this.loops), w1 = osc('sine', 900, whistle), w2 = osc('triangle', 1350, gain(0.35, whistle)); P('whistle', whistle.gain, 0.12); P('w1', w1.frequency, 0.06); P('w2', w2.frequency, 0.06);
    const wWob = gain(14); wobble.connect(wWob); wWob.connect(w1.detune); wWob.connect(w2.detune);

    // ── Wind and road ──
    const wind = gain(0, this.loops), windBp = filt('bandpass', 500, 0.6, wind); white.connect(windBp); P('wind', wind.gain, 0.1); P('windHz', windBp.frequency, 0.1);
    const gust = gain(0, wind.gain); wobble.connect(gust); P('gust', gust.gain, 0.1);
    const road = gain(0, this.loops), roadLp = filt('lowpass', 220, 0.9, road); white.connect(roadLp); P('road', road.gain, 0.05); P('roadHz', roadLp.frequency, 0.06);
    const hollow = gain(0, this.loops); white.connect(filt('bandpass', 142, 7, hollow)); P('hollow', hollow.gain, 0.05); // bridge decks and ramps ring
    const lumps = gain(0, road.gain); wobble.connect(lumps); P('lumps', lumps.gain, 0.05);

    // ── Tyres ──
    const sq = gain(0, this.loops), sqMix = gain(1, sq), s1 = filt('bandpass', 820, 9, sqMix), s2 = filt('bandpass', 1290, 11, gain(0.8, sqMix));
    white.connect(gain(1.5, s1)); white.connect(gain(1.5, s2));
    const saw = gain(0.34); saw.connect(s1); saw.connect(s2); const q1 = osc('sawtooth', 790, saw), q2 = osc('sawtooth', 640, saw);
    const jit = gain(110); wobble.connect(jit); jit.connect(q1.detune); jit.connect(s2.detune); const jit2 = gain(-150); wobble.connect(jit2); jit2.connect(q2.detune);
    P('squeal', sq.gain, 0.035); P('s1', s1.frequency, 0.05); P('s2', s2.frequency, 0.05); P('q1', q1.frequency, 0.05); P('q2', q2.frequency, 0.05);
    const scrub = gain(0, this.loops), scrubBp = filt('bandpass', 1000, 0.7, scrub); white.connect(scrubBp); P('scrub', scrub.gain, 0.04); P('scrubHz', scrubBp.frequency, 0.06);

    // ── Metal on concrete ──
    const scr = gain(0, this.loops); for (const [f, q, g] of [[740, 7, 1], [1930, 9, 0.9], [3400, 5, 0.6]]) white.connect(filt('bandpass', f, q, gain(g * 1.6, scr)));
    P('scrape', scr.gain, 0.025); const scrAm = gain(0, scr.gain); wobble.connect(scrAm); P('scrAm', scrAm.gain, 0.025);

    for (const k of Object.keys(data.shots) as SoundName[]) { const d = data.shots[k], b = c.createBuffer(1, d.length, sr); b.getChannelData(0).set(d); this.buffers.set(k, b); }
  }

  /** Per-frame update of everything continuous. */
  set(s: LoopState, t: number) {
    const p = this.p, rpm = clamp(s.rpm, 0, 1.1), load = clamp(s.load, 0, 1), v = Math.max(0, s.speed), b = clamp(s.boost, 0, 1);
    const slow = clamp((1 - s.rate) / 0.7, 0, 1), pitch = 1 - 0.3 * slow;
    p.master.to(s.muted ? 0 : 0.8, t);
    p.world.to(s.paused ? 0 : 1 - 0.35 * slow, t);
    p.slowHz.to(lerp(20000, 1300, Math.pow(slow, 0.5)), t);

    // Cycle frequency: 850 rpm at rest to about 7600 at the limiter. Taller gears sound a touch busier.
    const f = lerp(7.1, 62, rpm) * (0.95 + 0.017 * clamp(s.gear, 0, 7)) * (1 + 0.05 * b) * pitch;
    p.eng1.to(f, t); p.eng2.to(f, t);
    p.engDrive.to(0.26 + 0.32 * load + 0.1 * rpm, t);
    p.engHz.to((260 + 900 * rpm) * (1 - load) + (900 + 3900 * rpm) * load, t);
    p.engGain.to((0.1 - 0.02 * rpm) * (0.8 + 0.2 * load) * (1 - 0.2 * b), t);
    p.comb.to(0.25 + 0.6 * load, t);
    p.intake.to(0.17 * load * load * smoothstep(0.12, 0.6, rpm), t); p.intakeHz.to(190 + 620 * rpm, t);

    const spool = 1 - Math.exp(-s.boostTime / 1.1);
    p.roar.to(0.46 * b, t); p.roarHz.to(330 + 420 * spool, t); p.hiss.to(0.045 * b * (0.5 + 0.5 * spool), t); p.flutter.to(0.13 * b, t);
    p.sub.to(0.085 * b, t);
    p.whistle.to(0.022 * b * spool, t); p.w1.to((800 + 1900 * spool) * pitch, t); p.w2.to((800 + 1900 * spool) * 1.503 * pitch, t);

    const w = clamp((v / 90) ** 2, 0, 1.4), air = 1 - s.contact;
    p.wind.to(w * 0.3 * (1 + 0.45 * air), t); p.gust.to(w * 0.07, t); p.windHz.to(380 + 9 * v + 250 * air, t);

    const grip = s.contact, r = clamp(v / 70, 0, 1.3), sf = ROAD[s.surface] ?? ROAD[Surface.Road];
    p.road.to(sf.gain * Math.sqrt(r) * grip * 0.55, t); p.lumps.to(sf.gain * sf.lumps * Math.sqrt(r) * grip * 0.55, t); p.roadHz.to(sf.hz * (0.55 + 0.75 * r), t);
    p.hollow.to(sf.hollow * Math.sqrt(r) * grip, t);

    const q = clamp(s.squeal, 0, 1), sp = (0.88 + 0.24 * q + 0.12 * clamp(v / 60, 0, 1)) * pitch;
    p.squeal.to(q * q * 0.3 + q * 0.1, t); p.s1.to(820 * sp, t); p.s2.to(1290 * sp, t); p.q1.to(790 * sp, t); p.q2.to(640 * sp, t);
    p.scrub.to(q * 0.07 + s.dirt * 0.3, t); p.scrubHz.to(s.dirt > q ? 520 : 1500, t);
    p.scrape.to(s.scrape * 0.5, t); p.scrAm.to(s.scrape * 0.3, t);
  }

  play(name: SoundName, t: number, o: PlayOpts = {}) {
    const buf = this.buffers.get(name); if (!buf) return;
    const v = this.voices; for (let i = v.length - 1; i >= 0; i--) if (v[i] <= t) { v[i] = v[v.length - 1]; v.pop(); }
    if (v.length >= MAX_VOICES) return;
    const at = t + (o.delay ?? 0), rate = o.rate ?? 1, glide = o.glide ?? 0.2, c = this.ctx;
    const src = c.createBufferSource(), g = c.createGain(), pan = c.createStereoPanner();
    src.buffer = buf; src.playbackRate.setValueAtTime(rate, at); if (o.rateTo) src.playbackRate.linearRampToValueAtTime(o.rateTo, at + glide);
    g.gain.value = o.gain ?? 1; pan.pan.setValueAtTime(clamp(o.pan ?? 0, -1, 1), at); if (o.panTo !== undefined) pan.pan.linearRampToValueAtTime(clamp(o.panTo, -1, 1), at + glide);
    src.connect(g); g.connect(pan); pan.connect(o.ui ? this.ui : this.world);
    src.onended = () => { src.disconnect(); g.disconnect(); pan.disconnect(); };
    src.start(at); v.push(at + buf.duration / Math.min(rate, o.rateTo ?? rate));
  }
  /** Momentary loss of drive while the gearbox changes. */
  gearDip(t: number, depth = 0.7) { const g = this.shift.gain; g.cancelScheduledValues(t); g.setTargetAtTime(1 - depth, t, 0.012); g.setTargetAtTime(1, t + 0.075, 0.045); }
  /** Pull the loops down for a moment so that an impact reads. */
  duck(t: number, depth: number, back = 0.25) { const g = this.loops.gain; g.cancelScheduledValues(t); g.setTargetAtTime(1 - depth, t, 0.008); g.setTargetAtTime(1, t + 0.09, back); }
}

const ROAD: Record<Surface, { gain: number; hz: number; lumps: number; hollow: number }> = {
  [Surface.Road]: { gain: 0.75, hz: 230, lumps: 0.1, hollow: 0 },
  [Surface.Parking]: { gain: 0.8, hz: 260, lumps: 0.15, hollow: 0 },
  [Surface.Sidewalk]: { gain: 0.95, hz: 320, lumps: 0.4, hollow: 0 },
  [Surface.Path]: { gain: 1.0, hz: 420, lumps: 0.4, hollow: 0 },
  [Surface.Grass]: { gain: 1.5, hz: 300, lumps: 0.7, hollow: 0 },
  [Surface.Deck]: { gain: 0.7, hz: 260, lumps: 0.1, hollow: 0.55 },
  [Surface.Ramp]: { gain: 0.8, hz: 420, lumps: 0.1, hollow: 0.9 },
  [Surface.Water]: { gain: 1.2, hz: 700, lumps: 0.8, hollow: 0 },
};

function shaper(f: (x: number) => number) { const n = 2049, c = new Float32Array(n); for (let i = 0; i < n; i++) c[i] = f((i / (n - 1)) * 2 - 1); return c; }
