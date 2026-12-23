/**
 * Picture quality that looks after itself. The game must hold 60 fps first and look good second, so this watches how
 * long frames take and walks down a ladder of (level, resolution) steps, and back up only when the graphics card has
 * proved that it has time to spare. No imports from the page: the caller decides what a level means for its objects.
 */
import type { PostQuality } from './post';

export type QualityLevel = 'high' | 'medium' | 'low';
export interface QualitySettings { post: PostQuality; /** shadow map edge, texels */ shadow: number; /** metres */ viewFar: number; /** most canvas pixels per CSS pixel */ maxDpr: number }
export const QUALITY: Record<QualityLevel, QualitySettings> = {
  high: { post: { samples: 4, compact: false, taps: 9, smooth: false }, shadow: 2048, viewFar: 2900, maxDpr: 1.5 },
  medium: { post: { samples: 2, compact: true, taps: 7, smooth: false }, shadow: 2048, viewFar: 2200, maxDpr: 1.25 },
  low: { post: { samples: 0, compact: true, taps: 5, smooth: true }, shadow: 1024, viewFar: 1500, maxDpr: 1 },
};
/** Best first. The second number is Post.resolution. */
export const LADDER: readonly (readonly [QualityLevel, number])[] = [
  ['high', 1], ['high', 0.85], ['medium', 1], ['medium', 0.85], ['low', 1], ['low', 0.85], ['low', 0.72], ['low', 0.6],
];

/** Where to begin, from the name of the graphics card. Unknown cards begin at the top: the first seconds correct it. */
export function guessStep(gl: WebGL2RenderingContext): number {
  const ext = gl.getExtension('WEBGL_debug_renderer_info'), name = String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
  if (/swiftshader|llvmpipe|basic render/i.test(name)) return 6;
  if (/nvidia|geforce|quadro|\brtx|\bgtx|radeon (rx|pro)|\barc\b|apple m\d/i.test(name)) return 0;
  if (/intel|radeon|vega|mali|adreno|powervr/i.test(name)) return /iris|xe\b|radeon 6|radeon 7|radeon 8/i.test(name) ? 2 : 3;
  return 0;
}

const FRAME = 1 / 60;
/** Missing about one frame in twelve is already felt as judder at speed. */
const TOO_SLOW = 1.08, WINDOW = 1.2, SETTLE = 0.7, CALM = 12;

export class QualityGovernor {
  /** false = leave the picture alone */
  auto = true;
  private time = 0; private frames = 0; private settle = 1.5; private calm = 0; private strikes = 0;
  private before = 0; private useless = 0; private top: number; private readonly failed = new Set<number>();
  /** `apply` is called at once with the starting step and then on every change. */
  constructor(private at: number, private readonly apply: (level: QualityLevel, resolution: number, step: number) => void) {
    this.at = Math.min(LADDER.length - 1, Math.max(0, Math.round(at) || 0)); this.top = this.at; this.set(this.at);
  }
  get step() { return this.at; }
  get level() { return LADDER[this.at][0]; }

  set(step: number) {
    this.at = Math.min(LADDER.length - 1, Math.max(0, step)); this.time = this.frames = 0; this.settle = SETTLE; this.calm = 0;
    this.apply(LADDER[this.at][0], LADDER[this.at][1], this.at);
  }

  /** Once per displayed frame. `real` = seconds since the last one, `gpuMs` from Post, `cpuMs` = time spent in the frame's own code. */
  frame(real: number, gpuMs: number | null = null, cpuMs = 0) {
    if (!this.auto || real <= 0 || real > 0.25) return;       // hidden tab, breakpoint
    if ((this.settle -= real) > 0) return;
    this.time += real; this.frames++;
    if (this.time < WINDOW) return;
    const load = this.time / this.frames / FRAME; this.time = this.frames = 0;

    if (load > TOO_SLOW) {
      this.calm = 0;
      // One bad window can be a garbage collection or another program. A really bad one speaks for itself.
      if (++this.strikes < 2 && load < 1.5) return;
      this.strikes = 0;
      if (cpuMs > 14 || (gpuMs !== null && gpuMs < 9)) return;  // a cheaper picture would not help
      if (this.at === LADDER.length - 1) {
        // At the bottom and no faster than at the top: something else sets the pace (a 50 Hz screen, a power saver). Give the picture back.
        if (this.before && load > this.before * 0.93 && !this.useless) { this.useless = 1; this.auto = false; this.set(this.top); }
        return;
      }
      if (!this.before) this.before = load;
      this.failed.add(this.at); this.set(this.at + (load > 1.8 || (gpuMs ?? 0) > 28 ? 2 : 1));
      return;
    }
    this.strikes = 0; this.calm += WINDOW;
    // Going up again needs proof, and a step that failed once is not tried twice: better a little soft than pumping.
    if (this.calm >= CALM && this.at > 0 && gpuMs !== null && gpuMs < 8 && !this.failed.has(this.at - 1)) { this.top = Math.min(this.top, this.at - 1); this.set(this.at - 1); }
  }
}
