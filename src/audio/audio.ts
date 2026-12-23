import type { Frame } from '../contracts';
import { SoundGraph } from './graph';
import { Mixer } from './mixer';
import { samples } from './sounds';
import { status } from '../ui/status';

/** Synthesised game audio. Safe to construct and update before the browser allows sound. */
export class GameAudio {
  private ctx: AudioContext | null = null;
  private mixer: Mixer | null = null;
  private muted = false;
  private failed = false;
  private retry = 60; // frames

  constructor() {
    setTimeout(samples, 0); status.soundLocked = () => this.locked && !this.muted;
    // Browsers start audio only on a click, tap or key press. A gamepad button does not count, so keep listening.
    const go = () => { this.unlock(); if (!this.locked) for (const e of EVENTS) window.removeEventListener(e, go, true); };
    for (const e of EVENTS) window.addEventListener(e, go, true);
    document.addEventListener('visibilitychange', () => { if (!this.ctx) return; if (document.hidden) void this.ctx.suspend().catch(() => {}); else void this.ctx.resume().catch(() => {}); });
  }
  /** True until sound is actually running. Show "press any key or click for sound" to gamepad players. */
  get locked() { return !this.failed && this.ctx?.state !== 'running'; }

  unlock(): void {
    if (this.failed) return;
    try {
      if (!this.ctx) { this.ctx = new AudioContext({ latencyHint: 'interactive' }); this.mixer = new Mixer(new SoundGraph(this.ctx)); this.mixer.muted = this.muted; }
      if (this.ctx.state !== 'running') void this.ctx.resume().catch(() => {});
    } catch { this.failed = true; this.ctx = null; this.mixer = null; }
  }
  update(frame: Frame): void {
    // Some browsers do count a gamepad press: try again once this page has been granted sound
    if (this.locked && (this.retry -= 1) <= 0) { this.retry = 60; if (navigator.userActivation?.hasBeenActive) this.unlock(); }
    // Scheduling against a stopped clock would pile everything up on one instant.
    if (this.ctx && this.mixer && this.ctx.state === 'running') this.mixer.frame(frame, this.ctx.currentTime);
  }
  setMuted(b: boolean): void { this.muted = b; if (this.mixer) this.mixer.muted = b; }
}
const EVENTS = ['pointerdown', 'pointerup', 'touchend', 'keydown', 'click'] as const;
