import { clamp, damp } from '../core/math';
import { curve } from './pure';

const CSS = `
.tc{position:fixed;inset:0;z-index:15;pointer-events:none;font:600 14px/1 system-ui,sans-serif;user-select:none;-webkit-user-select:none}
.tc[hidden],body:has(.fullmap:not([hidden])) .tc{display:none}
.tc button{position:absolute;pointer-events:auto;touch-action:none;border:1.5px solid #ffffff66;background:#14181d66;color:#fff;border-radius:50%;padding:0;font:inherit;-webkit-tap-highlight-color:transparent}
.tc button.on{background:#ffffff40;border-color:#fff}
.tc .tc-boost{right:calc(24px + env(safe-area-inset-right));bottom:calc(28px + env(safe-area-inset-bottom));width:92px;height:92px;border-color:#35c2ff}
.tc .tc-boost.on{background:#35c2ff88}
.tc .tc-drift{right:calc(130px + env(safe-area-inset-right));bottom:calc(20px + env(safe-area-inset-bottom));width:74px;height:74px}
.tc .tc-brake{right:calc(104px + env(safe-area-inset-right));bottom:calc(112px + env(safe-area-inset-bottom));width:74px;height:74px}
.tc .tc-pause{left:50%;margin-left:-24px;top:calc(12px + env(safe-area-inset-top));width:48px;height:48px}
.tc .tc-pad{position:absolute;width:150px;height:44px;margin:-22px 0 0 -75px;border-radius:22px;border:1.5px solid #ffffff55;background:#14181d44;opacity:0;transition:opacity .15s}
.tc .tc-pad.on{opacity:1}
.tc .tc-pad i{position:absolute;left:50%;top:50%;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;background:#ffffffaa}
`;
const RANGE = 58; // px of thumb travel for full lock

/** On-screen controls. Built on the first touch, so mouse and gamepad players never see them. */
export class TouchControls {
  steer = 0; brake = false; boost = false; drift = false; pausePressed = false;
  private el: HTMLElement; private pad: HTMLElement; private knob: HTMLElement;
  private id = -1; private ox = 0; private raw = 0;
  private releases: (() => void)[] = [];

  constructor(area: HTMLElement) {
    const style = document.createElement('style'); style.textContent = CSS; document.head.append(style);
    this.el = document.createElement('div'); this.el.className = 'tc';
    this.pad = document.createElement('div'); this.pad.className = 'tc-pad'; this.knob = document.createElement('i'); this.pad.append(this.knob); this.el.append(this.pad);
    this.button('brake', 'Brake', v => { this.brake = v; });
    this.button('drift', 'Drift', v => { this.drift = v; });
    this.button('boost', 'Boost', v => { this.boost = v; });
    this.button('pause', 'II', v => { if (v) this.pausePressed = true; }).setAttribute('aria-label', 'Pause');
    document.body.append(this.el);
    area.addEventListener('pointerdown', e => this.begin(e));
    window.addEventListener('pointermove', e => { if (e.pointerId === this.id) this.move(e.clientX); });
    const end = (e: PointerEvent) => { if (e.pointerId === this.id) this.release(); };
    window.addEventListener('pointerup', end); window.addEventListener('pointercancel', end);
  }
  private begin(e: PointerEvent) {
    if (e.pointerType !== 'touch' || this.id >= 0 || e.clientX > window.innerWidth / 2) return;
    this.id = e.pointerId; this.ox = e.clientX; this.raw = 0;
    this.pad.style.left = `${e.clientX}px`; this.pad.style.top = `${e.clientY}px`; this.pad.classList.add('on'); this.knob.style.transform = '';
  }
  private move(x: number) {
    // The centre follows an over-long drag, so reversing direction responds at once.
    this.ox = clamp(this.ox, x - RANGE * 1.15, x + RANGE * 1.15);
    this.raw = clamp((x - this.ox) / RANGE, -1, 1);
    this.pad.style.left = `${this.ox}px`; this.knob.style.transform = `translateX(${this.raw * 54}px)`;
  }
  private release() { this.id = -1; this.raw = 0; this.pad.classList.remove('on'); }
  private button(cls: string, label: string, set: (v: boolean) => void) {
    const b = document.createElement('button'); b.className = `tc-${cls}`; b.textContent = label; b.tabIndex = -1;
    const on = (v: boolean) => { b.classList.toggle('on', v); set(v); };
    b.addEventListener('pointerdown', e => { e.preventDefault(); b.setPointerCapture?.(e.pointerId); on(true); });
    for (const t of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) b.addEventListener(t, () => on(false));
    b.addEventListener('contextmenu', e => e.preventDefault());
    this.releases.push(() => on(false)); this.el.append(b); return b;
  }
  set visible(v: boolean) { if (this.el.hidden === v) this.el.hidden = !v; }
  update(dt: number) { this.steer = damp(this.steer, curve(this.raw, 1.3), 20, dt); if (Math.abs(this.steer) < 0.004) this.steer = 0; }
  releaseAll() { this.release(); for (const r of this.releases) r(); }
}
