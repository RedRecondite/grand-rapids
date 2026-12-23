import type { DriveInput, InputDevice, InputSystem, UiInput } from '../contracts';
import { emptyPad, keySteer, radialDeadzone, readPad, Repeater, stickSteer, type PadState, type TriggerMemo } from './pure';
import { TouchControls } from './touch';
import { LIKELY, status } from '../ui/status';

type Action = 'gas' | 'brake' | 'left' | 'right' | 'boost' | 'handbrake' | 'lookBack' | 'camera' | 'map' | 'reset' | 'tuning' | 'mute' | 'esc' | 'enter';
const KEYS: Record<string, Action> = {
  ArrowUp: 'gas', KeyW: 'gas', ArrowDown: 'brake', KeyS: 'brake', ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right',
  // E as well as Shift: five quick Shift taps open the Windows sticky keys dialog.
  ShiftLeft: 'boost', ShiftRight: 'boost', KeyE: 'boost', Space: 'handbrake', KeyQ: 'lookBack', KeyC: 'camera', KeyM: 'map', KeyR: 'reset',
  KeyT: 'tuning', KeyN: 'mute', Escape: 'esc', Enter: 'enter', NumpadEnter: 'enter',
};
/** Keys that mean "I am playing on the keyboard now". T, M, N... do not, so a pad player can press them in passing. */
const TAKES_OVER = new Set<Action>(['gas', 'brake', 'left', 'right', 'boost', 'handbrake', 'enter', 'esc']);
const EDGE_BUTTONS = ['a', 'b', 'x', 'y', 'lb', 'rb', 'back', 'start', 'r3', 'up', 'down', 'left', 'right'] as const;

interface PadTrack { now: PadState; prev: PadState; memo: TriggerMemo; /** values when this pad last counted as touched */ ref: PadState; seen: boolean }

const isTextEntry = (el: Element | null) => !!el && (el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || (el as HTMLElement).isContentEditable
  || (el.tagName === 'INPUT' && !/^(range|checkbox|radio|button)$/.test((el as HTMLInputElement).type)));

export class GameInput implements InputSystem {
  /** The browser or the embedding page forbids gamepad access (happens in iframes without allow="gamepad"). */
  gamepadBlocked = false;
  /** Name of the pad in use, '' until one has been touched. */
  padName = '';

  private device: InputDevice;
  private codes = new Set<string>();
  private pressed = new Set<Action>(); // key presses since the last poll, so a tap shorter than a frame still counts
  private lastDir: 'left' | 'right' = 'left';
  private keySteering = 0;
  private pads: (PadTrack | undefined)[] = [];
  private active = -1;
  private actuator: Gamepad['vibrationActuator'] | null = null;
  private retryAt = 0;
  private touch: TouchControls | null = null;
  private rep = { up: new Repeater(), down: new Repeater(), left: new Repeater(), right: new Repeater() };
  private pad = { up: new Repeater(), down: new Repeater(), left: new Repeater(), right: new Repeater() };
  private rumbleEnd = 0; private rumbleLevel = 0; private rumbleAt = 0;
  private drive: DriveInput = { steer: 0, throttle: 0, brake: 0, handbrake: false, boost: false };
  private ui: UiInput = { reset: false, start: false, back: false, confirm: false, cancel: false, up: false, down: false, left: false, right: false, toggleTuning: false, toggleMap: false, nextCamera: false, mute: false, lookBack: false, lookX: 0, lookY: 0 };
  private look = { x: 0, y: 0 };
  private result: { drive: DriveInput; ui: UiInput; device: InputDevice };

  constructor(private canvasRoot: HTMLElement) {
    this.device = LIKELY;
    this.result = { drive: this.drive, ui: this.ui, device: this.device };
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', () => this.releaseAll());
    document.addEventListener('visibilitychange', () => { if (document.hidden) this.releaseAll(); });
    if (canvasRoot.style) canvasRoot.style.touchAction = 'none'; // must be set before the first touch, or that touch becomes a page pan
    canvasRoot.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointerdown', this.onFirstTouch, true);
    window.addEventListener('gamepadconnected', () => { this.retryAt = 0; });
  }

  poll(dt: number, speed: number) {
    const { drive, ui, pressed } = this;
    this.pollPads();
    const pad = this.active >= 0 ? this.pads[this.active]!.now : null;
    const prev = this.active >= 0 ? this.pads[this.active]!.prev : null;

    // Device in use. Held pad inputs win back control as soon as no driving key is down.
    if (this.device !== 'gamepad' && pad && !this.anyDriveKey() && (Math.abs(pad.lx) > 0.3 || pad.rt > 0.2 || pad.lt > 0.2 || pad.a || pad.rb)) this.device = 'gamepad';
    if (this.touch) this.touch.visible = this.device === 'touch';

    // Drive
    const dir = this.held('left') && this.held('right') ? (this.lastDir === 'left' ? -1 : 1) : this.held('left') ? -1 : this.held('right') ? 1 : 0;
    this.keySteering = keySteer(this.keySteering, dir, dt, speed);
    if (this.device === 'gamepad' && pad) {
      drive.steer = stickSteer(pad.lx); drive.throttle = pad.rt; drive.brake = pad.lt;
      drive.handbrake = pad.x || pad.b; drive.boost = pad.a || pad.rb;
    } else if (this.device === 'touch' && this.touch) {
      const t = this.touch; t.update(dt);
      drive.steer = t.steer; drive.brake = t.brake ? 1 : 0; drive.throttle = t.brake ? 0 : 1; drive.handbrake = t.drift; drive.boost = t.boost;
    } else {
      drive.steer = this.keySteering;
      drive.throttle = this.on('gas') ? 1 : 0; drive.brake = this.on('brake') ? 1 : 0;
      drive.handbrake = this.on('handbrake'); drive.boost = this.on('boost');
    }

    // UI: any device may press these at any time
    const hit = (b: (typeof EDGE_BUTTONS)[number]) => !!pad && !!prev && pad[b] && !prev[b];
    const esc = pressed.has('esc'), tp = !!this.touch?.pausePressed; if (this.touch) this.touch.pausePressed = false;
    ui.reset = pressed.has('reset') || hit('back');
    ui.start = esc || tp || hit('start');
    ui.back = ui.cancel = esc || hit('b');
    ui.confirm = pressed.has('enter') || hit('a');
    ui.toggleTuning = pressed.has('tuning') || hit('r3');
    // While the tuning panel is open the D-pad works its sliders
    const tuning = !!status.tuning?.open; for (const d of ['up', 'down', 'left', 'right'] as const) status.nav[d] = this.pad[d].update(tuning && !!pad?.[d], dt);
    ui.toggleMap = pressed.has('map') || (hit('up') && !tuning);
    ui.nextCamera = pressed.has('camera') || hit('y');
    ui.mute = pressed.has('mute');
    ui.lookBack = this.held('lookBack') || !!pad?.lb;
    // Menu directions: a stick only counts when clearly pushed along that axis
    const sx = pad && Math.abs(pad.lx) > Math.abs(pad.ly) ? pad.lx : 0, sy = pad && Math.abs(pad.ly) >= Math.abs(pad.lx) ? pad.ly : 0;
    ui.up = this.rep.up.update(this.on('gas') || !!pad?.up || sy < -0.55, dt);
    ui.down = this.rep.down.update(this.on('brake') || !!pad?.down || sy > 0.55, dt);
    ui.left = this.rep.left.update(this.on('left') || !!pad?.left || sx < -0.55, dt);
    ui.right = this.rep.right.update(this.on('right') || !!pad?.right || sx > 0.55, dt);
    radialDeadzone(pad?.rx ?? 0, pad?.ry ?? 0, this.look); ui.lookX = this.look.x; ui.lookY = this.look.y;

    pressed.clear();
    this.result.device = this.device;
    status.device = this.device; status.gamepadBlocked = this.gamepadBlocked; status.gamepadReady = !!pad;
    return this.result;
  }

  rumble(strong: number, weak: number, ms: number): void {
    if (this.device !== 'gamepad' || !this.actuator) return;
    const now = performance.now(), level = Math.max(strong, weak);
    if (!(level > 0.01) || ms <= 0) return;
    // A new effect replaces the running one, so a light buzz must not cut a crash short; and pads choke on 60 calls a second.
    if (now < this.rumbleEnd && level < this.rumbleLevel * 0.9) return;
    if (now - this.rumbleAt < 50 && level < this.rumbleLevel * 1.3) return;
    this.rumbleAt = now; this.rumbleEnd = now + ms; this.rumbleLevel = level;
    try {
      const p = this.actuator.playEffect('dual-rumble', { startDelay: 0, duration: Math.min(ms, 1500), strongMagnitude: Math.min(1, Math.max(0, strong)), weakMagnitude: Math.min(1, Math.max(0, weak)) });
      (p as Promise<unknown> | undefined)?.catch?.(() => {});
    } catch { this.actuator = null; }
  }

  // ── Gamepads ──
  private pollPads() {
    const now = performance.now();
    if (this.gamepadBlocked && now < this.retryAt) return;
    let list: readonly (Gamepad | null)[];
    try {
      if (typeof navigator.getGamepads !== 'function') throw new Error('no gamepad api');
      list = navigator.getGamepads(); this.gamepadBlocked = false;
    } catch { this.gamepadBlocked = true; this.retryAt = now + 3000; this.dropPad(); return; }

    for (let i = 0; i < list.length; i++) {
      const g = list[i], tr = this.pads[i];
      if (!g || !g.connected) { if (tr) { this.pads[i] = undefined; if (this.active === i) this.dropPad(); } continue; }
      const t = tr ?? (this.pads[i] = { now: emptyPad(), prev: emptyPad(), ref: emptyPad(), memo: { lt: false, rt: false }, seen: false });
      Object.assign(t.prev, t.now); readPad(g, t.memo, t.now);
      // Odd devices report sticks that rest off centre: take the first reading as "untouched"
      // rather than as movement. Buttons and triggers do count, since a pad only becomes visible when one is pressed.
      if (!t.seen) { t.seen = true; Object.assign(t.ref, t.now); t.ref.lt = t.ref.rt = 0; }
      if (this.touched(t)) {
        Object.assign(t.ref, t.now); this.device = 'gamepad';
        if (this.active !== i) { this.active = i; this.padName = g.id; }
      }
      if (this.active === i) this.actuator = g.vibrationActuator ?? null;
    }
  }
  private touched(t: PadTrack): boolean {
    for (const b of EDGE_BUTTONS) if (t.now[b] && !t.prev[b]) return true;
    const { now: n, ref: r } = t;
    // Follow the stick back to rest so that the next push is measured from there.
    if (Math.abs(n.lx) < 0.12) r.lx = n.lx; if (n.rt < 0.05) r.rt = n.rt; if (n.lt < 0.05) r.lt = n.lt;
    if (Math.abs(n.ly) < 0.12) r.ly = n.ly; if (Math.abs(n.rx) < 0.12) r.rx = n.rx; if (Math.abs(n.ry) < 0.12) r.ry = n.ry;
    return Math.abs(n.lx - r.lx) > 0.3 || Math.abs(n.ly - r.ly) > 0.3 || Math.abs(n.rx - r.rx) > 0.3 || Math.abs(n.ry - r.ry) > 0.3 || n.lt - r.lt > 0.2 || n.rt - r.rt > 0.2;
  }
  private dropPad() { this.active = -1; this.padName = ''; this.actuator = null; this.pads.length = 0; if (this.device === 'gamepad') this.device = 'keyboard'; }

  // ── Keyboard ──
  private held(a: Action) { for (const c of this.codes) if (KEYS[c] === a) return true; return false; }
  /** Held now, or tapped and released since the last poll. */
  private on(a: Action) { return this.pressed.has(a) || this.held(a); }
  private anyDriveKey() { return this.held('gas') || this.held('brake') || this.held('left') || this.held('right') || this.held('boost') || this.held('handbrake'); }

  private onKeyDown = (e: KeyboardEvent) => {
    const a = KEYS[e.code]; if (!a || e.ctrlKey || e.metaKey || e.altKey) return;
    const el = document.activeElement;
    if (isTextEntry(el)) return;
    // Sliders and buttons in the tuning panel own the arrows, space, enter and escape. Letters still drive.
    if (/^(Arrow|Space|Enter|NumpadEnter|Escape)/.test(e.code) && el && el !== document.body && (el.tagName === 'INPUT' || el.closest('.tuning-panel'))) return;
    e.preventDefault(); // no page scrolling, and no native click on a focused menu button on top of ui.confirm
    if (e.repeat) return;
    this.codes.add(e.code); this.pressed.add(a);
    if (a === 'left' || a === 'right') this.lastDir = a;
    if (TAKES_OVER.has(a)) this.device = 'keyboard';
  };
  private onKeyUp = (e: KeyboardEvent) => {
    this.codes.delete(e.code);
    if (e.key === 'Meta') this.codes.clear(); // macOS sends no keyup for keys released while Cmd is down
  };

  // ── Focus and touch ──
  private onPointerDown = (e: PointerEvent) => {
    const t = e.target as Element | null;
    if (t?.closest('input,textarea,select,button,a,.tuning-panel')) return;
    // Clicking the game takes focus back from sliders, and from the parent page when embedded.
    (document.activeElement as HTMLElement | null)?.blur?.(); window.focus();
  };
  private onFirstTouch = (e: PointerEvent) => {
    if (e.pointerType !== 'touch') return;
    this.device = 'touch';
    if (this.touch) return;
    this.touch = new TouchControls(this.canvasRoot);
  };
  private releaseAll() { this.codes.clear(); this.pressed.clear(); this.touch?.releaseAll(); }
}
