/** Full-screen menus: loading, title, pause, finish. Buttons sit in rows; gamepad, keyboard and pointer share one selection. */
import './ui.css';
import type { RaceDef, RaceState, UiInput } from '../contracts';
import { PRESETS, T, defaultTuning, type TuningKey } from '../sim/tuning';
import type { Spawn } from './fullMap';
import { credit } from './credit';
import { MEDAL, clock, el } from './hud';
import { notice, status } from './status';

export interface ScreenCallbacks { onResume(): void; /** without an id: the current one again */ onStartRace(id?: string): void; onSpawn(id: string): void; onMap(): void; onCancelRace(): void; onReset(): void; onPreset(id: string): void }
type Kind = 'loading' | 'title' | 'pause' | 'finish';

const PAD: [string, string][] = [
  ['Left stick', 'Steer'], ['RT', 'Gas'], ['LT', 'Brake, reverse'], ['LT + steer', 'Drift'], ['A or RB', 'Boost'], ['X or B', 'Handbrake'],
  ['Right stick', 'Look around'], ['LB', 'Look back'], ['Y', 'Camera'], ['D-pad up', 'Map'], ['Back / View', 'Reset car'], ['Click right stick', 'Tuning panel'], ['Start', 'Pause'],
];
const KEYS: [string, string][] = [
  ['Arrows / WASD', 'Drive'], ['Down + steer', 'Drift'], ['Shift', 'Boost'], ['Space', 'Handbrake'], ['C', 'Camera'], ['Q', 'Look back'],
  ['M', 'Map'], ['R', 'Reset car'], ['T', 'Tuning panel'], ['N', 'Mute'], ['Esc', 'Pause'],
];
const TOUCH: [string, string][] = [
  ['Drag, left half', 'Steer'], ['Automatic', 'Gas'], ['Brake', 'Brake, reverse'], ['Drift + steer', 'Drift'], ['Boost', 'Hold to boost'], ['II', 'Pause, reset car'],
];

/** The preset whose values are all in force, or '' after hand tuning. */
function activePreset(): string {
  const def = defaultTuning(), keys = Object.keys(def) as TuningKey[];
  return PRESETS.find(p => keys.every(k => Math.abs(T[k] - (p.values[k] ?? def[k])) < 1e-6))?.id ?? '';
}
function controls(parent: HTMLElement) {
  const box = el('div', 'controls', parent);
  for (const [title, rows] of [['Gamepad', PAD], ['Keyboard', KEYS], ['Touch', TOUCH]] as const) {
    const col = el('section', title.toLowerCase(), box); el('h3', '', col, title); const dl = el('dl', '', col);
    for (const [k, v] of rows) { el('dt', '', dl, k); el('dd', '', dl, v); }
  }
}

export class Screens {
  private kind: Kind | null = null;
  private layer: HTMLElement; private bar: HTMLElement | null = null; private status: HTMLElement | null = null;
  private rows: HTMLButtonElement[][] = []; private row = 0; private col = 0;
  private note: HTMLElement | null = null; private legend: HTMLElement | null = null; private shown = '';
  private openedAt = 0; private pressedAt = 0;
  /** Best guess when showPause() is called without the race. */
  private racing = false;
  /** Something to know about this copy of the game, shown on the title screen, and a button that may put it right. */ about = ''; remedy: { label: string; act(): void } | null = null;
  /** What there is to choose from. */ races: readonly RaceDef[] = []; spawns: readonly Spawn[] = [];

  constructor(private root: HTMLElement, private cb: ScreenCallbacks) {
    root.classList.add('gr-ui');
    this.layer = el('div', 'screen', root); this.layer.hidden = true;
    // Nice to have: without a connection the fallback condensed fonts are used
    const font = document.createElement('link'); font.rel = 'stylesheet'; font.href = 'https://fonts.googleapis.com/css2?family=Barlow+Condensed:ital,wght@0,500;0,600;0,700;1,700;1,800&display=swap'; document.head.append(font);
  }

  get open() { return this.kind !== null; }
  hide() { (document.activeElement as HTMLElement | null)?.blur?.(); this.kind = null; this.layer.hidden = true; this.root.classList.remove('screen-open'); }

  loading(f: number, label: string) {
    if (this.kind !== 'loading') { const b = this.begin('loading'), box = el('div', 'load', b); this.blades(box); const track = el('div', 'track', box); this.bar = el('i', '', track); this.status = el('p', '', box); }
    this.bar!.style.transform = `scaleX(${Math.max(0, Math.min(1, f))})`; this.status!.textContent = label;
  }

  showTitle() {
    const b = this.begin('title'), left = el('div', 'lead', b); this.blades(left);
    const menu = el('nav', 'menu', left);
    this.rows = [[this.button(menu, 'Start driving', () => this.leave(this.cb.onResume), 'primary')]]; this.places(menu, 'Or start from', this.spawns.slice(1)); this.goals(menu); this.map(menu); this.mend(menu); this.hints(left);
    if (this.about && !this.remedy) el('p', 'about', left, this.about);
    credit(this.layer);
    const right = el('div', 'panel', b); el('h2', '', right, 'Controls'); controls(right);
    this.select(0, 0);
  }

  showPause(race?: RaceState) {
    const on = race ? race.phase === 'countdown' || race.phase === 'racing' : this.racing;
    const b = this.begin('pause'), left = el('div', 'lead', b); el('h1', '', left, 'Paused');
    const menu = el('nav', 'menu', left);
    this.rows = [[this.button(menu, 'Resume', () => this.leave(this.cb.onResume), 'primary')]];
    if (on) this.rows.push([this.button(menu, 'Restart race', () => this.race())], [this.button(menu, 'Quit race', () => this.quit())]); else { this.places(menu, 'Go to', this.spawns); this.goals(menu); }
    this.map(menu); if (!on) this.mend(menu);
    this.rows.push([this.button(menu, 'Reset car', () => this.leave(this.cb.onReset))]);
    const tuning = status.tuning; if (tuning) this.rows.push([this.button(menu, tuning.open ? 'Close tuning panel' : 'Tuning panel', () => this.leave(() => { this.cb.onResume(); tuning.toggle(); }))]);
    this.hints(left);
    const right = el('div', 'panel', b); el('h2', '', right, 'Handling');
    const seg = el('div', 'presets', right), blurb = el('p', 'blurb', right), items: HTMLButtonElement[] = [];
    const mark = () => { const id = activePreset(); items.forEach((x, i) => { x.classList.toggle('chosen', PRESETS[i].id === id); x.setAttribute('aria-pressed', String(PRESETS[i].id === id)); }); blurb.textContent = PRESETS.find(p => p.id === id)?.blurb ?? 'Your own settings from the tuning panel (T). Picking a preset replaces them'; };
    PRESETS.forEach(p => { const x = this.button(seg, p.name, () => { this.cb.onPreset(p.id); mark(); }); x.addEventListener('focus', () => { blurb.textContent = p.blurb; }); x.addEventListener('blur', mark); items.push(x); });
    this.rows.push(items); mark();
    el('h2', '', right, 'Controls'); controls(right);
    this.select(0, 0);
  }

  showFinish(race: RaceState) {
    this.racing = false;
    const b = this.begin('finish'), d = race.def, box = el('div', 'result', b); box.dataset.medal = race.medal;
    el('p', 'from', box, `${d.start.label} to ${d.finish.label}`);
    el('div', 'medal', box, MEDAL[race.medal]);
    el('b', 'time', box, clock(race.time, 2));
    const isBest = race.best !== null && race.time <= race.best + 1e-6;
    el('p', 'best', box, isBest ? 'New best time' : race.best !== null ? `Best ${clock(race.best, 2)}` : '');
    const goals = el('dl', 'goals', box);
    for (const m of ['gold', 'silver', 'bronze'] as const) { const g = el('div', race.time <= d[m] ? 'got' : '', goals); g.dataset.medal = m; el('dt', '', g, MEDAL[m]); el('dd', '', g, clock(d[m], 0)); }
    const menu = el('nav', 'menu across', box);
    this.rows = [[this.button(menu, 'Retry', () => this.race(), 'primary'), this.button(menu, 'Free roam', () => this.quit())]]; this.hints(box);
    this.select(0, 0);
  }

  /** Call every frame while open. */
  handle(ui: UiInput) {
    if (!this.kind || this.kind === 'loading') return;
    this.drawHints();
    // The press that opened it must not close it, and a thumb still working the boost at the finish must not pick Retry
    if (performance.now() - this.openedAt < (this.kind === 'finish' ? 900 : 150)) return;
    if (ui.up) this.select(this.row - 1, this.col); if (ui.down) this.select(this.row + 1, this.col);
    if (ui.left) this.select(this.row, this.col - 1); if (ui.right) this.select(this.row, this.col + 1);
    if (ui.confirm) { this.rows[this.row]?.[this.col]?.click(); return; }
    if (this.kind === 'pause' && (ui.start || ui.cancel)) this.leave(this.cb.onResume);
    else if (this.kind === 'title' && ui.start && !ui.cancel) this.leave(this.cb.onResume);
    else if (this.kind === 'finish' && (ui.start || ui.cancel)) this.quit();
  }

  private race(id?: string) { this.racing = true; this.leave(() => this.cb.onStartRace(id)); }
  private map(menu: HTMLElement) { this.rows.push([this.button(menu, 'Map', () => this.leave(this.cb.onMap))]); }
  /** What is wrong with the map, next to the button that sees to it. */
  private mend(menu: HTMLElement) {
    const r = this.remedy; if (!r) return;
    const box = el('div', 'mend', menu); this.rows.push([this.button(box, r.label, () => r.act())]); el('p', 'about', box, this.about);
  }
  /** A row of choices under a small heading. */
  private choices(menu: HTMLElement, title: string, items: [string, () => void][]) {
    if (!items.length) return;
    const box = el('div', 'choice', menu); el('span', '', box, title); this.rows.push(items.map(([label, act]) => this.button(box, label, act)));
  }
  private places(menu: HTMLElement, title: string, spawns: readonly Spawn[]) { this.choices(menu, title, spawns.map(s => [s.name, () => this.leave(() => this.cb.onSpawn(s.id))])); }
  private goals(menu: HTMLElement) { this.choices(menu, 'Race the clock to', this.races.map(r => [r.finish.label, () => this.race(r.id)])); }
  private quit() { this.racing = false; this.leave(this.cb.onCancelRace); }
  private leave(cb: () => void) { this.hide(); cb.call(this.cb); }

  /** Which buttons work this menu on the device in hand, and what else needs doing (sound, blocked gamepad). */
  private hints(parent: HTMLElement) { this.legend = el('p', 'legend', parent); this.note = el('p', 'note', parent); this.shown = ''; this.drawHints(); }
  private drawHints() {
    const d = status.device, text = notice(this.kind === 'title'), key = d + text; if (!this.note || !this.legend || key === this.shown) return;
    this.shown = key; this.note.textContent = text; this.layer.dataset.device = d; this.legend.textContent = '';
    const pad = d === 'gamepad', back = this.kind === 'title' ? '' : this.kind === 'pause' ? 'Resume' : 'Free roam';
    if (d !== 'touch') for (const [k, v] of [[pad ? 'A' : 'Enter', 'Select'], [pad ? 'B' : 'Esc', back]]) if (v) { const s = el('span', '', this.legend); el('kbd', pad ? `pad ${k.toLowerCase()}` : '', s, k); s.append(v); }
  }

  private begin(kind: Kind): HTMLElement {
    this.kind = kind; this.openedAt = performance.now(); this.rows = []; this.note = this.legend = null; this.layer.textContent = ''; this.layer.dataset.kind = kind; this.layer.hidden = false; this.root.classList.add('screen-open');
    return el('div', 'inner', this.layer);
  }
  /** The title, as the pair of street blades you would find on a corner downtown. */
  private blades(parent: HTMLElement) { const t = el('div', 'blades', parent); el('h1', 'sign', t, 'Grand Rapids'); el('p', 'sign sub', t, 'Driving prototype'); }

  private button(parent: HTMLElement, label: string, act: () => void, cls = '') {
    const b = el('button', cls, parent, label); b.type = 'button';
    b.addEventListener('click', () => { const now = performance.now(); if (now - this.pressedAt < 120) return; this.pressedAt = now; act(); });
    const pick = () => { const r = this.rows.findIndex(x => x.includes(b)); if (r >= 0 && document.activeElement !== b) this.select(r, this.rows[r].indexOf(b)); };
    b.addEventListener('pointermove', e => { if (e.pointerType === 'mouse') pick(); });
    b.addEventListener('focus', () => { const r = this.rows.findIndex(x => x.includes(b)); if (r >= 0) { this.row = r; this.col = this.rows[r].indexOf(b); this.paint(); } });
    return b;
  }
  private select(r: number, c: number) {
    if (!this.rows.length) return;
    this.row = (r + this.rows.length) % this.rows.length; const row = this.rows[this.row]; this.col = Math.max(0, Math.min(row.length - 1, c));
    row[this.col].focus({ preventScroll: false }); this.paint();
  }
  /** Own highlight class, since :focus is lost whenever the page itself is not focused (embedded, or gamepad only). */
  private paint() { this.rows.forEach((x, i) => x.forEach((b, j) => b.classList.toggle('sel', i === this.row && j === this.col))); }
}
