import './tuning.css';
import type { Frame } from '../contracts';
import { clamp, damp, MPH } from '../core/math';
import { status } from './status';
import { applyPreset, defaultTuning, PRESETS, T, TUNING_SCHEMA, type Knob, type Tuning, type TuningKey } from '../sim/tuning';

type Values = Partial<Tuning>;
const DEF = defaultTuning();
const KNOB = new Map<string, Knob>(TUNING_SCHEMA.map(k => [k.key, k]));
const SLOTS = ['A', 'B', 'C'] as const;
const STORE = 'gr-tuning-v1';

// ── Values in and out (no DOM) ──
const same = (a: number, b: number) => Math.abs(a - b) < 1e-9;
const decimals = (k: Knob) => (String(k.step).split('.')[1] ?? '').length;
const fmt = (k: Knob, v: number) => String(+v.toFixed(Math.max(decimals(k), 3)));
export function changedValues(t: Tuning = T): Values { const o: Values = {}; for (const k of TUNING_SCHEMA) if (!same(t[k.key], k.def)) o[k.key] = +t[k.key].toFixed(4); return o; }
/** Reads what "Copy settings" produced, tolerating surrounding text and JS object style. Values are clamped to each knob's range. */
export function parseSettings(text: string): { values: Values; unknown: string[]; error?: string } {
  const body = text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1);
  if (!body) return { values: {}, unknown: [], error: 'No settings found. Paste the text from "Copy settings".' };
  let raw: unknown;
  try { raw = JSON.parse(body); } catch { try { raw = JSON.parse(body.replace(/([{,]\s*)([A-Za-z_]\w*)\s*:/g, '$1"$2":').replace(/,\s*}/g, '}')); } catch { return { values: {}, unknown: [], error: 'That text is not valid settings JSON.' }; } }
  const values: Values = {}, unknown: string[] = [];
  for (const [key, v] of Object.entries(raw as object)) { const k = KNOB.get(key); if (k && typeof v === 'number' && Number.isFinite(v)) values[k.key] = clamp(v, k.min, k.max); else unknown.push(key); }
  return { values, unknown };
}

interface Saved { last?: Values; slots?: Record<string, Values>; closed?: string[]; help?: boolean }
const load = (): Saved => { try { const o: unknown = JSON.parse(localStorage.getItem(STORE) ?? '{}'); return o && typeof o === 'object' ? o as Saved : {}; } catch { return {}; } };

type Change = [key: TuningKey, from: number, to: number];
interface Row { knob: Knob; el: HTMLElement; slider: HTMLInputElement; num: HTMLInputElement; shown: number }

const h = <K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', text = '', ...kids: Node[]): HTMLElementTagNameMap[K] => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; e.append(...kids); return e; };

/** Drawer with every knob in TUNING_SCHEMA. Never takes focus by itself: the game keeps running and stays drivable while it is open. */
export class TuningPanel {
  onRespawn?: () => void;
  private el: HTMLElement; private rows = new Map<TuningKey, Row>();
  private groups = new Map<string, { el: HTMLElement; badge: HTMLElement; keys: TuningKey[] }>();
  private presetBtns = new Map<string, HTMLButtonElement>(); private slotBtns = new Map<string, HTMLButtonElement>();
  private count: HTMLElement; private undoBtn: HTMLButtonElement; private redoBtn: HTMLButtonElement; private resetBtn: HTMLButtonElement; private helpBtn: HTMLButtonElement;
  private status: HTMLElement; private statusTimer = 0;
  private io: HTMLElement; private ioText: HTMLTextAreaElement; private ioLabel: HTMLElement; private ioApply: HTMLButtonElement;
  private undoStack: Change[][] = []; private redoStack: Change[][] = [];
  private known: Tuning; // last state the panel has seen, to notice presets applied elsewhere
  private dragFrom: Change | null = null;
  private saved = load(); private canSave = true;
  private tele: { speed: Text; slip: Text; lat: Text; bar: HTMLElement } ; private lat = 0; private pvx = 0; private pvz = 0; private teleAt = 0;
  private _open = false;
  private picked: TuningKey | null = null; private padHint: HTMLElement; // knob in hand on the D-pad

  constructor(root: HTMLElement) {
    // Pick up where the last visit left off
    if (this.saved.last) Object.assign(T, parseSettings(JSON.stringify(this.saved.last)).values);
    this.known = { ...T };

    const el = this.el = h('aside', 'tuning-panel'); el.setAttribute('aria-label', 'Handling tuning'); el.hidden = true;
    const button = (label: string, title: string, fn: () => void, cls = '') => { const b = h('button', cls, label); b.type = 'button'; b.title = title; b.addEventListener('click', fn); return b; };

    this.count = h('span', 'tp-count');
    const close = button('×', 'Close (T)', () => this.toggle(), 'tp-close'); close.setAttribute('aria-label', 'Close');
    const head = h('header', '', '', h('h2', '', 'Tuning'), this.count, close);

    const cell = (label: string, unit: string, kid?: HTMLElement) => { const t = document.createTextNode('0'); const b = h('b'); b.append(t); const d = h('div', '', '', h('span', '', label), h('p', '', '', b, h('i', '', unit))); if (kid) d.append(kid); return { d, t }; };
    const bar = h('em'); const c1 = cell('Speed', 'mph'), c2 = cell('Slip angle', '°'), c3 = cell('Cornering', 'g', bar);
    this.tele = { speed: c1.t, slip: c2.t, lat: c3.t, bar };
    const strip = h('div', 'tp-tele', '', c1.d, c2.d, c3.d); strip.hidden = true;

    const presets = h('div', 'tp-presets');
    for (const p of PRESETS) { const b = button(p.name, p.blurb, () => this.batch(() => applyPreset(p.id), `${p.name}: ${p.blurb}`)); this.presetBtns.set(p.id, b); presets.append(b); }

    this.undoBtn = button('Undo', 'Undo (Ctrl+Z)', () => this.undo()); this.redoBtn = button('Redo', 'Redo (Ctrl+Shift+Z)', () => this.redo());
    this.resetBtn = button('Reset all', 'Every value back to its default', () => this.batch(() => Object.assign(T, DEF), 'All values back to default. Undo brings them back.'));
    this.helpBtn = button('Help text', 'Show or hide the explanations', () => { this.saved.help = !(this.saved.help ?? true); this.applyHelp(); this.save(); });
    const tools = h('div', 'tp-tools', '', this.undoBtn, this.redoBtn, this.resetBtn, this.helpBtn,
      button('Copy settings', 'Copies the changed values as text, to share or keep', () => void this.copy()), button('Paste settings', 'Load values from copied text', () => this.showIo('paste')),
      button('Respawn', 'Put the car back on the road', () => this.onRespawn?.()));

    const slots = h('div', 'tp-slots', 'Slots');
    for (const s of SLOTS) {
      const b = button(s, '', () => this.loadSlot(s)); this.slotBtns.set(s, b);
      slots.append(h('span', '', '', b, button('Save', `Save the current values in slot ${s}`, () => this.saveSlot(s), 'tp-save')));
    }

    this.ioLabel = h('label'); this.ioText = h('textarea'); this.ioText.rows = 5; this.ioText.spellcheck = false; this.ioLabel.append(document.createTextNode(''), this.ioText);
    this.ioApply = button('Apply', 'Use these values', () => this.applyPaste(), 'tp-primary');
    this.io = h('div', 'tp-io', '', this.ioLabel, h('div', '', '', this.ioApply, button('Close', '', () => { this.io.hidden = true; }))); this.io.hidden = true;
    this.status = h('p', 'tp-status'); this.status.setAttribute('role', 'status');

    this.padHint = h('p', 'tp-pad', 'D-pad: up and down pick a setting, left and right change it. Click the right stick to close.'); this.padHint.hidden = true;
    const list = h('div', 'tp-list');
    for (const k of TUNING_SCHEMA) this.addRow(k, list, button);

    el.append(head, strip, h('div', 'tp-top', '', presets, slots, tools, this.io, this.status), this.padHint, list);
    root.append(el); status.tuning = this;

    // After a mouse or touch interaction hand the keyboard back to the game. Keyboard users keep their focus.
    el.addEventListener('pointerup', e => { const t = e.target as HTMLElement; if (t.matches('button, input[type=range]')) setTimeout(() => t.blur(), 0); });
    el.addEventListener('keydown', e => {
      const typing = (e.target as HTMLElement).matches('textarea, input[type=number]');
      if ((e.ctrlKey || e.metaKey) && e.code === 'KeyZ' && !(e.target as HTMLElement).matches('textarea')) { e.preventDefault(); if (e.shiftKey) this.redo(); else this.undo(); }
      else if (e.key === 'Escape') { (e.target as HTMLElement).blur(); e.stopPropagation(); }
      else if (typing) e.stopPropagation();
    });
    // Presets can also be applied from the pause menu; keep up with those, and save as we go.
    setInterval(() => this.sync(), 300);
    this.applyHelp(); this.refresh(true);
  }

  get open() { return this._open; }
  toggle() {
    this._open = !this._open; this.el.hidden = !this._open;
    if (this._open) this.sync(); else { this.io.hidden = true; const a = document.activeElement; if (a && this.el.contains(a)) (a as HTMLElement).blur(); }
  }

  /** Optional: feeds the live readout. Call every frame; does nothing while closed. */
  update(frame?: Frame) {
    if (!frame || !this._open) return;
    this.padHint.hidden = frame.device !== 'gamepad'; this.padNav();
    const c = frame.car, dt = Math.max(frame.dt, 1e-3);
    if (!frame.paused) {
      // Sideways acceleration (+ = right) measured from the actual path, so it reads the same in grip and drift. Ignores teleports and hits.
      const inv = 1 / Math.max(c.speed, 1), a = ((c.vel.x - this.pvx) * -c.vel.z + (c.vel.z - this.pvz) * c.vel.x) * inv / dt / 9.81;
      if (Math.abs(a) < 15) this.lat = damp(this.lat, c.speed > 2 ? a : 0, 7, dt);
      this.pvx = c.vel.x; this.pvz = c.vel.z;
    }
    if (frame.time < this.teleAt && this.teleAt - frame.time < 0.1) return;
    this.teleAt = frame.time + 0.1;
    const strip = this.el.querySelector<HTMLElement>('.tp-tele')!; if (strip.hidden) strip.hidden = false;
    this.tele.speed.data = String(Math.round(c.speed * MPH)); this.tele.slip.data = String(Math.round(Math.abs(c.slipAngle) * 57.3)); this.tele.lat.data = Math.abs(this.lat).toFixed(1);
    this.tele.bar.style.transform = `translateX(${clamp(this.lat / 5, -1, 1) * 25}%) scaleX(${Math.min(1, Math.abs(this.lat) / 5) / 2})`;
  }

  /** Tuning without letting go of the pad: the car stays drivable while the D-pad walks the knobs. */
  private padNav() {
    const n = status.nav, step = n.right ? 1 : n.left ? -1 : 0; if (!step && !n.up && !n.down) return;
    const rows = [...this.rows.values()].filter(r => r.el.offsetParent), at = rows.findIndex(r => r.knob.key === this.picked);
    if (!rows.length) return;
    if (at < 0 || !step) {
      const r = rows[at < 0 ? 0 : (at + (n.down ? 1 : -1) + rows.length) % rows.length];
      for (const x of this.rows.values()) x.el.classList.toggle('picked', x === r);
      this.picked = r.knob.key; r.el.scrollIntoView({ block: 'nearest' }); return;
    }
    // About forty presses from end to end, on the knob's own grid
    const k = rows[at].knob, size = Math.max(1, Math.round((k.max - k.min) / 40 / k.step)) * k.step;
    this.edit(k, clamp(+(T[k.key] + step * size).toFixed(4), k.min, k.max));
  }

  private addRow(k: Knob, list: HTMLElement, button: (l: string, t: string, f: () => void, c?: string) => HTMLButtonElement) {
    let g = this.groups.get(k.group);
    if (!g) {
      const badge = h('span', 'tp-badge'), body = h('div', 'tp-body'), head = button('', '', () => { const c = el.classList.toggle('closed'); head.setAttribute('aria-expanded', String(!c)); this.saved.closed = [...this.groups].filter(([, x]) => x.el.classList.contains('closed')).map(([n]) => n); this.save(); }, 'tp-ghead');
      head.append(h('span', '', k.group), badge); const el = h('section', '', '', head, body);
      // First visit: open what shapes the driving, fold the rest so the list is scannable.
      if ((this.saved.closed ?? ['Handbrake', 'Body', 'Impacts', 'Effects', 'World']).includes(k.group)) el.classList.add('closed');
      head.setAttribute('aria-expanded', String(!el.classList.contains('closed')));
      this.groups.set(k.group, g = { el, badge, keys: [] }); list.append(el);
    }
    g.keys.push(k.key);
    const id = `tp-${k.key}`, slider = h('input'), num = h('input'), help = h('small', '', k.help);
    slider.type = 'range'; num.type = 'number'; slider.id = id; help.id = `${id}-h`;
    for (const i of [slider, num]) { i.min = String(k.min); i.max = String(k.max); i.step = String(k.step); i.setAttribute('aria-describedby', help.id); }
    num.step = 'any'; num.setAttribute('aria-label', `${k.label} value`);
    slider.style.setProperty('--def', String((k.def - k.min) / (k.max - k.min)));
    const label = h('label', '', k.label); label.htmlFor = id;
    const reset = button('↺', `Back to ${fmt(k, k.def)}${k.unit ? ' ' + k.unit : ''}`, () => this.edit(k, k.def), 'tp-reset'); reset.setAttribute('aria-label', `Reset ${k.label}`);
    const row: Row = { knob: k, slider, num, shown: NaN, el: h('div', 'tp-row', '', h('div', 'tp-line', '', label, reset, num, h('span', 'tp-unit', k.unit)), slider, help) };
    row.el.title = k.help;
    // One undo step per drag, not one per pixel
    slider.addEventListener('input', () => { this.dragFrom ??= [k.key, T[k.key], 0]; if (this.dragFrom[0] !== k.key) { this.commitDrag(); this.dragFrom = [k.key, T[k.key], 0]; } T[k.key] = this.known[k.key] = +slider.value; this.refresh(); });
    slider.addEventListener('change', () => this.commitDrag());
    num.addEventListener('change', () => { const v = parseFloat(num.value); row.shown = NaN; if (Number.isFinite(v)) this.edit(k, clamp(v, k.min, k.max)); else this.refresh(); });
    num.addEventListener('keydown', e => {
      if (e.key === 'Enter') num.blur();
      else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); this.edit(k, clamp(+(T[k.key] + (e.key === 'ArrowUp' ? 1 : -1) * k.step * (e.shiftKey ? 10 : 1)).toFixed(4), k.min, k.max)); num.value = fmt(k, T[k.key]); }
    });
    num.addEventListener('focus', () => num.select()); num.addEventListener('blur', () => { row.shown = NaN; this.refresh(); });
    this.rows.set(k.key, row); g.el.lastElementChild!.append(row.el);
  }

  // ── Editing and history ──
  private edit(k: Knob, v: number) { this.batch(() => { T[k.key] = v; }); }
  private batch(fn: () => void, msg = '') { this.commitDrag(); this.sync(); fn(); this.record(); this.refresh(); if (msg) this.say(msg); this.saveLast(); }
  /** Turns whatever differs from the last known state into one undo step. */
  private record() { const c: Change[] = []; for (const k of TUNING_SCHEMA) if (!same(T[k.key], this.known[k.key])) { c.push([k.key, this.known[k.key], T[k.key]]); this.known[k.key] = T[k.key]; } if (c.length) this.push(c); return c.length > 0; }
  private push(c: Change[]) { this.undoStack.push(c); if (this.undoStack.length > 200) this.undoStack.shift(); this.redoStack.length = 0; }
  private commitDrag() { const d = this.dragFrom; if (!d) return; this.dragFrom = null; d[2] = T[d[0]]; if (!same(d[1], d[2])) { this.push([d]); this.saveLast(); this.refresh(); } }
  private sync() { if (this.dragFrom) return; if (this.record()) { this.saveLast(); this.refresh(); } }
  private undo() { this.commitDrag(); this.sync(); this.step(this.undoStack, this.redoStack, 1); }
  private redo() { this.commitDrag(); this.sync(); this.step(this.redoStack, this.undoStack, 2); }
  private step(from: Change[][], to: Change[][], side: 1 | 2) {
    const c = from.pop(); if (!c) return; to.push(c);
    for (const x of c) T[x[0]] = this.known[x[0]] = x[side];
    const k = KNOB.get(c[0][0])!; this.say(c.length === 1 ? `${k.label}: ${fmt(k, c[0][side])} ${k.unit}` : `${c.length} values changed`);
    this.refresh(); this.saveLast();
  }

  /** Redraws from T. Call after changing T elsewhere to see it at once; otherwise the panel notices within 0.3 s. */
  refresh(force = false) {
    let total = 0;
    for (const r of this.rows.values()) {
      const v = T[r.knob.key]; if (!same(v, r.knob.def)) total++;
      if (!force && r.shown === v) continue;
      r.shown = v; r.slider.value = String(v); if (document.activeElement !== r.num) r.num.value = fmt(r.knob, v);
      r.slider.style.setProperty('--v', String(clamp((v - r.knob.min) / (r.knob.max - r.knob.min), 0, 1)));
      r.el.classList.toggle('changed', !same(v, r.knob.def));
    }
    for (const g of this.groups.values()) { let n = 0; for (const k of g.keys) if (!same(T[k], DEF[k])) n++; g.badge.textContent = n ? `${n} changed` : ''; }
    this.count.textContent = total ? `${total} changed` : 'all default';
    this.undoBtn.disabled = !this.undoStack.length; this.redoBtn.disabled = !this.redoStack.length; this.resetBtn.disabled = !total;
    for (const p of PRESETS) this.presetBtns.get(p.id)!.setAttribute('aria-pressed', String(TUNING_SCHEMA.every(k => same(T[k.key], p.values[k.key] ?? k.def))));
    for (const s of SLOTS) { const v = this.saved.slots?.[s], b = this.slotBtns.get(s)!; b.disabled = !v; b.title = v ? `Load slot ${s} (${Object.keys(v).length} changed values)` : `Slot ${s} is empty`; b.setAttribute('aria-pressed', String(!!v && TUNING_SCHEMA.every(k => same(T[k.key], v[k.key] ?? k.def)))); }
  }
  private applyHelp() { const on = this.saved.help ?? true; this.el.classList.toggle('no-help', !on); this.helpBtn.setAttribute('aria-pressed', String(on)); }
  private say(msg: string) { this.status.textContent = msg; clearTimeout(this.statusTimer); this.statusTimer = window.setTimeout(() => { this.status.textContent = ''; }, 6000); }

  // ── Slots, copy, paste ──
  private save() { try { localStorage.setItem(STORE, JSON.stringify(this.saved)); this.canSave = true; } catch { this.canSave = false; } }
  private saveLast() { this.saved.last = changedValues(); this.save(); }
  private saveSlot(s: string) { this.commitDrag(); (this.saved.slots ??= {})[s] = changedValues(); this.save(); this.refresh(); this.say(this.canSave ? `Saved in slot ${s}.` : `Slot ${s} holds until you close this page. The browser blocks saving here, so use Copy settings to keep it.`); }
  private loadSlot(s: string) { const v = this.saved.slots?.[s]; if (v) this.batch(() => Object.assign(T, DEF, parseSettings(JSON.stringify(v)).values), `Slot ${s} loaded.`); }
  private async copy() {
    this.commitDrag(); const v = changedValues(), n = Object.keys(v).length, text = JSON.stringify(v, null, 1);
    if (!n) { this.say('Nothing to copy: every value is at its default.'); return; }
    try { await navigator.clipboard.writeText(text); this.io.hidden = true; this.say(`Copied ${n} changed value${n > 1 ? 's' : ''}.`); }
    catch { this.showIo('copy', text); }
  }
  private showIo(mode: 'copy' | 'paste', text = '') {
    this.io.hidden = false; this.ioApply.hidden = mode === 'copy'; this.ioText.value = text; this.ioText.readOnly = mode === 'copy';
    this.ioLabel.firstChild!.textContent = mode === 'copy' ? 'The browser blocked the clipboard. Copy this text yourself:' : 'Paste copied settings here:';
    this.ioText.focus(); if (mode === 'copy') this.ioText.select();
  }
  private applyPaste() {
    const r = parseSettings(this.ioText.value), n = Object.keys(r.values).length;
    if (r.error) { this.say(r.error); return; }
    if (!n && r.unknown.length) { this.say(`None of these names are known: ${r.unknown.join(', ')}`); return; }
    this.batch(() => Object.assign(T, DEF, r.values), `Loaded ${n} value${n === 1 ? '' : 's'}, everything else at default.${r.unknown.length ? ` Skipped: ${r.unknown.join(', ')}` : ''}`);
    this.io.hidden = true; this.ioText.blur();
  }
}
