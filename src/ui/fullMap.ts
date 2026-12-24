/**
 * The full-screen map: everything there is, north up, with pan and zoom. A spot picked on it becomes the destination of the route planner,
 * or the place to go on driving from.
 *
 * Three canvases on top of each other. Roads: while the view slides, the picture is moved by whole pixels and only the edge that comes into it is drawn; while it is
 * zoomed, the picture is stretched and drawn afresh some eight times a second. Names: put in place when the view rests, until then they move along. Route and car: every frame.
 */
import { credit } from './credit';
import type { CarState, DriveInput, Landmark, Place, RaceDef, RaceState, RoadClass, StuntLayout, UiInput, WorldSim } from '../contracts';
import { clamp } from '../core/math';
import { placeAt } from '../game/places';
import { emptyPad, radialDeadzone, readPad, type TriggerMemo } from '../input/pure';
import { roadIndex, type RoadIndex } from '../sim/roadIndex';
import { Look, MapLines } from './mapLines';
import { BACK, BORDER, beyond, BorderLine, brief, carMark, COL, flagPath, FONT, GRAVEL_W, OUTSIDE, OUTSIDE_ROAD, pinMark, plain, rampMark, RANK, signText, type Outline, size, slabMark, startMark, STYLE, WATER, WaterShapes, type Lakes, type SignText, type StuntProgress } from './minimap';
import { status } from './status';

export interface Spawn { id: string; name: string; x: number; z: number }
/** What the map can ask the game to do. */
export interface MapActions {
  /** returns false where no road is near */ setDestination(x: number, z: number, label: string): boolean;
  clearDestination(): void;
  driveFrom(x: number, z: number): void;
  spawn(id: string): void;
  close(): void;
}
export interface MapInfo { landmarks: Landmark[]; layout: StuntLayout; places?: readonly Place[]; races?: readonly RaceDef[]; spawns?: readonly Spawn[]; outline?: Outline; water?: Lakes | null }

/** Narrowest line per class in css px, and the zoom (css px per metre) from which the class is drawn. */
const LINE: Record<RoadClass, { min: number; from: number }> = {
  motorway: { min: 2.4, from: 0 }, ramp: { min: 0.8, from: 0.03 }, primary: { min: 1.8, from: 0 }, secondary: { min: 1.3, from: 0 }, tertiary: { min: 0.8, from: 0.017 }, residential: { min: 0.7, from: 0.055 }, service: { min: 0.6, from: 0.2 },
};
const DRAW_ORDER: RoadClass[] = ['service', 'residential', 'tertiary', 'secondary', 'primary', 'ramp', 'motorway'];
/** Zoom from which a kind of place is named, most important first. */
const PLACE_FROM: [Place['kind'], number, number][] = [['city', 0, 19], ['village', 0.018, 15], ['suburb', 0.026, 15], ['township', 0.026, 14], ['hamlet', 0.045, 13]];
const MAX_ZOOM = 1.3, OPEN_AT = 11000 /* metres across when first opened */, TAP = 6 /* px a press may move and still be a click */;
/** Milliseconds: without a change for this long the view rests; time between two fresh pictures while it is zoomed. */
const REST = 120, GAP = 130;
/** Zooming out, the picture is drawn for this much more ground, so that its rim does not show at once. */
const WIDER = 0.86;

/** Middle of a picture in metres, and css px per metre. */
interface View { x: number; z: number; k: number }
/** Something drawn at a place on the map, moved by dx, dy css px. */
interface Mark { x: number; z: number; dx: number; dy: number; draw(c: CanvasRenderingContext2D): void }
/** What the names are chosen from: per road the number of its name and its middle, per name how it is written. */
interface Names { of: Int32Array; mid: Float32Array; at: Int32Array; text: string[]; sign: SignText[]; /** room for one layout */ head: Int32Array; next: Int32Array; size: Float32Array }

export class FullMap {
  readonly el = document.createElement('div');
  open = false;
  actions: MapActions | null = null;

  private readonly stage = document.createElement('div'); private readonly base = document.createElement('canvas'); private readonly text = document.createElement('canvas'); private readonly over = document.createElement('canvas');
  private readonly index: RoadIndex; private readonly major: number[] = []; private readonly lines: MapLines; private readonly named: Names; private readonly outside: Path2D; private readonly line: BorderLine; private readonly water: WaterShapes | null;
  /** centre of the view in metres and css px per metre; `k` = 0 until first opened */ private cx = 0; private cz = 0; private k = 0;
  /** The view in whole pixels of the screen, which is what gets drawn, and when it last changed. */ private at: View = { x: 0, z: 0, k: 0 }; private since = 0;
  /** What the canvas of the roads shows, since when, and the views for which the names were chosen and drawn. null = nothing */ private sheet: View | null = null; private drawn = 0; private laid: View | null = null; private written: View | null = null;
  private marks: Mark[] = [];
  private race: RaceState | null = null; private car: CarState | null = null; private message = '';
  private readonly fingers = new Map<number, { x: number; y: number }>(); private moved = 0; private pinch = 0;
  private readonly keys = new Set<string>(); private readonly pad = emptyPad(); private readonly memo: TriggerMemo = { lt: false, rt: false }; private padX = true; private padY = true; private readonly stick = { x: 0, y: 0 };
  private cursor = false;
  // side panel
  private readonly counts: HTMLElement[] = []; private readonly target: HTMLElement; private readonly drive: HTMLButtonElement; private readonly clear: HTMLButtonElement; private readonly tip: HTMLElement; private shown = '';
  private readonly widths = new Map<string, number>();

  constructor(private readonly world: WorldSim, private readonly info: MapInfo, private readonly done: () => StuntProgress) {
    world.graph.edges.forEach((e, i) => { if (RANK[e.cls] >= 2) this.major.push(i); });
    this.index = roadIndex(world.graph); this.lines = new MapLines(world.graph, RANK); this.named = this.readNames(); this.outside = beyond(info.outline ?? []); this.line = new BorderLine(info.outline ?? []); this.water = info.water ? new WaterShapes(info.water) : null;
    const make = <K extends keyof HTMLElementTagNameMap>(tag: K, cls: string, parent: HTMLElement, text = '') => { const e = document.createElement(tag); e.className = cls; e.textContent = text; parent.append(e); return e; };
    const button = (parent: HTMLElement, text: string, act: () => void, cls = '') => { const b = make('button', cls, parent, text); b.type = 'button'; b.addEventListener('click', () => { b.blur(); act(); }); return b; };
    this.el.className = 'fullmap'; this.el.hidden = true; this.stage.className = 'fm-stage'; this.stage.append(this.base, this.text, this.over);
    const b = world.bounds, key = make('div', 'fm-key', this.el); this.el.prepend(this.stage);
    make('h2', '', key, b.maxX - b.minX > 20000 ? 'Kent County' : 'Grand Rapids');
    const pick = make('div', 'fm-pick', key); this.target = make('p', '', pick);
    this.drive = button(pick, 'Drive from here', () => this.driveFrom(), 'go'); this.clear = button(pick, 'Clear', () => { this.actions?.clearDestination(); });
    if (info.spawns?.length) { const box = make('div', 'fm-spawns', key); make('h3', '', box, 'Start from'); for (const s of info.spawns) button(box, s.name, () => { if (this.free()) this.actions?.spawn(s.id); }); }
    const list = make('div', 'fm-list', key);
    for (const [cls, label] of [['start', 'Race start'], ['finish', 'Race finish'], ['ramp', 'Jumps'], ['billboard', 'Billboards'], ['gate', 'Shortcuts']]) {
      const row = make('div', '', list), c = make('canvas', '', row), x = c.getContext('2d')!; make('span', '', row, label); this.counts.push(make('b', '', row)); c.width = c.height = 48; x.translate(24, 24);
      if (cls === 'start') startMark(x, 20); else if (cls === 'finish') flagPath(x, 20); else if (cls === 'ramp') rampMark(x, 17); else if (cls === 'gate') slabMark(x, 17, COL.gate, 0.35); else slabMark(x, 17, COL.billboard, 0.6);
    }
    credit(this.stage); this.tip = make('p', 'fm-tip', key); button(key, 'Close', () => this.actions?.close());
    this.listen();
  }

  toggle(race: RaceState, car: CarState) {
    this.open = !this.open; this.el.hidden = !this.open; this.race = race; this.car = car; this.keys.clear(); this.fingers.clear(); this.padX = this.padY = true; this.message = ''; this.shown = ''; this.laid = null;
    if (!this.open) return;
    if (!this.k) this.k = Math.max(this.fit(), this.stage.clientWidth / OPEN_AT);
    this.cx = car.pos.x; this.cz = car.pos.z; this.cursor = status.device === 'gamepad'; this.view();
  }
  /** To be called while the map is closed: gets the roads ready a little at a time. */
  prepare() { this.lines.work(1); }
  /** Zoom at which the whole playable area fits. */
  private fit() { const b = this.world.bounds, w = this.stage.clientWidth || 1000, h = this.stage.clientHeight || 600; return Math.min(w / (b.maxX - b.minX + 800), h / (b.maxZ - b.minZ + 800)); }
  private free() { return this.race?.phase === 'free'; }

  // ───────────────────────────── Moving about ─────────────────────────────

  /** After any change of cx, cz or k. */
  private view() {
    const b = this.world.bounds; this.k = clamp(this.k, this.fit(), MAX_ZOOM); this.cx = clamp(this.cx, b.minX, b.maxX); this.cz = clamp(this.cz, b.minZ, b.maxZ);
  }
  /** Zoom by a factor with the ground under this spot of the stage (css px) staying where it is. */
  private zoom(f: number, x = this.stage.clientWidth / 2, y = this.stage.clientHeight / 2) {
    const k = clamp(this.k * f, this.fit(), MAX_ZOOM), dx = x - this.stage.clientWidth / 2, dy = y - this.stage.clientHeight / 2;
    this.cx += dx / this.k - dx / k; this.cz += dy / this.k - dy / k; this.k = k;
    if (f < 1 && k === this.fit()) { const b = this.world.bounds; this.cx = (b.minX + b.maxX) / 2; this.cz = (b.minZ + b.maxZ) / 2; }
    this.view();
  }
  private listen() {
    const s = this.stage, at = (e: PointerEvent | WheelEvent) => { const r = s.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
    s.addEventListener('pointerdown', e => { if (e.button) return; try { s.setPointerCapture(e.pointerId); } catch { /* the pointer is gone already */ } if (!this.fingers.size) this.moved = 0; this.fingers.set(e.pointerId, at(e)); this.pinch = 0; this.cursor = false; });
    s.addEventListener('pointermove', e => {
      const p = at(e), was = this.fingers.get(e.pointerId); if (!was) return;
      this.fingers.set(e.pointerId, p); this.moved += Math.abs(p.x - was.x) + Math.abs(p.y - was.y); const n = this.fingers.size; if (this.moved <= TAP) return;
      this.cx -= (p.x - was.x) / n / this.k; this.cz -= (p.y - was.y) / n / this.k; this.view();
      if (n === 2) { const [a, b] = [...this.fingers.values()], d = Math.hypot(a.x - b.x, a.y - b.y); if (this.pinch) this.zoom(d / this.pinch, (a.x + b.x) / 2, (a.y + b.y) / 2); this.pinch = d; }
    });
    const up = (e: PointerEvent) => { if (this.fingers.delete(e.pointerId) && e.type === 'pointerup' && !this.fingers.size && this.moved <= TAP) { const p = at(e); this.pick(p.x, p.y); } this.pinch = 0; };
    s.addEventListener('pointerup', up); s.addEventListener('pointercancel', up);
    s.addEventListener('wheel', e => { e.preventDefault(); const p = at(e); this.zoom(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0016)), p.x, p.y); }, { passive: false });
    addEventListener('keydown', e => {
      if (!this.open || e.ctrlKey || e.metaKey || e.altKey) return; if (/^(Equal|Minus|NumpadAdd|NumpadSubtract|PageUp|PageDown)$/.test(e.code)) this.keys.add(e.code);
      if (e.repeat) return; if (e.code === 'KeyF') this.driveFrom(); if (e.code === 'Backspace' || e.code === 'Delete') this.actions?.clearDestination();
    });
    addEventListener('keyup', e => this.keys.delete(e.code)); addEventListener('blur', () => this.keys.clear());
  }
  /** Keyboard and gamepad, once per frame while open. */
  handle(drive: DriveInput, ui: UiInput, dt: number) {
    let x = 0, y = 0, z = 0;
    if (status.device === 'gamepad') {
      const p = this.readPad(); radialDeadzone(p.lx, p.ly, this.stick); x = this.stick.x + ui.lookX; y = this.stick.y + ui.lookY; z = p.rt - p.lt; this.cursor = true;
      if (p.x && !this.padX) this.driveFrom(); if (p.y && !this.padY) this.actions?.clearDestination(); this.padX = p.x; this.padY = p.y;
    } else if (status.device === 'keyboard') {
      x = Math.sign(drive.steer) * Math.min(1, Math.abs(drive.steer) * 2); y = drive.brake - drive.throttle; const on = (...k: string[]) => (k.some(c => this.keys.has(c)) ? 1 : 0);
      z = on('Equal', 'NumpadAdd', 'PageUp') - on('Minus', 'NumpadSubtract', 'PageDown'); if (x || y) this.cursor = true;
    }
    if (z) this.zoom(Math.exp(z * 1.9 * dt));
    if (x || y) { const v = Math.min(this.stage.clientWidth, 1400) * 0.75 * dt / this.k; this.cx += x * v; this.cz += y * v; this.view(); }
    if (ui.confirm && this.cursor) this.pick(this.stage.clientWidth / 2, this.stage.clientHeight / 2);
  }
  /** Only the left stick's other axis, X and Y are missing from the game's own input, so the pad is read again here. */
  private readPad() {
    let p: Gamepad | null | undefined; try { p = navigator.getGamepads().find(g => g?.connected && g.axes.length >= 2); } catch { /* not allowed on this page */ }
    return p ? readPad(p, this.memo, this.pad) : emptyPad();
  }

  // ───────────────────────────── Picking ─────────────────────────────

  private toX(x: number) { return (x - this.at.x) * this.at.k + this.stage.clientWidth / 2; }
  private toY(z: number) { return (z - this.at.z) * this.at.k + this.stage.clientHeight / 2; }
  /** Make this spot of the stage (css px) the destination; a named thing close by wins over the bare road. */
  private pick(px: number, py: number) {
    if (!this.free()) { this.message = 'Not during a race'; return; }
    let x = (px - this.stage.clientWidth / 2) / this.k + this.cx, z = (py - this.stage.clientHeight / 2) / this.k + this.cz, label = '', near = 16;
    const named = (q: { x: number; z: number }, name: string) => { const d = Math.hypot(this.toX(q.x) - px, this.toY(q.z) - py); if (d < near) { near = d; x = q.x; z = q.z; label = name; } };
    for (const r of this.info.races ?? []) named(r.start, `Race start: ${r.start.label}`);
    if (this.k >= 0.045) for (const m of this.info.landmarks) named(m, m.name);
    for (const [kind, from] of PLACE_FROM) if (this.k >= from && this.k < 0.12) for (const p of this.info.places ?? []) if (p.kind === kind) named(p, p.name);
    if (this.world.edgeDistance(x, z) < 0) { this.message = 'Beyond the edge of the map'; return; }
    this.message = this.actions?.setDestination(x, z, label) ? '' : 'No road near that spot';
  }
  private driveFrom() {
    const d = this.race?.dest; if (!this.free()) this.message = 'Not during a race'; else if (d) this.actions?.driveFrom(d.x, d.z); else this.message = 'Pick a spot on the map first';
  }

  // ───────────────────────────── Drawing ─────────────────────────────

  /** Brings roads and names in line with the view: little by little while it changes, exactly once it rests. At most one of the two is drawn as a whole in one frame. */
  private paint() {
    const { stage, base, text, at } = this, w = stage.clientWidth, h = stage.clientHeight, now = performance.now(); if (!w || !h) return;
    for (const c of [base, text, this.over]) if (size(c, w, h)) this.sheet = this.laid = null;
    const S = base.width / w * this.k, x = Math.round(this.cx * S) / S, z = Math.round(this.cz * S) / S, out = this.k < at.k; if (x !== at.x || z !== at.z || this.k !== at.k) { Object.assign(at, { x, z, k: this.k }); this.since = now; }
    const rest = now - this.since > REST, was = this.sheet, { k } = at;
    /** Lets a canvas show what it has where it belongs in this view. */
    const place = (c: HTMLElement, q: View) => { const f = k / q.k; c.style.transform = q.x === x && q.z === z && f === 1 ? '' : `translate(${(q.x - x) * k + w / 2 * (1 - f)}px,${(q.z - z) * k + h / 2 * (1 - f)}px) scale(${f})`; };
    const redraw = (q: View) => { this.sheet = q; this.drawn = now; this.roads(0, 0, base.width, base.height); };
    let busy = false;
    if (was?.k === k) this.slide(redraw);
    else if (!was || rest || now - this.drawn > GAP) { busy = true; redraw({ x, z, k: rest || !out || !was ? k : k * WIDER }); }
    place(base, this.sheet!);

    const L = this.laid, off = !L || Math.abs(L.x - x) * k > w * 0.3 || Math.abs(L.z - z) * k > h * 0.3 || Math.abs(Math.log(L.k / k)) > 0.5;
    if (!busy && (off || (rest && (L!.x !== x || L!.z !== z || L!.k !== k)))) { this.names(w, h, Math.max(1, h / 800)); this.laid = { ...at }; this.written = null; }
    if (this.written?.k !== k) {
      const c = text.getContext('2d')!, d = text.width / w; c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, text.width, text.height); c.setTransform(d, 0, 0, d, 0, 0); c.textBaseline = 'middle'; c.lineJoin = 'round';
      for (const m of this.marks) { const X = this.toX(m.x) + m.dx, Y = this.toY(m.z) + m.dy; if (X < -200 || Y < -200 || X > w + 200 || Y > h + 200) continue; c.save(); c.translate(X, Y); m.draw(c); c.restore(); }
      this.written = { ...at };
    }
    place(text, this.written);
  }

  /** The view has moved, the scale is the same: moves the picture and draws what has come into it. */
  private slide(redraw: (q: View) => void) {
    const q = this.sheet!, { base, at } = this, W = base.width, H = base.height, S = W / this.stage.clientWidth * at.k, dx = Math.round((q.x - at.x) * S), dy = Math.round((q.z - at.z) * S); if (!dx && !dy) return;
    if (Math.abs(dx) > W * 0.7 || Math.abs(dy) > H * 0.7) { redraw({ ...at }); return; }
    const c = base.getContext('2d')!; c.setTransform(1, 0, 0, 1, 0, 0); c.globalCompositeOperation = 'copy'; c.drawImage(base, dx, dy); c.globalCompositeOperation = 'source-over'; Object.assign(q, at);
    if (dx) this.roads(dx > 0 ? 0 : W + dx, 0, Math.abs(dx), H); if (dy) this.roads(Math.max(0, dx), dy > 0 ? 0 : H + dy, W - Math.abs(dx), Math.abs(dy));
  }

  /** Ground and roads in a part of the lowest canvas, given in its own pixels. */
  private roads(X: number, Y: number, W: number, H: number) {
    const { base, sheet, lines } = this, c = base.getContext('2d')!, { x, z, k } = sheet!, w = this.stage.clientWidth, h = this.stage.clientHeight, u = Math.max(1, h / 800), S = base.width / w * k, ox = base.width / 2 - x * S, oz = base.height / 2 - z * S;
    const width = (cls: RoadClass, look: Look) => Math.max(LINE[cls].min * u, STYLE[cls].w * k) * (look === Look.Gravel ? GRAVEL_W : 1) / k, pad = width('motorway', Look.Paved) / 2 + 5 + 2 / k, tol = 0.25 / S;
    const x0 = (X - ox) / S - pad, z0 = (Y - oz) / S - pad, x1 = (X + W - ox) / S + pad, z1 = (Y + H - oz) / S + pad;
    lines.work(Infinity, k < LINE.residential.from ? 2 : 0);
    c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.beginPath(); c.rect(X, Y, W, H); c.clip(); c.fillStyle = BACK; c.fillRect(X, Y, W, H); c.setTransform(S, 0, 0, S, ox, oz);
    const wet = this.water?.within(x0, z0, x1, z1, tol); if (wet) { c.fillStyle = WATER; c.fill(wet, 'evenodd'); }
    const rim = this.line.within(x0, z0, x1, z1); if (this.info.outline?.length && (rim.length || this.world.edgeDistance((x0 + x1) / 2, (z0 + z1) / 2) < 0)) { c.fillStyle = OUTSIDE; c.fill(this.outside, 'evenodd'); }

    // Roads by class, all of one look in one path
    c.lineJoin = 'round'; c.lineCap = 'round';
    for (const deck of k > 0.2 ? [false, true] : [null]) {
      const each = (draw: (cls: RoadClass, look: Look) => void) => { for (const cls of DRAW_ORDER) if (k >= LINE[cls].from) for (const look of [Look.Outside, Look.Gravel, Look.Paved]) { c.beginPath(); let any = false; for (const on of deck === null ? [false, true] : [deck]) any = lines.trace(c, cls, look, on, x0, z0, x1, z1, tol) || any; if (any) { draw(cls, look); c.stroke(); } } };
      if (deck) { c.lineCap = 'butt'; c.strokeStyle = BACK; each((cls, look) => { c.lineWidth = width(cls, look) + 9; }); c.lineCap = 'round'; }
      each((cls, look) => { c.strokeStyle = look === Look.Outside ? OUTSIDE_ROAD : STYLE[cls].c; c.lineWidth = width(cls, look); c.globalAlpha = k < 0.05 && RANK[cls] < 3 ? 0.6 : 1; }); c.globalAlpha = 1;
    }
    c.strokeStyle = BORDER; c.lineWidth = 2 * u / k; c.setLineDash([9 * u / k, 5 * u / k]); for (const { path, from } of rim) { c.lineDashOffset = from; c.stroke(path); }
    c.restore();
  }

  private readNames(): Names {
    const E = this.world.graph.edges, no = new Map<string, number>(), short = new Map<string, number>(), text: string[] = [], sign: SignText[] = [], of = new Int32Array(E.length).fill(-1), mid = new Float32Array(E.length * 2), at = new Int32Array(E.length);
    E.forEach((e, i) => {
      const j = at[i] = (e.pts.length / 3 >> 1) * 3; mid[i * 2] = e.pts[j]; mid[i * 2 + 1] = e.pts[j + 2]; if (!e.name || e.outside || RANK[e.cls] === 5) return;
      let id = no.get(e.name); if (id === undefined) { const n = plain(e.name); id = short.get(n); if (id === undefined) { short.set(n, id = text.length); text.push(n); sign.push(signText(e.name)); } no.set(e.name, id); } of[i] = id;
    });
    return { of, mid, at, text, sign, head: new Int32Array(text.length).fill(-1), next: new Int32Array(E.length), size: new Float32Array(text.length) };
  }

  /** Chooses what is named in this view, and where: `marks`. */
  private names(w: number, h: number, u: number) {
    const { k } = this.at, E = this.world.graph.edges, N = this.named, c = this.text.getContext('2d')!, boxes: number[][] = [], marks = this.marks = [] as Mark[];
    const put = (q: { x: number; z: number }, draw: Mark['draw'], dx = 0, dy = 0) => { marks.push({ x: q.x, z: q.z, dx, dy, draw }); };
    const free = (x: number, y: number, hw: number, hh: number) => { for (const q of boxes) if (Math.abs(q[0] - x) < q[2] + hw && Math.abs(q[1] - y) < q[3] + hh) return false; boxes.push([x, y, hw, hh]); return true; };
    const on = (x: number, y: number, m = 0) => x > -m && y > -m && x < w + m && y < h + m;
    const measure = (t: string, font: string) => { const id = font + t; let v = this.widths.get(id); if (v === undefined) { c.font = font; this.widths.set(id, v = c.measureText(t).width); } return v; };
    const L = this.info.layout, done = this.done(), r = this.race;
    if (k > 0.05) {
      const mu = u * clamp(k / 0.12, 0.6, 1);
      L.gates.forEach((g, i) => { if (!done.gatesDown[i]) put(g, c => { c.rotate(-g.yaw); slabMark(c, 5 * mu, COL.gate, 0.35); }); });
      L.billboards.forEach((g, i) => { if (!done.billboardsDown[i]) put(g, c => slabMark(c, 5.5 * mu, COL.billboard, 0.6)); });
      L.ramps.forEach(g => put(g, c => { c.rotate(-g.yaw); rampMark(c, 7 * mu); }));
    }
    const mark = (q: { x: number; z: number }, draw: Mark['draw']) => { const x = this.toX(q.x), y = this.toY(q.z); if (!on(x, y, 20)) return; put(q, draw); free(x, y, 11 * u, 11 * u); };
    if (r && r.phase !== 'free') mark(r.def.finish, c => flagPath(c, 11 * u));
    else for (const q of this.info.races ?? (r ? [r.def] : [])) { mark(q.start, c => startMark(c, 10 * u)); if (q === r?.def || k < 0.05) mark(q.finish, c => flagPath(c, 8 * u)); }

    // Roads by name, those with the most road first. Route numbers come before everything else, they are what one looks for on a county map
    const { of, mid, head, next, size: much, sign, text } = N, ids: number[] = [], min = k < 0.035 ? 4 : k < 0.07 ? 3 : k < 0.45 ? 2 : 1;
    const take = (i: number) => {
      const id = of[i], e = E[i], rank = RANK[e.cls]; if (id < 0 || k < LINE[e.cls].from || (rank < min && !sign[id].shield)) return;
      if (head[id] < 0) { ids.push(id); much[id] = 0; } next[i] = head[id]; head[id] = i; much[id] += e.len * (1 + rank);
    };
    if (k < LINE.residential.from) for (const i of this.major) take(i); else this.index.query(this.at.x - w / 2 / k, this.at.z - h / 2 / k, this.at.x + w / 2 / k, this.at.z + h / 2 / k, take);
    ids.sort((a, b) => much[b] - much[a]);
    /** The pieces of a road that can be seen: long ones near the middle first. */
    const best = (id: number) => { const l: { i: number; x: number; y: number; s: number }[] = []; for (let i = head[id]; i >= 0; i = next[i]) { const x = this.toX(mid[i * 2]), y = this.toY(mid[i * 2 + 1]); if (on(x, y, -14)) l.push({ i, x, y, s: Math.min(E[i].len * k, 160) - 0.12 * Math.hypot(x - w / 2, y - h / 2) }); } return l.sort((a, b) => b.s - a.s); };
    const middle = (i: number) => ({ x: mid[i * 2], z: mid[i * 2 + 1] });
    for (const id of ids) if (sign[id].shield) {
      const { shield, num } = sign[id], text = shield === 'I' ? num : `${shield}-${num}`, font = `800 ${12 * u}px ${FONT}`, hw = measure(text, font) / 2 + 5 * u; let n = 0;
      const q = best(id); for (const p of q) {
        if (n > 1) break; if ((p !== q[0] && Math.hypot(p.x - q[0].x, p.y - q[0].y) <= 260 * u) || !free(p.x, p.y, hw + 3 * u, 11 * u)) continue; n++;
        put(middle(p.i), c => { c.font = font; c.fillStyle = COL.ink; c.beginPath(); c.roundRect(-hw - 1.5 * u, -9.5 * u, 2 * hw + 3 * u, 19 * u, 5 * u); c.fill(); c.fillStyle = shield === 'I' ? '#274b9f' : '#fff'; c.beginPath(); c.roundRect(-hw, -8 * u, 2 * hw, 16 * u, 4 * u); c.fill(); c.fillStyle = shield === 'I' ? '#fff' : COL.ink; c.textAlign = 'center'; c.fillText(text, 0, 0.5 * u); });
      }
    }
    const word = (c: CanvasRenderingContext2D, text: string, x: number, y: number, fill: string) => { c.strokeStyle = BACK; c.lineWidth = 4 * u; c.strokeText(text, x, y); c.fillStyle = fill; c.fillText(text, x, y); };
    if (k < 0.16) for (const [kind, from, px] of PLACE_FROM) if (k >= from) for (const p of this.info.places ?? []) {
      if (p.kind !== kind) continue; const X = this.toX(p.x), y = this.toY(p.z); if (!on(X, y)) continue; const font = `${kind === 'city' ? 800 : 700} ${px * u}px ${FONT}`, tw = measure(p.name, font), x = clamp(X, tw / 2 + 6 * u, w - tw / 2 - 6 * u);
      if (free(x, y, tw / 2 + 3 * u, px * 0.62 * u)) put(p, c => { c.font = font; c.textAlign = 'center'; word(c, p.name, 0, 0, kind === 'township' ? '#aeb9c2' : '#fff'); }, x - X);
    }
    if (k >= 0.045) for (const m of this.info.landmarks) {
      const x = this.toX(m.x), y = this.toY(m.z), font = `700 ${13 * u}px ${FONT}`; if (!on(x, y)) continue; const tw = measure(m.name, font), tx = x + tw + 12 * u > w ? -tw - 8 * u : 8 * u; if (!free(x + tx + tw / 2, y, tw / 2 + 4 * u, 8 * u)) continue;
      put(m, c => { c.fillStyle = '#fff'; c.beginPath(); c.arc(0, 0, 3.4 * u, 0, 7); c.fill(); c.font = font; c.textAlign = 'left'; word(c, m.name, tx, 0, '#fff'); });
    }
    // One label per street, on its longest straight piece that still has room
    let left = 60; const font = `600 ${12 * u}px ${FONT}`;
    for (const id of ids) {
      if (sign[id].shield) continue; if (!left--) break; const name = text[id], tw = measure(name, font);
      for (const p of best(id).slice(0, 8)) {
        const P = E[p.i].pts, i = N.at[p.i], j = Math.max(0, i - 6), l = Math.min(P.length - 3, i + 6); let a = Math.atan2(P[l + 2] - P[j + 2], P[l] - P[j]); if (a > Math.PI / 2) a -= Math.PI; if (a <= -Math.PI / 2) a += Math.PI;
        const hw = (Math.abs(Math.cos(a)) * tw + 12 * u) / 2, hh = (Math.abs(Math.sin(a)) * tw + 12 * u) / 2; if (p.x < hw || p.x > w - hw || p.y < hh || p.y > h - hh || !free(p.x, p.y, hw, hh)) continue;
        put(middle(p.i), c => { c.font = font; c.textAlign = 'center'; c.rotate(a); word(c, name, 0, 0, '#dfe4e8'); }); break;
      }
    }
    for (const id of ids) head[id] = -1;
  }

  draw(car: CarState, race: RaceState) {
    if (race.phase !== this.race?.phase) this.laid = null; this.race = race; this.car = car;
    this.paint(); this.words();
    const c = this.over.getContext('2d')!, w = this.stage.clientWidth, h = this.stage.clientHeight, d = this.over.width / (w || 1), u = Math.max(1, h / 800), r = race.route;
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, this.over.width, this.over.height); c.setTransform(d, 0, 0, d, 0, 0);
    if (r.length > 3) {
      c.strokeStyle = COL.race; c.globalAlpha = 0.85; c.lineWidth = 4.5 * u; c.lineJoin = c.lineCap = 'round'; c.beginPath(); let lx = 1e9, ly = 1e9;
      for (let i = 0; i < r.length; i += 2) { const x = this.toX(r[i]), y = this.toY(r[i + 1]); if (Math.abs(x - lx) + Math.abs(y - ly) < 1.5 && i < r.length - 2) continue; c.lineTo(lx = x, ly = y); }
      c.stroke(); c.globalAlpha = 1;
    }
    const at = (q: { x: number; z: number }, draw: () => void) => { c.save(); c.translate(this.toX(q.x), this.toY(q.z)); draw(); c.restore(); };
    if (race.dest) at(race.dest, () => pinMark(c, 12 * u));
    at(car.pos, () => { c.rotate(-car.yaw); carMark(c, 12 * u); });
    if (this.cursor) { const s = 13 * u; c.translate(w / 2, h / 2); for (const [col, lw] of [[COL.ink, 5], ['#fff', 2]] as const) { c.strokeStyle = col; c.lineWidth = lw * u; c.beginPath(); for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { c.moveTo(a * s * 0.45, b * s * 0.45); c.lineTo(a * s * 1.3, b * s * 1.3); } c.stroke(); } }
    this.stage.style.cursor = this.fingers.size && this.moved > TAP ? 'grabbing' : 'crosshair';
  }

  /** The side panel: where the pin is and which buttons do what. */
  private words() {
    const race = this.race!, car = this.car!, dest = race.dest, d = status.device, L = this.info.layout, done = this.done();
    const id = [d, race.phase, this.message, dest ? `${dest.x},${dest.z},${Math.round(race.routeDistance / 100)}` : ''].join('|'); if (id === this.shown) return; this.shown = id;
    const [pick, go, off] = d === 'gamepad' ? ['Point with the stick, A sets a destination', 'X  ', 'Y  '] : d === 'touch' ? ['Tap a road to set a destination', '', ''] : ['Click a road to set a destination', '', ''];
    const miles = (m: number) => `${(m / 1609.344).toFixed(1)} mi`;
    const where = dest ? [brief(dest.label) || 'Unnamed road', placeAt(this.info.places ?? [], dest.x, dest.z)].filter((t, i, a) => t && a.indexOf(t) === i).join(', ') : '';
    this.target.textContent = this.message || (dest ? `${where}. ${miles(race.routeDistance || Math.hypot(dest.x - car.pos.x, dest.z - car.pos.z))} away` : this.free() ? pick : `${race.def.start.label} to ${race.def.finish.label}`);
    this.drive.hidden = this.clear.hidden = !dest; this.drive.textContent = `${go}Drive from here`; this.clear.textContent = `${off}Clear`;
    this.tip.textContent = d === 'gamepad' ? 'Triggers zoom. D-pad up or B to close' : d === 'touch' ? 'Drag to move, pinch to zoom' : 'Drag or arrow keys to move, wheel or +/- to zoom, Enter picks the middle, F drives from there. M to close';
    const left = (a: ArrayLike<boolean>, n: number) => { let t = 0; for (let i = 0; i < n; i++) if (a[i]) t++; return `${t}/${n}`; };
    this.counts[0].textContent = String(this.info.races?.length ?? 1); this.counts[2].textContent = String(L.ramps.length); this.counts[3].textContent = left(done.billboardsDown, L.billboards.length); this.counts[4].textContent = left(done.gatesDown, L.gates.length);
  }
}
