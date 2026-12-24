/** In-game display. Every element remembers what it last showed, so the DOM is only touched when that changes. */
import './ui.css';
import type { BoostState, CarState, DriveInput, Frame, GameEvent, Landmark, Medal, RaceState, StuntLayout, UiInput, WorldSim } from '../contracts';
import { MPH, clamp, wrapAngle } from '../core/math';
import { ARRIVED, nearStart } from '../game/race';
import { notice } from './status';
import { FullMap, type MapActions, type MapInfo } from './fullMap';
import { brief, Minimap, signText, type StuntProgress } from './minimap';

const FT = 3.28084;
export const clock = (t: number, digits = 1) => { const p = 10 ** digits, n = Math.floor(t * p + 1e-6), m = Math.floor(n / p / 60), s = n / p - m * 60; return `${m}:${s.toFixed(digits).padStart(digits ? digits + 3 : 2, '0')}`; };
const miles = (m: number) => { const mi = m / 1609.344; return mi >= 0.195 ? `${mi.toFixed(1)} mi` : `${Math.round(m * FT / 50) * 50} ft`; };
export const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', parent?: HTMLElement, text = ''): HTMLElementTagNameMap[K] => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; parent?.append(e); return e; };

/** Fill `box` with a street name set like a real sign: name, small quadrant, or a route shield. */
export function setSign(box: HTMLElement, name: string) {
  const s = signText(name); box.textContent = '';
  if (s.shield) { el('i', `shield ${s.shield.toLowerCase()}`, box, s.num); if (s.suffix) el('small', '', box, s.suffix); }
  else { el('b', '', box, s.main); if (s.suffix) { box.append(' '); el('small', '', box, s.suffix); } }
}
/** Change of direction (radians) between well before and well after the point `at` metres along the route (x,z pairs). */
export function bendAcross(route: Float32Array, at: number): number {
  const point = (d: number) => {
    let i = 2, s = 0; for (; i < route.length - 2; i += 2) { const l = Math.hypot(route[i] - route[i - 2], route[i + 1] - route[i - 1]); if (s + l >= d) break; s += l; }
    const dx = route[i] - route[i - 2], dz = route[i + 1] - route[i - 1], k = clamp((d - s) / (Math.hypot(dx, dz) || 1), 0, 1); return [route[i - 2] + dx * k, route[i - 1] + dz * k];
  };
  if (route.length < 4) return 0;
  const near = Math.max(0, at - 80), a = point(near), b = point(near + 30), c = point(at + 45), d = point(at + 75);
  return wrapAngle(Math.atan2(a[0] - b[0], a[1] - b[1]) - Math.atan2(c[0] - d[0], c[1] - d[1]));
}
export const MEDAL: Record<Medal, string> = { gold: 'Gold', silver: 'Silver', bronze: 'Bronze', none: 'No medal' };

class Text { private v = ''; constructor(readonly e: HTMLElement) {} set(v: string) { if (v !== this.v) { this.v = v; this.e.textContent = v; } } }
class Flag { private v = false; constructor(private e: HTMLElement, private c: string) {} set(v: boolean) { if (v !== this.v) { this.v = v; this.e.classList.toggle(this.c, v); } } }

// ── Award messages: three fixed lines, repeats update their own line ──
const SLOTS = 3;
interface Slot { e: HTMLElement; label: Text; value: Text; key: string; ttl: number; age: number }
class Awards {
  private slots: Slot[] = [];
  constructor(root: HTMLElement) {
    const box = el('div', 'awards', root);
    for (let i = 0; i < SLOTS; i++) { const e = el('div', 'award', box); this.slots.push({ e, label: new Text(el('span', '', e)), value: new Text(el('b', '', e)), key: '', ttl: 0, age: 0 }); }
  }
  has(key: string) { return this.slots.some(s => s.key === key); }
  /** `live` lines (a drift in progress) update quietly; others pop each time. */
  show(key: string, label: string, value: string, ttl = 1.7, tone = '', live = false) {
    let s = this.slots.find(s => s.key === key); const fresh = !s;
    s ??= this.slots.find(s => !s.key) ?? this.slots.reduce((a, b) => b.ttl < a.ttl ? b : a);
    if (fresh || s.e.dataset.tone !== tone) s.e.dataset.tone = tone;
    s.key = key; s.ttl = ttl; s.label.set(label); s.value.set(value);
    if (fresh) { s.age = 0; s.e.classList.add('on'); }
    if (fresh || !live) s.e.animate?.([{ transform: 'skewX(-8deg) scale(1.22)' }, { transform: 'skewX(-8deg) scale(1)' }], { duration: 170, easing: 'cubic-bezier(.2,.8,.3,1)' });
  }
  drop(key: string) { const s = this.slots.find(s => s.key === key); if (s) s.ttl = 0; }
  step(dt: number) { for (const s of this.slots) if (s.key && (s.ttl -= dt) <= 0) { s.key = ''; s.e.classList.remove('on'); } }
  clear() { for (const s of this.slots) { s.key = ''; s.e.classList.remove('on'); } }
}

const ARROW = { // turn arrow, drawn for a right turn
  turn: '<svg viewBox="0 0 64 64"><path d="M14 60V34a14 14 0 0 1 14-14h10V6l22 20-22 20V32H28a2 2 0 0 0-2 2v26z"/></svg>',
  compass: '<svg viewBox="-20 -20 40 40"><path d="M0-15 12 13 0 6-12 13z"/></svg>',
};

export class Hud {
  /** Set to the StuntSystem to leave finished stunts off the maps, including ones saved from an earlier visit. */
  stunts: StuntProgress | null = null;

  private root: HTMLElement; private mini: Minimap; private map: FullMap; private awards: Awards;
  private own: { gatesDown: boolean[]; billboardsDown: boolean[] };
  private speed: Text; private gear: Text; private rpm: HTMLElement; private rpmStep = -1;
  private boost: HTMLElement; private fill: HTMLElement; private boostStep = -1; private burning: Flag; private full: Flag; private low: Flag; private chain: Text; private hasChain: Flag;
  private plate: HTMLElement; private plateSign: HTMLElement; private plateTown: Text; private plateOn: Flag; private plateTtl = 0; private street = ''; private pending = ''; private pendingFor = 0;
  private race: HTMLElement; private raceOn: Flag; private timer: Text; private dist: Text; private target: Text; private targetTone = ''; private guiding: Flag; private dest: RaceState['dest'] = null; private needle: HTMLElement; private needleStep = NaN;
  private turns: Record<'left' | 'right', { e: HTMLElement; sign: HTMLElement; dist: Text; on: Flag; near: Flag; street: string }>;
  private count: HTMLElement; private countText = ''; private go = 0;
  private prompt: HTMLElement; private promptText = '';
  private hint: Text; private hintOn: Flag;
  private ahead = { street: '', dir: '', distance: 0, skip: false, shown: false };
  private touch: Flag; private phase = ''; private hidden: Flag;
  private driftDist = 0;

  constructor(uiRoot: HTMLElement, world: WorldSim, landmarks: Landmark[], private layout: StuntLayout, more: Partial<MapInfo> = {}) {
    uiRoot.classList.add('gr-ui');
    this.own = { gatesDown: layout.gates.map(() => false), billboardsDown: layout.billboards.map(() => false) };
    const done = () => this.stunts ?? this.own;
    const r = this.root = el('div', 'hud', uiRoot); r.setAttribute('aria-hidden', 'true');
    this.touch = new Flag(r, 'touch'); this.hidden = new Flag(r, 'paused');

    this.mini = new Minimap(world, layout, done, more.outline ?? [], more.water); this.mini.canvas.className = 'minimap'; r.append(this.mini.canvas);

    const b = this.boost = el('div', 'boost', r), bar = el('div', 'bar', b); this.fill = el('div', 'fill', bar); el('div', 'flow', this.fill); el('div', 'ticks', bar);
    el('span', 'name', b, 'Boost'); this.chain = new Text(el('b', 'chain', b));
    this.burning = new Flag(b, 'burning'); this.full = new Flag(b, 'full'); this.low = new Flag(b, 'low'); this.hasChain = new Flag(b, 'chained');

    const sp = el('div', 'speed', r); this.speed = new Text(el('b', 'num', sp)); const side = el('div', 'side', sp); el('span', 'unit', side, 'mph'); this.gear = new Text(el('span', 'gear', side));
    const tach = el('div', 'tach', sp); this.rpm = el('div', 'rpm', tach); el('div', 'ticks', tach);

    const ra = this.race = el('div', 'race', r); this.raceOn = new Flag(ra, 'on'); this.guiding = new Flag(ra, 'guide');
    const comp = el('div', 'compass', ra); comp.innerHTML = ARROW.compass; this.needle = comp.firstElementChild as HTMLElement;
    this.timer = new Text(el('b', 'time', ra)); this.dist = new Text(el('span', 'dist', ra)); this.target = new Text(el('span', 'target', ra));

    this.plate = el('div', 'plate', r); this.plateSign = el('div', 'sign', this.plate); this.plateSign.hidden = true; this.plateTown = new Text(el('div', 'town', this.plate)); this.plateOn = new Flag(this.plate, 'on');
    this.awards = new Awards(r);
    const turn = (d: 'left' | 'right') => {
      const e = el('div', `turn ${d}`, r), body = el('div', 'body', e), a = el('div', 'arrow', body); a.innerHTML = ARROW.turn;
      const w = el('div', 'words', body), sign = el('div', 'name', w), dist = new Text(el('span', 'far', w));
      return { e, sign, dist, on: new Flag(e, 'on'), near: new Flag(e, 'near'), street: '\n' };
    };
    this.turns = { left: turn('left'), right: turn('right') };
    this.count = el('div', 'count', r); this.prompt = el('div', 'prompt', r);
    this.hint = new Text(el('div', 'hint', r)); this.hintOn = new Flag(this.hint.e, 'on');
    this.map = new FullMap(world, { landmarks, layout, ...more }, done); uiRoot.append(this.map.el);

    new ResizeObserver(() => this.mini.resize(this.mini.canvas.clientWidth)).observe(this.mini.canvas);
  }

  get mapOpen() { return this.map.open; }
  toggleMap() { if (this.last) { this.map.toggle(this.last.race, this.last.car); this.root.classList.toggle('mapped', this.map.open); } }
  /** Pan, zoom and pick with the keyboard or gamepad. Once per frame while the map is open. */
  handleMap(drive: DriveInput, ui: UiInput, dt: number) { this.map.handle(drive, ui, dt); }
  set mapActions(a: MapActions) { this.map.actions = a; }
  private last: Frame | null = null;

  update(f: Frame) {
    const { car, race } = f; this.last = f;
    for (const e of f.events) this.onEvent(e);
    this.hidden.set(f.paused); this.touch.set(f.device === 'touch');
    if (this.map.open) this.map.draw(car, race);
    if (f.paused) return;

    // Speed
    this.speed.set(String(Math.round(car.speed * MPH)));
    this.gear.set(car.forwardSpeed < -0.5 ? 'R' : car.gear > 0 ? String(car.gear) : 'N');
    const rpm = Math.round(clamp(car.rpm, 0, 1) * 40); if (rpm !== this.rpmStep) { this.rpmStep = rpm; this.rpm.style.transform = `scaleX(${rpm / 40})`; }
    this.drawBoost(f.boost);
    this.drawStreet(f.street, f.place ?? '', f.dt);
    this.drawRace(f);
    this.drawLive(car, f.boost, f.dt);
    const say = notice(false); this.hint.set(say); this.hintOn.set(!!say);
    this.awards.step(f.dt);
    if (!this.map.open) { this.mini.draw(f); this.map.prepare(); }
  }

  private drawBoost(b: BoostState) {
    const n = Math.round(clamp(b.amount, 0, 1) * 200); if (n !== this.boostStep) { this.boostStep = n; this.fill.style.transform = `translateX(${n / 2 - 100}%)`; }
    this.burning.set(b.active); this.full.set(b.amount > 0.995); this.low.set(b.amount < 0.01);
    this.hasChain.set(b.chain > 0); this.chain.set(b.chain > 0 ? `x${b.chain}` : '');
  }

  private drawStreet(name: string, place: string, dt: number) {
    // A town line is worth a look at the sign too. After a trip that waits a moment for the street, and goes without one where there is none
    const settled = this.newHere > 0 && (this.newHere -= dt) <= 0;
    if (place && place !== this.town) { if (this.town && this.newHere <= 0) this.showPlate(); this.town = place; }
    this.plateTown.set(place); if (settled && place) this.showPlate();
    // Crossing a junction touches the side street for a moment: wait until a name sticks
    if (name && name !== this.street) {
      if (name !== this.pending) { this.pending = name; this.pendingFor = 0; }
      if ((this.pendingFor += dt) > 0.35) {
        const same = signText(name).main && signText(name).main === signText(this.street).main; this.street = name;
        if (!same) { setSign(this.plateSign, name); this.plateSign.hidden = false; this.newHere = 0; this.showPlate(); }
      }
    } else this.pending = '';
    this.plateTtl -= dt; this.plateOn.set(this.plateTtl > 0);
  }

  private town = ''; /** seconds left for a street to be found after a trip */ private newHere = 0;
  /** The car was put down somewhere else: the old sign goes, and the next street is shown even if it has the same name. */
  private leaveStreet() { this.street = this.pending = ''; this.plateSign.hidden = true; this.plateTtl = 0; this.newHere = 0.6; }
  private showPlate() { this.plateTtl = 3.2; this.plate.animate?.([{ transform: 'translateX(-50%) scaleY(.2)' }, { transform: 'translateX(-50%) scaleY(1)' }], { duration: 180, easing: 'ease-out' }); }

  private drawRace(f: Frame) {
    const { race, car } = f, d = race.def, on = race.phase === 'countdown' || race.phase === 'racing';
    if (race.phase !== this.phase) { if (race.phase === 'countdown') this.awards.clear(); if (race.phase === 'racing' && this.phase === 'countdown') this.go = 0.9; this.phase = race.phase; }
    const dest = race.phase === 'free' ? race.dest ?? null : null; this.raceOn.set(on || race.phase === 'finished' || !!dest); this.guiding.set(!!dest);
    if (this.dest && !dest && race.phase === 'free' && Math.hypot(this.dest.x - car.pos.x, this.dest.z - car.pos.z) < ARRIVED * 1.5) this.awards.show('arrive', 'You are there', brief(this.dest.label), 3, 'big');
    this.dest = dest;
    if (dest) { this.timer.set(miles(race.routeDistance || race.distance)); this.dist.set(brief(dest.label) || 'Destination'); this.target.set('to go'); if (this.targetTone) { this.targetTone = ''; delete this.race.dataset.medal; } this.point(car, dest); }
    if (on || race.phase === 'finished') {
      this.timer.set(clock(race.time));
      this.dist.set(race.phase === 'finished' ? 'Finish' : miles(race.routeDistance || race.distance));
      const m: Medal = race.phase === 'finished' ? race.medal : race.time <= d.gold ? 'gold' : race.time <= d.silver ? 'silver' : race.time <= d.bronze ? 'bronze' : 'none';
      this.target.set(m === 'none' ? (race.phase === 'finished' ? MEDAL.none : 'Past bronze') : race.phase === 'finished' ? MEDAL[m] : `${MEDAL[m]} ${clock(d[m], 0)}`);
      if (m !== this.targetTone) { this.targetTone = m; this.race.dataset.medal = m; }
      this.point(car, d.finish);
    }
    // Street-sign prompt on the side to turn to, early enough to react at any speed
    const t = race.phase === 'racing' || dest ? race.nextTurn : null, dir = t && t.dir !== 'straight' && this.turnDue(t, race.route, car.speed) ? t.dir : null;
    for (const side of ['left', 'right'] as const) {
      const w = this.turns[side], show = side === dir; w.on.set(show); if (!show) continue;
      if (t!.street !== w.street) { w.street = t!.street; setSign(w.sign, t!.street || (side === 'left' ? 'Left' : 'Right')); }
      w.dist.set(`${Math.max(1, Math.round(t!.distance * FT / 50)) * 50} ft`); w.near.set(t!.distance < Math.max(45, car.speed * 1.4));
    }
    this.go = Math.max(0, this.go - f.dt);
    const c = race.phase === 'countdown' ? String(Math.max(1, Math.ceil(race.countdown))) : race.phase === 'racing' && this.go > 0 ? 'Go' : '';
    if (c !== this.countText) {
      this.countText = c; this.count.textContent = c; this.count.classList.toggle('go', c === 'Go');
      if (c) this.count.animate?.(c === 'Go' ? [{ transform: 'skewX(-8deg) scale(.8)', opacity: 1 }, { transform: 'skewX(-8deg) scale(1.1)', opacity: 1, offset: 0.6 }, { transform: 'skewX(-8deg) scale(1.5)', opacity: 0 }] : [{ transform: 'skewX(-8deg) scale(1.5)', opacity: 0 }, { transform: 'skewX(-8deg) scale(1)', opacity: 1 }], { duration: c === 'Go' ? 850 : 200, easing: 'ease-out', fill: 'both' });
    }
    // Start prompt
    const key = nearStart(race, car) && car.speed < 30 ? (f.device === 'touch' ? 'touch' : car.speed > 6 ? 'stop' : f.device) : '';
    if (key !== this.promptText) {
      this.promptText = key; this.prompt.classList.toggle('on', !!key);
      if (key) { this.prompt.textContent = ''; const to = `Race to ${d.finish.label}`;
        if (key === 'stop') el('span', '', this.prompt, `${to}: stop here`); else if (key === 'touch') el('span', '', this.prompt, `${to}: pause to start`); else { el('kbd', key, this.prompt, key === 'gamepad' ? 'A' : 'Enter'); el('span', '', this.prompt, to); } }
    }
  }

  /** Compass: bearing to the goal relative to where the car points. Clockwise on screen, yaw is counter-clockwise. */
  private point(car: CarState, to: { x: number; z: number }) {
    const a = Math.round((car.yaw - Math.atan2(-(to.x - car.pos.x), -(to.z - car.pos.z))) * 180 / Math.PI / 2) * 2;
    if (a !== this.needleStep) { this.needleStep = a; this.needle.style.transform = `rotate(${a}deg)`; }
  }
  /** Once up, a prompt stays until its turn is done: braking for the corner must not blink it off. */
  private turnDue(t: NonNullable<RaceState['nextTurn']>, route: Float32Array, speed: number) {
    const a = this.ahead;
    if (t.street !== a.street || t.dir !== a.dir || t.distance > a.distance + 25) { a.street = t.street; a.dir = t.dir; a.shown = a.skip = false; }
    a.distance = t.distance;
    if (!a.shown && t.distance < Math.max(150, speed * 4.5)) {
      a.shown = true;
      // A roundabout bends left on the way to going straight on, along the same street
      a.skip = signText(t.street).main === signText(this.street).main && Math.abs(bendAcross(route, t.distance)) < 0.6;
    }
    return a.shown && !a.skip;
  }

  /** Lines that count up while something is going on. */
  private drawLive(car: CarState, b: BoostState, dt: number) {
    if (car.drifting) { this.driftDist += car.speed * dt; if (car.driftTime > 0.45) this.awards.show('drift', 'Drift', `${Math.round(this.driftDist * FT / 10) * 10} ft`, 1.2, 'live', true); }
    else this.driftDist = 0;
    if (b.oncomingTime > 0.6 && car.speed > 15) this.awards.show('oncoming', 'Oncoming', `${b.oncomingTime.toFixed(1)} s`, 1, 'live', true);
  }

  private onEvent(e: GameEvent) {
    const a = this.awards;
    switch (e.type) {
      case 'nearMiss': a.show('near', e.oncoming ? 'Oncoming near miss' : 'Near miss', e.chain > 1 ? `x${e.chain}` : '', 1.8); break;
      case 'driftEnd': if (e.distance > 15 && e.time > 0.45) a.show('drift', 'Drift', `${Math.round(e.distance * FT / 10) * 10} ft`, 1.5); else a.drop('drift'); break;
      case 'land': if (e.airTime > 0.6 && !a.has('jump')) a.show('air', 'Air', `${e.airTime.toFixed(1)} s`, 1.6); break;
      case 'jump': a.drop('air'); a.show('jump', e.name || 'Jump', `${Math.round(e.distance * FT)} ft${e.best ? ' best' : ''}`, 2.6, 'big'); break;
      case 'smash':
        if (e.kind === 'prop') break;
        a.show(e.kind, e.kind === 'gate' ? 'Shortcut' : 'Billboard', `${e.found}/${e.total}`, 2.2, 'big'); this.markDone(e.kind, e.x, e.z); break;
      case 'boostChain': a.show('chain', 'Boost chain', `x${e.count}`, 2.4, 'boost'); break;
      case 'boostEarn': if (e.amount > 0.03) this.boost.animate?.([{ filter: 'brightness(1.7)' }, { filter: 'brightness(1)' }], { duration: 260 }); break;
      case 'raceFinish': a.show('finish', e.best ? 'New best' : MEDAL[e.medal], clock(e.time, 2), 3, e.medal === 'none' ? 'big' : e.medal); break;
      case 'respawn': a.clear(); this.driftDist = 0; if (this.last!.street !== this.street) this.leaveStreet(); break;
    }
  }
  private markDone(kind: 'gate' | 'billboard', x: number, z: number) {
    const list = kind === 'gate' ? this.layout.gates : this.layout.billboards, flags = kind === 'gate' ? this.own.gatesDown : this.own.billboardsDown;
    let bi = -1, bd = 30; list.forEach((g, i) => { const d = Math.hypot(g.x - x, g.z - z); if (d < bd) { bd = d; bi = i; } }); if (bi >= 0) flags[bi] = true;
  }
}
