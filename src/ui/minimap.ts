/** The rotating corner map, and the drawing parts it shares with the full-screen map (fullMap.ts). */
import type { Frame, RoadClass, RoadEdge, StuntLayout, WorldSim } from '../contracts';
import { PAL } from '../view/palette';
import { clamp, damp } from '../core/math';
import { roadIndex, type RoadIndex } from '../sim/roadIndex';

export const FONT = '"Barlow Condensed","Avenir Next Condensed","Roboto Condensed","Arial Narrow","Liberation Sans Narrow",sans-serif';
const hex = (c: number) => '#' + c.toString(16).padStart(6, '0');
export const COL = { race: hex(PAL.race), ramp: hex(PAL.ramp), gate: hex(PAL.gate), billboard: '#ff5468', player: hex(PAL.player), ink: '#14181d', paper: '#f6f3ec' } as const;

// ── Street names the way they are printed on signs ──
const ABBR: Record<string, string> = {
  Avenue: 'Ave', Street: 'St', Drive: 'Dr', Boulevard: 'Blvd', Road: 'Rd', Court: 'Ct', Place: 'Pl', Lane: 'Ln', Parkway: 'Pkwy', Freeway: 'Fwy', Highway: 'Hwy', Terrace: 'Ter', Circle: 'Cir',
};
const QUAD: Record<string, string> = { Northwest: 'NW', Northeast: 'NE', Southwest: 'SW', Southeast: 'SE', North: 'N', South: 'S', East: 'E', West: 'W', NW: 'NW', NE: 'NE', SW: 'SW', SE: 'SE' };
export interface SignText { main: string; suffix: string; /** interstate, US or state route marker */ shield: '' | 'I' | 'US' | 'M'; num: string }
const signs = new Map<string, SignText>();
export function signText(name: string): SignText {
  let s = signs.get(name); if (s) return s;
  const raw = /^Gerald R\.? Ford Freeway/i.test(name) ? 'I 196' : name, ref = /^(I|US|M)[ -]?(\d+)\b\s*(.*)$/.exec(raw);
  if (ref) s = { main: '', suffix: ref[3], shield: ref[1] as 'I' | 'US' | 'M', num: ref[2] };
  else {
    const w = raw.replace(/Martin Luther King,? Jr\.?/, 'MLK Jr').split(/\s+/); let suffix = '';
    if (w.length > 1 && QUAD[w[w.length - 1]]) suffix = QUAD[w.pop()!];
    if (w.length > 1 && ABBR[w[w.length - 1]]) w[w.length - 1] = ABBR[w[w.length - 1]];
    s = { main: w.join(' '), suffix, shield: '', num: '' };
  }
  signs.set(name, s); return s;
}
/** The whole name in short form, for running text. */
export const brief = (name: string) => { const s = signText(name); return [s.shield && `${s.shield}-${s.num}`, s.main, s.suffix].filter(Boolean).join(' '); };
export const plain = (name: string) => { const s = signText(name); return s.shield ? `${s.shield}-${s.num}` : s.main; };

/** Which stunts are already done; filled from events, or by the caller from saved progress. */
export interface StuntProgress { gatesDown: ArrayLike<boolean>; billboardsDown: ArrayLike<boolean> }

export const RANK: Record<RoadClass, number> = { service: 0, residential: 1, tertiary: 2, secondary: 3, primary: 4, ramp: 5, motorway: 6 };
export const STYLE: Record<RoadClass, { w: number; c: string }> = {
  service: { w: 6, c: '#555d66' }, residential: { w: 9, c: '#6d7680' }, tertiary: { w: 12, c: '#8a939d' }, secondary: { w: 15, c: '#a9b1b9' },
  primary: { w: 18, c: '#c4cad0' }, ramp: { w: 11, c: '#e9d9ae' }, motorway: { w: 20, c: '#ffe9b8' },
};
export const BACK = '#1d232a', WATER = '#24465f', OUTSIDE = '#14181d', OUTSIDE_ROAD = '#3a424b', BORDER = '#ff8a5c';
/** width of a gravel road relative to a paved one */ export const GRAVEL_W = 0.55;

/** Paint these roads into ctx, which is already transformed to metres. Small scales need thicker lines, except where two carriageways would run into one. */
function paintRoads(ctx: CanvasRenderingContext2D, roads: RoadEdge[], level: number) {
  const order = roads.sort((a, b) => RANK[a.cls] - RANK[b.cls]), thick = [1.15, 1.6, 3][level], fast = [1.15, 1.05, 1.5][level], width = (e: RoadEdge) => STYLE[e.cls].w * (RANK[e.cls] > 4 ? fast : thick) * (e.unpaved ? GRAVEL_W : 1);
  ctx.lineJoin = 'round';
  const trace = (e: RoadEdge) => { const p = e.pts; ctx.beginPath(); ctx.moveTo(p[0], p[2]); for (let i = 3; i < p.length; i += 3) ctx.lineTo(p[i], p[i + 2]); ctx.stroke(); };
  // Bridges go on top with dark edges, so it reads what passes over what
  for (const deck of [false, true]) {
    if (deck) { ctx.lineCap = 'butt'; ctx.strokeStyle = BACK; for (const e of order) if (e.deck) { ctx.lineWidth = width(e) + 10; trace(e); } }
    ctx.lineCap = 'round';
    for (const e of order) if (e.deck === deck) { ctx.strokeStyle = e.outside ? OUTSIDE_ROAD : STYLE[e.cls].c; ctx.lineWidth = width(e); trace(e); }
  }
}
/** Rings of x,z pairs around the playable area. */
export type Outline = readonly ArrayLike<number>[];
/** Everything but the playable area as one path, for ctx in metres. */
export function beyond(outline: Outline): Path2D { const p = new Path2D(), m = 1e5; p.rect(-m, -m, 2 * m, 2 * m); p.addPath(border(outline)); return p; }
/** The line around the playable area. */
export function border(outline: Outline): Path2D {
  const p = new Path2D(); for (const r of outline) { p.moveTo(r[0], r[1]); for (let i = 2; i < r.length; i += 2) p.lineTo(r[i], r[i + 1]); p.closePath(); } return p;
}

/** The same line for a map that shows a small part of it: a dashed line is worked out in full otherwise, however little of it can be seen. */
export class BorderLine {
  constructor(private readonly outline: Outline) {}
  /** The pieces that touch a box, each with its distance from the start of the line, for lineDashOffset. */
  within(x0: number, z0: number, x1: number, z1: number): { path: Path2D; from: number }[] {
    const out: { path: Path2D; from: number }[] = [];
    for (const r of this.outline) {
      const n = r.length; let s = 0, on = false;
      for (let i = 0; i < n; i += 2) {
        const ax = r[i], az = r[i + 1], bx = r[(i + 2) % n], bz = r[(i + 3) % n], l = Math.hypot(bx - ax, bz - az);
        if (Math.min(ax, bx) > x1 || Math.max(ax, bx) < x0 || Math.min(az, bz) > z1 || Math.max(az, bz) < z0) on = false;
        else { if (!on) { const path = new Path2D(); path.moveTo(ax, az); out.push({ path, from: s }); on = true; } out[out.length - 1].path.lineTo(bx, bz); }
        s += l;
      }
    }
    return out;
  }
}

/** Rivers and lakes: rings of x,z pairs, ring k = points start[k] .. start[k + 1]. */
export interface Lakes { xz: ArrayLike<number>; start: ArrayLike<number> }
/** Each ring with its box, so that a small piece of the map only takes what reaches into it. Fill with 'evenodd'. */
export class WaterShapes {
  private readonly box: Float32Array;
  constructor(private readonly w: Lakes) {
    const n = w.start.length - 1, b = this.box = new Float32Array(n * 4);
    for (let k = 0; k < n; k++) {
      let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity; for (let i = w.start[k] * 2, e = w.start[k + 1] * 2; i < e; i += 2) { const x = w.xz[i], z = w.xz[i + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (z < z0) z0 = z; if (z > z1) z1 = z; }
      b.set([x0, z0, x1, z1], k * 4);
    }
  }
  /** Null where there is none. Points nearer than `tol` to the one before are left out. */
  within(x0: number, z0: number, x1: number, z1: number, tol = 0): Path2D | null {
    const { xz, start } = this.w, b = this.box; let p: Path2D | null = null;
    for (let k = 0; k < b.length / 4; k++) {
      if (b[k * 4] > x1 || b[k * 4 + 1] > z1 || b[k * 4 + 2] < x0 || b[k * 4 + 3] < z0) continue;
      p ??= new Path2D(); const from = start[k] * 2, to = start[k + 1] * 2; let x = xz[from], z = xz[from + 1]; p.moveTo(x, z);
      for (let i = from + 2; i < to; i += 2) { if (tol && Math.abs(xz[i] - x) + Math.abs(xz[i + 1] - z) < tol) continue; p.lineTo(x = xz[i], z = xz[i + 1]); } p.closePath();
    }
    return p;
  }
}

export function flagPath(ctx: CanvasRenderingContext2D, r: number) {   // chequered finish disc
  ctx.fillStyle = COL.race; ctx.beginPath(); ctx.arc(0, 0, r, 0, 7); ctx.fill();
  const q = r * 0.34; ctx.fillStyle = '#fff'; ctx.fillRect(-q * 1.5, -q * 1.5, q * 3, q * 3); ctx.fillStyle = COL.ink;
  for (let j = 0; j < 3; j++) for (let i = (j & 1) ? 1 : 0; i < 3; i += 2) ctx.fillRect((i - 1.5) * q, (j - 1.5) * q, q, q);
}
export function startMark(ctx: CanvasRenderingContext2D, r: number) {
  ctx.fillStyle = COL.race; ctx.beginPath(); ctx.arc(0, 0, r, 0, 7); ctx.fill();
  ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.moveTo(-r * 0.32, -r * 0.5); ctx.lineTo(r * 0.55, 0); ctx.lineTo(-r * 0.32, r * 0.5); ctx.fill();
}
/** Map pin whose tip is at the origin. */
export function pinMark(ctx: CanvasRenderingContext2D, r: number) {
  ctx.beginPath(); ctx.moveTo(0, 0); ctx.bezierCurveTo(-r * 0.25, -r * 0.7, -r * 0.8, -r * 0.9, -r * 0.8, -r * 1.45); ctx.arc(0, -r * 1.45, r * 0.8, Math.PI, 0); ctx.bezierCurveTo(r * 0.8, -r * 0.9, r * 0.25, -r * 0.7, 0, 0); ctx.closePath();
  ctx.lineJoin = 'round'; ctx.strokeStyle = COL.ink; ctx.lineWidth = r * 0.4; ctx.stroke(); ctx.fillStyle = COL.race; ctx.fill(); ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(0, -r * 1.45, r * 0.32, 0, 7); ctx.fill();
}
export function rampMark(ctx: CanvasRenderingContext2D, r: number) {          // points along the jump
  ctx.fillStyle = COL.ramp; ctx.strokeStyle = COL.ink; ctx.lineWidth = r * 0.3;
  ctx.beginPath(); ctx.moveTo(0, -r); ctx.lineTo(r * 0.8, r * 0.75); ctx.lineTo(-r * 0.8, r * 0.75); ctx.closePath(); ctx.stroke(); ctx.fill();
}
export function slabMark(ctx: CanvasRenderingContext2D, r: number, color: string, h: number) {
  ctx.fillStyle = COL.ink; ctx.fillRect(-r * 1.2, -r * h - r * 0.2, r * 2.4, r * h * 2 + r * 0.4); ctx.fillStyle = color; ctx.fillRect(-r, -r * h, r * 2, r * h * 2);
}
export function carMark(ctx: CanvasRenderingContext2D, r: number) {
  ctx.beginPath(); ctx.moveTo(0, -r); ctx.lineTo(r * 0.78, r * 0.85); ctx.lineTo(0, r * 0.45); ctx.lineTo(-r * 0.78, r * 0.85); ctx.closePath();
  ctx.lineJoin = 'round'; ctx.strokeStyle = COL.ink; ctx.lineWidth = r * 0.55; ctx.stroke(); ctx.strokeStyle = '#fff'; ctx.lineWidth = r * 0.28; ctx.stroke(); ctx.fillStyle = COL.player; ctx.fill();
}

export function size(c: HTMLCanvasElement, w: number, h: number): boolean {
  const d = Math.min(devicePixelRatio || 1, 2.5); w = Math.round(w * d); h = Math.round(h * d);
  if (c.width === w && c.height === h) return false; c.width = w; c.height = h; return true;
}

const TILE = 512 /* px, and metres on the finest level */, GUTTER = 2, KEEP = 48;

export class Minimap {
  readonly canvas = document.createElement('canvas');
  private ctx = this.canvas.getContext('2d')!;
  private index: RoadIndex; private outside: Path2D; private line: Path2D; private water: WaterShapes | null;
  /** prerendered squares of the network, least recently used first */
  private tiles = new Map<string, HTMLCanvasElement>();
  private radius = 260; private open = 1; private sinceCount = 9; private roads = 99; private made = 0; /** level that was last complete */ private whole = 0;

  constructor(private world: WorldSim, private layout: StuntLayout, private done: () => StuntProgress, private outline: Outline, water: Lakes | null = null) { this.water = water && new WaterShapes(water); this.index = roadIndex(world.graph); this.outside = beyond(outline); this.line = border(outline); }
  resize(css: number) { size(this.canvas, css, css); }

  /** The square (i, j) of TILE << level metres, drawn now if `make`, with a little of its neighbours around it so that no seams show. */
  private tile(level: number, i: number, j: number, make: boolean): HTMLCanvasElement | null {
    const key = `${level},${i},${j}`, old = this.tiles.get(key);
    if (old) { this.tiles.delete(key); this.tiles.set(key, old); return old; }
    if (!make) return null;
    let c: HTMLCanvasElement | undefined;
    if (this.tiles.size >= KEEP) { const [k, v] = this.tiles.entries().next().value!; this.tiles.delete(k); c = v; }
    if (!c) { c = document.createElement('canvas'); c.width = c.height = TILE + 2 * GUTTER; }
    const x = c.getContext('2d', { alpha: false })!, m = 1 << level, x0 = i * TILE * m, z0 = j * TILE * m, pad = 30, roads: RoadEdge[] = [], E = this.world.graph.edges;
    x.setTransform(1, 0, 0, 1, 0, 0); x.fillStyle = BACK; x.fillRect(0, 0, c.width, c.height); x.setTransform(1 / m, 0, 0, 1 / m, GUTTER - i * TILE, GUTTER - j * TILE);
    const wet = this.water?.within(x0, z0, x0 + TILE * m, z0 + TILE * m); if (wet) { x.fillStyle = WATER; x.fill(wet, 'evenodd'); }
    if (this.outline.length) { x.fillStyle = OUTSIDE; x.fill(this.outside, 'evenodd'); }
    this.index.query(x0 - pad, z0 - pad, x0 + TILE * m + pad, z0 + TILE * m + pad, e => { if (level === 0 || E[e].cls !== 'service') roads.push(E[e]); });
    paintRoads(x, roads, level);
    x.strokeStyle = BORDER; x.lineWidth = 7 * m; x.setLineDash([36 * m, 22 * m]); x.stroke(this.line); x.setLineDash([]);
    this.tiles.set(key, c); this.made++; return c;
  }

  /** Lays out the squares around the car, drawing at most `budget` new ones. True if some are still missing. */
  private sheet(level: number, px: number, pz: number, R: number, budget: number) {
    const m = 1 << level, span = TILE * m, G = GUTTER * m; let missing = false;
    for (let j = Math.floor((pz - R) / span); j <= Math.floor((pz + R) / span); j++) for (let i = Math.floor((px - R) / span); i <= Math.floor((px + R) / span); i++) {
      const had = this.made, t = this.tile(level, i, j, budget > 0); budget -= this.made - had;
      if (t) this.ctx.drawImage(t, i * span - G - px, j * span - G - pz, span + 2 * G, span + 2 * G); else missing = true;
    }
    return missing;
  }

  draw(f: Frame) {
    const { ctx } = this, W = this.canvas.width; if (!W) return;
    const car = f.car, race = f.race, half = W / 2, cy = W * 0.62;
    // Out in the country the next road is further away: show more of it
    if ((this.sinceCount += f.dt) > 0.5) { this.sinceCount = 0; this.roads = 0; this.index.query(car.pos.x - 500, car.pos.z - 500, car.pos.x + 500, car.pos.z + 500, () => { this.roads++; }); }
    this.open = damp(this.open, 1 + 1.4 * clamp((40 - this.roads) / 30, 0, 1), 0.8, f.dt);
    this.radius = damp(this.radius, (210 + clamp(car.speed / 90, 0, 1) * 170) * this.open, 1.5, f.dt);
    const k = half / this.radius, u = W / 200, cos = Math.cos(car.yaw), sin = Math.sin(car.yaw), px = car.pos.x, pz = car.pos.z;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = BACK; ctx.fillRect(0, 0, W, W);
    ctx.setTransform(cos * k, sin * k, -sin * k, cos * k, half, cy);
    const R = this.radius * 1.75, level = k < 0.24 ? 2 : k < 0.55 ? 1 : 0, here = (l: number) => this.tiles.has(`${l},${Math.floor(px / (TILE << l))},${Math.floor(pz / (TILE << l))}`);
    // One new square per frame is plenty while driving, with the last level showing through until all are there. After a jump to somewhere else everything is drawn at once
    const fresh = !here(level) && !here(this.whole); if (this.whole !== level && !fresh) this.sheet(this.whole, px, pz, R, 0);
    if (!this.sheet(level, px, pz, R, fresh ? 99 : 1)) this.whole = level;

    const r = race.route;
    if (r.length > 3 && race.phase !== 'finished') {
      ctx.strokeStyle = COL.race; ctx.lineWidth = 5.5 * u / k; ctx.lineJoin = ctx.lineCap = 'round'; ctx.beginPath(); ctx.moveTo(0, 0);
      for (let i = 2; i < r.length; i += 2) { const x = r[i] - px, z = r[i + 1] - pz; if (i < 14 && x * -sin + z * -cos < 0 && x * x + z * z < 900) continue; ctx.lineTo(x, z); if (x * x + z * z > R * R * 2) break; }
      ctx.stroke();
    }
    const mark = (x: number, z: number, clampIn: boolean, yaw: number, draw: () => void) => {
      const dx = x - px, dz = z - pz; let mx = (dx * cos - dz * sin) * k + half, my = (dx * sin + dz * cos) * k + cy;
      const ex = mx - half, ey = my - half, d = Math.hypot(ex, ey), lim = half - 13 * u;
      if (d > half + 8 * u && !clampIn) return;
      if (clampIn && d > lim) { mx = half + ex / d * lim; my = half + ey / d * lim; }
      const a = car.yaw - yaw, c = Math.cos(a), n = Math.sin(a); ctx.setTransform(c, n, -n, c, mx, my); draw();
    };
    const L = this.layout, done = this.done();
    for (let i = 0; i < L.gates.length; i++) if (!done.gatesDown[i]) { const g = L.gates[i]; mark(g.x, g.z, false, g.yaw, () => slabMark(ctx, 5 * u, COL.gate, 0.35)); }
    for (let i = 0; i < L.billboards.length; i++) if (!done.billboardsDown[i]) { const g = L.billboards[i]; mark(g.x, g.z, false, car.yaw, () => slabMark(ctx, 5.5 * u, COL.billboard, 0.6)); }
    for (const g of L.ramps) mark(g.x, g.z, false, g.yaw, () => rampMark(ctx, 6.5 * u));
    if (race.phase === 'free') {
      mark(race.def.start.x, race.def.start.z, !race.dest, car.yaw, () => startMark(ctx, 10 * u));
      if (race.dest) mark(race.dest.x, race.dest.z, true, car.yaw, () => pinMark(ctx, 11 * u));
    }
    else if (race.phase !== 'finished') mark(race.def.finish.x, race.def.finish.z, true, car.yaw, () => flagPath(ctx, 10.5 * u));
    ctx.setTransform(1, 0, 0, 1, half, cy); carMark(ctx, 11 * u);
    // North
    const nx = half + sin * (half - 9 * u), ny = half - cos * (half - 9 * u);
    ctx.setTransform(1, 0, 0, 1, nx, ny); ctx.fillStyle = COL.ink; ctx.beginPath(); ctx.arc(0, 0, 8 * u, 0, 7); ctx.fill();
    ctx.fillStyle = '#fff'; ctx.font = `800 ${11 * u}px ${FONT}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('N', 0, 0.6 * u);
  }
}
