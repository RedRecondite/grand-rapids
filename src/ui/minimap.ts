/** Road map drawing: the rotating corner map and the full-screen map, both from one prerendered road network. */
import type { CarState, Frame, Landmark, RaceDef, RaceState, RoadClass, RoadEdge, RoadGraph, StuntLayout, WorldSim } from '../contracts';
import { PAL } from '../view/palette';
import { clamp, damp } from '../core/math';
import { status } from './status';

const FONT = '"Barlow Condensed","Avenir Next Condensed","Roboto Condensed","Arial Narrow","Liberation Sans Narrow",sans-serif';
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
const plain = (name: string) => { const s = signText(name); return s.shield ? `${s.shield}-${s.num}` : s.main; };

/** Which stunts are already done; filled from events, or by the caller from saved progress. */
export interface StuntProgress { gatesDown: ArrayLike<boolean>; billboardsDown: ArrayLike<boolean> }

const RANK: Record<RoadClass, number> = { service: 0, residential: 1, tertiary: 2, secondary: 3, primary: 4, ramp: 5, motorway: 6 };
const STYLE: Record<RoadClass, { w: number; c: string }> = {
  service: { w: 6, c: '#555d66' }, residential: { w: 9, c: '#6d7680' }, tertiary: { w: 12, c: '#8a939d' }, secondary: { w: 15, c: '#a9b1b9' },
  primary: { w: 18, c: '#c4cad0' }, ramp: { w: 11, c: '#e9d9ae' }, motorway: { w: 20, c: '#ffe9b8' },
};
const BACK = '#1d232a';

/** Paint the network into ctx, which is already transformed to metres. `k` thickens lines on small scales. */
function paintRoads(ctx: CanvasRenderingContext2D, g: RoadGraph, k: number, minRank = 0) {
  const order = g.edges.filter(e => RANK[e.cls] >= minRank).sort((a, b) => RANK[a.cls] - RANK[b.cls]);
  ctx.lineJoin = 'round';
  const trace = (e: RoadEdge) => { const p = e.pts; ctx.beginPath(); ctx.moveTo(p[0], p[2]); for (let i = 3; i < p.length; i += 3) ctx.lineTo(p[i], p[i + 2]); ctx.stroke(); };
  // Bridges go on top with dark edges, so it reads what passes over what
  for (const deck of [false, true]) {
    if (deck) { ctx.lineCap = 'butt'; ctx.strokeStyle = BACK; for (const e of order) if (e.deck) { ctx.lineWidth = STYLE[e.cls].w * k + 10; trace(e); } }
    ctx.lineCap = 'round';
    for (const e of order) if (e.deck === deck) { ctx.strokeStyle = STYLE[e.cls].c; ctx.lineWidth = STYLE[e.cls].w * k; trace(e); }
  }
}

export function flagPath(ctx: CanvasRenderingContext2D, r: number) {   // chequered finish disc
  ctx.fillStyle = COL.race; ctx.beginPath(); ctx.arc(0, 0, r, 0, 7); ctx.fill();
  const q = r * 0.34; ctx.fillStyle = '#fff'; ctx.fillRect(-q * 1.5, -q * 1.5, q * 3, q * 3); ctx.fillStyle = COL.ink;
  for (let j = 0; j < 3; j++) for (let i = (j & 1) ? 1 : 0; i < 3; i += 2) ctx.fillRect((i - 1.5) * q, (j - 1.5) * q, q, q);
}
function startMark(ctx: CanvasRenderingContext2D, r: number) {
  ctx.fillStyle = COL.race; ctx.beginPath(); ctx.arc(0, 0, r, 0, 7); ctx.fill();
  ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.moveTo(-r * 0.32, -r * 0.5); ctx.lineTo(r * 0.55, 0); ctx.lineTo(-r * 0.32, r * 0.5); ctx.fill();
}
function rampMark(ctx: CanvasRenderingContext2D, r: number) {          // points along the jump
  ctx.fillStyle = COL.ramp; ctx.strokeStyle = COL.ink; ctx.lineWidth = r * 0.3;
  ctx.beginPath(); ctx.moveTo(0, -r); ctx.lineTo(r * 0.8, r * 0.75); ctx.lineTo(-r * 0.8, r * 0.75); ctx.closePath(); ctx.stroke(); ctx.fill();
}
function slabMark(ctx: CanvasRenderingContext2D, r: number, color: string, h: number) {
  ctx.fillStyle = COL.ink; ctx.fillRect(-r * 1.2, -r * h - r * 0.2, r * 2.4, r * h * 2 + r * 0.4); ctx.fillStyle = color; ctx.fillRect(-r, -r * h, r * 2, r * h * 2);
}
function carMark(ctx: CanvasRenderingContext2D, r: number) {
  ctx.beginPath(); ctx.moveTo(0, -r); ctx.lineTo(r * 0.78, r * 0.85); ctx.lineTo(0, r * 0.45); ctx.lineTo(-r * 0.78, r * 0.85); ctx.closePath();
  ctx.lineJoin = 'round'; ctx.strokeStyle = COL.ink; ctx.lineWidth = r * 0.55; ctx.stroke(); ctx.strokeStyle = '#fff'; ctx.lineWidth = r * 0.28; ctx.stroke(); ctx.fillStyle = COL.player; ctx.fill();
}

function size(c: HTMLCanvasElement, w: number, h: number): boolean {
  const d = Math.min(devicePixelRatio || 1, 2.5); w = Math.round(w * d); h = Math.round(h * d);
  if (c.width === w && c.height === h) return false; c.width = w; c.height = h; return true;
}

export class Minimap {
  readonly canvas = document.createElement('canvas');
  private ctx = this.canvas.getContext('2d')!;
  private net = document.createElement('canvas');
  private s: number; private x0: number; private z0: number;
  private radius = 260;

  constructor(world: WorldSim, private layout: StuntLayout, private done: () => StuntProgress) {
    const b = world.bounds, w = b.maxX - b.minX, h = b.maxZ - b.minZ;
    this.s = Math.min(1, Math.sqrt(11e6 / (w * h)), 4096 / Math.max(w, h)); this.x0 = b.minX; this.z0 = b.minZ;
    this.net.width = Math.ceil(w * this.s); this.net.height = Math.ceil(h * this.s);
    const c = this.net.getContext('2d')!; c.scale(this.s, this.s); c.translate(-b.minX, -b.minZ);
    paintRoads(c, world.graph, 1.15);
  }
  resize(css: number) { size(this.canvas, css, css); }

  draw(f: Frame) {
    const { ctx, s, net } = this, W = this.canvas.width; if (!W) return;
    const car = f.car, race = f.race, half = W / 2, cy = W * 0.62;
    this.radius = damp(this.radius, 210 + clamp(car.speed / 90, 0, 1) * 170, 1.5, f.dt);
    const k = half / this.radius, u = W / 200, cos = Math.cos(car.yaw), sin = Math.sin(car.yaw), px = car.pos.x, pz = car.pos.z;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = BACK; ctx.fillRect(0, 0, W, W);
    ctx.setTransform(cos * k, sin * k, -sin * k, cos * k, half, cy);
    const R = this.radius * 1.75, sx = (px - R - this.x0) * s, sz = (pz - R - this.z0) * s;
    ctx.drawImage(net, sx, sz, 2 * R * s, 2 * R * s, -R, -R, 2 * R, 2 * R);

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
    if (race.phase === 'free') mark(race.def.start.x, race.def.start.z, true, car.yaw, () => startMark(ctx, 10 * u));
    else if (race.phase !== 'finished') mark(race.def.finish.x, race.def.finish.z, true, car.yaw, () => flagPath(ctx, 10.5 * u));
    ctx.setTransform(1, 0, 0, 1, half, cy); carMark(ctx, 11 * u);
    // North
    const nx = half + sin * (half - 9 * u), ny = half - cos * (half - 9 * u);
    ctx.setTransform(1, 0, 0, 1, nx, ny); ctx.fillStyle = COL.ink; ctx.beginPath(); ctx.arc(0, 0, 8 * u, 0, 7); ctx.fill();
    ctx.fillStyle = '#fff'; ctx.font = `800 ${11 * u}px ${FONT}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('N', 0, 0.6 * u);
  }
}

/** Whole city, north up. The base is drawn when opened; only route and car are redrawn while it is up. */
export class FullMap {
  readonly el = document.createElement('div');
  open = false;
  private tip = document.createElement('p');
  private base = document.createElement('canvas'); private over = document.createElement('canvas'); private text = document.createElement('canvas');
  private b: { x: number; z: number; w: number; h: number };
  private k = 1; private ox = 0; private oy = 0; private counts: HTMLElement[] = []; private race: RaceDef | null = null; private since = 0;

  constructor(private world: WorldSim, private landmarks: Landmark[], private layout: StuntLayout, private done: () => StuntProgress) {
    let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (const n of world.graph.nodes) { x0 = Math.min(x0, n.x); x1 = Math.max(x1, n.x); z0 = Math.min(z0, n.z); z1 = Math.max(z1, n.z); }
    this.b = { x: x0 - 40, z: z0 - 40, w: x1 - x0 + 80, h: z1 - z0 + 80 };
    this.el.className = 'fullmap'; this.el.hidden = true;
    const stage = document.createElement('div'); stage.className = 'fm-stage'; stage.append(this.base, this.over, this.text);
    const key = document.createElement('div'); key.className = 'fm-key';
    const h = document.createElement('h2'); h.textContent = 'Grand Rapids'; key.append(h);
    for (const [cls, label] of [['start', 'Race start'], ['finish', 'Race finish'], ['ramp', 'Jumps'], ['billboard', 'Billboards'], ['gate', 'Shortcuts']]) {
      const row = document.createElement('div'), c = document.createElement('canvas'), t = document.createElement('span'), n = document.createElement('b'); c.width = c.height = 48; t.textContent = label;
      const x = c.getContext('2d')!; x.translate(24, 24);
      if (cls === 'start') startMark(x, 20); else if (cls === 'finish') flagPath(x, 20); else if (cls === 'ramp') rampMark(x, 17); else if (cls === 'gate') slabMark(x, 17, COL.gate, 0.35); else slabMark(x, 17, COL.billboard, 0.6);
      row.append(c, t, n); key.append(row); this.counts.push(n);
    }
    key.append(this.tip);
    this.el.append(stage, key);
    addEventListener('resize', () => { if (this.open) this.render(); });
  }
  toggle(race: RaceState) { this.open = !this.open; this.el.hidden = !this.open; this.race = race.def; this.tip.textContent = status.device === 'gamepad' ? 'D-pad up to close' : 'M to close'; if (this.open) { this.render(); this.since = 1; } }

  private toX(x: number) { return (x - this.b.x) * this.k + this.ox; }
  private toY(z: number) { return (z - this.b.z) * this.k + this.oy; }

  private render() {
    const stage = this.base.parentElement!, w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return;
    for (const c of [this.base, this.over, this.text]) size(c, w, h);
    const W = this.base.width, H = this.base.height, b = this.b, u = Math.max(W / w, H / 800);
    this.k = Math.min(W / b.w, H / b.h); this.ox = (W - b.w * this.k) / 2; this.oy = (H - b.h * this.k) / 2;
    let c = this.base.getContext('2d')!; c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, W, H);
    c.setTransform(this.k, 0, 0, this.k, this.ox - b.x * this.k, this.oy - b.z * this.k);
    paintRoads(c, this.world.graph, Math.max(1, 0.13 * u / this.k), this.k / u < 0.09 ? 1 : 0);
    c.setTransform(1, 0, 0, 1, 0, 0);
    const boxes: number[][] = [];
    const free = (x: number, y: number, hw: number, hh: number) => { for (const q of boxes) if (Math.abs(q[0] - x) < q[2] + hw && Math.abs(q[1] - y) < q[3] + hh) return false; boxes.push([x, y, hw, hh]); return true; };
    const at = (x: number, z: number, draw: () => void) => { c.save(); c.translate(this.toX(x), this.toY(z)); draw(); c.restore(); };
    const done = this.done(), L = this.layout;
    L.gates.forEach((g, i) => { if (!done.gatesDown[i]) at(g.x, g.z, () => { c.rotate(-g.yaw); slabMark(c, 5 * u, COL.gate, 0.35); }); });
    L.billboards.forEach((g, i) => { if (!done.billboardsDown[i]) at(g.x, g.z, () => slabMark(c, 5.5 * u, COL.billboard, 0.6)); });
    L.ramps.forEach(g => at(g.x, g.z, () => { c.rotate(-g.yaw); rampMark(c, 7 * u); }));
    const r = this.race;
    if (r) { at(r.start.x, r.start.z, () => startMark(c, 10 * u)); at(r.finish.x, r.finish.z, () => flagPath(c, 11 * u)); free(this.toX(r.start.x), this.toY(r.start.z), 11 * u, 11 * u); free(this.toX(r.finish.x), this.toY(r.finish.z), 11 * u, 11 * u); }
    // Names sit above the route line. Landmarks first, they win over street names
    c = this.text.getContext('2d')!; c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, W, H);
    c.textBaseline = 'middle'; c.lineJoin = 'round'; c.font = `700 ${13 * u}px ${FONT}`; c.textAlign = 'left';
    for (const m of this.landmarks) {
      const x = this.toX(m.x), y = this.toY(m.z), tw = c.measureText(m.name).width; if (x < 0 || y < 0 || x > W || y > H) continue;
      const left = x + tw + 12 * u > W, tx = left ? x - tw - 8 * u : x + 8 * u; if (!free(tx + tw / 2, y, tw / 2 + 4 * u, 8 * u)) continue;
      c.fillStyle = '#fff'; c.beginPath(); c.arc(x, y, 3.4 * u, 0, 7); c.fill();
      c.strokeStyle = BACK; c.lineWidth = 4 * u; c.strokeText(m.name, tx, y); c.fillStyle = '#fff'; c.fillText(m.name, tx, y);
    }
    // One label per big street, on its longest straight piece that still has room
    const by = new Map<string, RoadEdge[]>();
    for (const e of this.world.graph.edges) if (e.name && RANK[e.cls] >= 2) { const n = plain(e.name); (by.get(n) ?? by.set(n, []).get(n)!).push(e); }
    const total = (es: RoadEdge[]) => es.reduce((t, e) => t + e.len * (1 + RANK[e.cls]), 0);
    c.textAlign = 'center'; c.font = `600 ${12 * u}px ${FONT}`;
    for (const [name, es] of [...by].sort((p, q) => total(q[1]) - total(p[1])).slice(0, 60)) {
      const tw = c.measureText(name).width; let tries = 0;
      const score = (e: RoadEdge) => { const i = (e.pts.length / 3 >> 1) * 3; return Math.min(e.len, 250) - 0.12 * Math.hypot(e.pts[i] - b.x - b.w / 2, e.pts[i + 2] - b.z - b.h / 2); };
      for (const e of es.sort((p, q) => score(q) - score(p))) {
        if (tries++ > 12) break;
        const i = (e.pts.length / 3 >> 1) * 3, x = this.toX(e.pts[i]), y = this.toY(e.pts[i + 2]), j = Math.max(0, i - 6), l = Math.min(e.pts.length - 3, i + 6);
        let a = Math.atan2(e.pts[l + 2] - e.pts[j + 2], e.pts[l] - e.pts[j]); if (a > Math.PI / 2) a -= Math.PI; if (a <= -Math.PI / 2) a += Math.PI;
        const hw = (Math.abs(Math.cos(a)) * tw + 12 * u) / 2, hh = (Math.abs(Math.sin(a)) * tw + 12 * u) / 2;
        if (x < hw || x > W - hw || y < hh || y > H - hh || !free(x, y, hw, hh)) continue;
        c.save(); c.translate(x, y); c.rotate(a); c.strokeStyle = BACK; c.lineWidth = 4 * u; c.strokeText(name, 0, 0); c.fillStyle = RANK[e.cls] > 4 ? '#ffe9b8' : '#dfe4e8'; c.fillText(name, 0, 0); c.restore(); break;
      }
    }
    const left = (a: ArrayLike<boolean>, n: number) => { let d = 0; for (let i = 0; i < n; i++) if (a[i]) d++; return `${d}/${n}`; };
    this.counts[2].textContent = String(L.ramps.length); this.counts[3].textContent = left(done.billboardsDown, L.billboards.length); this.counts[4].textContent = left(done.gatesDown, L.gates.length);
  }

  draw(car: CarState, race: RaceState, dt: number) {
    if ((this.since += dt || 0.016) < 0.05) return; this.since = 0;
    const c = this.over.getContext('2d')!, W = this.over.width, H = this.over.height, u = Math.max(W / (this.over.clientWidth || W), H / 800);
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, W, H);
    const r = race.route;
    if (r.length > 3) { c.strokeStyle = COL.race; c.globalAlpha = 0.85; c.lineWidth = 4.5 * u; c.lineJoin = c.lineCap = 'round'; c.beginPath(); for (let i = 0; i < r.length; i += 2) c.lineTo(this.toX(r[i]), this.toY(r[i + 1])); c.stroke(); c.globalAlpha = 1; }
    c.translate(this.toX(race.def.finish.x), this.toY(race.def.finish.z)); flagPath(c, 11 * u); c.setTransform(1, 0, 0, 1, 0, 0);
    c.translate(this.toX(car.pos.x), this.toY(car.pos.z)); c.rotate(-car.yaw); carMark(c, 12 * u);
  }
}
