/**
 * Builds the player car. Local frame: metres, +X right, +Y up, -Z forward, origin on the ground under the centre.
 * Shape lives in the curves and panel lists below; everything is authored for the right side and mirrored.
 */
import * as THREE from 'three';
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { CAR } from '../contracts';
import { PAL } from './palette';

export type P3 = readonly [number, number, number];

/** Nozzle centres, right side. Flames start here. */
export const EXHAUST: P3 = [0.43, 0.335, 2.33];
/** Tail lamp centre, right side. */
export const TAIL_LAMP: P3 = [0.62, 0.755, 2.27];

const PAINT = new THREE.Color(PAL.player), STRIPE = new THREE.Color(0x26272b), TRIM = new THREE.Color(0x1d1e21);
const DARK = new THREE.Color(0x0d0e10), METAL = new THREE.Color(0x9a9ea4), PLATE = new THREE.Color(0xd9d9d2);

/** Triangle soup with vertex colours. */
class Soup {
  pos: number[] = []; col: number[] = [];
  tri(a: P3, b: P3, c: P3, k: THREE.Color) { this.pos.push(...a, ...b, ...c); for (let i = 0; i < 3; i++) this.col.push(k.r, k.g, k.b); }
  quad(a: P3, b: P3, c: P3, d: P3, k: THREE.Color) { this.tri(a, b, c, k); this.tri(a, c, d, k); }
  /** Counter-clockwise quad seen from outside, plus its mirror image across X=0. */
  quad2(a: P3, b: P3, c: P3, d: P3, k: THREE.Color) { this.quad(a, b, c, d, k); this.quad(mx(d), mx(c), mx(b), mx(a), k); }
  tri2(a: P3, b: P3, c: P3, k: THREE.Color) { this.tri(a, b, c, k); this.tri(mx(c), mx(b), mx(a), k); }
  /** Skins a list of equal-length closed rings and caps both ends. Rings run counter-clockwise seen from the first end. */
  loft(rings: P3[][], k: THREE.Color, stripe?: (x0: number, x1: number) => boolean) {
    for (let r = 0; r + 1 < rings.length; r++) for (let i = 0, n = rings[r].length; i < n; i++) {
      const j = (i + 1) % n; this.quad(rings[r][i], rings[r + 1][i], rings[r + 1][j], rings[r][j], stripe?.(rings[r][0][0], rings[r + 1][0][0]) ? STRIPE : k);
    }
    const f = rings[0], b = rings[rings.length - 1];
    for (let i = 1; i + 1 < f.length; i++) { this.tri(f[0], f[i], f[i + 1], k); this.tri(b[0], b[i + 1], b[i], k); }
  }
  box(cx: number, cy: number, cz: number, sx: number, sy: number, sz: number, k: THREE.Color) {
    const x = sx / 2, y = sy / 2, z = sz / 2;
    this.loft([-x, x].map(e => [[cx + e, cy - y, cz - z], [cx + e, cy - y, cz + z], [cx + e, cy + y, cz + z], [cx + e, cy + y, cz - z]] as P3[]), k);
  }
  box2(cx: number, cy: number, cz: number, sx: number, sy: number, sz: number, k: THREE.Color) { this.box(cx, cy, cz, sx, sy, sz, k); this.box(-cx, cy, cz, sx, sy, sz, k); }
  /**
   * Bar across the car: a (z,y) profile, clockwise seen from +X, swept over x stations.
   * Each station can pull the profile forward (dz) and squash it towards its mean height (sy), which wraps the ends round the body.
   */
  bar(profile: readonly (readonly [number, number])[], stations: readonly (readonly [x: number, dz: number, sy: number])[], k: THREE.Color, stripe?: (x0: number, x1: number) => boolean) {
    const my = profile.reduce((s, p) => s + p[1], 0) / profile.length;
    this.loft(stations.map(([x, dz, sy]) => profile.map(([z, y]) => [x, my + (y - my) * sy, z + dz] as P3)), k, stripe);
  }
  /** Thin square beam from a to b, mirrored. */
  beam2(a: P3, b: P3, w: number, h: number, k: THREE.Color) {
    const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), d = B.clone().sub(A).normalize();
    const s = new THREE.Vector3(0, 1, 0).cross(d).normalize().multiplyScalar(w / 2), u = d.clone().cross(s).normalize().multiplyScalar(h / 2);
    const ring = (o: THREE.Vector3) => [[1, -1], [-1, -1], [-1, 1], [1, 1]].map(([p, q]) => o.clone().addScaledVector(s, p).addScaledVector(u, q).toArray() as unknown as P3);
    const ra = ring(A), rb = ring(B);
    this.loft([ra, rb], k); this.loft([rb.map(mx), ra.map(mx)], k);
  }
  geometry(crease = 0.55) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    return toCreasedNormals(g, crease);
  }
}
const mx = (p: P3): P3 => [-p[0], p[1], p[2]];

/** Smooth curve through (z, value) keys that never overshoots them (monotone cubic). */
function curve(keys: readonly (readonly [number, number])[]) {
  const n = keys.length, m: number[] = [], s = (i: number) => (keys[i + 1][1] - keys[i][1]) / (keys[i + 1][0] - keys[i][0]);
  for (let i = 0; i < n; i++) m.push(i === 0 ? s(0) : i === n - 1 ? s(n - 2) : s(i - 1) * s(i) <= 0 ? 0 : 2 / (1 / s(i - 1) + 1 / s(i)));
  return (z: number) => {
    let i = 0; while (i < n - 2 && z > keys[i + 1][0]) i++;
    const [z0, v0] = keys[i], [z1, v1] = keys[i + 1], h = z1 - z0, t = Math.min(1, Math.max(0, (z - z0) / h)), t2 = t * t, t3 = t2 * t;
    return v0 * (2 * t3 - 3 * t2 + 1) + m[i] * h * (t3 - 2 * t2 + t) + v1 * (3 * t2 - 2 * t3) + m[i + 1] * h * (t3 - t2);
  };
}

const AXLE = CAR.wheelBase / 2, ARCH = 0.425, TAIL_Z = 2.17;
const halfW = curve([[-2.24, 0.72], [-2.0, 0.86], [-1.35, 0.945], [-0.55, 0.885], [0.35, 0.885], [1.3, 0.985], [1.75, 0.985], [TAIL_Z, 0.93]]);
const shoulderY = curve([[-2.24, 0.6], [-1.9, 0.69], [-1.35, 0.8], [-0.6, 0.79], [0.4, 0.81], [1.2, 0.945], [1.7, 0.96], [TAIL_Z, 0.93]]);
const centreY = curve([[-2.24, 0.6], [-1.9, 0.71], [-1.2, 0.81], [-0.75, 0.85], [0.4, 0.86], [1.3, 0.9], [1.75, 0.945], [TAIL_Z, 0.94]]);
const sillY = curve([[-2.24, 0.27], [-1.8, 0.21], [0.6, 0.2], [1.6, 0.27], [TAIL_Z, 0.43]]);

/** Half cross-section of the lower body from the centreline of the bonnet down to the sill. */
function section(z: number, lower: number): P3[] {
  const w = halfW(z), sh = shoulderY(z), c = centreY(z), mid = Math.max(lerp3(z), lower + 0.055);
  return [
    [0, c, z], [0.07, c, z], [0.27, c + 0.004, z], [0.34, c - 0.012, z],
    [w * 0.84, sh, z], [w * 0.93, sh - 0.035, z], [w, Math.max(mid, sh - 0.2), z], [w * 0.985, mid - (mid - lower) * 0.5, z], [w * 0.965, lower, z],
  ];
}
const lerp3 = (z: number) => 0.45 + 0.03 * z;

function bodyShell(s: Soup, trim: Soup) {
  // stations: dense round the arches so the cut-outs look round
  const st: { z: number; low: number }[] = [];
  for (const z of [-2.24, -2.12, -1.95]) st.push({ z, low: sillY(z) });
  for (const ax of [-AXLE, AXLE]) {
    st.push({ z: ax - ARCH - 0.012, low: sillY(ax - ARCH) });
    for (let i = 0; i <= 12; i++) { const a = Math.PI * (1 - i / 12); st.push({ z: ax + Math.cos(a) * ARCH, low: CAR.wheelRadius + Math.sin(a) * ARCH - 0.01 }); }
    st.push({ z: ax + ARCH + 0.012, low: sillY(ax + ARCH) });
    if (ax < 0) for (const z of [-0.6, -0.2, 0.2, 0.6]) st.push({ z, low: sillY(z) });
  }
  st.push({ z: 1.95, low: sillY(1.95) }, { z: TAIL_Z, low: sillY(TAIL_Z) });
  const secs = st.map(o => section(o.z, o.low));
  for (let i = 0; i + 1 < secs.length; i++) {
    const a = secs[i], b = secs[i + 1];
    for (let r = 0; r + 1 < a.length; r++) s.quad2(a[r], b[r], b[r + 1], a[r + 1], r === 1 ? STRIPE : PAINT);
    // return lip: gives the panels thickness and hides the inside of the arches
    const lip = (p: P3): P3 => [0.6, p[1], p[2]], n = a.length - 1;
    trim.quad2(a[n], b[n], lip(b[n]), lip(a[n]), DARK);
  }
  // flat nose and tail caps, mostly covered by the bumpers
  const cap = (sec: P3[], front: boolean) => { for (let r = 0; r + 1 < sec.length; r++) { const a = sec[r], b = sec[r + 1], ca: P3 = [0, a[1], a[2]], cb: P3 = [0, b[1], b[2]]; front ? trim.quad2(ca, a, b, cb, TRIM) : trim.quad2(ca, cb, b, a, TRIM); } };
  cap(secs[0], true); cap(secs[secs.length - 1], false);
}

function cabin(s: Soup, glass: Soup) {
  const wb: P3 = [0.71, 0.835, -0.66], wbc: P3 = [0, 0.85, -0.84], wt: P3 = [0.55, 1.165, -0.03], wtc: P3 = [0, 1.2, -0.1];
  const rt: P3 = [0.53, 1.165, 0.68], rtc: P3 = [0, 1.205, 0.72], rb: P3 = [0.6, 0.935, 1.62], rbc: P3 = [0, 0.945, 1.7];
  const mt: P3 = [0.565, 1.2, 0.3], mtc: P3 = [0, 1.24, 0.3], bm: P3 = [0.77, 0.81, 0.35], cb: P3 = [0.8, 0.85, 0.92], cq: P3 = [0.76, 0.95, 1.5];
  const g = new THREE.Color(0x101418);
  const q = (a: P3, b: P3, c: P3, d: P3) => glass.quad2(a, b, c, d, g);
  q(wbc, wtc, wt, wb); q(rtc, rbc, rb, rt);                 // windscreen, rear window
  q(wb, wt, mt, bm); glass.quad2(bm, mt, rt, cb, g);        // side glass
  const strip = (a: P3, b: P3, f: number): P3 => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  for (const [a0, a1, b0, b1] of [[wtc, wt, mtc, mt], [mtc, mt, rtc, rt]]) {   // roof, stripes carried over
    const f1 = 0.13, f2 = 0.5;
    s.quad2(a0, b0, strip(b0, b1, f1), strip(a0, a1, f1), PAINT);
    s.quad2(strip(a0, a1, f1), strip(b0, b1, f1), strip(b0, b1, f2), strip(a0, a1, f2), STRIPE);
    s.quad2(strip(a0, a1, f2), strip(b0, b1, f2), b1, a1, PAINT);
  }
  s.quad2(cb, rt, rb, cq, PAINT);                            // flying-buttress C pillar
  s.beam2(wb, wt, 0.06, 0.03, PAINT); s.beam2(wt, mt, 0.05, 0.035, PAINT); s.beam2(mt, rt, 0.05, 0.035, PAINT);
  s.beam2(rt, rb, 0.06, 0.05, PAINT);
  // rear window louvres: the biggest thing the chase camera sees, so give it some structure
  for (let i = 1; i <= 5; i++) {
    const f = i / 6 + 0.02, y = rtc[1] + (rbc[1] - rtc[1]) * f, z = rtc[2] + (rbc[2] - rtc[2]) * f, w = rt[0] + (rb[0] - rt[0]) * f - 0.05;
    s.bar([[z - 0.075, y + 0.035], [z - 0.06, y + 0.012], [z + 0.07, y + 0.008], [z + 0.07, y + 0.03]], [[-w, -0.04, 1], [-0.0, 0, 1], [w, -0.04, 1]], STRIPE);
  }
}

function details(paint: Soup, trim: Soup) {
  // floor pan and inner arches
  trim.box(0, 0.4, 0, 1.22, 0.36, 3.9, DARK);
  // ── rear ──
  paint.bar([[2.02, 0.93], [2.3, 0.955], [2.37, 1.03], [2.345, 1.04], [2.24, 0.985], [1.92, 0.965]],        // ducktail
    [[-0.9, -0.2, 0.55], [-0.74, -0.03, 0.95], [-0.27, 0, 1], [-0.07, 0, 1], [0.07, 0, 1], [0.27, 0, 1], [0.74, -0.03, 0.95], [0.9, -0.2, 0.55]], PAINT,
    (a, b) => Math.abs(a + b) > 0.3 && Math.abs(a + b) < 0.4);
  const wrap = [[-0.965, -0.34, 0.9], [-0.92, -0.12, 1], [-0.76, 0, 1], [0.76, 0, 1], [0.92, -0.12, 1], [0.965, -0.34, 0.9]] as const;
  paint.bar([[2.1, 0.46], [2.26, 0.44], [2.31, 0.49], [2.31, 0.61], [2.27, 0.645], [2.1, 0.645]], wrap, PAINT);  // bumper
  trim.bar([[2.1, 0.645], [2.215, 0.645], [2.235, 0.88], [2.1, 0.9]], [[-0.885, -0.1, 1], [-0.8, 0, 1], [0.8, 0, 1], [0.885, -0.1, 1]], DARK); // lamp panel
  trim.bar([[1.7, 0.2], [2.05, 0.22], [2.25, 0.33], [2.27, 0.45], [2.05, 0.47], [1.7, 0.4]], [[-0.64, -0.1, 0.9], [-0.56, 0, 1], [0.56, 0, 1], [0.64, -0.1, 0.9]], TRIM);  // valance, narrow so the fat rear tyres show
  for (const x of [0, 0.12, 0.24]) for (const m of x ? [1, -1] : [1]) trim.bar([[1.85, 0.16], [2.24, 0.2], [2.31, 0.31], [2.29, 0.42], [1.85, 0.4]], [[x * m - 0.011, 0, 1], [x * m + 0.011, 0, 1]], METAL); // diffuser fins
  trim.box(0, 0.545, 2.315, 0.36, 0.11, 0.012, PLATE);
  // ── front ──
  paint.bar([[-2.3, 0.4], [-2.05, 0.38], [-2.05, 0.6], [-2.26, 0.6], [-2.31, 0.54]], [[-0.86, 0.34, 0.9], [-0.7, 0.1, 1], [-0.4, 0, 1], [0.4, 0, 1], [0.7, 0.1, 1], [0.86, 0.34, 0.9]], PAINT);
  trim.bar([[-2.34, 0.17], [-1.9, 0.17], [-1.9, 0.38], [-2.22, 0.4], [-2.24, 0.22], [-2.34, 0.2]], [[-0.9, 0.4, 1], [-0.72, 0.1, 1], [-0.4, 0, 1], [0.4, 0, 1], [0.72, 0.1, 1], [0.9, 0.4, 1]], TRIM);
  // ── sides ──
  trim.bar([[-0.88, 0.17], [0.88, 0.17], [0.88, 0.235], [-0.88, 0.235]], [[-0.92, 0, 1], [0.92, 0, 1]], TRIM);  // skirt
  for (const [a, b, c, d] of [[[0.905, 0.62, 0.42], [0.905, 0.46, 0.5], [0.945, 0.5, 0.86], [0.955, 0.7, 0.84]]] as P3[][]) trim.quad2(a, d, c, b, DARK); // side intake
  paint.beam2([0.7, 0.86, -0.42], [0.88, 0.9, -0.4], 0.05, 0.03, STRIPE); paint.box2(0.93, 0.925, -0.4, 0.16, 0.1, 0.1, PAINT); // mirrors
  // bonnet vents
  trim.quad2([0.42, 0.823, -1.3], [0.42, 0.846, -0.95], [0.6, 0.835, -0.95], [0.58, 0.812, -1.3], DARK);
}

function exhausts(trim: Soup) {
  const N = 12, [ex, ey, ez] = EXHAUST;
  for (const sx of [1, -1]) {
    const ring = (r: number, z: number) => Array.from({ length: N }, (_, i) => { const a = i / N * Math.PI * 2; return [sx * ex + Math.cos(a) * r * 1.25, ey + Math.sin(a) * r, z] as P3; });
    const R = [ring(0.066, ez - 0.3), ring(0.07, ez), ring(0.054, ez), ring(0.05, ez - 0.16)];
    for (let k = 0; k < 3; k++) for (let i = 0; i < N; i++) { const j = (i + 1) % N; trim.quad(R[k][i], R[k][j], R[k + 1][j], R[k + 1][i], k === 2 ? DARK : METAL); }
    const e = R[3]; for (let i = 1; i + 1 < N; i++) trim.tri(e[0], e[i], e[i + 1], DARK);
  }
}

/** `run` glows all the time and brightens; `brake` is dark until the pedal is pressed. */
function lamps(run: Soup, brake: Soup, head: Soup) {
  const w = new THREE.Color(1, 1, 1), [, ly, lz] = TAIL_LAMP, z = lz - 0.02;
  // three slanted blocks a side, outermost pulled round the corner
  for (let i = 0; i < 3; i++) {
    const x0 = 0.33 + i * 0.185, x1 = x0 + 0.155, d0 = i === 2 ? -0.015 : 0, d1 = i === 2 ? -0.05 : 0, h = 0.07, lean = 0.02;
    for (const m of [1, -1]) {
      const ring = (x: number, d: number): P3[] => [[m * (x - lean), ly - h, z - 0.06 + d], [m * (x - lean), ly - h, z + d], [m * (x + lean), ly + h, z + 0.012 + d], [m * (x + lean), ly + h, z - 0.06 + d]];
      const a = ring(x0, d0), b = ring(x1, d1); run.loft(m > 0 ? [a, b] : [b, a], w);
    }
  }
  brake.box(0, ly, z - 0.02, 0.52, 0.028, 0.03, w);
  brake.box(0, 1.212, 0.735, 0.34, 0.02, 0.02, w);
  for (const m of [1, -1]) {
    const r = (x: number, dz: number): P3[] => [[m * x, 0.625, -2.27 + dz], [m * x, 0.625, -2.0 + dz], [m * x, 0.68, -1.95 + dz], [m * x, 0.665, -2.2 + dz]];
    const a = r(0.44, 0), b = r(0.76, 0.17); head.loft(m > 0 ? [a, b] : [b, a], w);
  }
}

/** Unit wheel, axle along X, outer face towards +X. `blurred` smears the spokes for high speed. */
function wheel(blurred: boolean): THREE.BufferGeometry {
  const s = new Soup(), N = 18, R = CAR.wheelRadius, H = 0.15, TYRE = new THREE.Color(0x202124), RIM = new THREE.Color(0xa6a9ae), LIP = new THREE.Color(0xc9ccd0), GAP = new THREE.Color(0x151618);
  const pt = (r: number, x: number, a: number): P3 => [x, Math.cos(a) * r, Math.sin(a) * r];
  const rev = (prof: readonly (readonly [r: number, x: number, k: THREE.Color])[]) => {
    for (let p = 0; p + 1 < prof.length; p++) for (let i = 0; i < N; i++) {
      const a = i / N * Math.PI * 2, b = (i + 1) / N * Math.PI * 2, [r0, x0] = prof[p], [r1, x1, k] = prof[p + 1];
      if (r0 > 0) s.tri(pt(r0, x0, a), pt(r0, x0, b), pt(r1, x1, b), k); if (r1 > 0) s.tri(pt(r0, x0, a), pt(r1, x1, b), pt(r1, x1, a), k);
    }
  };
  rev([[0.001, -H + 0.03, GAP], [0.25, -H + 0.03, GAP], [0.27, -H, TYRE], [R - 0.03, -H, TYRE], [R, -H + 0.035, TYRE], [R, -0.05, TYRE], [R - 0.012, -0.045, GAP], [R - 0.012, -0.03, GAP], [R, -0.025, TYRE], [R, 0.025, TYRE], [R - 0.012, 0.03, GAP], [R - 0.012, 0.045, GAP], [R, 0.05, TYRE],
    [R, H - 0.035, TYRE], [R - 0.03, H, TYRE], [0.272, H, TYRE], [0.262, H + 0.004, LIP], [0.246, H - 0.02, LIP], [0.24, H - 0.09, GAP], [0.001, H - 0.09, GAP]]);
  if (blurred) rev([[0.245, H - 0.04, GAP], [0.2, H - 0.03, new THREE.Color(0x5c5f64)], [0.07, H - 0.015, new THREE.Color(0x85888d)], [0.001, H - 0.01, RIM]]);
  else {
    for (let k = 0; k < 5; k++) for (const o of [-0.13, 0.13]) {
      const a = k / 5 * Math.PI * 2, f = (r: number, x: number, da: number) => pt(r, x, a + da);
      const w0 = 0.12, w1 = 0.075;
      s.quad(f(0.05, H - 0.012, o * 1.6 - w0 * 2), f(0.05, H - 0.012, o * 1.6 + w0 * 2), f(0.246, H - 0.02, o + w1), f(0.246, H - 0.02, o - w1), RIM);
    }
    rev([[0.066, H - 0.04, RIM], [0.06, H - 0.008, RIM], [0.001, H - 0.005, RIM]]);
  }
  return s.geometry(0.6);
}

export interface CarParts {
  /** body colour + satin black, vertex coloured */ paint: THREE.BufferGeometry;
  trim: THREE.BufferGeometry; glass: THREE.BufferGeometry;
  runLamps: THREE.BufferGeometry; brakeLamps: THREE.BufferGeometry; headLamps: THREE.BufferGeometry;
  wheel: THREE.BufferGeometry; wheelBlur: THREE.BufferGeometry; tris: number;
}

export function buildCar(): CarParts {
  const paint = new Soup(), trim = new Soup(), glass = new Soup(), run = new Soup(), brake = new Soup(), head = new Soup();
  bodyShell(paint, trim); cabin(paint, glass); details(paint, trim); exhausts(trim); lamps(run, brake, head);
  const out = {
    paint: paint.geometry(0.5), trim: trim.geometry(0.5), glass: glass.geometry(0.35),
    runLamps: run.geometry(0.2), brakeLamps: brake.geometry(0.2), headLamps: head.geometry(0.2), wheel: wheel(false), wheelBlur: wheel(true), tris: 0,
  };
  const n = (g: THREE.BufferGeometry) => g.getAttribute('position').count / 3;
  out.tris = n(out.paint) + n(out.trim) + n(out.glass) + n(out.runLamps) + n(out.brakeLamps) + n(out.headLamps) + 4 * n(out.wheel);
  return out;
}
