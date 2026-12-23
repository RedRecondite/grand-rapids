/**
 * Baked light for the whole city, so that it stays grounded beyond the reach of the real shadow map.
 * One pass over a height field in the direction the sunlight travels gives, for every point, the height below which
 * the sun is blocked. A blurred copy of the heights says how much of the sky the surroundings hide.
 */
import * as THREE from 'three';
import { STRIDE } from './mapFile';
import type { MapWorldSim } from './worldSim';

export const FIELD_CELL = 3;

export function bakeField(sim: MapWorldSim, sun: THREE.Vector3): { texture: THREE.DataTexture; rect: [number, number, number, number] } {
  const map = sim.map, g = map.grid, C = FIELD_CELL, x0 = g.x0, z0 = g.z0;
  const nx = Math.ceil((g.nx - 1) * g.cell / C), nz = Math.ceil((g.nz - 1) * g.cell / C), H = new Float32Array(nx * nz);
  for (let j = 0, k = 0; j < nz; j++) for (let i = 0; i < nx; i++, k++) H[k] = sim.terrainY(x0 + (i + 0.5) * C, z0 + (j + 0.5) * C);

  const raise = (i: number, j: number, y: number) => { if (i >= 0 && j >= 0 && i < nx && j < nz && H[j * nx + i] < y) H[j * nx + i] = y; };
  const { bldInfo: B, bldXZ: XZ, deckPos: P, deckIdx: I, trees: T } = map, xs: number[] = [];
  for (let o = 0; o < B.length; o += STRIDE.bld) {
    const v0 = B[o], n = B[o + 1], y = B[o + 2] + B[o + 3];
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < n; k++) { const z = XZ[(v0 + k) * 2 + 1]; if (z < lo) lo = z; if (z > hi) hi = z; }
    for (let j = Math.floor((lo - z0) / C); j <= (hi - z0) / C; j++) {
      const z = z0 + (j + 0.5) * C;
      xs.length = 0;
      for (let k = 0; k < n; k++) {
        const a = (v0 + k) * 2, b = (v0 + (k + 1) % n) * 2;
        if (XZ[a + 1] > z !== XZ[b + 1] > z) xs.push(XZ[a] + (XZ[b] - XZ[a]) * (z - XZ[a + 1]) / (XZ[b + 1] - XZ[a + 1]));
      }
      xs.sort((a, b) => a - b);
      for (let k = 0; k + 1 < xs.length; k += 2) for (let i = Math.round((xs[k] - x0) / C); i < Math.round((xs[k + 1] - x0) / C); i++) raise(i, j, y);
    }
  }
  for (let t = 0; t < I.length; t += 3) {
    // Decks: a few samples per triangle are plenty at this resolution.
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3, n = Math.ceil(Math.max(Math.hypot(P[b] - P[a], P[b + 2] - P[a + 2]), Math.hypot(P[c] - P[a], P[c + 2] - P[a + 2]), 1) / C) + 1;
    for (let u = 0; u <= n; u++) for (let v = 0; v <= n - u; v++) {
      const f = u / n, h = v / n, w = 1 - f - h;
      raise(Math.floor((P[a] * w + P[b] * f + P[c] * h - x0) / C), Math.floor((P[a + 2] * w + P[b + 2] * f + P[c + 2] * h - z0) / C), P[a + 1] * w + P[b + 1] * f + P[c + 1] * h);
    }
  }
  for (let o = 0; o < T.length; o += STRIDE.prop) raise(Math.floor((T[o] - x0) / C), Math.floor((T[o + 2] - z0) / C), T[o + 1] + 6.5 * T[o + 3]);

  // March along the axis the light moves fastest on, one row or column at a time.
  const dx = -sun.x, dz = -sun.z, alongX = Math.abs(dx) >= Math.abs(dz), major = alongX ? dx : dz, minor = alongX ? dz : dx;
  const n = alongX ? nx : nz, m = alongX ? nz : nx, sn = alongX ? 1 : nx, sm = alongX ? nx : 1;
  const dir = major > 0 ? 1 : -1, shift = minor / Math.abs(major), drop = sun.y / Math.abs(major) * C, shade = new Float32Array(nx * nz).fill(-1e3);
  const fl = Math.floor(-shift), fr = -shift - fl;
  for (let a = dir > 0 ? 1 : n - 2; a >= 0 && a < n; a += dir) for (let b = 0; b < m; b++) {
    const r0 = Math.max(0, Math.min(m - 1, b + fl)), r1 = Math.max(0, Math.min(m - 1, b + fl + 1)), row = (a - dir) * sn, k0 = row + r0 * sm, k1 = row + r1 * sm;
    const h0 = Math.max(H[k0], shade[k0]), h1 = Math.max(H[k1], shade[k1]);
    shade[a * sn + b * sm] = h0 + (h1 - h0) * fr - drop;
  }

  const blur = boxBlur(boxBlur(H, nx, nz, 4), nx, nz, 4), out = new Uint16Array(nx * nz * 2), half = THREE.DataUtils.toHalfFloat;
  for (let k = 0; k < nx * nz; k++) { out[k * 2] = half(shade[k]); out[k * 2 + 1] = half(blur[k]); }
  const texture = new THREE.DataTexture(out, nx, nz, THREE.RGFormat, THREE.HalfFloatType);
  texture.minFilter = texture.magFilter = THREE.LinearFilter; texture.needsUpdate = true;
  return { texture, rect: [x0, z0, 1 / (nx * C), 1 / (nz * C)] };
}

function boxBlur(src: Float32Array, nx: number, nz: number, r: number): Float32Array {
  const pass = (from: Float32Array, n: number, m: number, sn: number, sm: number) => {
    const to = new Float32Array(from.length), w = 1 / (2 * r + 1);
    for (let b = 0; b < m; b++) {
      const o = b * sm;
      let sum = 0;
      for (let a = -r; a <= r; a++) sum += from[o + Math.max(0, Math.min(n - 1, a)) * sn];
      for (let a = 0; a < n; a++) { to[o + a * sn] = sum * w; sum += from[o + Math.min(n - 1, a + r + 1) * sn] - from[o + Math.max(0, a - r) * sn]; }
    }
    return to;
  };
  return pass(pass(src, nx, nz, 1, nx), nz, nx, nx, 1);
}
