/** Procedural textures for the car view and FX. All DataTextures, so nothing here touches the DOM. */
import * as THREE from 'three';
import { clamp, lerp, mulberry32, smoothstep } from '../core/math';

/**
 * Smoke atlas, 2x2 different puffs. R = density, G = fake top-lit shading.
 * Cloudy noise eats into the rim so the billboards never read as discs.
 */
export function smokeAtlas(cell = 96): THREE.DataTexture {
  const N = cell * 2, data = new Uint8Array(N * N * 4), rnd = mulberry32(7);
  const G = 32, grid = new Float32Array(G * G);
  for (let i = 0; i < grid.length; i++) grid[i] = rnd();
  const noise = (x: number, y: number) => {
    const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const g = (a: number, b: number) => grid[((b % G + G) % G) * G + ((a % G + G) % G)];
    return lerp(lerp(g(xi, yi), g(xi + 1, yi), sx), lerp(g(xi, yi + 1), g(xi + 1, yi + 1), sx), sy);
  };
  const fbm = (x: number, y: number) => noise(x, y) * 0.5 + noise(x * 2.03, y * 2.03) * 0.27 + noise(x * 4.1, y * 4.1) * 0.15 + noise(x * 8.2, y * 8.2) * 0.08;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const cx = i < cell ? 0 : 1, cy = j < cell ? 0 : 1;
    const u = ((i % cell) + 0.5) / cell * 2 - 1, v = ((j % cell) + 0.5) / cell * 2 - 1, r = Math.hypot(u, v);
    const ox = cx * 9.3 + 3, oy = cy * 11.7 + 5;
    const n = fbm(u * 2.2 + ox, v * 2.2 + oy);
    const body = smoothstep(1, 0.15, r + (n - 0.5) * 0.9) * smoothstep(1, 0.8, r);
    // light from above: compare density with a sample taken a little higher up
    const n2 = fbm(u * 2.2 + ox, (v + 0.22) * 2.2 + oy);
    const k = (j * N + i) * 4;
    data[k] = 255 * body * lerp(0.7, 1, n);
    data[k + 1] = 255 * clamp(0.62 + v * 0.28 + (n - n2) * 1.3, 0, 1);
    data[k + 3] = 255;
  }
  return finish(new THREE.DataTexture(data, N, N), true);
}

/** Soft dark footprint of the car (rounded box falloff), alpha in A. */
export function contactShadowTexture(): THREE.DataTexture {
  const W = 64, H = 128, data = new Uint8Array(W * H * 4);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    // plane is 1.5x the car footprint in both directions
    const x = Math.abs((i + 0.5) / W * 2 - 1) * 1.5, y = Math.abs((j + 0.5) / H * 2 - 1) * 1.5 * 2.35;
    const qx = Math.max(x - 0.62, 0), qy = Math.max(y - 1.95, 0);
    data[(j * W + i) * 4 + 3] = 255 * Math.pow(1 - smoothstep(0, 0.86, Math.hypot(qx, qy)), 1.4);
  }
  return finish(new THREE.DataTexture(data, W, H), false);
}

/**
 * Equirectangular studio-ish sky for reflections. three turns it into a PMREM on first use.
 * Horizon band + overhead softbox is what gives low-poly paint its shape.
 */
export function reflectionTexture(): THREE.DataTexture {
  const W = 128, H = 64, data = new Uint16Array(W * H * 4), half = THREE.DataUtils.toHalfFloat;
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const el = ((j + 0.5) / H - 0.5) * Math.PI, az = (i + 0.5) / W * Math.PI * 2;
    let r: number, g: number, b: number;
    if (el < 0) { const t = smoothstep(-0.02, -0.5, el); r = lerp(0.3, 0.09, t); g = lerp(0.3, 0.09, t); b = lerp(0.31, 0.1, t); }
    else {
      const t = smoothstep(0, 0.9, el); r = lerp(0.95, 0.4, t); g = lerp(0.92, 0.52, t); b = lerp(0.86, 0.66, t);
      // blocky skyline so reflections move when the car turns
      const block = 0.1 + 0.22 * (0.5 + 0.5 * Math.sin(Math.floor(az * 5) * 12.9898));
      const s = smoothstep(block + 0.02, block - 0.02, el); r = lerp(r, 0.36, s); g = lerp(g, 0.37, s); b = lerp(b, 0.39, s);
      const box = smoothstep(0.95, 1.1, el) * 2.2; r += box; g += box; b += box;
    }
    const k = (j * W + i) * 4; data[k] = half(r); data[k + 1] = half(g); data[k + 2] = half(b); data[k + 3] = half(1);
  }
  const t = new THREE.DataTexture(data, W, H, THREE.RGBAFormat, THREE.HalfFloatType);
  t.mapping = THREE.EquirectangularReflectionMapping; t.colorSpace = THREE.LinearSRGBColorSpace;
  t.wrapS = THREE.RepeatWrapping; t.magFilter = t.minFilter = THREE.LinearFilter; t.needsUpdate = true;
  return t;
}

function finish(t: THREE.DataTexture, mips: boolean) {
  t.magFilter = THREE.LinearFilter; t.minFilter = mips ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter;
  t.generateMipmaps = mips; t.needsUpdate = true; return t;
}
