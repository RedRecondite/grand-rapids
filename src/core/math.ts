import type { Quat, V3 } from '../contracts';

export const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const smoothstep = (a: number, b: number, v: number) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
/** Frame-rate independent exponential approach. rate = 1/seconds. */
export const damp = (a: number, b: number, rate: number, dt: number) => b + (a - b) * Math.exp(-rate * dt);
export const wrapAngle = (a: number) => { a = (a + Math.PI) % (2 * Math.PI); return a < 0 ? a + Math.PI : a - Math.PI; };
export const dampAngle = (a: number, b: number, rate: number, dt: number) => a + wrapAngle(b - a) * (1 - Math.exp(-rate * dt));
export const v3 = (x = 0, y = 0, z = 0): V3 => ({ x, y, z });
export const MPH = 2.236936;

export const quatIdentity = (): Quat => ({ x: 0, y: 0, z: 0, w: 1 });
export function quatMul(a: Quat, b: Quat, o: Quat): Quat {
  const x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
  const y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
  const z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
  const w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
  o.x = x; o.y = y; o.z = z; o.w = w; return o;
}
export function quatNorm(q: Quat): Quat { const l = Math.hypot(q.x, q.y, q.z, q.w) || 1; q.x /= l; q.y /= l; q.z /= l; q.w /= l; return q; }
/** Rotate the world-space orientation q by angular velocity w (rad/s, world axes) over dt. */
export function quatIntegrate(q: Quat, wx: number, wy: number, wz: number, dt: number): Quat {
  const a = Math.hypot(wx, wy, wz) * dt; if (a < 1e-9) return q;
  const s = Math.sin(a / 2) * dt / a, r = { x: wx * s, y: wy * s, z: wz * s, w: Math.cos(a / 2) };
  return quatNorm(quatMul(r, q, q));
}
export function quatRotate(q: Quat, v: V3, o: V3): V3 {
  const tx = 2 * (q.y * v.z - q.z * v.y), ty = 2 * (q.z * v.x - q.x * v.z), tz = 2 * (q.x * v.y - q.y * v.x);
  const x = v.x + q.w * tx + q.y * tz - q.z * ty, y = v.y + q.w * ty + q.z * tx - q.x * tz, z = v.z + q.w * tz + q.x * ty - q.y * tx;
  o.x = x; o.y = y; o.z = z; return o;
}
export function quatNlerp(a: Quat, b: Quat, t: number, o: Quat): Quat {
  const s = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w < 0 ? -1 : 1;
  o.x = a.x + (b.x * s - a.x) * t; o.y = a.y + (b.y * s - a.y) * t; o.z = a.z + (b.z * s - a.z) * t; o.w = a.w + (b.w * s - a.w) * t;
  return quatNorm(o);
}
/** Orientation from heading plus ground normal: local +Y = normal, local -Z = heading projected on the plane. */
export function quatFromYawNormal(yaw: number, nx: number, ny: number, nz: number, o: Quat): Quat {
  const hx = -Math.sin(yaw), hz = -Math.cos(yaw), d = hx * nx + hz * nz;
  let fx = hx - nx * d, fy = -ny * d, fz = hz - nz * d; const l = Math.hypot(fx, fy, fz) || 1; fx /= l; fy /= l; fz /= l;
  const rx = fy * nz - fz * ny, ry = fz * nx - fx * nz, rz = fx * ny - fy * nx; // right = f x n
  return quatFromBasis(rx, ry, rz, nx, ny, nz, -fx, -fy, -fz, o);
}
/** Columns are the world directions of local X, Y, Z. */
export function quatFromBasis(xx: number, xy: number, xz: number, yx: number, yy: number, yz: number, zx: number, zy: number, zz: number, o: Quat): Quat {
  const t = xx + yy + zz;
  if (t > 0) { const s = 0.5 / Math.sqrt(t + 1); o.w = 0.25 / s; o.x = (yz - zy) * s; o.y = (zx - xz) * s; o.z = (xy - yx) * s; }
  else if (xx > yy && xx > zz) { const s = 2 * Math.sqrt(1 + xx - yy - zz); o.w = (yz - zy) / s; o.x = 0.25 * s; o.y = (yx + xy) / s; o.z = (zx + xz) / s; }
  else if (yy > zz) { const s = 2 * Math.sqrt(1 + yy - xx - zz); o.w = (zx - xz) / s; o.x = (yx + xy) / s; o.y = 0.25 * s; o.z = (zy + yz) / s; }
  else { const s = 2 * Math.sqrt(1 + zz - xx - yy); o.w = (xy - yx) / s; o.x = (zx + xz) / s; o.y = (zy + yz) / s; o.z = 0.25 * s; }
  return quatNorm(o);
}
export function mulberry32(seed: number) {
  return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
