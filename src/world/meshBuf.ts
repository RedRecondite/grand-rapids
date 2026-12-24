/** Growable vertex/index buffers for merging thousands of small pieces into one draw call. Plain arrays, so they can be filled in a worker. */

export type RGB = readonly [number, number, number];
export const rgb = (hex: number, k = 1): RGB => [Math.min(255, (hex >> 16 & 255) * k), Math.min(255, (hex >> 8 & 255) * k), Math.min(255, (hex & 255) * k)];

export interface MeshData {
  pos: Float32Array; nrm: Int16Array | Int8Array; col: Uint8Array; /** height that storeys are counted from */ base?: Float32Array; idx: Uint16Array | Uint32Array;
  /** bounding sphere: x, y, z, radius */ sphere: number[];
}

const grown = <T extends Float32Array | Int16Array | Int8Array | Uint8Array | Uint32Array>(a: T): T => { const n = new (a.constructor as any)(a.length * 2); n.set(a); return n; };

/** Sphere around x,y,z triples. */
export function sphereOf(P: Float32Array, n = P.length): number[] {
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let k = 0; k < n; k += 3) { const x = P[k], y = P[k + 1], z = P[k + 2]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z; }
  return n ? [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, Math.hypot(x1 - x0, y1 - y0, z1 - z0) / 2] : [0, 0, 0, 0];
}

export class MeshBuf {
  nv = 0; ni = 0;
  private pos: Float32Array; private nrm: Int16Array | Int8Array; private col: Uint8Array; private base: Float32Array; private idx: Uint32Array;
  private readonly unit: number;
  /** Applied to every following vertex: colour, style code, and the height that storeys are counted from. */
  private r = 255; private g = 255; private b = 255; private style = 0; private h0 = 0;

  /** `standing`: for the structure material, with a storey base per vertex; flat faces make do with coarse normals. */
  constructor(private readonly standing = false, room = 256) {
    this.pos = new Float32Array(3 * room); this.nrm = standing ? new Int8Array(4 * room) : new Int16Array(4 * room); this.col = new Uint8Array(4 * room);
    this.base = new Float32Array(standing ? room : 0); this.idx = new Uint32Array(3 * room); this.unit = standing ? 127 : 32767;
  }

  paint(c: RGB, style: number, base = 0) { this.r = c[0]; this.g = c[1]; this.b = c[2]; this.style = style; this.h0 = base; return this; }

  vert(x: number, y: number, z: number, nx: number, ny: number, nz: number): number {
    const v = this.nv++, p = v * 3, q = v * 4, u = this.unit;
    if (p >= this.pos.length) { this.pos = grown(this.pos); this.nrm = grown(this.nrm); this.col = grown(this.col); if (this.standing) this.base = grown(this.base); }
    this.pos[p] = x; this.pos[p + 1] = y; this.pos[p + 2] = z;
    this.nrm[q] = nx * u; this.nrm[q + 1] = ny * u; this.nrm[q + 2] = nz * u;
    this.col[q] = this.r; this.col[q + 1] = this.g; this.col[q + 2] = this.b; this.col[q + 3] = this.style;
    if (this.standing) this.base[v] = this.h0;
    return v;
  }

  tri(a: number, b: number, c: number) {
    if (this.ni + 3 > this.idx.length) this.idx = grown(this.idx);
    this.idx[this.ni++] = a; this.idx[this.ni++] = b; this.idx[this.ni++] = c;
  }

  /** Flat quad from four corners, counter-clockwise seen from its front. */
  quad(ax: number, ay: number, az: number, bx: number, by: number, bz: number, cx: number, cy: number, cz: number, dx: number, dy: number, dz: number) {
    const ux = cx - ax, uy = cy - ay, uz = cz - az, vx = dx - bx, vy = dy - by, vz = dz - bz;
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1; nx /= l; ny /= l; nz /= l;
    const a = this.vert(ax, ay, az, nx, ny, nz); this.vert(bx, by, bz, nx, ny, nz); this.vert(cx, cy, cz, nx, ny, nz); this.vert(dx, dy, dz, nx, ny, nz);
    this.tri(a, a + 1, a + 2); this.tri(a, a + 2, a + 3);
  }
  /** Flat triangle, counter-clockwise seen from its front. */
  face(ax: number, ay: number, az: number, bx: number, by: number, bz: number, cx: number, cy: number, cz: number) {
    const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az, nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    const a = this.vert(ax, ay, az, nx / l, ny / l, nz / l); this.vert(bx, by, bz, nx / l, ny / l, nz / l); this.vert(cx, cy, cz, nx / l, ny / l, nz / l); this.tri(a, a + 1, a + 2);
  }

  /** Beam with a rectangular section along a->b (heights are its top at each end), closed on all sides. `shift` moves it to the right of travel. */
  beam(ax: number, ay: number, az: number, bx: number, by: number, bz: number, half: number, down: number, shift = 0) {
    const l = Math.hypot(bx - ax, bz - az); if (l < 1e-3) return;
    const sx = -(bz - az) / l * shift, sz = (bx - ax) / l * shift;
    ax += sx; bx += sx; az += sz; bz += sz;
    const ox = -(bz - az) / l * half, oz = (bx - ax) / l * half; // to the right of travel
    this.quad(ax + ox, ay - down, az + oz, bx + ox, by - down, bz + oz, bx + ox, by, bz + oz, ax + ox, ay, az + oz);
    this.quad(bx - ox, by - down, bz - oz, ax - ox, ay - down, az - oz, ax - ox, ay, az - oz, bx - ox, by, bz - oz);
    this.quad(ax + ox, ay, az + oz, bx + ox, by, bz + oz, bx - ox, by, bz - oz, ax - ox, ay, az - oz);
    this.quad(ax - ox, ay - down, az - oz, bx - ox, by - down, bz - oz, bx + ox, by - down, bz + oz, ax + ox, ay - down, az + oz);
    this.quad(ax - ox, ay - down, az - oz, ax + ox, ay - down, az + oz, ax + ox, ay, az + oz, ax - ox, ay, az - oz);
    this.quad(bx + ox, by - down, bz + oz, bx - ox, by - down, bz - oz, bx - ox, by, bz - oz, bx + ox, by, bz + oz);
  }

  /** Square bar between any two points, without end faces. */
  bar(a: number[], b: number[], hw: number, hh = hw) {
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = Math.hypot(d[0], d[1], d[2]) || 1, f = d.map(v => v / l), h = Math.hypot(f[0], f[2]);
    const r = h > 1e-3 ? [-f[2] / h, 0, f[0] / h] : [1, 0, 0], u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    const c = (p: number[], i: number, j: number) => [p[0] + r[0] * i * hw + u[0] * j * hh, p[1] + r[1] * i * hw + u[1] * j * hh, p[2] + r[2] * i * hw + u[2] * j * hh] as const;
    for (const [i0, j0, i1, j1] of [[1, -1, 1, 1], [1, 1, -1, 1], [-1, 1, -1, -1], [-1, -1, 1, -1]]) {
      const A = c(a, i0, j0), B = c(b, i0, j0), C = c(b, i1, j1), D = c(a, i1, j1);
      // whichever winding faces away from the bar's axis
      const mx = (A[0] + C[0]) / 2 - (a[0] + b[0]) / 2, my = (A[1] + C[1]) / 2 - (a[1] + b[1]) / 2, mz = (A[2] + C[2]) / 2 - (a[2] + b[2]) / 2;
      const e = [C[0] - A[0], C[1] - A[1], C[2] - A[2]], g = [D[0] - B[0], D[1] - B[1], D[2] - B[2]];
      const out = (e[1] * g[2] - e[2] * g[1]) * mx + (e[2] * g[0] - e[0] * g[2]) * my + (e[0] * g[1] - e[1] * g[0]) * mz > 0;
      if (out) this.quad(...A, ...B, ...C, ...D); else this.quad(...D, ...C, ...B, ...A);
    }
  }

  box(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number) {
    this.quad(x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1);
    this.quad(x1, y0, z0, x0, y0, z0, x0, y1, z0, x1, y1, z0);
    this.quad(x1, y0, z1, x1, y0, z0, x1, y1, z0, x1, y1, z1);
    this.quad(x0, y0, z0, x0, y0, z1, x0, y1, z1, x0, y1, z0);
    this.quad(x0, y1, z1, x1, y1, z1, x1, y1, z0, x0, y1, z0);
    this.quad(x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1);
  }

  /** The finished arrays, cut to size. */
  data(): MeshData {
    const n = this.nv, pos = this.pos.slice(0, n * 3);
    return { pos, nrm: this.nrm.slice(0, n * 4), col: this.col.slice(0, n * 4), base: this.standing ? this.base.slice(0, n) : undefined, idx: n < 65536 ? Uint16Array.from(this.idx.subarray(0, this.ni)) : this.idx.slice(0, this.ni), sphere: sphereOf(pos) };
  }
}
