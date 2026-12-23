/** Growable vertex/index buffers for merging thousands of small pieces into one draw call. */
import * as THREE from 'three';

type RGB = readonly [number, number, number];
export const rgb = (hex: number, k = 1): RGB => [Math.min(255, (hex >> 16 & 255) * k), Math.min(255, (hex >> 8 & 255) * k), Math.min(255, (hex & 255) * k)];

export class MeshBuf {
  nv = 0; ni = 0;
  private pos = new Float32Array(3 * 256);
  private nrm = new Int16Array(4 * 256);
  private col = new Uint8Array(4 * 256);
  private base = new Float32Array(256);
  private idx = new Uint32Array(768);
  /** Applied to every following vertex: colour, style code, and the height that storeys are counted from. */
  private r = 255; private g = 255; private b = 255; private style = 0; private h0 = 0;

  constructor(private readonly hasBase = false) {}

  paint(c: RGB, style: number, base = 0) { this.r = c[0]; this.g = c[1]; this.b = c[2]; this.style = style; this.h0 = base; return this; }

  vert(x: number, y: number, z: number, nx: number, ny: number, nz: number): number {
    const v = this.nv++;
    if (v * 3 >= this.pos.length) {
      const grow = <T extends Float32Array | Int16Array | Uint8Array>(a: T): T => { const n = new (a.constructor as any)(a.length * 2); n.set(a); return n; };
      this.pos = grow(this.pos); this.nrm = grow(this.nrm); this.col = grow(this.col); if (this.hasBase) this.base = grow(this.base);
    }
    this.pos[v * 3] = x; this.pos[v * 3 + 1] = y; this.pos[v * 3 + 2] = z;
    this.nrm[v * 4] = nx * 32767; this.nrm[v * 4 + 1] = ny * 32767; this.nrm[v * 4 + 2] = nz * 32767;
    this.col[v * 4] = this.r; this.col[v * 4 + 1] = this.g; this.col[v * 4 + 2] = this.b; this.col[v * 4 + 3] = this.style;
    if (this.hasBase) this.base[v] = this.h0;
    return v;
  }

  tri(a: number, b: number, c: number) {
    if (this.ni + 3 > this.idx.length) { const n = new Uint32Array(this.idx.length * 2); n.set(this.idx); this.idx = n; }
    this.idx[this.ni++] = a; this.idx[this.ni++] = b; this.idx[this.ni++] = c;
  }

  /** Flat quad from four corners, counter-clockwise seen from its front. */
  quad(ax: number, ay: number, az: number, bx: number, by: number, bz: number, cx: number, cy: number, cz: number, dx: number, dy: number, dz: number) {
    const ux = cx - ax, uy = cy - ay, uz = cz - az, vx = dx - bx, vy = dy - by, vz = dz - bz;
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    const a = this.vert(ax, ay, az, nx, ny, nz), b = this.vert(bx, by, bz, nx, ny, nz), c = this.vert(cx, cy, cz, nx, ny, nz), d = this.vert(dx, dy, dz, nx, ny, nz);
    this.tri(a, b, c); this.tri(a, c, d);
  }

  /** Beam with a rectangular section along a→b (heights are its top at each end), closed on all sides. `shift` moves it to the right of travel. */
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

  box(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number) {
    this.quad(x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1);
    this.quad(x1, y0, z0, x0, y0, z0, x0, y1, z0, x1, y1, z0);
    this.quad(x1, y0, z1, x1, y0, z0, x1, y1, z0, x1, y1, z1);
    this.quad(x0, y0, z0, x0, y0, z1, x0, y1, z1, x0, y1, z0);
    this.quad(x0, y1, z1, x1, y1, z1, x1, y1, z0, x0, y1, z0);
    this.quad(x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1);
  }

  geometry(): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry(), n = this.nv;
    g.setAttribute('position', new THREE.BufferAttribute(this.pos.slice(0, n * 3), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(this.nrm.slice(0, n * 4), 4, true));
    g.setAttribute('aCol', new THREE.BufferAttribute(this.col.slice(0, n * 4), 4, true));
    if (this.hasBase) g.setAttribute('aBase', new THREE.BufferAttribute(this.base.slice(0, n), 1));
    g.setIndex(new THREE.BufferAttribute(n < 65536 ? Uint16Array.from(this.idx.subarray(0, this.ni)) : this.idx.slice(0, this.ni), 1));
    g.computeBoundingSphere();
    return g;
  }
}
