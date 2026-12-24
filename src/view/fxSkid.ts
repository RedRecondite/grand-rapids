import * as THREE from 'three';
import { FXU, ORIGIN } from './fxParticles';

const STRIDE = 8, VPS = 4, STEP = 0.4, LIFT = 0.022, LIFE = 26;

/** Rubber laid on the road: one ring buffer of quads shared by all four wheels. */
export class SkidMarks {
  readonly mesh: THREE.Mesh;
  private readonly data: Float32Array;
  private readonly buf: THREE.InterleavedBuffer;
  private head = 0; private last = -1e9;
  private dirtyFrom = 0; private dirty = 0;               // segments touched since the last upload
  private readonly rangeA = { start: 0, count: 0 }; private readonly rangeB = { start: 0, count: 0 };
  private readonly trail = Array.from({ length: 4 }, () => ({ on: false, x: 0, y: 0, z: 0, lx: 0, ly: 0, lz: 0, rx: 0, ry: 0, rz: 0, a: 0, has: false }));

  constructor(readonly segments = 4000) {
    const n = segments * VPS; this.data = new Float32Array(n * STRIDE);
    for (let i = 0; i < n; i++) this.data[i * STRIDE + 4] = -1e6;
    this.buf = new THREE.InterleavedBuffer(this.data, STRIDE); this.buf.setUsage(THREE.DynamicDrawUsage); this.buf.onUpload(() => { this.dirty = 0; });
    const idx = new Uint32Array(segments * 6);
    for (let i = 0; i < segments; i++) idx.set([i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 2, i * 4 + 1, i * 4 + 3], i * 6);
    const g = new THREE.BufferGeometry(); g.setIndex(new THREE.BufferAttribute(idx, 1)); g.setDrawRange(0, 0);
    g.setAttribute('position', new THREE.InterleavedBufferAttribute(this.buf, 3, 0)); g.setAttribute('aInfo', new THREE.InterleavedBufferAttribute(this.buf, 4, 3));
    this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4, uniforms: FXU,
      vertexShader: /* glsl */`
attribute vec4 aInfo; uniform float uTime; varying vec2 vS; varying float vDirt;
void main() { vec4 mv = modelViewMatrix * vec4(position, 1.); float age = uTime - aInfo.y;
  vS = vec2(aInfo.z, aInfo.x * (1. - smoothstep(${(LIFE * 0.6).toFixed(1)}, ${LIFE.toFixed(1)}, age)) * smoothstep(260., 120., -mv.z)); vDirt = aInfo.w; gl_Position = projectionMatrix * mv; }`,
      fragmentShader: /* glsl */`
varying vec2 vS; varying float vDirt;
void main() { float e = 1. - pow(abs(vS.x), 4.), a = vS.y * e * (.82 + .18 * cos(vS.x * 14.)); if (a < .01) discard;
  gl_FragColor = vec4(mix(vec3(.012, .012, .014), vec3(.09, .065, .04), vDirt), a);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`,
    }));
    this.mesh.frustumCulled = false; this.mesh.renderOrder = 1;   // hidden by the first flush; until then it can be warmed up
  }

  /** Call every frame for each wheel. strength <= 0 lifts the pen. (nx,ny,nz) = ground normal. */
  wheel(i: number, x: number, y: number, z: number, nx: number, ny: number, nz: number, strength: number, width: number, dirt: number): void {
    const t = this.trail[i];
    if (strength <= 0) { t.on = false; return; }
    if (!t.on) { t.on = true; t.has = false; t.x = x; t.y = y; t.z = z; t.a = 0; return; }
    const dx = x - t.x, dy = y - t.y, dz = z - t.z, d = Math.hypot(dx, dy, dz);
    if (d < STEP) return; if (d > 9) { t.on = false; return; }        // teleported
    // edge direction = travel x normal
    let sx = dy * nz - dz * ny, sy = dz * nx - dx * nz, sz = dx * ny - dy * nx; const l = (Math.hypot(sx, sy, sz) || 1) / (width / 2); sx /= l; sy /= l; sz /= l;
    const ox = nx * LIFT, oy = ny * LIFT, oz = nz * LIFT;
    if (!t.has) { t.lx = t.x - sx + ox; t.ly = t.y - sy + oy; t.lz = t.z - sz + oz; t.rx = t.x + sx + ox; t.ry = t.y + sy + oy; t.rz = t.z + sz + oz; t.has = true; }
    const lx = x - sx + ox, ly = y - sy + oy, lz = z - sz + oz, rx = x + sx + ox, ry = y + sy + oy, rz = z + sz + oz;
    const o = this.head * VPS * STRIDE;
    this.vert(o, t.lx, t.ly, t.lz, t.a, -1, dirt); this.vert(o + STRIDE, t.rx, t.ry, t.rz, t.a, 1, dirt);
    this.vert(o + STRIDE * 2, lx, ly, lz, strength, -1, dirt); this.vert(o + STRIDE * 3, rx, ry, rz, strength, 1, dirt);
    if (this.dirty === 0) this.dirtyFrom = this.head;
    this.dirty = Math.min(this.segments, this.dirty + 1); this.head = (this.head + 1) % this.segments; this.last = FXU.uTime.value;
    const dr = this.mesh.geometry.drawRange; if (dr.count < this.segments * 6) dr.count += 6;
    t.x = x; t.y = y; t.z = z; t.lx = lx; t.ly = ly; t.lz = lz; t.rx = rx; t.ry = ry; t.rz = rz; t.a = strength;
  }
  private vert(o: number, x: number, y: number, z: number, a: number, u: number, dirt: number) {
    const d = this.data; d[o] = x - ORIGIN.x; d[o + 1] = y; d[o + 2] = z - ORIGIN.z; d[o + 3] = a; d[o + 4] = FXU.uTime.value; d[o + 5] = u; d[o + 6] = dirt;
  }
  /** The origin moves by (dx,dz). */
  shift(dx: number, dz: number): void { for (let o = 0; o < this.data.length; o += STRIDE) { this.data[o] -= dx; this.data[o + 2] -= dz; } this.dirtyFrom = this.head; this.dirty = this.segments; }
  lift(): void { for (let i = 0; i < 4; i++) this.trail[i].on = false; }

  flush(): void {
    this.mesh.visible = FXU.uTime.value - this.last < LIFE;
    if (this.dirty === 0) return;
    const S = VPS * STRIDE, end = this.dirtyFrom + this.dirty, r = this.buf.updateRanges; r.length = 0;
    this.rangeA.start = this.dirtyFrom * S; this.rangeA.count = (Math.min(end, this.segments) - this.dirtyFrom) * S; r.push(this.rangeA);
    if (end > this.segments) { this.rangeB.start = 0; this.rangeB.count = (end - this.segments) * S; r.push(this.rangeB); }
    this.buf.needsUpdate = true;
  }
}
