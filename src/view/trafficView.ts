import * as THREE from 'three';
import type { TrafficBody, TrafficCar } from '../contracts';
import { BODIES, TRAFFIC } from '../sim/traffic';

/**
 * Greybox traffic: one InstancedMesh (one draw call) per body type. Paint, glass, wheels and lamps are a single
 * vertex-coloured mesh; the shader tints only the paint, lights the lamps and dithers cars in and out.
 */

// vertex `aPart`: x = takes the instance paint, y = lamp (0 none, 1 head, 2 tail)
const GLASS = 0x20272e, TRIM = 0x2b2e33, TYRE = 0x1b1c1e, HUB = 0x74787d, WHITE = 0xffffff, HEAD = 0xfff4d8, TAIL = 0x7a1512, BOX = 0xdedcd6;

class Builder {
  pos: number[] = []; col: number[] = []; part: number[] = []; lamp: number[] = [];
  private c = new THREE.Color();
  tri(a: number[], b: number[], c: number[], hex: number, paint: number, lamp = 0, centre?: number[]) {
    this.c.set(hex); // converts to linear
    for (const p of [a, b, c]) { this.pos.push(p[0], p[1], p[2]); this.col.push(this.c.r, this.c.g, this.c.b); this.part.push(paint, lamp); if (centre) this.lamp.push(p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]); else this.lamp.push(0, 0, 0); }
  }
  quad(a: number[], b: number[], c: number[], d: number[], hex: number, paint: number, lamp = 0, centre?: number[]) { this.tri(a, b, c, hex, paint, lamp, centre); this.tri(a, c, d, hex, paint, lamp, centre); }
  /**
   * Skin over cross-sections from front (-Z) to back. Each section: z, bottom y, top y, half width at bottom and top.
   * `top`/`side` colours; caps included. `colour(i)` lets the windscreen differ from the roof.
   */
  loft(sec: [z: number, y0: number, y1: number, w0: number, w1: number][], side: number, sidePaint: number, top: (i: number) => [number, number]) {
    const P = (s: typeof sec[number], r: number, up: boolean) => up ? [r * s[4], s[2], s[0]] : [r * s[3], s[1], s[0]];
    for (let i = 0; i + 1 < sec.length; i++) {
      const a = sec[i], b = sec[i + 1], [tc, tp] = top(i);
      this.quad(P(a, 1, false), P(a, 1, true), P(b, 1, true), P(b, 1, false), side, sidePaint);
      this.quad(P(b, -1, false), P(b, -1, true), P(a, -1, true), P(a, -1, false), side, sidePaint);
      this.quad(P(a, -1, true), P(b, -1, true), P(b, 1, true), P(a, 1, true), tc, tp);
      this.quad(P(a, 1, false), P(b, 1, false), P(b, -1, false), P(a, -1, false), TRIM, 0);
    }
    const f = sec[0], r = sec[sec.length - 1];
    this.quad(P(f, 1, false), P(f, -1, false), P(f, -1, true), P(f, 1, true), side, sidePaint);
    this.quad(P(r, -1, false), P(r, 1, false), P(r, 1, true), P(r, -1, true), side, sidePaint);
  }
  box(x: number, y: number, z: number, hw: number, hh: number, hl: number, hex: number, paint = 0) {
    const s = (a: number, b: number, c: number) => [x + a * hw, y + b * hh, z + c * hl];
    this.quad(s(1, -1, 1), s(1, -1, -1), s(1, 1, -1), s(1, 1, 1), hex, paint); this.quad(s(-1, -1, -1), s(-1, -1, 1), s(-1, 1, 1), s(-1, 1, -1), hex, paint);
    this.quad(s(-1, 1, 1), s(1, 1, 1), s(1, 1, -1), s(-1, 1, -1), hex, paint); this.quad(s(-1, -1, -1), s(1, -1, -1), s(1, -1, 1), s(-1, -1, 1), hex, paint);
    this.quad(s(-1, -1, 1), s(1, -1, 1), s(1, 1, 1), s(-1, 1, 1), hex, paint); this.quad(s(1, -1, -1), s(-1, -1, -1), s(-1, 1, -1), s(1, 1, -1), hex, paint);
  }
  wheel(x: number, z: number, r: number, w: number) {
    const n = 10, o = x > 0 ? 1 : -1, xo = x, xi = x - o * w;
    for (let i = 0; i < n; i++) {
      const a = i / n * Math.PI * 2, b = (i + 1) / n * Math.PI * 2, ca = Math.cos(a) * r, sa = Math.sin(a) * r, cb = Math.cos(b) * r, sb = Math.sin(b) * r;
      const A = [xo, r + sa, z + ca], B = [xo, r + sb, z + cb], C = [xi, r + sb, z + cb], D = [xi, r + sa, z + ca], k = 0.58;
      const a2 = [xo, r + sa * k, z + ca * k], b2 = [xo, r + sb * k, z + cb * k], hub = [xo - o * 0.02, r, z];
      if (o > 0) { this.quad(A, D, C, B, TYRE, 0); this.quad(a2, A, B, b2, TYRE, 0); this.tri(hub, a2, b2, HUB, 0); }
      else { this.quad(B, C, D, A, TYRE, 0); this.quad(b2, B, A, a2, TYRE, 0); this.tri(hub, b2, a2, HUB, 0); }
    }
  }
  /** Lamp quad on the front (z < 0) or back. The shader grows it with distance so that it never vanishes. */
  light(x: number, y: number, z: number, hw: number, hh: number, kind: 1 | 2) {
    const c = [x, y, z], hex = kind === 1 ? HEAD : TAIL, s = z > 0 ? 1 : -1;
    this.quad([x - s * hw, y - hh, z], [x + s * hw, y - hh, z], [x + s * hw, y + hh, z], [x - s * hw, y + hh, z], hex, 0, kind, c);
  }
  geometry() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    g.setAttribute('aPart', new THREE.Float32BufferAttribute(this.part, 2)); g.setAttribute('aLamp', new THREE.Float32BufferAttribute(this.lamp, 3));
    g.computeVertexNormals(); return g;
  }
}

function wheels(b: Builder, hw: number, zf: number, zr: number, r: number, w = 0.22) { for (const z of [zf, zr]) for (const s of [1, -1]) b.wheel(s * (hw + 0.045), z, r, w); }
function lamps(b: Builder, hw: number, hl: number, yh: number, yt: number, w = 0.2, h = 0.08) { for (const s of [1, -1]) { b.light(s * (hw - w - 0.07), yh, -hl - 0.012, w, h, 1); b.light(s * (hw - w - 0.05), yt, hl + 0.012, w, h * 1.1, 2); } }

function build(body: TrafficBody): THREE.BufferGeometry {
  const { hw, hl, h } = BODIES[body], b = new Builder(), paint = (): [number, number] => [WHITE, 1];
  // Cabins are glass all round with a painted roof panel: the dark band is what makes a box read as a car.
  const cabin = (z0: number, z1: number, z2: number, z3: number, y0: number, y1: number, w0: number, w1: number) => {
    b.loft([[z0, y0, y0 + 0.02, w0, w0], [z1, y0, y1, w0, w1], [z2, y0, y1, w0, w1], [z3, y0, y0 + 0.02, w0, w0]], GLASS, 0, () => [GLASS, 0]);
    b.box(0, y1 + 0.015, (z1 + z2) / 2, w1 + 0.01, 0.025, (z2 - z1) / 2 + 0.05, WHITE, 1);
  };
  if (body === 'sedan') {
    b.loft([[-hl, 0.34, 0.66, hw * 0.9, hw * 0.86], [-hl + 0.25, 0.24, 0.76, hw, hw * 0.93], [-0.85, 0.24, 0.9, hw, hw * 0.95], [1.45, 0.24, 0.94, hw, hw * 0.95], [hl - 0.12, 0.26, 0.92, hw, hw * 0.92], [hl, 0.36, 0.84, hw * 0.92, hw * 0.88]], WHITE, 1, paint);
    cabin(-1.0, -0.3, 0.9, 1.75, 0.9, h - 0.04, hw * 0.92, hw * 0.72);
    wheels(b, hw, -1.4, 1.38, 0.33); lamps(b, hw * 0.92, hl, 0.58, 0.74);
  } else if (body === 'suv') {
    b.loft([[-hl, 0.4, 0.86, hw * 0.92, hw * 0.88], [-hl + 0.2, 0.3, 1.0, hw, hw * 0.94], [-0.95, 0.3, 1.1, hw, hw * 0.96], [hl - 0.08, 0.3, 1.12, hw, hw * 0.96], [hl, 0.42, 1.06, hw * 0.94, hw * 0.92]], WHITE, 1, paint);
    cabin(-1.1, -0.55, 1.95, 2.28, 1.08, h - 0.04, hw * 0.94, hw * 0.8);
    wheels(b, hw, -1.48, 1.45, 0.38); lamps(b, hw * 0.94, hl, 0.76, 0.92, 0.18, 0.1);
  } else if (body === 'van') {
    b.loft([[-hl, 0.4, 0.9, hw * 0.92, hw * 0.88], [-hl + 0.18, 0.3, 1.02, hw, hw * 0.94], [-hl + 0.85, 0.3, 1.18, hw, hw * 0.95], [-1.2, 0.3, h - 0.06, hw, hw * 0.92], [hl - 0.06, 0.3, h, hw, hw * 0.92], [hl, 0.4, h - 0.05, hw * 0.96, hw * 0.9]], WHITE, 1, i => i === 2 ? [GLASS, 0] : [WHITE, 1]);
    for (const s of [1, -1]) b.box(s * hw * 0.955, 1.52, -1.05, 0.03, 0.26, 0.48, GLASS);
    b.box(0, 1.6, hl + 0.002, hw * 0.74, 0.26, 0.012, GLASS);
    wheels(b, hw, -1.75, 1.6, 0.37); lamps(b, hw * 0.94, hl, 0.72, 0.98, 0.14, 0.13);
  } else if (body === 'truck') {
    // cab, frame, then a plain cargo box
    b.loft([[-hl, 0.55, 1.35, hw * 0.92, hw * 0.88], [-hl + 0.15, 0.5, 1.5, hw * 0.96, hw * 0.9], [-hl + 0.6, 0.5, 2.35, hw * 0.96, hw * 0.84], [-hl + 1.75, 0.5, 2.4, hw * 0.96, hw * 0.84]], WHITE, 1, i => i === 1 ? [GLASS, 0] : [WHITE, 1]);
    for (const s of [1, -1]) b.box(s * hw * 0.92, 1.75, -hl + 1.05, 0.05, 0.27, 0.36, GLASS);
    b.box(0, 0.62, 0.6, hw * 0.6, 0.16, hl - 0.75, TRIM);
    b.box(0, (h + 0.95) / 2, 0.95, hw, (h - 0.95) / 2, hl - 0.95, BOX);
    b.box(0, 0.6, hl - 0.06, hw * 0.94, 0.07, 0.05, TRIM);
    wheels(b, hw * 0.98, -hl + 1.0, 2.35, 0.48, 0.3); lamps(b, hw * 0.94, hl, 0.85, 0.78, 0.17, 0.11);
  } else {
    b.loft([[-hl, 0.4, h - 0.2, hw * 0.94, hw * 0.9], [-hl + 0.15, 0.32, h - 0.05, hw, hw * 0.95], [hl - 0.1, 0.32, h - 0.05, hw, hw * 0.95], [hl, 0.42, h - 0.15, hw * 0.97, hw * 0.92]], WHITE, 1, paint);
    for (const s of [1, -1]) b.box(s * hw * 0.975, 1.95, 0.1, 0.03, 0.42, hl - 0.55, GLASS);
    b.box(0, 1.85, -hl + 0.02, hw * 0.86, 0.62, 0.06, GLASS); b.box(0, 2.1, hl - 0.02, hw * 0.7, 0.35, 0.04, GLASS);
    b.box(0, h + 0.05, 1.2, hw * 0.7, 0.12, 1.4, TRIM);
    wheels(b, hw, -hl + 2.3, hl - 2.4, 0.48, 0.3); lamps(b, hw * 0.94, hl, 0.7, 1.0, 0.18, 0.12);
  }
  return b.geometry();
}

interface Batch { mesh: THREE.InstancedMesh; state: THREE.InstancedBufferAttribute; n: number }

export class TrafficView {
  readonly group = new THREE.Group();
  private readonly batches = new Map<TrafficBody, Batch>();
  private readonly m = new THREE.Matrix4(); private readonly q = new THREE.Quaternion(); private readonly p = new THREE.Vector3(); private readonly one = new THREE.Vector3(1, 1, 1); private readonly c = new THREE.Color();

  constructor() {
    this.group.name = 'traffic';
    const mat = new THREE.MeshLambertMaterial({ vertexColors: true });
    mat.onBeforeCompile = s => {
      s.vertexShader = s.vertexShader
        .replace('#include <color_pars_vertex>', '#include <color_pars_vertex>\nattribute vec2 aPart; attribute vec3 aLamp; attribute vec2 aState; varying vec3 vLamp; varying float vFade;')
        .replace('#include <color_vertex>', `vColor = vec4( mix( color, color * instanceColor, aPart.x ), 1.0 ); vFade = aState.y;
          vLamp = aPart.y < 0.5 ? vec3( 0.0 ) : aPart.y < 1.5 ? vec3( 1.0, 0.93, 0.78 ) * 0.9 : mix( vec3( 0.10, 0.004, 0.0 ), vec3( 1.7, 0.0, 0.015 ), aState.x );`)
        .replace('#include <begin_vertex>', `#include <begin_vertex>
          if ( aPart.y > 0.5 ) { // keep lamps a couple of pixels wide far away: they tell which way a car is going
            float d = - ( modelViewMatrix * instanceMatrix * vec4( position, 1.0 ) ).z;
            transformed += aLamp * clamp( ( d - 45.0 ) / 70.0, 0.0, 2.4 ) * ( aPart.y > 1.5 ? 0.55 + aState.x * 0.6 : 0.8 ); transformed.z += sign( position.z ) * d * 0.0006;
          }`);
      s.fragmentShader = s.fragmentShader
        .replace('#include <color_pars_fragment>', '#include <color_pars_fragment>\nvarying vec3 vLamp; varying float vFade;')
        .replace('#include <color_fragment>', `#include <color_fragment>
          if ( vFade < 0.999 && fract( 52.9829189 * fract( dot( floor( gl_FragCoord.xy ), vec2( 0.06711056, 0.00583715 ) ) ) ) > vFade ) discard;
          totalEmissiveRadiance += vLamp;`);
    };
    const depth = new THREE.MeshDepthMaterial();   // not shared with plain meshes, or three re-derives its shader key on every switch
    for (const body of Object.keys(BODIES) as TrafficBody[]) {
      const g = build(body), mesh = new THREE.InstancedMesh(g, mat, TRAFFIC.pool), state = new THREE.InstancedBufferAttribute(new Float32Array(TRAFFIC.pool * 2), 2);
      state.setUsage(THREE.DynamicDrawUsage); g.setAttribute('aState', state); mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.setColorAt(0, this.c.set(0xffffff)); mesh.instanceColor!.setUsage(THREE.DynamicDrawUsage);
      mesh.count = 1; /* until the first update: lets the loading screen warm it up */ mesh.customDepthMaterial = depth; mesh.castShadow = true; mesh.receiveShadow = true; mesh.frustumCulled = false; mesh.name = `traffic ${body}`;
      this.batches.set(body, { mesh, state, n: 0 }); this.group.add(mesh);
    }
  }

  /** leftover = seconds since the last sim step, to extrapolate so that cars do not judder. */
  update(cars: readonly TrafficCar[], leftover: number): void {
    for (const b of this.batches.values()) b.n = 0;
    // Relative to a point nearby: far from the middle of the map 32-bit floats are too coarse for world coordinates
    const o = this.group.position, near = cars.find(c => c.active); if (near) o.set(Math.round(near.x / 512) * 512, 0, Math.round(near.z / 512) * 512);
    for (const c of cars) {
      if (!c.active) continue;
      const b = this.batches.get(c.body)!, i = b.n++, s = c as Partial<{ vx: number; vy: number; vz: number; fade: number }>;
      const vx = s.vx ?? -Math.sin(c.yaw) * c.speed, vz = s.vz ?? -Math.cos(c.yaw) * c.speed;
      this.p.set(c.x + vx * leftover - o.x, c.y + (s.vy ?? 0) * leftover, c.z + vz * leftover - o.z); this.q.set(c.quat.x, c.quat.y, c.quat.z, c.quat.w);
      b.mesh.setMatrixAt(i, this.m.compose(this.p, this.q, this.one)); b.mesh.setColorAt(i, this.c.set(c.color));
      b.state.setXY(i, c.braking ? 1 : 0, s.fade ?? 1);
    }
    for (const b of this.batches.values()) {
      b.mesh.count = b.n; b.mesh.visible = b.n > 0; if (!b.n) continue;
      this.upload(b.mesh.instanceMatrix, b.n); this.upload(b.mesh.instanceColor!, b.n); this.upload(b.state, b.n);
    }
  }
  /** Only send the part of the buffer that is in use. */
  private upload(a: THREE.InstancedBufferAttribute, n: number) { a.clearUpdateRanges(); a.addUpdateRange(0, n * a.itemSize); a.needsUpdate = true; }
}
