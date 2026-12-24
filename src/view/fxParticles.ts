/**
 * Stateless particle pools. Spawning writes one instance record into a ring buffer; the vertex shader works out where
 * the particle is from its age. So live particles cost the CPU nothing and nothing is allocated per frame.
 */
import * as THREE from 'three';

const STRIDE = 20;
/** Metres after which the speed streaks repeat. */
const WRAP = 34;

/**
 * Positions in the buffers are relative to this point, which follows the player in big steps: at the county line, 40 km from the
 * middle of the map, a 32-bit float only resolves 4 mm and everything would shiver.
 */
export const ORIGIN = { x: 0, z: 0 };
/** Where the origin should be for a player here, or null while the present one will do. In whole streak boxes, so that they do not jump. */
export function newOrigin(x: number, z: number) { return Math.abs(x - ORIGIN.x) + Math.abs(z - ORIGIN.z) > 1500 ? { x: Math.round(x / WRAP) * WRAP, z: Math.round(z / WRAP) * WRAP } : null; }

/** Shared by every FX material. Mutated in place once per frame. */
export const FXU = {
  uTime: { value: 0 },
  uWind: { value: new THREE.Vector3(1.4, 0.25, 0.6) },
  /** velocity of the camera (≈ the car): sparks smear by how fast they move across the picture */ uCamVel: { value: new THREE.Vector3() },
};

/** Set the fields, then call pool.spawn(). One shared record avoids allocating. */
export const S = {
  x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, /** seconds ago it was born */ age: 0, life: 1, size0: 1, size1: 1, ground: 0,
  r: 1, g: 1, b: 1, a: 1, gravity: 0, drag: 0, spin: 0,
};

const ATTR = /* glsl */`
attribute vec4 iA; // origin, birth
attribute vec4 iB; // velocity, life
attribute vec4 iC; // size0, size1, seed, ground height
attribute vec4 iD; // colour, alpha
attribute vec3 iE; // gravity, drag, spin
uniform float uTime;
float expo(float k, float t) { return k > .001 ? (1. - exp(-k * t)) / k : t; }
// Falls under gravity, bounces once, then lies still. Closed form, so it works at any age.
vec3 ballistic(float t, out vec3 vel, out float rest) {
  float g = iE.x, k = iE.y; vec3 p = iA.xyz + iB.xyz * expo(k, t); vel = iB.xyz * exp(-k * t); rest = 0.;
  float root = sqrt(max(iB.y * iB.y + 2. * g * max(iA.y - iC.w, 0.), 0.)), t1 = (iB.y + root) / g;
  if (t < t1) { p.y = iA.y + iB.y * t - .5 * g * t * t; vel.y = iB.y - g * t; }
  else { float vb = root * .36, tt = t - t1, t2 = 2. * vb / g;
    if (tt < t2) { p.y = iC.w + vb * tt - .5 * g * tt * tt; vel.y = vb - g * tt; } else { p.y = iC.w; vel.y = 0.; rest = tt - t2; } }
  return p;
}
`;
const OUT = '#include <tonemapping_fragment>\n#include <colorspace_fragment>';
/** Additive layers skip the sRGB encode: on the direct-to-canvas path encoding before blending would blow them out. */
export const OUT_ADD = '#include <tonemapping_fragment>';
const DEAD = 'gl_Position = vec4(2., 2., 2., 1.); return;';

export class Pool {
  readonly mesh: THREE.Mesh;
  private readonly buf: THREE.InstancedInterleavedBuffer;
  private readonly data: Float32Array;
  private readonly geo: THREE.InstancedBufferGeometry;
  private head = 0; private dirty = 0; private lastDeath = -1;
  private readonly rangeA = { start: 0, count: 0 }; private readonly rangeB = { start: 0, count: 0 };

  constructor(readonly capacity: number, base: THREE.BufferGeometry, material: THREE.ShaderMaterial, order: number) {
    this.data = new Float32Array(capacity * STRIDE); this.data.fill(-1e6);
    for (let i = 0; i < capacity; i++) this.data[i * STRIDE + 7] = 0;
    this.buf = new THREE.InstancedInterleavedBuffer(this.data, STRIDE); this.buf.setUsage(THREE.DynamicDrawUsage);
    this.buf.onUpload(() => { this.dirty = 0; });
    const g = this.geo = new THREE.InstancedBufferGeometry(); g.index = base.index; for (const k in base.attributes) g.setAttribute(k, base.attributes[k]);
    g.setAttribute('iA', new THREE.InterleavedBufferAttribute(this.buf, 4, 0)); g.setAttribute('iB', new THREE.InterleavedBufferAttribute(this.buf, 4, 4));
    g.setAttribute('iC', new THREE.InterleavedBufferAttribute(this.buf, 4, 8)); g.setAttribute('iD', new THREE.InterleavedBufferAttribute(this.buf, 4, 12));
    g.setAttribute('iE', new THREE.InterleavedBufferAttribute(this.buf, 3, 16)); g.instanceCount = 1;
    // Visible with one dead particle until the first flush: the warm-up draw behind the loading screen then compiles the
    // shader and uploads the buffers, instead of the first crash doing it mid-drive.
    this.mesh = new THREE.Mesh(g, material); this.mesh.frustumCulled = false; this.mesh.renderOrder = order;
  }

  spawn(): void {
    const d = this.data, o = this.head * STRIDE, birth = FXU.uTime.value - S.age;
    d[o] = S.x - ORIGIN.x; d[o + 1] = S.y; d[o + 2] = S.z - ORIGIN.z; d[o + 3] = birth; d[o + 4] = S.vx; d[o + 5] = S.vy; d[o + 6] = S.vz; d[o + 7] = S.life;
    d[o + 8] = S.size0; d[o + 9] = S.size1; d[o + 10] = Math.random(); d[o + 11] = S.ground; d[o + 12] = S.r; d[o + 13] = S.g; d[o + 14] = S.b; d[o + 15] = S.a;
    d[o + 16] = S.gravity; d[o + 17] = S.drag; d[o + 18] = S.spin;
    this.head = (this.head + 1) % this.capacity; this.dirty = Math.min(this.capacity, this.dirty + 1);
    if (this.geo.instanceCount < this.capacity) this.geo.instanceCount++;
    this.lastDeath = Math.max(this.lastDeath, birth + S.life);
  }

  /** Queue the upload of what was spawned and skip the draw when everything has died. */
  flush(): void {
    this.mesh.visible = FXU.uTime.value < this.lastDeath;
    if (!this.mesh.visible) { this.geo.instanceCount = 0; if (this.dirty === 0) this.head = 0; }
    if (this.dirty === 0) return;
    const from = this.head - this.dirty, r = this.buf.updateRanges; r.length = 0;
    if (from >= 0) { this.rangeA.start = from * STRIDE; this.rangeA.count = this.dirty * STRIDE; r.push(this.rangeA); }
    else {
      this.rangeA.start = 0; this.rangeA.count = this.head * STRIDE; if (this.head > 0) r.push(this.rangeA);
      this.rangeB.start = (from + this.capacity) * STRIDE; this.rangeB.count = -from * STRIDE; r.push(this.rangeB);
    }
    this.buf.needsUpdate = true;
  }

  /** The origin moves by (dx,dz). */
  shift(dx: number, dz: number): void { for (let o = 0; o < this.data.length; o += STRIDE) { this.data[o] -= dx; this.data[o + 2] -= dz; } this.dirty = this.capacity; }

  clear(): void { this.lastDeath = -1; }
}

const quad = () => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); return g; };

/** Eight-sided billboard round the visible part of a puff: a square would spend 30 % of its pixels on nothing. */
const octagon = (r: number) => { const g = new THREE.BufferGeometry(), p: number[] = []; for (let i = 0; i < 8; i++) { const a = (i + 0.5) / 4 * Math.PI, k = r / Math.cos(Math.PI / 8); p.push(Math.cos(a) * k, Math.sin(a) * k, 0); } g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.setIndex([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 6, 0, 6, 7]); return g; };

/** Soft puffs: tyre smoke, dust, spray. */
export function smokePool(capacity: number, atlas: THREE.Texture): Pool {
  return new Pool(capacity, octagon(0.9), new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, uniforms: { ...FXU, uMap: { value: atlas } },
    vertexShader: ATTR + /* glsl */`
uniform vec3 uWind; varying vec2 vUv; varying vec4 vCol; varying float vH;
void main() {
  float t = uTime - iA.w, f = t / iB.w; if (t < 0. || f >= 1.) { ${DEAD} }
  float d = expo(iE.y, t), w = iE.y > .001 ? 1. : 0.;
  vec3 p = iA.xyz + (iB.xyz - uWind * w) * d + uWind * w * t; p.y -= .5 * iE.x * t * t;
  float size = mix(iC.x, iC.y, 1. - (1. - f) * (1. - f));
  float an = iC.z * 6.283 + iE.z * t * (iC.z > .5 ? 1. : -1.), c = cos(an), s = sin(an);
  vec2 q = mat2(c, s, -s, c) * position.xy * size;
  // world-space billboard, so we know each corner's height and can fade it into the road instead of slicing it
  vec3 right = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]), up = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
  vec3 wp = p + right * q.x + up * q.y; vH = (wp.y - iC.w) / max(.12, size * .35);
  vec4 mv = modelViewMatrix * vec4(p, 1.);
  float a = iD.w * smoothstep(0., .1, f) * pow(1. - f, 1.4) * smoothstep(1.8, 4.6, -mv.z) - .012;      // puffs at the lens and nearly dead ones cost the most and show the least
  if (a < .002) { ${DEAD} }
  vCol = vec4(iD.rgb, a);
  float v = floor(fract(iC.z * 7.31) * 4.); vUv = (position.xy * .485 + .5 + vec2(mod(v, 2.), floor(v / 2.))) * .5;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(wp, 1.);
}`,
    fragmentShader: /* glsl */`
uniform sampler2D uMap; varying vec2 vUv; varying vec4 vCol; varying float vH;
void main() {
  vec4 t = texture2D(uMap, vUv); float a = vCol.a * t.r * smoothstep(0., 1., vH); if (a < .003) discard;
  gl_FragColor = vec4(vCol.rgb * (.66 + .5 * t.g), a);
  ${OUT}
}`,
  }), 20);
}

/** Hot streaks: wall sparks, landing sparks. Stretched along their motion relative to the camera. */
export function sparkPool(capacity: number): Pool {
  return new Pool(capacity, quad(), new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: FXU,
    vertexShader: ATTR + /* glsl */`
uniform vec3 uCamVel; varying vec2 vQ; varying vec3 vCol;
void main() {
  float t = uTime - iA.w, f = t / iB.w; if (t < 0. || f >= 1.) { ${DEAD} }
  vec3 vel; float rest; vec3 p = ballistic(t, vel, rest);
  vec3 tail = p - (mix(vel, vel - uCamVel, .45)) * .03;
  vec4 a = modelViewMatrix * vec4(p, 1.), b = modelViewMatrix * vec4(tail, 1.); if (a.z > -.6 || b.z > -.6) { ${DEAD} }
  vec2 dir = b.xy / -b.z - a.xy / -a.z; float l = length(dir); dir = l > 1e-5 ? dir / l : vec2(1., 0.);
  float w = iC.x * (1. - f * .6) + .0011 * -a.z;                 // keep at least about a pixel wide far away
  vec4 mv = position.x < 0. ? a : b; mv.xy += (dir * position.x + vec2(-dir.y, dir.x) * position.y) * w;
  vQ = position.xy; float heat = 1. - f;
  vCol = iD.rgb * mix(vec3(1., .24, .03), vec3(1., .74, .3), heat * heat) * iD.w * smoothstep(0., .35, heat);
  gl_Position = projectionMatrix * mv;
}`,
    fragmentShader: /* glsl */`
varying vec2 vQ; varying vec3 vCol;
void main() {
  float e = 1. - vQ.y * vQ.y, head = smoothstep(1., -.9, vQ.x) * smoothstep(-1., -.8, vQ.x);
  gl_FragColor = vec4(vCol * e * e * (.25 + head), 1.);
  ${OUT_ADD}
}`,
  }), 24);
}

/** Lit solid bits: body panels, glass, turf. Tumble, bounce once, shrink away. */
export function chunkPool(capacity: number): Pool {
  const g = new THREE.BoxGeometry(1, 0.32, 0.7).toNonIndexed(), p = g.getAttribute('position') as THREE.BufferAttribute;
  // knock the box about so it reads as a torn shard
  for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i), z = p.getZ(i); p.setXYZ(i, x * (z > 0 ? 0.55 : 1) + y * 0.4, y * (x > 0 ? 0.5 : 1.2), z + x * 0.25); }
  g.computeVertexNormals(); g.deleteAttribute('uv');
  return new Pool(capacity, g, new THREE.ShaderMaterial({
    uniforms: FXU,
    vertexShader: ATTR + /* glsl */`
varying vec3 vCol;
void main() {
  float t = uTime - iA.w, f = t / iB.w; if (t < 0. || f >= 1.) { ${DEAD} }
  vec3 vel; float rest; vec3 p = ballistic(t, vel, rest);
  float s = iC.z, an = s * 40. + iE.z * (t - rest);
  vec3 ax = normalize(vec3(sin(s * 91.), cos(s * 57.), sin(s * 33. + 1.)));
  float c = cos(an), n = sin(an); vec3 q = position * iC.x * (1. - smoothstep(.75, 1., f));
  vec3 r = q * c + cross(ax, q) * n + ax * dot(ax, q) * (1. - c), N = normal * c + cross(ax, normal) * n + ax * dot(ax, normal) * (1. - c);
  vCol = iD.rgb * (.42 + .3 * N.y + .55 * max(dot(N, normalize(vec3(.45, .7, .4))), 0.));
  p.y += iC.x * .16; gl_Position = projectionMatrix * modelViewMatrix * vec4(p + r, 1.);
}`,
    fragmentShader: `varying vec3 vCol; void main() { gl_FragColor = vec4(vCol, 1.); ${OUT} }`.replace(/; #/g, ';\n#').replace(/> }/, '>\n}'),
  }), 0);
}

/** Speed streaks: motes fixed in the world that the camera rushes past. Wraps a small seed set round the camera. */
export class Streaks {
  readonly mesh: THREE.Mesh;
  private readonly u = { uVel: { value: new THREE.Vector3() }, uCam: { value: new THREE.Vector3() }, uFwd: { value: new THREE.Vector3() }, uAmt: { value: 0 }, uTint: { value: new THREE.Color(1, 1, 1) } };
  constructor(count = 110) {
    const g = new THREE.InstancedBufferGeometry(), q = quad(); g.index = q.index; g.setAttribute('position', q.attributes.position);
    const s = new Float32Array(count * 4); for (let i = 0; i < s.length; i++) s[i] = Math.random();
    g.setAttribute('seed', new THREE.InstancedBufferAttribute(s, 4)); g.instanceCount = count;
    this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: this.u,
      vertexShader: /* glsl */`
attribute vec4 seed; uniform vec3 uVel, uCam, uFwd; uniform float uAmt; varying vec2 vQ; varying float vA;
void main() {
  vec3 box = vec3(${WRAP}., 13., ${WRAP}.), c = uCam + uFwd * 15. + vec3(0., 4.4, 0.);
  vec3 p = c + (fract(seed.xyz - c / box) - .5) * box;
  vec3 d = normalize(uVel), rel = p - uCam; float ahead = dot(rel, uFwd);
  float off = length(rel - uFwd * ahead);                        // distance from the line of sight
  vA = uAmt * smoothstep(2.2, 4.5, off) * smoothstep(17., 11., abs(dot(p - c, vec3(1., 0., 0.)))) * smoothstep(17., 11., abs(p.z - c.z)) * smoothstep(1.5, 5., ahead) * (.4 + .6 * seed.w);
  if (vA < .004) { ${DEAD} }
  vec3 side = normalize(cross(d, rel)); float len = length(uVel) * .024 * (.6 + seed.w);
  p += d * position.x * len + side * position.y * (.004 + .0021 * length(rel));
  vQ = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.);
}`,
      fragmentShader: /* glsl */`
uniform vec3 uTint; varying vec2 vQ; varying float vA;
void main() { float e = (1. - vQ.y * vQ.y) * (1. - vQ.x * vQ.x); gl_FragColor = vec4(uTint * vA * e, 1.);
  ${OUT_ADD}
}`,
    }));
    this.mesh.frustumCulled = false; this.mesh.renderOrder = 25;   // hidden by the first update; until then it can be warmed up
  }
  update(amount: number, boost: number, vx: number, vy: number, vz: number, camera: THREE.Camera): void {
    this.mesh.visible = amount > 0.01; if (!this.mesh.visible) return;
    const u = this.u; u.uAmt.value = amount; u.uVel.value.set(vx, vy, vz); u.uCam.value.setFromMatrixPosition(camera.matrixWorld); u.uCam.value.x -= ORIGIN.x; u.uCam.value.z -= ORIGIN.z;
    camera.getWorldDirection(u.uFwd.value); u.uTint.value.setRGB(1 - 0.35 * boost, 1 - 0.08 * boost, 1);
  }
}
