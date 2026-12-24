/**
 * Ramps, smash gates and billboards. One draw call each for: ramps, markers, gate planks, posts, panels, shards.
 * Reads StuntSystem.gatesDown / billboardsDown rather than events, so a reset or a late start always looks right.
 */
import * as THREE from 'three';
import { CAR, type Frame, type StuntLayout, type V3, type WorldSim } from '../contracts';
import { clamp, mulberry32, smoothstep } from '../core/math';
import { GATE_HEIGHT, type Ramp, type StuntSystem } from '../sim/stunts';
import { PAL } from './palette';

const DEBRIS_LIFE = 3, DEBRIS_GRAVITY = 15;
const PLANK_ROWS = 3, PLANK_LEN = 1.5, PLANK_H = 0.24;
const SHARD_X = 5, SHARD_Y = 4, SHARDS = SHARD_X * SHARD_Y * 2, SHARD_BURSTS = 4;

const M = new THREE.Matrix4(), P = new THREE.Vector3(), Q = new THREE.Quaternion(), S = new THREE.Vector3(), DQ = new THREE.Quaternion(), UP = new THREE.Vector3(0, 1, 0);
const NONE = new THREE.Matrix4().makeScale(0, 0, 0);
const hit = { y: 0, nx: 0, ny: 1, nz: 0, surface: 0 };
/** Not shared with plain meshes, or three re-derives its shader key on every switch between the two. */
const INSTANCED_DEPTH = new THREE.MeshDepthMaterial();

export class StuntsView {
  readonly group = new THREE.Group();
  private rampMesh?: THREE.Mesh; private posts?: THREE.InstancedMesh;
  private markers?: THREE.InstancedMesh; private markerY: number[] = [];
  private planks?: Debris; private plankOwner: number[] = [];   // first plank of each gate, plus the end
  private panels?: THREE.InstancedMesh; private shards?: Debris;
  private uvRect?: THREE.InstancedBufferAttribute; private nextBurst = 0;
  private gateWas: boolean[] = []; private boardWas: boolean[] = [];
  private built = 0; private settled = -1; private lastTime = 0; private backlog = 0; private clock = 0;
  private readonly rnd = mulberry32(99);

  constructor(private readonly layout: StuntLayout) { this.group.name = 'stunts'; }

  /** Optional: builds the meshes now instead of on the first frame, so that the loading screen can warm them up. */
  prepare(sys: StuntSystem): void { if (!this.built) this.build(sys); }

  update(frame: Frame, sys: StuntSystem): void {
    // Shards are drawn (shrunk to nothing) on the first frame: compiling their shader when the first billboard breaks would stutter.
    if (!this.built) this.build(sys); else if (this.built === 1) { this.built = 2; this.shards?.settle(); }
    if (this.settled !== sys.settled) this.place(sys);
    // Follow sim time (so hit-stop and slow motion apply) but paced by the frame, which hides the 120 Hz steps.
    this.backlog = clamp(this.backlog + frame.time - this.lastTime, 0, 0.1); this.lastTime = frame.time;
    const dt = Math.min(frame.dt, this.backlog); this.backlog -= dt; this.clock += dt;

    for (let i = 0; i < this.gateWas.length; i++) if (sys.gatesDown[i] !== this.gateWas[i]) {
      this.gateWas[i] = sys.gatesDown[i];
      if (sys.gatesDown[i]) this.burstGate(i, frame.car.pos, frame.car.vel); else this.standGate(i, sys);
    }
    for (let i = 0; i < this.boardWas.length; i++) if (sys.billboardsDown[i] !== this.boardWas[i]) {
      this.boardWas[i] = sys.billboardsDown[i];
      if (sys.billboardsDown[i]) this.burstBoard(i, sys, frame.car.pos, frame.car.vel);
      this.panels!.setMatrixAt(i, sys.billboardsDown[i] ? NONE : this.panelMatrix(i, sys)); this.panels!.instanceMatrix.needsUpdate = true;
    }
    this.planks?.update(dt, sys.world); this.shards?.update(dt, sys.world);
    this.updateMarkers(sys, frame.car.pos);
  }

  // ── building ──

  private build(sys: StuntSystem) {
    this.built = 1;
    const { ramps, gates, billboards } = this.layout;
    if (ramps.length) {
      this.rampMesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshLambertMaterial({ map: rampTexture(), vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -6, polygonOffsetUnits: -6 }));
      this.rampMesh.castShadow = this.rampMesh.receiveShadow = true; this.rampMesh.renderOrder = 1;
      this.markers = new THREE.InstancedMesh(markerGeometry(), new THREE.MeshBasicMaterial({ color: PAL.ramp, vertexColors: true, transparent: true, opacity: 0.82, depthWrite: false, fog: false, side: THREE.DoubleSide }), ramps.length);
      this.markers.frustumCulled = false; this.markers.renderOrder = 5;
      this.group.add(this.rampMesh, this.markers);
    }
    if (gates.length) {
      const counts = gates.map(g => Math.max(2, Math.round(g.width / PLANK_LEN)) * PLANK_ROWS);
      this.plankOwner = [0]; for (const c of counts) this.plankOwner.push(this.plankOwner[this.plankOwner.length - 1] + c);
      const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), lit(stripeTexture(), 0.3), this.plankOwner[gates.length]);
      this.planks = new Debris(mesh, 0.12); this.group.add(mesh); this.gateWas = gates.map(() => false);
    }
    if (billboards.length) {
      const tex = boardTexture(), geo = new THREE.BoxGeometry(1, 1, 1), face = lit(tex, 0.4);
      // edges use a sliver of the red border, so one material and one draw call do for all six sides
      const uv = geo.getAttribute('uv') as THREE.BufferAttribute; for (let v = 0; v < 16; v++) uv.setXY(v, 0.004, 0.5);
      this.panels = new THREE.InstancedMesh(geo, face, billboards.length); this.panels.castShadow = true; this.panels.customDepthMaterial = INSTANCED_DEPTH; this.boardWas = billboards.map(() => false);
      const shardMat = lit(tex, 0.4); shardMat.side = THREE.DoubleSide;
      shardMat.onBeforeCompile = s => { s.vertexShader = 'attribute vec4 uvRect;\n' + s.vertexShader.replace('#include <uv_vertex>', '#include <uv_vertex>\n vMapUv = vEmissiveMapUv = uvRect.xy + uvRect.zw * uv;'); };
      const mesh = new THREE.InstancedMesh(shardGeometry(), shardMat, SHARDS * SHARD_BURSTS);
      this.uvRect = new THREE.InstancedBufferAttribute(new Float32Array(SHARDS * SHARD_BURSTS * 4), 4); mesh.geometry.setAttribute('uvRect', this.uvRect);
      this.shards = new Debris(mesh, 0.05, true);
      this.group.add(this.panels, mesh);
    }
    if (gates.length + billboards.length) {
      this.posts = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0), new THREE.MeshLambertMaterial({ color: 0x5b5f66 }), (gates.length + billboards.length) * 2);
      this.posts.castShadow = true; this.posts.customDepthMaterial = INSTANCED_DEPTH; this.group.add(this.posts);
    }
    this.place(sys);
  }

  /** Puts everything at the height of its ground, which only the system knows. Again whenever more ground has been loaded. */
  private place(sys: StuntSystem) {
    this.settled = sys.settled;
    const { ramps, gates, billboards } = this.layout;
    if (ramps.length) {
      this.rampMesh!.geometry.dispose(); this.rampMesh!.geometry = rampGeometry(sys.world.ramps.filter(r => r.ready));
      this.markerY = sys.world.ramps.map(r => r.surface(r.def.x + r.fx * r.def.length * 0.99, r.def.z + r.fz * r.def.length * 0.99, hit));
    }
    let n = 0; const post = (d: { x: number; z: number; yaw: number; width: number }, out: number, y: number, h: number, w: number) => { for (const s of [-1, 1]) this.posts!.setMatrixAt(n++, postMatrix(d, s * (d.width / 2 + out), y, h, w, 0)); };
    gates.forEach((g, i) => { if (!this.gateWas[i]) this.standGate(i, sys); post(g, 0.1, sys.gateY[i], GATE_HEIGHT + 0.15, 0.2); });
    billboards.forEach((b, i) => { if (!this.boardWas[i]) this.panels!.setMatrixAt(i, this.panelMatrix(i, sys)); post(b, 0.14, sys.billboardY[i], b.bottom + b.height + 0.3, 0.28); });
    for (const m of [this.posts, this.panels]) if (m) { m.instanceMatrix.needsUpdate = true; m.computeBoundingSphere(); }
  }

  private panelMatrix(i: number, sys: StuntSystem) {
    const b = this.layout.billboards[i];
    return M.compose(P.set(b.x, sys.billboardY[i] + b.bottom + b.height / 2, b.z), Q.setFromAxisAngle(UP, b.yaw), S.set(b.width, b.height, 0.16));
  }
  private standGate(i: number, sys: StuntSystem) {
    const g = this.layout.gates[i], first = this.plankOwner[i], cols = (this.plankOwner[i + 1] - first) / PLANK_ROWS, len = g.width / cols;
    const rx = Math.cos(g.yaw), rz = -Math.sin(g.yaw); Q.setFromAxisAngle(UP, g.yaw);
    for (let r = 0; r < PLANK_ROWS; r++) for (let c = 0; c < cols; c++) {
      const u = -g.width / 2 + (c + 0.5) * len;
      P.set(g.x + rx * u, sys.gateY[i] + GATE_HEIGHT - PLANK_H / 2 - r * (PLANK_H + 0.17), g.z + rz * u);
      this.planks!.rest(first + r * cols + c, P, Q, S.set(len, PLANK_H, 0.09));
    }
  }

  // ── smashing ──

  private burstGate(i: number, at: V3, vel: V3) {
    const speed = Math.hypot(vel.x, vel.z);
    for (let k = this.plankOwner[i]; k < this.plankOwner[i + 1]; k++) this.fling(this.planks!, k, at, vel, 0.45, 1.05, 2.5 + speed * 0.09, 14);
  }

  private burstBoard(i: number, sys: StuntSystem, at: V3, vel: V3) {
    const b = this.layout.billboards[i], d = this.shards!, base = this.nextBurst * SHARDS; this.nextBurst = (this.nextBurst + 1) % SHARD_BURSTS;
    const rx = Math.cos(b.yaw), rz = -Math.sin(b.yaw), w = b.width / SHARD_X, h = b.height / SHARD_Y, y0 = sys.billboardY[i] + b.bottom;
    // Triangles that tile the panel exactly at the moment of impact, each carrying its own piece of the picture.
    for (let k = 0; k < SHARDS; k++) {
      const flip = k & 1, c = (k >> 1) % SHARD_X, r = Math.floor((k >> 1) / SHARD_X), sg = flip ? -1 : 1;
      const u = (c + (flip ? 2 : 1) / 3) * w - b.width / 2, v = (r + (flip ? 2 : 1) / 3) * h;
      this.uvRect!.setXYZW(base + k, (c + flip) / SHARD_X, (r + flip) / SHARD_Y, sg / SHARD_X, sg / SHARD_Y);
      Q.setFromAxisAngle(UP, b.yaw); if (flip) Q.multiply(DQ.set(0, 0, 1, 0));
      d.rest(base + k, P.set(b.x + rx * u, y0 + v, b.z + rz * u), Q, S.set(w, h, 1));
      this.fling(d, base + k, at, vel, 0.2, 0.8, 6, 9);
    }
    this.uvRect!.needsUpdate = true;
  }

  /** Pieces near the point of impact take most of the car's speed, the rest are thrown outwards. */
  private fling(d: Debris, k: number, at: V3, vel: V3, lo: number, hi: number, burst: number, spin: number) {
    const R = this.rnd, o = k * 3, dx = d.pos[o] - at.x, dy = d.pos[o + 1] - at.y - CAR.height / 2, dz = d.pos[o + 2] - at.z;
    const speed = Math.hypot(vel.x, vel.z) || 1, along = (dx * vel.x + dz * vel.z) / speed, sx = dx - vel.x / speed * along, sz = dz - vel.z / speed * along;  // offset across the line of travel
    const dist = Math.hypot(sx, dy, sz) || 1, near = 1 - smoothstep(0.5, 5, dist), carry = (lo + (hi - lo) * near) * (0.75 + 0.45 * R());
    const out = burst * (0.4 + 0.8 * R()) / Math.max(dist, 0.6);
    d.launch(k, vel.x * carry + sx * out + (R() - 0.5) * 4, vel.y * 0.4 + dy * out * 0.7 + 2 + R() * burst * 0.6, vel.z * carry + sz * out + (R() - 0.5) * 4, (R() - 0.5) * 2 * spin, (R() - 0.5) * 2 * spin, (R() - 0.5) * 2 * spin, DEBRIS_LIFE * (0.75 + 0.25 * R()));
  }

  private updateMarkers(sys: StuntSystem, eye: V3) {
    const m = this.markers; if (!m) return;
    for (let i = 0; i < sys.world.ramps.length; i++) {
      const r = sys.world.ramps[i], d = r.def, x = d.x + r.fx * d.length * 0.6, z = d.z + r.fz * d.length * 0.6, far = Math.hypot(x - eye.x, z - eye.z);
      // Grows with distance to stay readable at 300 m, melts away as you commit so it never hides the landing.
      const size = smoothstep(18, 55, far) * clamp(far / 90, 1, 3.2);
      Q.setFromAxisAngle(UP, d.yaw + Math.sin(this.clock * 1.6 + i) * 0.22);
      m.setMatrixAt(i, M.compose(P.set(x, this.markerY[i] + 3.2 + size * 0.8 + Math.sin(this.clock * 3.2 + i) * 0.35 * size, z), Q, S.setScalar(Math.max(size, 1e-4))));
    }
    m.instanceMatrix.needsUpdate = true;
  }
}

// ───────────────────────────── Tumbling pieces ─────────────────────────────

/** Instances that sit still until launched, then fly, bounce, settle and shrink away. Costs nothing while idle. */
class Debris {
  readonly pos: Float32Array;
  private readonly vel: Float32Array; private readonly rot: Float32Array; private readonly spin: Float32Array; private readonly size: Float32Array;
  private readonly life: Float32Array; private readonly floor: Float32Array;
  private flying = 0; private tick = 0;
  /** `transient`: pieces only exist while flying, so the mesh is skipped entirely when none are. */
  constructor(private readonly mesh: THREE.InstancedMesh, private readonly radius: number, private readonly transient = false) {
    const n = mesh.count;
    this.pos = new Float32Array(n * 3); this.vel = new Float32Array(n * 3); this.spin = new Float32Array(n * 3); this.size = new Float32Array(n * 3);
    this.rot = new Float32Array(n * 4); this.life = new Float32Array(n); this.floor = new Float32Array(n);
    for (let i = 0; i < n; i++) mesh.setMatrixAt(i, NONE);
    mesh.frustumCulled = false; mesh.castShadow = !transient; mesh.customDepthMaterial = INSTANCED_DEPTH;
  }
  private write(i: number, shrink: number) {
    const o = i * 3, q = i * 4;
    this.mesh.setMatrixAt(i, M.compose(P.fromArray(this.pos, o), Q.fromArray(this.rot, q), S.fromArray(this.size, o).multiplyScalar(shrink)));
    this.mesh.instanceMatrix.needsUpdate = true;
  }
  rest(i: number, p: THREE.Vector3, q: THREE.Quaternion, s: THREE.Vector3) {
    if (this.life[i] > 0) this.flying--;
    p.toArray(this.pos, i * 3); q.toArray(this.rot, i * 4); s.toArray(this.size, i * 3); this.life[i] = 0;
    this.write(i, 1);
  }
  launch(i: number, vx: number, vy: number, vz: number, wx: number, wy: number, wz: number, life: number) {
    const o = i * 3; this.vel[o] = vx; this.vel[o + 1] = vy; this.vel[o + 2] = vz; this.spin[o] = wx; this.spin[o + 1] = wy; this.spin[o + 2] = wz;
    this.life[i] = life; this.floor[i] = NaN; this.flying++; this.mesh.visible = true;
  }
  settle() { if (this.transient && !this.flying) this.mesh.visible = false; }
  update(dt: number, world: WorldSim) {
    if (!this.flying || dt <= 0) return;
    const { pos, vel, spin, rot, life } = this, drag = Math.exp(-0.35 * dt); this.tick++;
    for (let i = 0; i < life.length; i++) {
      if (life[i] <= 0) continue;
      const o = i * 3, q = i * 4;
      if ((life[i] -= dt) <= 0) { life[i] = 0; this.flying--; this.mesh.setMatrixAt(i, NONE); this.mesh.instanceMatrix.needsUpdate = true; continue; }
      vel[o + 1] -= DEBRIS_GRAVITY * dt; vel[o] *= drag; vel[o + 2] *= drag;
      pos[o] += vel[o] * dt; pos[o + 1] += vel[o + 1] * dt; pos[o + 2] += vel[o + 2] * dt;
      // ground heights are staggered over frames: flying scrap does not need better
      if ((this.tick + i) % 5 === 0 || this.floor[i] !== this.floor[i]) this.floor[i] = world.groundAt(pos[o], pos[o + 2], pos[o + 1] + 1.5, hit) ? hit.y : -1e9;
      const floor = this.floor[i] + this.radius;
      if (pos[o + 1] < floor) {
        pos[o + 1] = floor;
        if (vel[o + 1] < 0) vel[o + 1] *= vel[o + 1] < -2 ? -0.35 : 0;
        const f = Math.exp(-(vel[o + 1] === 0 ? 5 : 30) * dt); vel[o] *= f; vel[o + 2] *= f; spin[o] *= f; spin[o + 1] *= f; spin[o + 2] *= f;
      }
      const w = Math.hypot(spin[o], spin[o + 1], spin[o + 2]);
      if (w > 0.05) { P.set(spin[o] / w, spin[o + 1] / w, spin[o + 2] / w); Q.fromArray(rot, q).premultiply(DQ.setFromAxisAngle(P, w * dt)).normalize().toArray(rot, q); }
      this.write(i, smoothstep(0, 0.4, life[i]));
    }
    this.settle();
  }
}

// ───────────────────────────── Geometry ─────────────────────────────

function postMatrix(d: { x: number; z: number; yaw: number }, u: number, y: number, h: number, w: number, back: number) {
  return new THREE.Matrix4().compose(new THREE.Vector3(d.x + Math.cos(d.yaw) * u + Math.sin(d.yaw) * back, y - 0.3, d.z - Math.sin(d.yaw) * u + Math.cos(d.yaw) * back), new THREE.Quaternion().setFromAxisAngle(UP, d.yaw), new THREE.Vector3(w, h + 0.3, w));
}

const CHEVRON_PERIOD = 4;      // metres of ramp per texture repeat
const PLAIN_U = 0.975;         // texture column that is solid orange

/** All ramps in one buffer, sampled from the very surface the car drives on. */
function rampGeometry(ramps: readonly Ramp[]) {
  const pos: number[] = [], uv: number[] = [], col: number[] = [], idx: number[] = [];
  const vert = (x: number, y: number, z: number, u: number, v: number, c: number) => { pos.push(x, y, z); uv.push(u, v); col.push(c, c, c); return pos.length / 3 - 1; };
  for (const r of ramps) {
    const d = r.def, hw = d.width / 2, rows = Math.ceil(d.length / 0.75), cols = 4;
    const xz = (s: number, u: number) => [d.x + r.fx * s + r.rx * u, d.z + r.fz * s + r.rz * u] as const;
    const top = (s: number, u: number) => r.surface(...xz(s, u), hit) + 0.03, foot = (s: number, u: number) => r.footing(...xz(s, u), hit) - 0.3;
    const quad = (a: number, b: number, c: number, e: number) => idx.push(a, b, c, a, c, e);
    let first = pos.length / 3;
    for (let i = 0; i <= rows; i++) for (let j = 0; j <= cols; j++) {
      const s = d.length * i / rows, u = -hw + d.width * j / cols, [x, z] = xz(s, u);
      vert(x, top(s, u), z, 0.95 * j / cols, (s - d.length) / CHEVRON_PERIOD, 1);
    }
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) { const a = first + i * (cols + 1) + j; quad(a, a + 1, a + cols + 2, a + cols + 1); }
    for (const side of [-1, 1]) {
      first = pos.length / 3;
      for (let i = 0; i <= rows; i++) { const s = d.length * i / rows, [x, z] = xz(s, side * hw); vert(x, foot(s, side * hw), z, PLAIN_U, 0, 0.62); vert(x, top(s, side * hw), z, PLAIN_U, 0, 0.62); }
      for (let i = 0; i < rows; i++) { const a = first + i * 2; side > 0 ? quad(a, a + 2, a + 3, a + 1) : quad(a, a + 1, a + 3, a + 2); }
    }
    const L = d.length, [lx, lz] = xz(L, -hw), [qx, qz] = xz(L, hw);
    quad(vert(qx, foot(L, hw), qz, PLAIN_U, 0, 0.5), vert(lx, foot(L, -hw), lz, PLAIN_U, 0, 0.5), vert(lx, top(L, -hw), lz, PLAIN_U, 0, 0.5), vert(qx, top(L, hw), qz, PLAIN_U, 0, 0.5));
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx); g.computeVertexNormals(); return g;
}

/** Glows faintly with its own picture, so it still reads as "yours to hit" when the sun is behind it. */
const lit = (map: THREE.Texture, glow: number) => new THREE.MeshLambertMaterial({ map, emissive: 0xffffff, emissiveMap: map, emissiveIntensity: glow });

/** Two stacked chevrons pointing up and over the ramp, about 4 m tall at size 1, facing the run-up. */
function markerGeometry() {
  const shapes = [0, 1.7].map(y => new THREE.Shape([[-1.9, y], [0, y + 1.7], [1.9, y], [1.9, y + 1.05], [0, y + 2.75], [-1.9, y + 1.05]].map(p => new THREE.Vector2(p[0], p[1]))));
  const g = new THREE.ExtrudeGeometry(shapes, { depth: 0.35, bevelEnabled: false }).translate(0, 0, -0.175);
  const n = g.getAttribute('normal'), c = new Float32Array(n.count * 3);
  for (let i = 0; i < n.count; i++) c.fill(Math.abs(n.getZ(i)) > 0.5 ? 1 : 0.7, i * 3, i * 3 + 3);
  g.setAttribute('color', new THREE.BufferAttribute(c, 3)); return g;
}

/** Right triangle with legs of 1, centred on its centroid: two of them (one turned 180 degrees) tile a cell. */
function shardGeometry() {
  const g = new THREE.BufferGeometry(), a = -1 / 3, b = 2 / 3;
  g.setAttribute('position', new THREE.Float32BufferAttribute([a, a, 0, b, a, 0, a, b, 0], 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2)); return g;
}

// ───────────────────────────── Textures ─────────────────────────────

const css = (c: number) => '#' + c.toString(16).padStart(6, '0');
function paint(w: number, h: number, draw: (g: CanvasRenderingContext2D) => void) {
  const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d')!);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}
function rampTexture() {
  const t = paint(512, 512, g => {
    g.fillStyle = css(PAL.ramp); g.fillRect(0, 0, 512, 512);
    const W = 486, mid = W / 2;   // the last columns stay plain for the sides
    g.fillStyle = '#fff3e2';
    for (const y of [-512, 0, 512]) { g.beginPath(); g.moveTo(40, y + 430); g.lineTo(mid, y + 190); g.lineTo(W - 40, y + 430); g.lineTo(W - 40, y + 560); g.lineTo(mid, y + 320); g.lineTo(40, y + 560); g.fill(); }
    g.fillStyle = '#c9620a'; g.fillRect(0, 0, 16, 512); g.fillRect(W - 16, 0, 16, 512);
  });
  t.wrapT = THREE.RepeatWrapping; return t;
}
function stripeTexture() {
  return paint(256, 64, g => {
    g.fillStyle = css(PAL.gate); g.fillRect(0, 0, 256, 64); g.fillStyle = '#26282c';
    for (let x = -128; x < 256; x += 128) { g.beginPath(); g.moveTo(x, 64); g.lineTo(x + 46, 64); g.lineTo(x + 110, 0); g.lineTo(x + 64, 0); g.fill(); }
  });
}
function boardTexture() {
  return paint(1024, 512, g => {
    const red = css(PAL.billboard), cream = '#fff6ea';
    g.fillStyle = red; g.fillRect(0, 0, 1024, 512);
    // impact star behind the word
    g.fillStyle = '#b31b2f'; g.beginPath();
    for (let i = 0; i < 28; i++) { const a = i / 28 * Math.PI * 2, r = i % 2 ? 0.52 : 1.05; g.lineTo(512 + Math.cos(a) * 520 * r, 256 + Math.sin(a) * 280 * r); }
    g.fill();
    g.strokeStyle = cream; g.lineWidth = 18; g.strokeRect(34, 34, 956, 444);
    g.fillStyle = cream; g.textAlign = 'center'; g.textBaseline = 'middle'; g.font = 'italic 900 250px "Arial Black", Impact, system-ui, sans-serif';
    g.save(); g.translate(500, 268); const fit = Math.min(1, 840 / g.measureText('SMASH').width); g.scale(fit, 1); g.fillText('SMASH', 0, 0); g.restore();
  });
}
