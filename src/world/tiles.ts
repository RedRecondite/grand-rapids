/** The picture of the loaded tiles: turns the worker's arrays into meshes a little at a time, picks the level of detail, and cleans up behind the car. */
import * as THREE from 'three';
import { BLOCK, BLOCKS, FIELD_CELL, FIELD_TILES, treeShare, TRUNKS_FAR } from './styles';
import type { BuiltTile } from './buildTile';
import { terrainIndex } from './ground';
import { TILE, type Lattice } from './mapFile';
import { makeFieldTexture, uniforms, type Materials } from './materials';
import type { MeshBuf, MeshData } from './meshBuf';
import { lampShape, signalShape, signShape, SPARSE, treeShape, type Instances } from './props';

/** Bytes and meshes given to the graphics card per frame while driving, and while a loading screen is up. */
const GENTLE = 1e6, FEW = 14, BRISK = 24e6;
/** Beyond this the markings are thinner than a pixel and only cost time and flicker. */
const PAINT_FAR = 800, SOLIDS_FAR = 480, LAMPS_FAR = 350, SIGNALS_FAR = 450, SIGNS_FAR = 300;

/** `show` sets detail for a distance and says whether the mesh is to be drawn at all. */
interface Part { mesh: THREE.Mesh; block: number; bytes: number; range: [number, number]; show(d: number): boolean }
interface View { i: number; j: number; group: THREE.Group; parts: Part[]; waiting: Part[]; /** uploading in the frame that is about to be drawn */ warm: Part[]; shown: boolean; field: Uint16Array; stale: boolean }

const F32 = THREE.BufferAttribute;
/** The page has no more use for the numbers once the graphics card has them. */
function handOver(this: { array: unknown }) { this.array = null; }
const attribute = (a: ArrayLike<number>, n: number, norm = false) => { const b = new F32(a as any, n, norm); b.onUpload(handOver as any); return b; };
const sphere = (s: number[]) => new THREE.Sphere(new THREE.Vector3(s[0], s[1], s[2]), s[3]);

function geometry(d: MeshData): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', attribute(d.pos, 3)); g.setAttribute('normal', attribute(d.nrm, 4, true)); g.setAttribute('aCol', attribute(d.col, 4, true));
  if (d.base) g.setAttribute('aBase', attribute(d.base, 1));
  g.setIndex(attribute(d.idx, 1)); g.boundingSphere = sphere(d.sphere); return g;
}
/** Kept for good, shared by every block. */
function shape(b: MeshBuf): THREE.BufferGeometry {
  const d = b.data(), g = new THREE.BufferGeometry(); g.setAttribute('position', new F32(d.pos, 3)); g.setAttribute('normal', new F32(d.nrm, 4, true)); g.setAttribute('aCol', new F32(d.col, 4, true)); g.setIndex(new F32(d.idx, 1)); return g;
}
const SHARED = ['position', 'normal', 'aCol'];
/** three deletes the buffers of everything a geometry still holds, so what others use as well has to come off first. */
function discard(g: THREE.BufferGeometry) {
  if (g.userData.sharesIndex) g.setIndex(null);
  if (g.userData.sharesShape) for (const n of SHARED) g.deleteAttribute(n);
  g.dispose();
}

export class Tiles {
  readonly root = new THREE.Group();
  private readonly views = new Map<number, View>();
  private readonly ground = terrainIndex();
  private readonly groundIndex = new F32(this.ground.idx, 1);
  private readonly tree = treeShape(); private readonly treeGeo = shape(this.tree.buf);
  private readonly lampGeo = shape(lampShape()); private readonly signalGeo = shape(signalShape()); private readonly signGeo = shape(signShape());
  private readonly field = makeFieldTexture();
  /** What each slot of the field texture holds. */
  private readonly slots: (View | null)[] = new Array(FIELD_TILES * FIELD_TILES).fill(null);
  private readonly eye = new THREE.Vector3();
  private viewFar = 1; private treeFar = 1;
  /** Bytes sent to the graphics card for tiles that are there now. */
  bytes = 0;

  constructor(private readonly lattice: Lattice, private readonly mats: Materials) {
    this.root.name = 'tiles'; this.root.matrixAutoUpdate = false;
    this.root.updateMatrixWorld = () => {};       // nothing in here ever moves, and it would visit some two thousand objects per frame
    uniforms.uField.value = this.field; uniforms.uFieldRect.value.set(lattice.x0, lattice.z0, 1 / (FIELD_TILES * TILE));
  }

  setFar(viewFar: number) { this.viewFar = viewFar; this.treeFar = uniforms.uTreeFar.value = Math.min(viewFar, 2300); }

  add(t: BuiltTile) {
    this.remove(t.i, t.j);
    const group = new THREE.Group(), v: View = { i: t.i, j: t.j, group, parts: [], waiting: [], warm: [], shown: false, field: t.field, stale: true }, m = this.mats;
    group.name = `tile ${t.i} ${t.j}`; group.matrixAutoUpdate = false; group.matrix.makeTranslation(t.tile.x, 0, t.tile.z); group.matrixWorld.copy(group.matrix); this.root.add(group);
    const pos = attribute(t.terrain.pos, 3), nrm = attribute(t.terrain.nrm, 4, true), col = attribute(t.terrain.col, 4, true);
    t.blocks.forEach((b, block) => {
      const g = new THREE.BufferGeometry(); g.setAttribute('position', pos); g.setAttribute('normal', nrm); g.setAttribute('aCol', col); g.setIndex(this.groundIndex); g.userData.sharesIndex = true; g.boundingSphere = sphere(t.terrain.spheres[block]);
      const range = (p: Part, n: number) => { const r = this.ground.ranges[block * 3 + n]; p.range = r; return true; };
      this.part(v, g, m.terrain, 'terrain', block, 1, false, (d, p) => range(p, d < 500 ? 0 : d < 1100 ? 1 : 2), block ? 0 : t.terrain.pos.byteLength + t.terrain.nrm.byteLength + t.terrain.col.byteLength);
      const D = b.drapes; if (D) { const all = D.mesh.idx.length; this.mesh(v, D.mesh, m.drape, 'drapes', block, 3, false, (d, p) => { p.range = [0, d < PAINT_FAR ? all : D.solid]; return p.range[1] > 0; }); }
      if (b.decks) this.mesh(v, b.decks, m.deck, 'decks', block, 2, true, () => true);
      if (b.paint) this.mesh(v, b.paint, m.deckPaint, 'deck paint', block, 4, false, d => d < PAINT_FAR);
      if (b.structures) this.mesh(v, b.structures, m.structure, 'structures', block, 0, true, () => true);
      if (b.solids) this.mesh(v, b.solids, m.structure, 'solids', block, 0, true, d => d < SOLIDS_FAR);
      if (b.trees) {
        const n = b.trees.at.length / 4, full = Math.max(SPARSE, n);
        this.instances(v, b.trees, this.treeGeo, m.tree, m.treeDepth, 'trees', block, (d, p) => {
          p.range = this.tree.lods[d < 25 ? 0 : d < TRUNKS_FAR ? 1 : d < 900 ? 2 : 3];
          return ((p.mesh.geometry as THREE.InstancedBufferGeometry).instanceCount = Math.min(n, Math.ceil(full * Math.min(1, 1.1 * treeShare(d, this.treeFar))))) > 0;
        });
      }
      if (b.lamps) this.instances(v, b.lamps, this.lampGeo, m.post, m.postDepth, 'lamps', block, d => d < LAMPS_FAR);
      if (b.signals) this.instances(v, b.signals, this.signalGeo, m.post, m.postDepth, 'signals', block, d => d < SIGNALS_FAR);
      if (b.signs) this.instances(v, b.signs, this.signGeo, m.sign, m.signDepth, 'signs', block, d => d < SIGNS_FAR);
    });
    this.views.set(t.j * this.lattice.nx + t.i, v);
  }

  /** One more mesh for a tile that is there already. */
  extra(i: number, j: number, d: MeshData, block: number) { const v = this.view(i, j); if (v) { this.mesh(v, d, this.mats.structure, 'bridge', block, 0, true, () => true); } }

  private mesh(v: View, d: MeshData, mat: THREE.Material, name: string, block: number, order: number, casts: boolean, show: (d: number, p: Part) => boolean) {
    this.part(v, geometry(d), mat, name, block, order, casts, show, d.pos.byteLength + d.nrm.byteLength + d.col.byteLength + (d.base?.byteLength ?? 0) + d.idx.byteLength);
  }
  private instances(v: View, d: Instances, base: THREE.BufferGeometry, mat: THREE.Material, depth: THREE.Material, name: string, block: number, show: (d: number, p: Part) => boolean) {
    const g = new THREE.InstancedBufferGeometry(), at = new THREE.InstancedBufferAttribute(d.at, 4); at.onUpload(handOver as any);
    for (const n of SHARED) g.setAttribute(n, base.attributes[n]); g.setIndex(base.index); g.userData.sharesIndex = g.userData.sharesShape = true;
    g.setAttribute('aAt', at); if (d.look) { const look = new THREE.InstancedBufferAttribute(d.look, 4, true); look.onUpload(handOver as any); g.setAttribute('aLook', look); }
    g.instanceCount = d.at.length / 4; g.boundingSphere = sphere(d.sphere);
    this.part(v, g, mat, name, block, 0, true, show, d.at.byteLength + (d.look?.byteLength ?? 0)).customDepthMaterial = depth;
  }
  private part(v: View, g: THREE.BufferGeometry, mat: THREE.Material, name: string, block: number, order: number, casts: boolean, show: (d: number, p: Part) => boolean, bytes: number): THREE.Mesh {
    const mesh = new THREE.Mesh(g, mat); mesh.name = name; mesh.renderOrder = order; mesh.castShadow = casts; mesh.receiveShadow = true; mesh.matrixAutoUpdate = false; mesh.matrixWorld.copy(v.group.matrixWorld); mesh.visible = false;
    const p: Part = { mesh, block, bytes, range: [0, Infinity], show: d => show(d, p) }; v.parts.push(p); v.waiting.push(p); v.group.add(mesh); return mesh;
  }

  relight(i: number, j: number, field: Uint16Array) { const v = this.view(i, j); if (v) { v.field = field; v.stale = true; } }

  remove(i: number, j: number) {
    const k = j * this.lattice.nx + i, v = this.views.get(k); if (!v) return;
    this.views.delete(k); this.root.remove(v.group);
    for (const p of v.parts) { if (!v.waiting.includes(p)) this.bytes -= p.bytes; discard(p.mesh.geometry); }
    this.slots.forEach((s, q) => { if (s === v) this.slots[q] = null; });
  }
  has(i: number, j: number) { return this.view(i, j) !== undefined; }
  private view(i: number, j: number) { return this.views.get(j * this.lattice.nx + i); }

  /** Whether everything is on the graphics card, light included. */
  get settled() { for (const v of this.views.values()) if (!v.shown || v.waiting.length || v.warm.length) return false; return this.nextSlot() === null; }

  /** Detail and draw distance for a camera at (x, z); frustum culling is left to three.js. `hurry` = nobody minds a long frame. */
  update(x: number, y: number, z: number, hurry: boolean) {
    this.eye.set(x, y, z); uniforms.uEye.value.copy(this.eye);
    // The light of a tile is a megabyte as well: not in the same frame.
    let room = hurry ? BRISK : this.nextSlot() ? 0 : GENTLE, meshes = hurry ? Infinity : FEW;
    for (const v of this.views.values()) {
      // What was drawn with nothing in it last frame is on the graphics card now.
      for (const p of v.warm) p.mesh.frustumCulled = true;
      v.warm.length = 0;
      if (!v.waiting.length) v.shown = true;
    }
    for (const v of this.byDistance()) {
      const lx = x - v.group.matrix.elements[12], lz = z - v.group.matrix.elements[14];
      while (v.waiting.length && room > 0 && meshes-- > 0) { const p = v.waiting.shift()!; room -= p.bytes; this.bytes += p.bytes; p.mesh.visible = true; p.mesh.frustumCulled = false; p.mesh.geometry.setDrawRange(0, 0); v.warm.push(p); }
      for (const p of v.parts) {
        if (!v.shown || !p.mesh.frustumCulled) { if (p.mesh.frustumCulled) p.mesh.visible = false; continue; }
        const bx = p.block % BLOCKS * BLOCK, bz = Math.floor(p.block / BLOCKS) * BLOCK, dx = Math.max(bx - lx, 0, lx - bx - BLOCK), dz = Math.max(bz - lz, 0, lz - bz - BLOCK), d = Math.sqrt(dx * dx + dz * dz);
        if (p.mesh.visible = d < this.viewFar && p.show(d)) p.mesh.geometry.setDrawRange(p.range[0], p.range[1]);
      }
    }
  }
  /** Everything still waiting goes to the graphics card with the next frame. */
  warmAll() { for (const v of this.views.values()) { for (const p of v.waiting) { this.bytes += p.bytes; p.mesh.visible = true; p.mesh.frustumCulled = false; p.mesh.geometry.setDrawRange(0, 0); v.warm.push(p); } v.waiting.length = 0; } }
  /** One small thing of every material, to compile the shaders with. */
  samples(): THREE.Group {
    const g = new THREE.Group(), m = this.mats, one = (geo: THREE.BufferGeometry, mat: THREE.Material, depth?: THREE.Material) => { const q = new THREE.Mesh(geo, mat); q.frustumCulled = false; q.castShadow = q.receiveShadow = true; q.position.z = -5; if (depth) q.customDepthMaterial = depth; g.add(q); };
    const based = this.lampGeo.clone(); based.setAttribute('aBase', new F32(new Float32Array(based.attributes.position.count), 1));
    for (const mat of [m.terrain, m.drape, m.deck, m.deckPaint]) one(this.lampGeo, mat); one(based, m.structure);
    for (const [base, mat, depth] of [[this.treeGeo, m.tree, m.treeDepth], [this.lampGeo, m.post, m.postDepth], [this.signGeo, m.sign, m.signDepth]] as const) {
      const q = new THREE.InstancedBufferGeometry(); for (const n of SHARED) q.setAttribute(n, base.attributes[n]); q.setIndex(base.index); q.instanceCount = 1;
      q.setAttribute('aAt', new THREE.InstancedBufferAttribute(new Float32Array(4), 4)); q.setAttribute('aLook', new THREE.InstancedBufferAttribute(new Uint8Array([30, 25, 0, 100]), 4, true)); one(q, mat, depth);
    }
    return g;
  }
  private byDistance(): View[] { const far = (v: View) => Math.hypot(v.group.matrix.elements[12] + TILE / 2 - this.eye.x, v.group.matrix.elements[14] + TILE / 2 - this.eye.z); return [...this.views.values()].sort((a, b) => far(a) - far(b)); }

  /** Several tiles can want the same slot of the light texture: the nearest gets it. */
  private nextSlot(): { slot: number; v: View } | null {
    const taken = new Set<number>();
    for (const v of this.byDistance()) { const slot = v.j % FIELD_TILES * FIELD_TILES + v.i % FIELD_TILES; if (taken.has(slot)) continue; taken.add(slot); if (this.slots[slot] !== v || v.stale) return { slot, v }; }
    return null;
  }
  /** Copies the light of `most` tiles to the graphics card. To be called before a frame is drawn. */
  light(renderer: THREE.WebGLRenderer, most: number) {
    const n = TILE / FIELD_CELL;
    for (let k = 0, q; k < most && (q = this.nextSlot()); k++) {
      const src = new THREE.DataTexture(q.v.field as any, n, n, THREE.RGFormat, THREE.HalfFloatType);
      renderer.copyTextureToTexture(src, this.field, null, new THREE.Vector2(q.slot % FIELD_TILES * n, Math.floor(q.slot / FIELD_TILES) * n)); src.dispose();
      this.slots[q.slot] = q.v; q.v.stale = false;
    }
  }
}
