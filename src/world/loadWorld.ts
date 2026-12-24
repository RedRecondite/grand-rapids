/** Loads the map and keeps the world around the car there: physics and picture, tile by tile. Browser only. */
import * as THREE from 'three';
import packUrl from '../../assets/city.pack?url';
import type { Landmark, Place, V3 } from '../contracts';
import { fetchCounty, mapUrl, type Rest } from './beside';
import { PAL } from '../view/palette';
import { dressBridge, styledBridges, type StyledBridge } from './bridgeStyles';
import { Builder } from './builder';
import { revive, type FromBuilder } from './buildTile';
import { CountySim } from './countySim';
import { blockAt } from './ground';
import { Labels } from './labels';
import { inflate, openPack, parseWorld, readBytes, tileName, type Pack } from './mapFile';
import { makeMaterials, makeNoise, makeSigns, makeSky, SHADOW_RADIUS, SUN_DIR, uniforms } from './materials';
import { patience, Streamer, type Want } from './stream';
import { Tiles } from './tiles';
import { TileSim } from './tileSim';

export const VIEW_FAR = 2900;
/** Tiles are fetched this much (metres) before the edge of the view reaches them: five seconds at full speed. */
const AHEAD = 500;
/** What `ensure` insists on (metres), and how long (ms) it waits for the rest of the view after that. */
const STAND = 250, NEAR = 1100, PATIENCE = 2500;

interface Bridge { style: StyledBridge; /** tiles it needs, and the one that owns its mesh */ under: [number, number][]; i: number; j: number; block: number; built: boolean }

export class WorldView {
  readonly group = new THREE.Group();
  readonly sun = new THREE.DirectionalLight(PAL.sun, 3.3);
  /** Milliseconds: what the last tile took to build in the worker and to receive here, and the longest `update` so far. For tests. */
  readonly cost = { build: 0, receive: 0, update: 0 };
  readonly tiles: Tiles;
  private readonly fill = new THREE.HemisphereLight(PAL.ambientSky, PAL.ambientGround, 1.9);
  private readonly sky = makeSky();
  private readonly right = new THREE.Vector3();
  private readonly up = new THREE.Vector3();
  private readonly look = new THREE.Vector3();
  /** The server has moved on to another map than this page was started with: nothing more to be had from it. */
  outdated = false;
  private viewFar = VIEW_FAR; private fog: THREE.Fog | null = null;

  private readonly mats = makeMaterials();
  private readonly labels: Labels;
  private readonly builder = new Builder(m => this.receive(m));
  private readonly stream: Streamer;
  private readonly bridges: Bridge[];
  private goal: Want | null = null;
  /** Speed of the focus, m/s, smoothed: where to load first. */
  private vx = 0; private vz = 0; private focus: V3 | null = null; private nextLook = 0;

  constructor(private readonly sim: CountySim, private readonly pack: Pack, /** false when only the built-in pack can be reached */ readonly wholeCounty: boolean) {
    const L = sim.world.lattice, build = sim.world.build;
    this.group.name = 'world'; this.labels = new Labels(sim.landmarks); this.tiles = new Tiles(L, this.mats); this.tiles.setFar(this.viewFar);
    this.group.add(this.tiles.root, this.labels.group);
    this.stream = new Streamer(L, (i, j) => sim.exists(i, j), {
      load: (i, j) => {
        const name = tileName(i, j), bytes = pack.build === build ? pack.get(name)?.slice() as Uint8Array<ArrayBuffer> | undefined : undefined; let near = 0;
        for (let q = 0; q < 9; q++) if (sim.exists(i + q % 3 - 1, j + Math.floor(q / 3) - 1)) near |= 1 << q;
        this.builder.post({ type: 'load', i, j, build, near, bytes, url: bytes ? undefined : mapUrl(document.baseURI, name, build) });
      },
      drop: (i, j) => { sim.remove(i, j); this.tiles.remove(i, j); this.builder.post({ type: 'drop', i, j }); for (const b of this.bridges) if (b.i === i && b.j === j) b.built = false; },
    });
    const styles = styledBridges(sim.graph), tile = (x: number, z: number): [number, number] => [Math.floor((x - L.x0) / L.size), Math.floor((z - L.z0) / L.size)];
    this.bridges = styles.map(style => {
      const s = style.segs, under = new Map<string, [number, number]>(); for (let k = 0; k < s.length; k += 7) for (const q of [k, k + 3]) { const t = tile(s[q], s[q + 2]); under.set(t.join(), t); }
      const m = Math.floor(s.length / 14) * 7, [i, j] = tile(s[m], s[m + 2]); return { style, under: [...under.values()], i, j, block: blockAt(s[m] - L.x0 - i * L.size, s[m + 2] - L.z0 - j * L.size), built: false };
    });
    this.builder.post({ type: 'bridges', bridges: styles });
    addEventListener('online', () => { this.stream.forgive(); this.fetch(true); });

    const sun = this.sun, c = sun.shadow.camera;
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    c.left = c.bottom = -SHADOW_RADIUS; c.right = c.top = SHADOW_RADIUS; c.near = 1; c.far = 700;
    sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.12; sun.shadow.radius = 1.5;
    this.right.crossVectors(new THREE.Vector3(0, 1, 0), SUN_DIR).normalize();
    this.up.crossVectors(SUN_DIR, this.right);
  }

  attach(scene: THREE.Scene): void {
    scene.background = new THREE.Color(PAL.horizon);
    scene.fog = this.fog = new THREE.Fog(PAL.horizon, 500, VIEW_FAR);
    scene.add(this.sky, this.fill, this.sun, this.sun.target);
    // The first moment of a frame in which the renderer is at hand.
    scene.onBeforeRender = renderer => { this.tiles.light(renderer as THREE.WebGLRenderer, this.goal ? 99 : 1); };
  }

  /** Picture quality: metres of view and shadow map size. No shader is recompiled. */
  setQuality(viewFar: number, shadow: number): void {
    this.viewFar = viewFar; this.tiles.setFar(viewFar); if (this.fog) { this.fog.near = viewFar * 0.17; this.fog.far = viewFar; }
    const s = this.sun.shadow; if (s.mapSize.x !== shadow) { s.mapSize.set(shadow, shadow); s.map?.dispose(); s.map = null; }
  }

  /**
   * Sends everything loaded so far to the graphics card and compiles the shaders by drawing into a tiny target.
   * Call it after everything is in the scene, behind the loading screen: otherwise the first tree or bridge hitches mid-drive.
   */
  prewarm(renderer: THREE.WebGLRenderer, scene: THREE.Scene): void {
    const cam = new THREE.PerspectiveCamera(60, 1, 1, 10), target = new THREE.WebGLRenderTarget(4, 4), samples = this.tiles.samples(), old = renderer.getRenderTarget(), signs = this.labels.group.children, seen = signs.map(s => [s.visible, s.frustumCulled]);
    this.tiles.warmAll(); this.group.add(samples); for (const s of signs) { s.visible = true; s.frustumCulled = false; }
    this.tiles.light(renderer, 99);
    renderer.setRenderTarget(target);
    // Twice: on the first frame three makes the shadow shaders before it has counted the lights, and again on the second.
    renderer.render(scene, cam); renderer.render(scene, cam); renderer.setRenderTarget(old);
    this.group.remove(samples); signs.forEach((s, k) => { [s.visible, s.frustumCulled] = seen[k]; });
    target.dispose();
  }

  /** Whether nothing is on its way to the graphics card, so that a frame may be left out. */
  get settled() { return this.tiles.settled; }

  update(camera: THREE.Camera, focus: V3, dt: number): void {
    const t0 = performance.now(), cam = camera.position, u = uniforms;
    u.uTime.value += dt;
    this.sky.position.copy(cam);
    this.follow(focus, dt); this.dress(); this.tiles.update(cam.x, cam.y, cam.z, this.goal !== null);
    this.labels.update(cam);

    // Most of the shadowed square goes in front of the car. Moving it by whole texels keeps edges from crawling.
    camera.getWorldDirection(this.look).setY(0);
    if (this.look.lengthSq() > 1e-6) this.look.normalize();
    const px = focus.x + this.look.x * 65, pz = focus.z + this.look.z * 65, r = this.right, up = this.up, texel = 2 * SHADOW_RADIUS / this.sun.shadow.mapSize.x;
    const a = r.x * px + r.y * focus.y + r.z * pz, b = up.x * px + up.y * focus.y + up.z * pz, d = SUN_DIR.x * px + SUN_DIR.y * focus.y + SUN_DIR.z * pz;
    const sa = Math.round(a / texel) * texel, sb = Math.round(b / texel) * texel, t = this.sun.target.position;
    t.set(r.x * sa + up.x * sb + SUN_DIR.x * d, r.y * sa + up.y * sb + SUN_DIR.y * d, r.z * sa + up.z * sb + SUN_DIR.z * d);
    this.sun.position.copy(t).addScaledVector(SUN_DIR, 350);
    u.uShadowCentre.value.copy(t);
    this.cost.update = Math.max(this.cost.update, performance.now() - t0);
  }

  /** Keeps the tiles around the car coming. */
  private follow(focus: V3, dt: number) {
    const old = this.focus, f = this.focus = { x: focus.x, y: focus.y, z: focus.z };
    if (old && dt > 0) { const vx = (f.x - old.x) / dt, vz = (f.z - old.z) / dt, k = Math.min(1, dt * 2); if (Math.hypot(vx, vz) < 200) { this.vx += (vx - this.vx) * k; this.vz += (vz - this.vz) * k; } }
    this.fetch(false);
  }
  private fetch(now: boolean) {
    const t = performance.now(); if (!now && t < this.nextLook) return; this.nextLook = t + 200;
    const wants: Want[] = this.goal ? [this.goal] : []; if (this.focus) wants.push({ x: this.focus.x, z: this.focus.z, radius: this.viewFar + AHEAD });
    const v = Math.max(30, Math.hypot(this.vx, this.vz)); if (wants.length) this.stream.update(wants, this.vx / v, this.vz / v, t / 1000);
  }

  private receive(m: FromBuilder) {
    const t0 = performance.now();
    if (m.type === 'field') { this.tiles.relight(m.i, m.j, m.field); return; }
    if (m.type === 'failed') { console.warn(`map tile ${m.i} ${m.j}: ${m.error}`); if (m.outdated) { this.outdated = true; this.stream.refused(m.i, m.j); } else this.stream.failed(m.i, m.j, t0 / 1000); this.fetch(true); return; }
    this.sim.add(new TileSim(m.tile, revive(m.index))); this.tiles.add(m); this.stream.arrived(m.i, m.j);
    this.fetch(true); this.cost.build = m.ms; this.cost.receive = performance.now() - t0;
  }

  /** Steel and arches for a bridge, once all the tiles under it are there. A few milliseconds each, so one at a time. */
  private dress(): boolean {
    const b = this.bridges.find(q => !q.built && this.tiles.has(q.i, q.j) && q.under.every(([i, j]) => this.sim.has(i, j))); if (!b) return false;
    const L = this.sim.world.lattice, mesh = dressBridge(b.style, this.sim, L.x0 + b.i * L.size, L.z0 + b.j * L.size); b.built = true;
    if (mesh) this.tiles.extra(b.i, b.j, mesh.data(), b.block);
    return true;
  }

  /**
   * Resolves once a car can stand at (x, z) and the view around it is built. Works whether or not frames are drawn meanwhile. To be called before every
   * teleport out of the loaded area. Rejects if the place cannot be had, for lack of a connection or because of a new map (`outdated`): the car had better stay
   * where it is then.
   */
  async ensure(x: number, z: number, onProgress?: (f: number) => void): Promise<void> {
    const L = this.sim.world.lattice, goal = this.goal = { x, z, radius: this.viewFar }, all: [number, number, number][] = [];
    for (let j = 0; j < L.nz; j++) for (let i = 0; i < L.nx; i++) if (this.sim.exists(i, j)) { const d = this.stream.distance(i, j, x, z); if (d <= goal.radius) all.push([i, j, d]); }
    if (!all.some(t => t[2] === 0)) { this.goal = null; throw new Error('there is no map at this place'); }
    const missing = (r: number) => all.filter(([i, j, d]) => d <= r && !this.tiles.has(i, j) && !this.stream.isRefused(i, j)).length;
    this.stream.forgive();       // what went wrong before says nothing about now
    try {
      for (let near = 0, t0 = performance.now(); this.goal === goal; await new Promise(r => setTimeout(r, 12))) {
        this.fetch(true); const left = missing(goal.radius); onProgress?.(1 - left / all.length);
        const enough = patience(performance.now() - t0);
        if (all.some(([i, j, d]) => d <= STAND && this.stream.isRefused(i, j))) throw new Error('the server has another map now');
        if (all.some(([i, j, d]) => d <= STAND && this.stream.tries(i, j) >= enough)) throw new Error('the map cannot be loaded');
        if (missing(NEAR)) { if (performance.now() - t0 < 60_000 || missing(STAND)) continue; }
        near ||= performance.now();
        if (left === 0 || performance.now() - near > PATIENCE) break;
      }
      while (this.dress());
      // Two frames for the graphics card, if any are being drawn.
      for (let k = 0; k < 40 && this.goal === goal && !this.tiles.settled; k++) await new Promise(r => setTimeout(r, 12));
      // The car follows in a moment. Until then its old place must not decide which tiles to keep.
      if (this.goal === goal) this.focus = { x, y: 0, z };
    } finally { if (this.goal === goal) this.goal = null; }
  }
  /** The car goes somewhere else after all: ends an `ensure` that is still waiting, without an error. */
  leave(): void { this.goal = null; }
}

/** A page can be locked in: in a frame without an origin of its own, or by the rules it was served with. Then no request gets out, and asking again is no use. */
let lockedIn = self.origin === 'null'; addEventListener('securitypolicyviolation', e => { if (e.effectiveDirective === 'connect-src') lockedIn = true; });
/** The county's own files, or why not. Also for a second attempt later on: one that ends with 'here' takes effect when the page is loaded again. */
export const county = (build: string, again?: (failed: number) => void) => fetchCounty(document.baseURI, build, again, () => lockedIn);

export async function loadWorld(onProgress: (f: number, label: string) => void): Promise<{ sim: CountySim; view: WorldView; landmarks: Landmark[]; places: Place[]; rest: Rest }> {
  /** Lets the page paint. */
  const step = async (f: number, label: string) => { onProgress(f, label); await new Promise(r => setTimeout(r)); };
  await step(0, 'Loading map');
  const pack = openPack(await readBytes(packUrl)), { world: whole, rest } = await county(pack.build, failed => onProgress(0, `Loading map, attempt ${failed + 1}`));
  await step(0.15, 'Building roads');
  let world = whole;
  if (!world) {
    world = parseWorld(await inflate(pack.get('world.bin.gz')!));
    const n = world.lattice.nx; world.tileSize.forEach((_, k) => { if (!pack.has(tileName(k % n, Math.floor(k / n)))) world!.tileSize[k] = 0; });
  }
  const sim = new CountySim(world); uniforms.uNoise.value = makeNoise(); uniforms.uSigns.value = makeSigns();
  await step(0.25, 'Raising the city');
  const view = new WorldView(sim, pack, whole !== null); view.outdated = rest === 'outdated';
  await view.ensure(0, 0, f => onProgress(0.25 + 0.7 * f, 'Raising the city'));
  await step(1, 'Ready');
  return { sim, view, landmarks: sim.landmarks, places: sim.places, rest };
}
