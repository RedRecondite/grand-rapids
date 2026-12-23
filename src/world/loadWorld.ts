/** Loads the map and turns it into the physics world and the picture of it. Browser only. */
import * as THREE from 'three';
import mapUrl from '../../assets/map.bin.gz?url';
import type { Landmark, V3 } from '../contracts';
import { PAL } from '../view/palette';
import { bakeField, FIELD_CELL } from './field';
import { buildDecks, buildDrapes, buildTerrain } from './ground';
import { inflate, parseMap, readBytes, STRIDE } from './mapFile';
import { makeMaterials, makeNoise, makeSky, SHADOW_RADIUS, SUN_DIR, uniforms } from './materials';
import type { MeshBuf } from './meshBuf';
import { buildProps, Labels } from './props';
import { riverBridges } from './bridgeStyles';
import { StructureBuilder } from './structures';
import { Tiles } from './tiles';
import { MapWorldSim } from './worldSim';

/** 5 x 96 m chunks: about 40 tiles in the widest view. */
const CHUNKS_PER_TILE = 5;
export const VIEW_FAR = 2900;


export class WorldView {
  readonly group = new THREE.Group();
  readonly sun = new THREE.DirectionalLight(PAL.sun, 3.3);
  private readonly fill = new THREE.HemisphereLight(PAL.ambientSky, PAL.ambientGround, 1.9);
  private readonly sky = makeSky();
  private readonly right = new THREE.Vector3();
  private readonly up = new THREE.Vector3();
  private viewFar = VIEW_FAR; private fog: THREE.Fog | null = null;
  private readonly look = new THREE.Vector3();

  constructor(private readonly tiles: Tiles, private readonly labels: Labels) {
    this.group.name = 'world';
    this.group.add(labels.group);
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
  }

  /** Picture quality: metres of view and shadow map size. No shader is recompiled. */
  setQuality(viewFar: number, shadow: number): void {
    this.viewFar = viewFar; if (this.fog) { this.fog.near = viewFar * 0.17; this.fog.far = viewFar; }
    const s = this.sun.shadow; if (s.mapSize.x !== shadow) { s.mapSize.set(shadow, shadow); s.map?.dispose(); s.map = null; }
  }

  /**
   * Sends every tile to the graphics card and compiles the shaders by drawing the whole city once into a tiny target.
   * Call it after everything is in the scene, behind the loading screen: otherwise each new tile hitches mid-drive.
   */
  prewarm(renderer: THREE.WebGLRenderer, scene: THREE.Scene): void {
    const cam = new THREE.PerspectiveCamera(60, 1, 1, 10), target = new THREE.WebGLRenderTarget(4, 4), hidden: THREE.Object3D[] = [], culled: THREE.Object3D[] = [];
    this.group.traverse(o => {
      if (!o.visible) { hidden.push(o); o.visible = true; }
      if (o.frustumCulled) { culled.push(o); o.frustumCulled = false; }
    });
    const old = renderer.getRenderTarget();
    renderer.setRenderTarget(target);
    // Twice: on the first frame three makes the shadow shaders before it has counted the lights, and again on the second.
    renderer.render(scene, cam); renderer.render(scene, cam); renderer.setRenderTarget(old);
    for (const o of hidden) o.visible = false;
    for (const o of culled) o.frustumCulled = true;
    target.dispose();
  }

  update(camera: THREE.Camera, focus: V3, dt: number): void {
    const cam = camera.position, u = uniforms;
    u.uTime.value += dt;
    this.sky.position.copy(cam);
    this.tiles.update(cam.x, cam.z, this.viewFar);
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
  }
}

export async function loadWorld(onProgress: (f: number, label: string) => void): Promise<{ sim: MapWorldSim; view: WorldView; landmarks: Landmark[] }> {
  let last = 0;
  /** Lets the page paint, but not so often that it slows loading down. */
  const step = async (f: number, label: string, force = false) => {
    const now = performance.now();
    if (!force && now - last < 40) return;
    onProgress(f, label);
    await new Promise(r => setTimeout(r));
    last = performance.now();
  };

  await step(0, 'Loading map', true);
  const bytes = await readBytes(mapUrl);
  await step(0.15, 'Unpacking', true);
  const map = parseMap(await inflate(bytes));
  await step(0.2, 'Building roads', true);
  const sim = new MapWorldSim(map);
  await step(0.3, 'Building shadows', true);
  const field = bakeField(sim, SUN_DIR);
  uniforms.uField.value = field.texture; uniforms.uFieldRect.value.set(...field.rect); uniforms.uFieldCell.value = FIELD_CELL;
  uniforms.uNoise.value = makeNoise();

  const labels = new Labels(map.landmarks), root = new THREE.Group(), tiles = new Tiles(map, CHUNKS_PER_TILE, root), mats = makeMaterials();
  const view = new WorldView(tiles, labels);
  view.group.add(root);

  await step(0.4, 'Shaping the ground', true);
  const byTile: number[][] = Array.from({ length: tiles.count }, () => []);
  map.drapes.forEach((d, i) => byTile[tiles.index(map.grid.x0 + (d.cx + 0.5) * map.chunk, map.grid.z0 + (d.cz + 0.5) * map.chunk)].push(i));
  const lifted = new Map<number, MeshBuf>();
  for (let t = 0; t < tiles.count; t++) {
    buildTerrain(tiles, sim, mats, t);
    buildDrapes(tiles, sim, mats, t, byTile[t], lifted);
    await step(0.4 + 0.3 * t / tiles.count, 'Shaping the ground');
  }
  await step(0.7, 'Building bridges', true);
  buildDecks(tiles, sim, mats, lifted);
  const river = riverBridges(sim), structures = new StructureBuilder(tiles, sim, river), nb = map.bldInfo.length / STRIDE.bld;
  structures.bridges();
  structures.looseWalls();
  for (let b = 0; b < nb; b += 400) {
    structures.buildings(b, Math.min(nb, b + 400));
    await step(0.75 + 0.17 * b / nb, 'Raising the city');
  }
  structures.finish(mats);
  await step(0.94, 'Planting trees', true);
  buildProps(tiles, map, mats, river.filter(b => b.kind === 'truss'));
  // Nothing in here ever moves.
  root.traverse(o => { o.matrixAutoUpdate = false; });
  root.updateMatrixWorld(true);
  await step(1, 'Ready', true);
  return { sim, view, landmarks: map.landmarks };
}
