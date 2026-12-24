/**
 * Dev-only fly-through of the world: open /tools/worldview.html on the dev server.
 * WASD + QE fly, drag to look, shift = fast. #x,y,z,yaw,pitch in the URL sets the camera, anywhere in the county.
 * tools/worldshots.mjs drives it through window.shoot().
 */
import * as THREE from 'three';
import { Post } from '../src/view/post';
import { loadWorld } from '../src/world/loadWorld';

const info = document.getElementById('i')!;
const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.info.autoReset = false;
document.body.append(renderer.domElement);
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(70, innerWidth / innerHeight, 0.3, 4000);
cam.rotation.order = 'YXZ';

const post = new Post(renderer); post.setSize(innerWidth, innerHeight);
const t0 = performance.now();
const { sim, view, landmarks } = await loadWorld((f, l) => { info.textContent = `${(f * 100).toFixed(0)}% ${l}`; });
const loadMs = performance.now() - t0;
scene.add(view.group); view.attach(scene);
const t1 = performance.now(); view.prewarm(renderer, scene); renderer.getContext().finish();
console.log(`prewarm ${(performance.now() - t1).toFixed(0)} ms`);

const draw = (dt: number) => {
  cam.updateMatrixWorld();
  view.update(cam, { x: cam.position.x, y: cam.position.y - 1.5, z: cam.position.z }, dt);
  renderer.info.reset();
  post.render(scene, cam, { blur: 0, boost: 0, flash: 0 });
};
const g = { y: 0, nx: 0, ny: 0, nz: 0, surface: 0 };
/** y is measured from the ground found below yRef; pitch and yaw in radians. */
(window as any).shoot = async (x: number, up: number, z: number, yaw: number, pitch: number, yRef = 1e9, fov = 70) => {
  await view.ensure(x, z); sim.groundAt(x, z, yRef, g);
  cam.position.set(x, g.y + up, z); cam.rotation.set(pitch, yaw, 0); cam.fov = fov; cam.updateProjectionMatrix();
  for (let k = 0; k < 400 && (k < 3 || !view.tiles.settled); k++) draw(0);
  draw(0.016);
  info.textContent = '';
  return { ground: +g.y.toFixed(2), surface: g.surface, calls: renderer.info.render.calls, tris: renderer.info.render.triangles, megabytes: Math.round(view.tiles.bytes / 1e6) };
};
Object.assign(window, { sim, view, landmarks, loadMs, THREE, renderer, scene, cam, post, draw, ready: true });

const keys = new Set<string>();
addEventListener('keydown', e => keys.add(e.code)); addEventListener('keyup', e => keys.delete(e.code));
addEventListener('pointermove', e => { if (e.buttons) { cam.rotation.y -= e.movementX * 0.004; cam.rotation.x -= e.movementY * 0.004; } });
addEventListener('resize', () => { renderer.setSize(innerWidth, innerHeight); post.setSize(innerWidth, innerHeight); cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix(); });
const [x = 0, y = 30, z = 60, yaw = 0, pitch = -0.2] = location.hash.slice(1).split(',').filter(Boolean).map(Number);
cam.position.set(x, y, z); cam.rotation.set(pitch, yaw, 0); await view.ensure(x, z);
let prev = performance.now();
const move = new THREE.Vector3();
if (!new URLSearchParams(location.search).has('still')) renderer.setAnimationLoop(now => {
  const dt = Math.min(0.1, (now - prev) / 1000); prev = now;
  move.set(+keys.has('KeyD') - +keys.has('KeyA'), +keys.has('KeyE') - +keys.has('KeyQ'), +keys.has('KeyS') - +keys.has('KeyW'));
  cam.position.addScaledVector(move.applyEuler(cam.rotation), dt * (keys.has('ShiftLeft') ? 250 : 40));
  draw(dt);
  const p = cam.position, r = renderer.info.render;
  info.textContent = `${p.x.toFixed(1)}, ${p.y.toFixed(1)}, ${p.z.toFixed(1)}  yaw ${cam.rotation.y.toFixed(2)}\n${r.calls} draws  ${(r.triangles / 1e6).toFixed(2)} M tris  ${(view.tiles.bytes / 1e6).toFixed(0)} MB  loaded in ${loadMs.toFixed(0)} ms${view.wholeCounty ? '' : '  (built-in map only)'}`;
});
