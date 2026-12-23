/**
 * Dev page for ramps, gates and billboards: npx vite, then /tools/stuntview.html
 * Plays the real vehicle through the course. Scripts drive it through window.stunt (see the bottom).
 */
import * as THREE from 'three';
import type { Frame, GameEvent, StuntLayout } from '../src/contracts';
import { StuntSystem, StuntWorld } from '../src/sim/stunts';
import { TestWorld } from '../src/sim/testWorld';
import { Vehicle } from '../src/sim/vehicle';
import { PAL } from '../src/view/palette';
import { StuntsView } from '../src/view/stuntsView';

const layout: StuntLayout = {
  ramps: [
    { x: 0, y: 0, z: 0, yaw: 0, length: 16, width: 7, height: 2.5, name: 'Test jump' },
    { x: 0, y: 0, z: 330, yaw: 0, length: 16, width: 7, height: 2.5, name: 'Downhill' },
    { x: 240, y: 0, z: -40, yaw: -Math.PI / 2, length: 20, width: 9, height: 3, name: 'Side street' },
  ],
  gates: [{ x: 0, y: 0, z: 60, yaw: 0, width: 9 }, { x: 14, y: 0, z: 20, yaw: 0.5, width: 6 }],
  billboards: [{ x: 0, y: 0, z: -62, yaw: 0, width: 9, height: 4.5, bottom: 5 }, { x: -30, y: 0, z: 0, yaw: Math.PI / 2, width: 8, height: 4, bottom: 4 }],
};
const world = new StuntWorld(new TestWorld(), layout), sys = new StuntSystem(layout, world), view = new StuntsView(layout), car = new Vehicle(world);

const renderer = new THREE.WebGLRenderer({ antialias: true }); document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(PAL.sky); scene.fog = new THREE.Fog(PAL.horizon, 150, 900);
const camera = new THREE.PerspectiveCamera(62, 1, 0.3, 2000);
scene.add(new THREE.HemisphereLight(PAL.ambientSky, PAL.ambientGround, 1.7)); const sun = new THREE.DirectionalLight(PAL.sun, 2.4); sun.position.set(-60, 100, 50); scene.add(sun);
const ground = new THREE.PlaneGeometry(1600, 1600, 200, 200).rotateX(-Math.PI / 2), gp = ground.getAttribute('position');
for (let i = 0; i < gp.count; i++) gp.setY(i, (world.base as TestWorld).h(gp.getX(i), gp.getZ(i)));
ground.computeVertexNormals(); scene.add(new THREE.Mesh(ground, new THREE.MeshLambertMaterial({ color: PAL.road })));
const box = new THREE.Mesh(new THREE.BoxGeometry(1.96, 1, 4.6).translate(0, 0.75, 0), new THREE.MeshLambertMaterial({ color: PAL.player })); scene.add(box, view.group);

const events: GameEvent[] = []; let time = 0, chase = true;
const input = { steer: 0, throttle: 1, brake: 0, handbrake: false, boost: false };
function run(seconds: number, fps = 60) {
  for (let n = Math.round(seconds * fps); n > 0; n--) {
    for (let k = 0; k < 120 / fps; k++) { car.step(1 / 120, input, false, e => events.push(e)); sys.step(1 / 120, car, e => events.push(e)); time += 1 / 120; }
    view.update({ dt: 1 / fps, time, car: car.state } as Frame, sys);
  }
}
function draw() {
  const s = car.state; box.position.set(s.pos.x, s.pos.y, s.pos.z); box.quaternion.set(s.quat.x, s.quat.y, s.quat.z, s.quat.w);
  if (chase) { camera.position.set(s.pos.x + Math.sin(s.yaw) * 6.5, s.pos.y + 2.2, s.pos.z + Math.cos(s.yaw) * 6.5); camera.lookAt(s.pos.x - Math.sin(s.yaw) * 6, s.pos.y + 1, s.pos.z - Math.cos(s.yaw) * 6); }
  renderer.render(scene, camera);
}
const resize = () => { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }; addEventListener('resize', resize); resize();
const start = (z = 150, speed = 60, x = 0) => { events.length = 0; sys.reset(); car.teleport(x, 0, z, 0, speed); };
start(); run(1 / 60);
const look = (px: number, py: number, pz: number, tx: number, ty: number, tz: number) => { chase = false; camera.position.set(px, py, pz); camera.lookAt(tx, ty, tz); };
Object.assign(window, { stunt: { run, draw, start, look, follow: () => { chase = true; }, events, renderer, car, sys } });
if (!new URLSearchParams(location.search).has('manual')) renderer.setAnimationLoop(() => { run(1 / 60); if (car.state.pos.z < -400) start(); draw(); });
