/** Dev page for the car, FX and post pass: scripted car motion, no game code. `npx vite` then open /tools/fxview.html?s=drift */
import * as THREE from 'three';
import { CAR, Surface, type CarState, type Frame, type GameEvent } from '../src/contracts';
import { quatFromYawNormal, quatIdentity, quatMul, smoothstep, v3 } from '../src/core/math';
import { CarView } from '../src/view/carView';
import { Fx } from '../src/view/fx';
import { PAL } from '../src/view/palette';
import { Post } from '../src/view/post';

const q = new URLSearchParams(location.search), still = q.has('still');
const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: still }); renderer.shadowMap.enabled = true;
document.body.append(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(PAL.sky); scene.fog = new THREE.Fog(PAL.horizon, 200, 900);
scene.add(new THREE.HemisphereLight(PAL.ambientSky, PAL.ambientGround, 1.9));
const sun = new THREE.DirectionalLight(PAL.sun, 3.3); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -30, right: 30, top: 30, bottom: -30, far: 200 }); scene.add(sun, sun.target);
const box = (x: number, y: number, z: number, sx: number, sy: number, sz: number, c: number) => { const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), new THREE.MeshLambertMaterial({ color: c })); m.position.set(x, y, z); m.receiveShadow = m.castShadow = sy > 1; m.receiveShadow = true; scene.add(m); return m; };
box(0, -0.25, -700, 26, 0.5, 2000, PAL.road); box(-113, -0.28, -700, 200, 0.5, 2000, PAL.grass); box(113, -0.28, -700, 200, 0.5, 2000, PAL.grass);
for (let i = 0; i < 160; i++) box(0, 0.003, 100 - i * 10, 0.18, 0.01, 4, PAL.paintYellow);
for (const s of [-1, 1]) for (let i = 0; i < 40; i++) box(s * (32 + (i * 7 % 5) * 2), 8 + (i * 13 % 7) * 2, 60 - i * 34, 20, 16 + (i * 13 % 7) * 4, 26, [PAL.commercial, PAL.tower, PAL.house][i % 3]);
box(13.4, 0.5, -700, 0.5, 1, 2000, PAL.barrier);

const car = new CarView(), fx = new Fx(), post = new Post(renderer); scene.add(car.group, fx.group);
const cam = new THREE.PerspectiveCamera(62, 1.78, 0.3, 4000);
const wheels = () => Array.from({ length: 4 }, () => ({ comp: 0, spin: 0, steer: 0, contact: true, slip: 0, x: 0, y: 0, z: 0, surface: Surface.Road }));
const c: CarState = { pos: v3(), vel: v3(), quat: quatIdentity(), yaw: 0, yawRate: 0, speed: 0, forwardSpeed: 0, slipAngle: 0, drifting: false, driftTime: 0, grounded: true, airTime: 0, boosting: false, throttle: 0, brake: 0, steer: 0, gear: 1, rpm: 0, surface: Surface.Road, wheels: wheels(), stun: 0 };
let events: GameEvent[] = [], t = 0, camYaw = 0, orbit = 0;
const DT = 1 / 60;

/** Each scenario sets velocity, yaw, slip and events for time t. */
const SCN: Record<string, (t: number) => void> = {
  idle: () => { },
  brake: () => { go(18, 0); c.brake = 1; },
  boost: t => { go(80, 0); if (!c.boosting) events.push({ type: 'boostStart' }); c.boosting = true; },
  ignite: t => { go(60, 0); if (t > 0.5 && !c.boosting) { events.push({ type: 'boostStart' }); c.boosting = true; } },
  drift: t => { const a = 0.6 * smoothstep(0, 0.4, t); c.yaw = 0.55 * t; go(34, a); slip(0.85 * smoothstep(0.1, 0.4, t), 0.35); steer(-0.4); c.drifting = true; },
  burnout: () => { go(0.5, 0); slip(1, 0); },
  wall: t => { c.pos.x = 12.1; go(52, 0); events.push({ type: 'wallHit', x: 13.1, y: 0.5, z: c.pos.z - 1.6, impact: 3, scrape: true }); },
  hit: t => { c.pos.x = 11.9; go(30, 0); if (Math.round(t / DT) === 30) events.push({ type: 'wallHit', x: 13.1, y: 0.6, z: c.pos.z - 2, impact: 28, scrape: false }); },
  crash: t => { go(48, 0); if (Math.round(t / DT) === 30) events.push({ type: 'trafficHit', x: c.pos.x + 0.5, y: 0.7, z: c.pos.z - 2.4, impact: 30 }); },
  air: t => { go(60, 0); c.pos.y = Math.max(0, 9 * t - 10 * t * t); const up = c.pos.y > 0.02; contact(!up); tilt(up ? 0.12 : 0); if (!up && t > 0.5 && !c.grounded) events.push({ type: 'land', impact: 14, airTime: 0.9, clean: 1 }); c.grounded = !up; },
  grass: () => { c.pos.x = -20; go(36, 0.1); surf(Surface.Grass); },
  splash: t => { go(14, 0); if (Math.round(t / DT) === 18) events.push({ type: 'splash', x: c.pos.x, y: 0, z: c.pos.z }); },
};
function go(v: number, slipAng: number) {
  const h = c.yaw - slipAng; c.vel.x = -Math.sin(h) * v; c.vel.z = -Math.cos(h) * v; c.speed = v; c.forwardSpeed = v * Math.cos(slipAng); c.slipAngle = slipAng;
}
const slip = (r: number, f: number) => c.wheels.forEach((w, i) => { w.slip = i > 1 ? r : f; });
const steer = (a: number) => { c.wheels[0].steer = c.wheels[1].steer = a; };
const contact = (b: boolean) => c.wheels.forEach(w => { w.contact = b; w.comp = b ? 0 : -0.12; });
const surf = (s: Surface) => { c.surface = s; c.wheels.forEach(w => { w.surface = s; }); };
let pitch = 0; const tilt = (a: number) => { pitch = a; };

const input = { steer: 0, throttle: 0, brake: 0, handbrake: false, boost: false };
const frame = () => ({ dt: DT, time: t, car: c, input, device: 'gamepad', boost: { amount: 1, active: c.boosting, chain: 0, oncomingTime: 0 }, traffic: [], race: null as never, events, street: '', paused: false }) as Frame;
let flash = 0, blurAmt = 0;
function step(name: string) {
  events = []; SCN[name](t); t += DT;
  c.pos.x += c.vel.x * DT; c.pos.z += c.vel.z * DT;
  quatFromYawNormal(c.yaw, 0, 1, 0, c.quat); if (pitch) quatMul(c.quat, { x: Math.sin(pitch / 2), y: 0, z: 0, w: Math.cos(pitch / 2) }, c.quat);
  const s = Math.sin(c.yaw), k = Math.cos(c.yaw);
  c.wheels.forEach((w, i) => { const lx = (i % 2 ? 1 : -1) * CAR.track / 2, lz = (i > 1 ? 1 : -1) * CAR.wheelBase / 2; w.x = c.pos.x + k * lx + s * lz; w.z = c.pos.z - s * lx + k * lz; w.y = 0; w.spin += c.forwardSpeed / CAR.wheelRadius * DT; });
  camYaw = c.yaw - c.slipAngle * 0.6 + orbit;
  const kph = c.speed / 67, d = Number(q.get('d') ?? 5.6) + (c.boosting ? 0.9 : 0), h = Number(q.get('h') ?? 1.75);
  cam.position.set(c.pos.x + Math.sin(camYaw) * d, (c.pos.y * 0.7) + h, c.pos.z + Math.cos(camYaw) * d); cam.lookAt(c.pos.x, c.pos.y * 0.85 + 1, c.pos.z);
  cam.fov = 62 + 16 * Math.min(1, kph) + (c.boosting ? 11 : 0); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
  sun.position.set(c.pos.x + 40, 70, c.pos.z + 45); sun.target.position.set(c.pos.x, 0, c.pos.z);
  for (const e of events) if (e.type === 'trafficHit' || (e.type === 'wallHit' && !e.scrape)) flash = 0.7;
  flash *= 0.86; blurAmt = smoothstep(30, 85, c.speed) * (c.boosting ? 1 : 0.6);
  const f = frame(); car.update(f); fx.update(f, cam);
}
function draw() { post.trackCar(c.pos, cam); post.render(scene, cam, { blur: q.has('noblur') ? 0 : blurAmt, boost: c.boosting ? 1 : 0, flash }); }
function size() { renderer.setSize(innerWidth, innerHeight); post.setSize(innerWidth, innerHeight); cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix(); }
size(); addEventListener('resize', size); post.enabled = !q.has('direct');

function reset() { t = 0; Object.assign(c.pos, { x: 4, y: 0, z: 0 }); c.yaw = 0; c.boosting = false; c.brake = 0; c.grounded = true; pitch = 0; go(0, 0); slip(0, 0); steer(0); contact(true); surf(Surface.Road); events = [{ type: 'respawn' }]; fx.update(frame(), cam); }
let name = q.get('s') ?? 'drift'; orbit = Number(q.get('orbit') ?? 0);
Object.assign(window, {
  /** Runs a scenario for `sec` seconds off screen, then draws one picture. */
  shot(s: string, sec: number, orb = 0) { name = s; orbit = orb; reset(); for (let i = 0; i < Math.round(sec / DT); i++) step(name); draw(); renderer.info.autoReset = false; renderer.info.reset(); draw(); return { tris: car.tris, calls: renderer.info.render.calls, triangles: renderer.info.render.triangles }; },
  dbg: { car, fx, post, scene, cam, renderer },
});
if (!still) {
  const bar = document.getElementById('bar')!;
  for (const k of Object.keys(SCN)) { const b = document.createElement('button'); b.textContent = k; b.onclick = () => { name = k; reset(); }; bar.append(b); }
  reset(); renderer.setAnimationLoop(() => { step(name); if (t > 5) reset(); draw(); });
}
