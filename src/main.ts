/** Wiring and frame loop. Input -> fixed 120 Hz simulation -> interpolated car -> views -> render. */
import * as THREE from 'three';
import { Surface, type CarState, type DriveInput, type Frame, type GameEvent, type UiInput, type V3, type WorldSim } from './contracts';
import { clamp, damp, lerp, quatNlerp, smoothstep, wrapAngle } from './core/math';
import { applyPreset, T } from './sim/tuning';
import { makeCarState, Vehicle } from './sim/vehicle';
import { BoostSystem } from './sim/boost';
import { TrafficSystem } from './sim/traffic';
import { setStuntStorage, StuntSystem, StuntWorld } from './sim/stunts';
import { RaceSystem } from './game/race';
import { RACE, SPAWN, STUNTS } from './game/layout';
import { loadWorld } from './world/loadWorld';
import { ChaseCamera } from './view/camera';
import { CarView } from './view/carView';
import { Fx } from './view/fx';
import { Post } from './view/post';
import { TrafficView } from './view/trafficView';
import { StuntsView } from './view/stuntsView';
import { Hud } from './ui/hud';
import { Screens } from './ui/screens';
import { TuningPanel } from './ui/tuningPanel';
import { GameInput } from './input/input';
import { GameAudio } from './audio/audio';

const STEP = 1 / 120, MAX_STEPS = 14;
const app = document.getElementById('app')!, uiRoot = document.getElementById('ui')!;
const NO_UI: UiInput = { reset: false, start: false, back: false, confirm: false, cancel: false, up: false, down: false, left: false, right: false, toggleTuning: false, toggleMap: false, nextCamera: false, mute: false, lookBack: false, lookX: 0, lookY: 0 };
const PARKED: DriveInput = { steer: 0, throttle: 0, brake: 0, handbrake: false, boost: false };

function store<V>(key: string, fallback: V) {
  return { get(): V { try { const s = localStorage.getItem(key); return s ? JSON.parse(s) : fallback; } catch { return fallback; } }, set(v: V) { try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* private mode */ } } };
}

async function boot() {
  const screens = new Screens(uiRoot, {
    onResume: () => { play(); },
    onStartRace: () => { play(); startRace(); },
    onCancelRace: () => { showFinishIn = -1; race.cancel(); play(); },
    onReset: () => { play(); respawn(false); },
    onPreset: id => { applyPreset(id); panel.refresh(); },
  });
  screens.loading(0, 'Starting');

  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance', stencil: false });
  app.appendChild(renderer.domElement);
  renderer.shadowMap.enabled = true;
  const { sim: base, view: worldView, landmarks } = await loadWorld((f, label) => screens.loading(f, label));

  const found = store<string | null>('gr.stunts', null);
  setStuntStorage({ load: found.get, save: found.set });
  const world: WorldSim = new StuntWorld(base, STUNTS);
  const stunts = new StuntSystem(STUNTS, world);
  const car = new Vehicle(world), boost = new BoostSystem(), traffic = new TrafficSystem(world, 7), race = new RaceSystem(world, RACE);
  const input = new GameInput(renderer.domElement), audio = new GameAudio();
  const panel = new TuningPanel(uiRoot);
  const hud = new Hud(uiRoot, world, landmarks, STUNTS);

  const scene = new THREE.Scene(), chase = new ChaseCamera(), post = new Post(renderer);
  const carView = new CarView(), fx = new Fx(), trafficView = new TrafficView(), stuntsView = new StuntsView(STUNTS);
  worldView.attach(scene);
  hud.stunts = stunts;
  scene.add(worldView.group, carView.group, fx.group, trafficView.group, stuntsView.group);

  // ── state ──
  let paused = false, started = false, simTime = 0, acc = 0, hitStop = 0, flash = 0, boosting = false, muted = false;
  let street = '', streetTimer = 0, safeTimer = 0, last = performance.now(), wet = 0, showFinishIn = -1;
  const safe = { x: SPAWN.x, y: SPAWN.y, z: SPAWN.z, yaw: SPAWN.yaw };
  const shown = makeCarState(), prevPos: V3 = { x: 0, y: 0, z: 0 }, prevQuat = { x: 0, y: 0, z: 0, w: 1 }; let prevYaw = 0;
  let events: GameEvent[] = [], stepEvents: GameEvent[] = [];
  const emit = (e: GameEvent) => { stepEvents.push(e); };
  const frame: Frame = { dt: 0, time: 0, car: shown, input: PARKED, device: 'keyboard', boost: boost.state, traffic: traffic.cars, race: race.state, events, street: '', paused: false };

  car.teleport(SPAWN.x, SPAWN.y, SPAWN.z, SPAWN.yaw); traffic.reset(car); remember();

  /** Every way out of a menu ends here, whether by mouse, key or pad. Embedded pages also need the focus for keys. */
  function play() { started = true; paused = false; audio.unlock(); window.focus(); }
  addEventListener('pointerdown', () => window.focus(), true);
  const focusHint = document.createElement('div'); focusHint.textContent = 'Click the game to use the keyboard'; focusHint.hidden = true;
  focusHint.style.cssText = 'position:fixed;left:50%;top:22%;transform:translateX(-50%);z-index:14;padding:10px 18px;background:#1d2126e6;color:#fff;font:600 17px system-ui;border-radius:6px;pointer-events:none';
  uiRoot.appendChild(focusHint);
  function remember() { const s = car.state; Object.assign(prevPos, s.pos); Object.assign(prevQuat, s.quat); prevYaw = s.yaw; }
  function startRace() { showFinishIn = -1; race.start(car); stunts.reset(); traffic.reset(car); chase.snap(); remember(); }
  /** Back onto the road near the last good spot, pointing along it, already rolling. */
  function respawn(rolling = true) {
    if (atEdge()) { turnAround(); return; }
    const s = car.state, from = s.surface === Surface.Water || wet > 0 ? safe : { x: s.pos.x, y: s.pos.y, z: s.pos.z, yaw: s.yaw };
    const r = world.nearestRoad(from.x, from.y + 0.5, from.z, 400, e => e.cls !== 'service') ?? world.nearestRoad(safe.x, safe.y, safe.z, 800);
    if (r) {
      const e = world.graph.edges[r.edge], along = Math.abs(wrapAngle(r.yaw - from.yaw)) < Math.PI / 2 || e.oneway ? r.yaw : r.yaw + Math.PI;
      const off = e.oneway ? 0 : e.width * 0.24;          // right-hand lane
      car.teleport(r.x + Math.cos(along) * off, r.y, r.z - Math.sin(along) * off, along, rolling ? 14 : 0);
    } else car.teleport(SPAWN.x, SPAWN.y, SPAWN.z, SPAWN.yaw);
    wet = 0; chase.snap(); remember(); emit({ type: 'respawn' }); events.push(...stepEvents); stepEvents.length = 0; flash = 0.5;
  }
  const EDGE = 26;     // metres before the invisible wall at which the city hands the car back
  function atEdge() { const p = car.state.pos, b = world.bounds; return p.x < b.minX + EDGE || p.x > b.maxX - EDGE || p.z < b.minZ + EDGE || p.z > b.maxZ - EDGE; }
  /** Roads stop where the map does: carry the car over to a road leading back into town, keeping some speed. */
  function turnAround() {
    const s = car.state, b = world.bounds, cx = (b.minX + b.maxX) / 2, cz = (b.minZ + b.maxZ) / 2, l = Math.hypot(cx - s.pos.x, cz - s.pos.z) || 1;
    const inX = (cx - s.pos.x) / l, inZ = (cz - s.pos.z) / l, speed = clamp(s.speed * 0.6, 14, 45);
    const x = clamp(s.pos.x, b.minX + 90, b.maxX - 90), z = clamp(s.pos.z, b.minZ + 90, b.maxZ - 90);
    // a one-way carriageway only counts if it leads inwards
    const inward = (e: { pts: Float32Array }) => { const p = e.pts, n = p.length; return (p[n - 3] - p[0]) * inX + (p[n - 1] - p[2]) * inZ; };
    const r = world.nearestRoad(x, s.pos.y, z, 500, e => e.cls !== 'service' && Math.abs(inward(e)) > e.len * 0.4 && (!e.oneway || inward(e) > 0));
    if (r) {
      const e = world.graph.edges[r.edge], yaw = -Math.sin(r.yaw) * inX - Math.cos(r.yaw) * inZ > 0 ? r.yaw : r.yaw + Math.PI, off = e.oneway ? 0 : e.width * 0.24;
      car.teleport(r.x + Math.cos(yaw) * off, r.y, r.z - Math.sin(yaw) * off, yaw, speed);
    } else car.teleport(SPAWN.x, SPAWN.y, SPAWN.z, SPAWN.yaw);
    wet = 0; chase.snap(); remember(); events.push({ type: 'respawn' }); flash = 0.6;
  }
  panel.onRespawn = () => respawn(false);

  function simStep(drive: DriveInput) {
    stepEvents.length = 0;
    remember();
    const d = race.controlsLocked ? PARKED : drive;
    car.step(STEP, d, boosting, emit);
    traffic.step(STEP, car, emit);
    stunts.step(STEP, car, emit);
    race.step(STEP, car, emit);
    boosting = boost.step(STEP, car, d, world, stepEvents, emit) && !race.controlsLocked;
    simTime += STEP;

    const s = car.state;
    if (s.surface === Surface.Water && s.grounded) {
      if (wet === 0) emit({ type: 'splash', x: s.pos.x, y: s.pos.y, z: s.pos.z });
      wet += STEP; s.vel.x *= 0.985; s.vel.z *= 0.985;
    } else if (wet > 0) wet = Math.max(0, wet - STEP);
    for (const e of stepEvents) events.push(e);
  }

  function react(e: GameEvent) {
    switch (e.type) {
      case 'wallHit': if (!e.scrape) { input.rumble(clamp(e.impact / 25, 0.15, 1), 0.5, 160); if (e.impact > 18) { hitStop = 0.05; flash = 0.35; } } else input.rumble(0.12, 0.35, 60); break;
      case 'trafficHit': input.rumble(clamp(e.impact / 25, 0.4, 1), 0.8, 220); hitStop = clamp(e.impact / 400, 0.03, 0.09); flash = Math.max(flash, clamp(e.impact / 80, 0.1, 0.5)); break;
      case 'land': input.rumble(clamp(e.impact / 22, 0.1, 1), 0.2, 180); break;
      case 'boostStart': input.rumble(0.7, 0.6, 180); break;
      case 'nearMiss': input.rumble(0.1, 0.45, 70); break;
      case 'smash': input.rumble(0.6, 0.6, 140); if (e.kind === 'billboard') hitStop = 0.05; break;
      case 'raceFinish': showFinishIn = 1.6; break;
    }
  }

  /** One rendered frame. `real` = wall-clock seconds since the previous one. */
  function tick(real: number, render = true) {
    const dt = Math.min(real, 0.1);
    const { drive, ui, device } = input.poll(dt, car.state.speed);
    const menu = screens.open;
    if (menu) screens.handle(ui);
    else {
      if (ui.start) { paused = true; screens.showPause(race.state); }
      if (ui.reset) respawn();
      if (ui.toggleTuning) panel.toggle();
    }
    if (ui.mute) audio.setMuted(muted = !muted);
    if (!menu && ui.confirm && race.canStart(car)) startRace();
    const frozen = paused || (menu && started && race.state.phase !== 'finished');

    events.length = 0;
    if (!frozen) {
      hitStop = Math.max(0, hitStop - dt);
      acc += dt * T.timeScale * (hitStop > 0 ? 0.12 : 1);
      const d = started && !(menu && race.state.phase === 'finished') ? drive : PARKED;
      let n = 0; while (acc >= STEP && n < MAX_STEPS) { simStep(d); acc -= STEP; n++; }
      if (n === MAX_STEPS) acc = 0;
      frame.input = d;
    }

    // ── bookkeeping at frame rate ──
    const s = car.state;
    if ((safeTimer -= dt) <= 0 && s.grounded && s.speed > 4 && (s.surface === Surface.Road || s.surface === Surface.Deck)) { safeTimer = 0.5; safe.x = s.pos.x; safe.y = s.pos.y; safe.z = s.pos.z; safe.yaw = s.yaw; }
    if (atEdge()) turnAround();
    else if (wet > 0.55 || !Number.isFinite(s.pos.x + s.pos.y + s.pos.z)) respawn();
    if ((streetTimer -= dt) <= 0) { streetTimer = 0.15; const r = world.nearestRoad(s.pos.x, s.pos.y, s.pos.z, 16); const name = r ? world.graph.edges[r.edge].name : ''; if (name) street = name; else if (!r) street = ''; }
    for (const e of events) react(e);
    if (showFinishIn > 0 && (showFinishIn -= dt) <= 0) screens.showFinish(race.state);

    // ── interpolate ──
    const a = frozen ? 1 : clamp(acc / STEP, 0, 1); copyCar(s, shown);
    shown.pos.x = lerp(prevPos.x, s.pos.x, a); shown.pos.y = lerp(prevPos.y, s.pos.y, a); shown.pos.z = lerp(prevPos.z, s.pos.z, a);
    quatNlerp(prevQuat, s.quat, a, shown.quat); shown.yaw = prevYaw + wrapAngle(s.yaw - prevYaw) * a;

    frame.dt = frozen ? 0 : dt * T.timeScale; frame.time = simTime; frame.device = device; frame.street = street; frame.paused = frozen;
    let cu = menu ? NO_UI : ui;
    if (!started) { cu = { ...NO_UI, lookX: 0.55 + 0.25 * Math.sin(performance.now() / 9000) }; }
    const camFrame = frozen ? frame : { ...frame, dt };
    chase.update(camFrame, cu, world);
    flash = damp(flash, 0, 7, dt);
    if (!render) return;
    carView.update(frame); fx.update(frame, chase.camera); trafficView.update(traffic.cars, acc - STEP); stuntsView.update(frame, stunts);
    worldView.update(chase.camera, shown.pos, dt);
    hud.update(frame); if (ui.toggleMap && !menu) hud.toggleMap();
    panel.update(frame); audio.update(frame);
    const lost = started && !menu && device === 'keyboard' && !document.hasFocus(); if (focusHint.hidden === lost) focusHint.hidden = !lost;
    const fast = smoothstep(30, 92, s.speed);
    post.trackCar(shown.pos, chase.camera);
    post.render(scene, chase.camera, { blur: clamp(T.blur * (0.5 * fast + 0.5 * chase.boostMix * smoothstep(20, 60, s.speed)), 0, 1.5), boost: chase.boostMix, flash });
  }

  // ── resolution follows the GPU: drop quickly when frames run long, never oscillate ──
  let scale = Math.min(devicePixelRatio || 1, 1.75), slow = 0, seen = 0;
  const resize = () => { const w = innerWidth, h = innerHeight; renderer.setPixelRatio(scale); renderer.setSize(w, h); post.setSize(w, h); chase.camera.aspect = w / h; chase.camera.updateProjectionMatrix(); };
  addEventListener('resize', resize); resize();
  const govern = (real: number) => { if (++seen < 90 || document.hidden || real > 0.25) return; slow = damp(slow, real > 0.0205 ? 1 : 0, 1.2, real); if (slow > 0.6 && scale > 0.65) { scale = Math.max(0.65, scale * 0.85); slow = 0; seen = 0; resize(); } };

  screens.loading(1, 'Warming up'); chase.update({ ...frame, dt: 0.016 }, NO_UI, world); worldView.update(chase.camera, shown.pos, 0.016);
  worldView.prewarm(renderer, scene);
  screens.showTitle();
  const manual = new URLSearchParams(location.search).has('manual');   // tests drive the clock themselves
  if (!manual) renderer.setAnimationLoop(now => { const real = (now - last) / 1000; last = now; if (real <= 0) return; govern(real); tick(real); });
  addEventListener('visibilitychange', () => { if (document.hidden && started && !paused && !screens.open) { paused = true; screens.showPause(race.state); } });
  Object.assign(window, { __game: { car, world, traffic, boost, race, stunts, chase, renderer, scene, tick, respawn, startRace, T, frame, screens, hud, panel, begin: () => { screens.hide(); started = true; paused = false; } } });
}

function copyCar(a: CarState, b: CarState) {
  Object.assign(b.vel, a.vel); b.yawRate = a.yawRate; b.speed = a.speed; b.forwardSpeed = a.forwardSpeed; b.slipAngle = a.slipAngle; b.drifting = a.drifting; b.driftTime = a.driftTime;
  b.grounded = a.grounded; b.airTime = a.airTime; b.boosting = a.boosting; b.throttle = a.throttle; b.brake = a.brake; b.steer = a.steer; b.gear = a.gear; b.rpm = a.rpm; b.surface = a.surface; b.stun = a.stun;
  for (let i = 0; i < 4; i++) Object.assign(b.wheels[i], a.wheels[i]);
}

boot().catch(err => {
  console.error(err);
  const d = document.createElement('div'); d.style.cssText = 'position:fixed;inset:0;display:grid;place-items:center;background:#1d2126;color:#fff;font:16px system-ui;padding:24px;text-align:center';
  d.textContent = 'The prototype could not start: ' + (err?.message ?? err) + '. It needs a browser with WebGL 2.'; document.body.appendChild(d);
});
