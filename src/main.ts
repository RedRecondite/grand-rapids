/** Wiring and frame loop. Input -> fixed 120 Hz simulation -> interpolated car -> views -> render. */
import * as THREE from 'three';
import { Surface, type CarState, type DriveInput, type Frame, type GameEvent, type GroundHit, type UiInput, type V3, type WorldSim } from './contracts';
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
import { guessStep, QUALITY, QualityGovernor } from './view/quality';
import { TrafficView } from './view/trafficView';
import { StuntsView } from './view/stuntsView';
import { RaceView } from './view/raceView';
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
    onReset: () => { play(); events.length = 0; respawn(false); },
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
  const carView = new CarView(), fx = new Fx(), trafficView = new TrafficView(), stuntsView = new StuntsView(STUNTS), raceView = new RaceView(RACE, world);
  worldView.attach(scene);
  hud.stunts = stunts;
  scene.add(worldView.group, carView.group, fx.group, trafficView.group, stuntsView.group, raceView.group);

  // ── state ──
  let paused = false, started = false, simTime = 0, acc = 0, hitStop = 0, flash = 0, boosting = false, muted = false;
  let street = '', streetTimer = 0, safeTimer = 0, last = performance.now(), wet = 0, showFinishIn = -1, edgeRest = 0, stuckFor = 0, swallow = false;
  const safe = { x: SPAWN.x, y: SPAWN.y, z: SPAWN.z, yaw: SPAWN.yaw };
  const shown = makeCarState(), prevPos: V3 = { x: 0, y: 0, z: 0 }, prevQuat = { x: 0, y: 0, z: 0, w: 1 }; let prevYaw = 0;
  let events: GameEvent[] = [], stepEvents: GameEvent[] = [];
  const emit = (e: GameEvent) => { stepEvents.push(e); };
  const frame: Frame = { dt: 0, time: 0, car: shown, input: PARKED, device: 'keyboard', boost: boost.state, traffic: traffic.cars, race: race.state, events, street: '', paused: false };

  car.teleport(SPAWN.x, SPAWN.y, SPAWN.z, SPAWN.yaw); traffic.reset(car); remember();

  /** Every way out of a menu ends here, whether by mouse, key or pad. Embedded pages also need the focus for keys. */
  function play() { started = true; paused = false; swallow = true; audio.unlock(); window.focus(); }
  addEventListener('pointerdown', () => window.focus(), true);
  const focusHint = document.createElement('div'); focusHint.textContent = 'Click the game to use the keyboard'; focusHint.hidden = true;
  focusHint.style.cssText = 'position:fixed;left:50%;top:22%;transform:translateX(-50%);z-index:14;padding:10px 18px;background:#1d2126e6;color:#fff;font:600 17px system-ui;border-radius:6px;pointer-events:none';
  uiRoot.appendChild(focusHint);
  function remember() { const s = car.state; Object.assign(prevPos, s.pos); Object.assign(prevQuat, s.quat); prevYaw = s.yaw; }
  function startRace() { showFinishIn = -1; race.start(car); boost.reset(); boosting = false; hitStop = wet = 0; stunts.reset(); traffic.reset(car); events.push({ type: 'respawn' }); chase.snap(); remember(); }
  /** Back onto the road near the last good spot, pointing along it, already rolling. */
  function respawn(rolling = true) {
    if (atEdge()) { turnAround(); return; }
    const s = car.state, from = s.surface === Surface.Water || wet > 0 ? safe : { x: s.pos.x, y: s.pos.y, z: s.pos.z, yaw: s.yaw };
    const r = world.nearestRoad(from.x, from.y + 0.5, from.z, 400, e => e.cls !== 'service') ?? world.nearestRoad(safe.x, safe.y, safe.z, 800);
    if (r) {
      // face the way the car was going, or in a race the way the suggested route goes
      const e = world.graph.edges[r.edge], q = race.state.route, racing = race.state.phase === 'racing' && q.length >= 4;
      const k = Math.min(q.length - 2, 6), want = racing ? Math.atan2(-(q[k] - q[0]), -(q[k + 1] - q[1])) : from.yaw;
      const along = Math.abs(wrapAngle(r.yaw - want)) < Math.PI / 2 || (e.oneway && !racing) ? r.yaw : r.yaw + Math.PI;
      const off = e.oneway ? 0 : e.width * 0.24;          // right-hand lane
      car.teleport(r.x + Math.cos(along) * off, r.y, r.z - Math.sin(along) * off, along, rolling ? 14 : 0);
    } else car.teleport(SPAWN.x, SPAWN.y, SPAWN.z, SPAWN.yaw);
    placed(0.5);
  }
  /** After any relocation of the car. */
  function placed(blink: number) {
    const p = car.state; traffic.clearAround(p.pos.x, p.pos.y, p.pos.z, p.yaw, 50, 22);
    wet = stuckFor = 0; chase.snap(); remember(); events.push({ type: 'respawn' }); flash = blink;
  }
  /** True once the car has been below a roof, inside the walls, for most of a second. */
  let inside = 0; const above: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };
  function indoors(dt: number) {
    const p = car.state.pos, roof = base.groundAt(p.x, p.z, 1e4, above) && above.surface === Surface.Parking && above.y > p.y + 2.5;
    inside = roof ? inside + dt : 0; if (inside < 0.8) return false; inside = 0; return true;
  }
  const EDGE = 26;     // metres before the invisible wall at which the city hands the car back
  function atEdge() { const p = car.state.pos, b = world.bounds; return p.x < b.minX + EDGE || p.x > b.maxX - EDGE || p.z < b.minZ + EDGE || p.z > b.maxZ - EDGE; }
  /** Roads stop where the map does: carry the car over to a road leading back into town, keeping some speed. */
  function turnAround() {
    const s = car.state, b = world.bounds, cx = (b.minX + b.maxX) / 2, cz = (b.minZ + b.maxZ) / 2, l = Math.hypot(cx - s.pos.x, cz - s.pos.z) || 1;
    const inX = (cx - s.pos.x) / l, inZ = (cz - s.pos.z) / l, speed = clamp(s.speed * 0.6, 14, 45);
    // a one-way carriageway only counts if it leads inwards
    const inward = (e: { pts: Float32Array }) => { const p = e.pts, n = p.length; return (p[n - 3] - p[0]) * inX + (p[n - 1] - p[2]) * inZ; };
    const safeSpot = (q: { x: number; z: number } | null) => !!q && q.x > b.minX + EDGE + 15 && q.x < b.maxX - EDGE - 15 && q.z > b.minZ + EDGE + 15 && q.z < b.maxZ - EDGE - 15;
    let r = null;
    for (const m of [90, 150, 250, 400]) {
      r = world.nearestRoad(clamp(s.pos.x, b.minX + m, b.maxX - m), s.pos.y, clamp(s.pos.z, b.minZ + m, b.maxZ - m), 500, e => e.cls !== 'service' && Math.abs(inward(e)) > e.len * 0.4 && (!e.oneway || inward(e) > 0));
      if (safeSpot(r)) break; r = null;
    }
    if (r) {
      const e = world.graph.edges[r.edge], yaw = -Math.sin(r.yaw) * inX - Math.cos(r.yaw) * inZ > 0 ? r.yaw : r.yaw + Math.PI, off = e.oneway ? 0 : e.width * 0.24;
      car.teleport(r.x + Math.cos(yaw) * off, r.y, r.z - Math.sin(yaw) * off, yaw, speed);
    } else car.teleport(SPAWN.x, SPAWN.y, SPAWN.z, SPAWN.yaw);
    edgeRest = 0.5; placed(0.6);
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

  /** Across the finish line the car drives itself: stay on the road and brake to a stop behind the result screen. */
  function coolDown(): DriveInput {
    const s = car.state, r = world.nearestRoad(s.pos.x, s.pos.y, s.pos.z, 40); let steer = 0;
    if (r && s.speed > 3) {
      const yaw = Math.abs(wrapAngle(r.yaw - s.yaw)) < Math.PI / 2 ? r.yaw : r.yaw + Math.PI, side = (s.pos.x - r.x) * Math.cos(yaw) - (s.pos.z - r.z) * Math.sin(yaw);
      steer = clamp(-(wrapAngle(yaw - s.yaw) + clamp(side * 0.04, -0.35, 0.35)) * 3, -0.45, 0.45);       // below the drift threshold
    }
    return { steer, throttle: 0, brake: s.forwardSpeed > 1.5 ? 0.5 : 0, handbrake: false, boost: false };
  }

  /** One rendered frame. `real` = wall-clock seconds since the previous one. */
  function tick(real: number, render = true) {
    const dt = Math.min(real, 0.1);
    events.length = 0;
    const { drive, ui, device } = input.poll(dt, car.state.speed);
    const menu = screens.open;
    if (menu) screens.handle(ui);
    else {
      if (hud.mapOpen && (ui.start || ui.cancel || ui.toggleMap)) hud.toggleMap();
      else if (ui.toggleMap) hud.toggleMap();
      else if (ui.start) { paused = true; screens.showPause(race.state); }
      if (ui.reset && !hud.mapOpen) respawn();
      if (ui.toggleTuning) panel.toggle();
    }
    if (ui.mute) audio.setMuted(muted = !muted);
    if (!menu && !hud.mapOpen && ui.confirm && race.canStart(car)) startRace();
    // the button that closed a menu is also boost or handbrake: wait until it has been let go
    if (swallow) { if (drive.boost || drive.handbrake) drive.boost = drive.handbrake = false; else swallow = false; }
    const frozen = paused || hud.mapOpen || (menu && started && race.state.phase !== 'finished');

    if (!frozen) {
      hitStop = Math.max(0, hitStop - dt);
      acc += dt * T.timeScale * (hitStop > 0 ? 0.12 : 1);
      const d = !started ? PARKED : race.state.phase === 'finished' ? coolDown() : drive;
      let n = 0; while (acc >= STEP && n < MAX_STEPS) { simStep(d); acc -= STEP; n++; }
      if (n === MAX_STEPS) acc = 0;
      frame.input = d;
    }

    // ── bookkeeping at frame rate ──
    const s = car.state;
    if ((safeTimer -= dt) <= 0 && s.grounded && s.speed > 4 && (s.surface === Surface.Road || s.surface === Surface.Deck)) { safeTimer = 0.5; safe.x = s.pos.x; safe.y = s.pos.y; safe.z = s.pos.z; safe.yaw = s.yaw; }
    edgeRest -= dt;
    // wedged against something with the pedals down: put the car back on the road
    stuckFor = !frozen && started && race.state.phase !== 'countdown' && s.speed < 0.6 && (frame.input.throttle > 0.5 || frame.input.brake > 0.5) ? stuckFor + dt : 0;
    if (atEdge() && edgeRest <= 0) turnAround();
    else if (stuckFor > 3 || indoors(dt)) respawn(false);
    else if (wet > 0.55 || !Number.isFinite(s.pos.x + s.pos.y + s.pos.z)) respawn();
    if ((streetTimer -= dt) <= 0) { streetTimer = 0.15; const r = world.nearestRoad(s.pos.x, s.pos.y, s.pos.z, 16); const name = r ? world.graph.edges[r.edge].name : ''; if (name) street = name; else if (!r) street = ''; }
    for (const e of events) react(e);
    if (showFinishIn > 0 && !frozen && !menu && (showFinishIn -= dt) <= 0) screens.showFinish(race.state);

    // ── interpolate ──
    const a = clamp(acc / STEP, 0, 1); copyCar(s, shown);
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
    raceView.update(frame); hud.update(frame);
    panel.update(frame); audio.update(frame);
    const lost = started && !menu && device === 'keyboard' && !document.hasFocus(); if (focusHint.hidden === lost) focusHint.hidden = !lost;
    const fast = smoothstep(30, 92, s.speed);
    post.trackCar(shown.pos, chase.camera);
    post.render(scene, chase.camera, { blur: clamp(T.blur * (0.5 * fast + 0.5 * chase.boostMix * smoothstep(20, 60, s.speed)), 0, 1.5), boost: chase.boostMix, flash });
  }

  // ── resolution follows the GPU: drop quickly when frames run long, never oscillate ──
  let maxDpr = 1.5, cpuMs = 0;
  const resize = () => { const w = innerWidth, h = innerHeight; renderer.setPixelRatio(Math.min(devicePixelRatio || 1, maxDpr)); renderer.setSize(w, h); post.setSize(w, h); chase.camera.aspect = w / h; chase.camera.updateProjectionMatrix(); };
  const remembered = store<number | null>('gr.quality', null); let shownLevel = '';
  const quality = new QualityGovernor(remembered.get() ?? guessStep(renderer.getContext() as WebGL2RenderingContext), (level, resolution, step) => {
    const q = QUALITY[level]; post.resolution = resolution; remembered.set(step);
    if (level === shownLevel) return; shownLevel = level;
    post.setQuality(q.post); worldView.setQuality(q.viewFar, q.shadow); maxDpr = q.maxDpr; resize();
  });
  addEventListener('resize', resize);

  screens.loading(1, 'Warming up'); chase.update({ ...frame, dt: 0.016 }, NO_UI, world); worldView.update(chase.camera, shown.pos, 0.016);
  stuntsView.prepare(stunts); worldView.prewarm(renderer, scene); post.prewarm();
  screens.showTitle();
  const manual = new URLSearchParams(location.search).has('manual');   // tests drive the clock themselves
  if (!manual) renderer.setAnimationLoop(now => { const real = (now - last) / 1000; last = now; if (real <= 0) return; quality.frame(real, post.gpuMs, cpuMs); const t = performance.now(); tick(real); cpuMs = damp(cpuMs, performance.now() - t, 2, real); });
  addEventListener('visibilitychange', () => { if (document.hidden && started && !paused && !screens.open) { paused = true; screens.showPause(race.state); } });
  Object.assign(window, { __game: { post, quality, worldView, car, world, traffic, boost, race, stunts, chase, renderer, scene, tick, respawn, startRace, T, frame, screens, hud, panel, begin: () => { screens.hide(); started = true; paused = false; } } });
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
