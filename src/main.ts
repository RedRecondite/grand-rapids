/** Wiring and frame loop. Input -> fixed 120 Hz simulation -> interpolated car -> views -> render. */
import * as THREE from 'three';
import { Surface, type CarState, type DriveInput, type Frame, type GameEvent, type GroundHit, type NearestRoad, type RoadEdge, type UiInput, type V3, type WorldSim } from './contracts';
import { clamp, damp, lerp, quatNlerp, smoothstep, wrapAngle } from './core/math';
import { applyPreset, T } from './sim/tuning';
import { makeCarState, Vehicle } from './sim/vehicle';
import { BoostSystem } from './sim/boost';
import { TrafficSystem } from './sim/traffic';
import { setStuntStorage, StuntSystem, StuntWorld } from './sim/stunts';
import { RaceSystem } from './game/race';
import { roadIndex } from './sim/roadIndex';
import { RACES, SPAWN, SPAWNS, STUNTS } from './game/layout';
import { placeAt, towns } from './game/places';
import { county, loadWorld } from './world/loadWorld';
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

const STEP = 1 / 120, MAX_STEPS = 14, EDGE = 26 /* metres before the edge of the map at which the car is handed back */;
const app = document.getElementById('app')!, uiRoot = document.getElementById('ui')!;
const NO_UI: UiInput = { reset: false, start: false, back: false, confirm: false, cancel: false, up: false, down: false, left: false, right: false, toggleTuning: false, toggleMap: false, nextCamera: false, mute: false, lookBack: false, lookX: 0, lookY: 0 };
const PARKED: DriveInput = { steer: 0, throttle: 0, brake: 0, handbrake: false, boost: false };

function store<V>(key: string, fallback: V) {
  return { get(): V { try { const s = localStorage.getItem(key); return s ? JSON.parse(s) : fallback; } catch { return fallback; } }, set(v: V) { try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* private mode */ } } };
}

async function boot() {
  const screens = new Screens(uiRoot, {
    onResume: () => { play(); },
    onStartRace: id => { play(); startRace(id); },
    onSpawn: id => { play(); startFrom(id); },
    onMap: () => { play(); hud.toggleMap(); },
    onCancelRace: () => { showFinishIn = -1; race.cancel(); play(); },
    onReset: () => { play(); respawn(false); },
    onPreset: id => { applyPreset(id); panel.refresh(); },
  });
  screens.loading(0, 'Starting');

  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance', stencil: false });
  app.appendChild(renderer.domElement);
  renderer.shadowMap.enabled = true;
  const { sim: base, view: worldView, landmarks, places: named, rest } = await loadWorld((f, label) => screens.loading(f, label));

  const found = store<string | null>('gr.stunts', null);
  setStuntStorage({ load: found.get, save: found.set });
  const world: WorldSim = new StuntWorld(base, STUNTS);
  const stunts = new StuntSystem(STUNTS, world);
  const car = new Vehicle(world), boost = new BoostSystem(), traffic = new TrafficSystem(world, 7), race = new RaceSystem(world, RACES);
  const input = new GameInput(renderer.domElement), audio = new GameAudio();
  const panel = new TuningPanel(uiRoot);
  const spawns = SPAWNS.filter(s => base.edgeDistance(s.x, s.z) > EDGE);
  const places = towns(named), hud = new Hud(uiRoot, world, landmarks, STUNTS, { places, races: race.races, spawns, outline: base.world.edge, water: base.world.water });
  screens.races = race.races; screens.spawns = spawns;
  const missing = (still = '') => `The rest of Kent County ${still}could not be loaded. For now there is only central Grand Rapids`, RENEWED = 'The map has been updated. Reload the page.';
  if (rest === 'none') screens.about = 'This page only contains central Grand Rapids. The rest of Kent County needs the hosted game: the dist folder, with its map folder, on any web server (npx vite preview, for example)';
  else if (rest === 'outdated') { screens.about = RENEWED; screens.remedy = { label: 'Reload', act: () => location.reload() }; }
  else if (rest === 'failed') { screens.about = missing(); screens.remedy = { label: 'Try again', act: tryAgain }; }
  /** Is the county to be had by now? It then takes a fresh start: roads, races and maps are all made from the one file. The page is only given up once the server has proved to be there. */
  async function tryAgain() {
    const back = started ? () => screens.showPause(race.state) : () => screens.showTitle(), wait = (failed: number) => screens.loading(0.1 + 0.2 * failed, failed ? `Loading map, attempt ${failed + 1}` : 'Loading map');
    wait(0); const { rest } = await county(base.world.build, wait); if (rest === 'here' || rest === 'outdated') { screens.loading(1, 'Starting'); location.reload(); return; }
    screens.about = missing('still '); back();
  }

  const scene = new THREE.Scene(), chase = new ChaseCamera(), post = new Post(renderer);
  const carView = new CarView(), fx = new Fx(), trafficView = new TrafficView(), stuntsView = new StuntsView(STUNTS), raceView = new RaceView(race.races, world);
  worldView.attach(scene);
  hud.stunts = stunts;
  scene.add(worldView.group, carView.group, fx.group, trafficView.group, stuntsView.group, raceView.group);

  // ── state ──
  let paused = false, started = false, simTime = 0, acc = 0, hitStop = 0, flash = 0, boosting = false, muted = false;
  let street = '', place = '', streetTimer = 0, safeTimer = 0, last = performance.now(), wet = 0, showFinishIn = -1, edgeRest = 0, stuckFor = 0, loadingFor = 0, staleFor = 0, swallow = false;
  const safe = { x: SPAWN.x, y: SPAWN.y, z: SPAWN.z, yaw: SPAWN.yaw };
  const shown = makeCarState(), prevPos: V3 = { x: 0, y: 0, z: 0 }, prevQuat = { x: 0, y: 0, z: 0, w: 1 }; let prevYaw = 0;
  /** What happened since the last frame. Clicks and finished loading add to it between frames, so only what a frame has `seen` is dropped. */
  const events: GameEvent[] = [], stepEvents: GameEvent[] = []; let seen = 0;
  const emit = (e: GameEvent) => { stepEvents.push(e); };
  const frame: Frame = { dt: 0, time: 0, car: shown, input: PARKED, device: 'keyboard', boost: boost.state, traffic: traffic.cars, race: race.state, events, street: '', place: '', paused: false };

  if (!world.loaded(SPAWN.x, SPAWN.z, 200)) await worldView.ensure(SPAWN.x, SPAWN.z);
  car.teleport(SPAWN.x, SPAWN.y, SPAWN.z, SPAWN.yaw); traffic.reset(car); remember();

  /** Every way out of a menu ends here, whether by mouse, key or pad. Embedded pages also need the focus for keys. */
  function play() { started = true; paused = false; swallow = true; audio.unlock(); window.focus(); }
  addEventListener('pointerdown', () => window.focus(), true);
  const note = document.createElement('div'); note.hidden = true; note.setAttribute('role', 'status');
  note.style.cssText = 'position:fixed;left:50%;top:22%;transform:translateX(-50%);z-index:14;padding:10px 18px;background:#1d2126e6;color:#fff;font:600 17px system-ui;border-radius:6px;pointer-events:none';
  uiRoot.appendChild(note);
  function say(text: string) { if (note.textContent !== text) note.textContent = text; note.hidden = !text; }
  function remember() { const s = car.state; Object.assign(prevPos, s.pos); Object.assign(prevQuat, s.quat); prevYaw = s.yaw; }

  // ── moving the car ──
  /** Runs `arrive` once the ground around (x,z) is there: at once, or after loading it. A later trip replaces one that is still waiting. */
  let trip = 0, waiting = false, noWay = 0;
  function go(x: number, z: number, arrive: () => void) {
    const id = ++trip; waiting = false; noWay = 0;
    if (world.loaded(x, z, 200)) { worldView.leave(); arrive(); return; }
    waiting = true;
    worldView.ensure(x, z).then(() => { if (id === trip) { waiting = false; arrive(); } }, err => { console.error(err); if (id === trip) { waiting = false; noWay = 5; } });
  }
  /** The car stands somewhere else, on a road: that is the last good spot now, and the sign names the street there, or none. Driving over a short piece without a name keeps it. */
  function arrived() { const s = car.state; safe.x = s.pos.x; safe.y = s.pos.y; safe.z = s.pos.z; safe.yaw = s.yaw; street = ''; streetTimer = 0; }
  function startRace(id?: string) {
    const def = race.races.find(r => r.id === id) ?? race.state.def; showFinishIn = -1;
    go(def.start.x, def.start.z, () => { race.start(car, def); boost.reset(); boosting = false; hitStop = wet = 0; stunts.reset(); traffic.reset(car); events.push({ type: 'respawn' }); chase.snap(); arrived(); remember(); });
  }
  const DRIVABLE = (e: RoadEdge) => !e.outside && e.cls !== 'service';
  /** Into the right-hand lane of a road, pointing whichever way along it is closer to `yaw`. A one-way street has only one, except in a race. */
  function onRoad(r: NearestRoad, yaw: number, speed: number, anyWay = false) {
    const e = world.graph.edges[r.edge], along = Math.abs(wrapAngle(r.yaw - yaw)) < Math.PI / 2 || (e.oneway && !anyWay) ? r.yaw : r.yaw + Math.PI, off = e.oneway ? 0 : e.width * 0.24;
    car.teleport(r.x + Math.cos(along) * off, r.y, r.z - Math.sin(along) * off, along, speed);
  }
  /** Go on driving from the road nearest to a spot anywhere on the map. A race or a destination ends only once the car is there. */
  function driveFrom(x: number, z: number, yaw = car.state.yaw) {
    const r = roadIndex(world.graph).nearest(x, z, 3000, e => !e.outside); if (!r) return;
    go(r.x, r.z, () => { race.cancel(); race.clearDestination(); showFinishIn = -1; onRoad(r, yaw, 0); boost.reset(); boosting = false; placed(0.5); traffic.reset(car); });
  }
  function startFrom(id: string) { const s = SPAWNS.find(q => q.id === id); if (s) driveFrom(s.x, s.z, s.yaw); }
  hud.mapActions = {
    setDestination: (x, z, label) => race.setDestination(car, x, z, label), clearDestination: () => race.clearDestination(), close: () => { hud.toggleMap(); swallow = true; },
    driveFrom: (x, z) => { hud.toggleMap(); play(); driveFrom(x, z); }, spawn: id => { hud.toggleMap(); play(); startFrom(id); },
  };
  /** Back onto the road near the last good spot, pointing along it, already rolling. */
  function respawn(rolling = true) {
    if (atEdge()) { turnAround(); return; }
    const s = car.state, from = s.surface === Surface.Water || wet > 0 ? safe : { x: s.pos.x, y: s.pos.y, z: s.pos.z, yaw: s.yaw };
    const r = world.nearestRoad(from.x, from.y + 0.5, from.z, 400, DRIVABLE) ?? world.nearestRoad(safe.x, safe.y, safe.z, 1500, e => !e.outside);
    if (!r) { startFrom(SPAWNS[0].id); return; }
    // face the way the car was going, or with somewhere to go the way the suggested route leads
    const q = race.state.route, led = q.length >= 4, k = Math.min(q.length - 2, 6), want = led ? Math.atan2(-(q[k] - q[0]), -(q[k + 1] - q[1])) : from.yaw;
    go(r.x, r.z, () => { onRoad(r, want, rolling ? 14 : 0, race.state.phase === 'racing'); placed(0.5); });
  }
  /** After any relocation of the car. */
  function placed(blink: number) {
    const p = car.state; traffic.clearAround(p.pos.x, p.pos.y, p.pos.z, p.yaw, 50, 22);
    wet = stuckFor = 0; chase.snap(); arrived(); remember(); events.push({ type: 'respawn' }); flash = blink;
  }
  /** True once the car has been below a roof, inside the walls, for most of a second. */
  let inside = 0; const above: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };
  function indoors(dt: number) {
    const p = car.state.pos, roof = base.groundAt(p.x, p.z, 1e4, above) && above.surface === Surface.Parking && above.y > p.y + 2.5;
    inside = roof ? inside + dt : 0; if (inside < 0.8) return false; inside = 0; return true;
  }
  function atEdge() { return base.edgeDistance(car.state.pos.x, car.state.pos.z) < EDGE; }
  /** Roads stop where the map does: carry the car over to a road leading back into the county, keeping some speed. */
  function turnAround() {
    const { pos, speed } = car.state, b = world.bounds, at = (x: number, z: number) => base.edgeDistance(x, z), here = at(pos.x, pos.z);
    let inX = at(pos.x + 15, pos.z) - at(pos.x - 15, pos.z), inZ = at(pos.x, pos.z + 15) - at(pos.x, pos.z - 15), l = Math.hypot(inX, inZ);
    if (l < 1) { inX = (b.minX + b.maxX) / 2 - pos.x; inZ = (b.minZ + b.maxZ) / 2 - pos.z; l = Math.hypot(inX, inZ) || 1; }
    inX /= l; inZ /= l;
    // a one-way carriageway only counts if it leads inwards
    const inward = (e: { pts: Float32Array }) => { const p = e.pts, n = p.length; return (p[n - 3] - p[0]) * inX + (p[n - 1] - p[2]) * inZ; };
    const back = (e: RoadEdge) => DRIVABLE(e) && Math.abs(inward(e)) > e.len * 0.4 && (!e.oneway || inward(e) > 0), safeSpot = (q: NearestRoad | null) => !!q && at(q.x, q.z) > EDGE + 15;
    let r: NearestRoad | null = null;
    for (const m of [90, 150, 250, 400, 700]) {
      const x = pos.x + inX * (m - here), z = pos.z + inZ * (m - here);
      r = world.nearestRoad(x, pos.y, z, 500, back); if (safeSpot(r)) break;
      r = world.nearestRoad(x, pos.y, z, 250, DRIVABLE); if (m >= 400 && safeSpot(r)) break; r = null;
    }
    edgeRest = 0.5; if (!r) { startFrom(SPAWNS[0].id); return; }
    const to = r; go(to.x, to.z, () => { onRoad(to, Math.atan2(-inX, -inZ), clamp(speed * 0.6, 14, 45)); edgeRest = 0.5; placed(0.6); });
  }
  panel.onRespawn = () => respawn(false);

  /** A position or speed that is not a number would spread to the sound, the camera and everything else, and no ground is ever loaded around it: back to where all was well. */
  function mend(): boolean {
    const { pos: p, vel: v, yaw, speed, rpm } = car.state; if (Number.isFinite(p.x + p.y + p.z + v.x + v.y + v.z + yaw + speed + rpm)) return false;
    car.teleport(safe.x, safe.y, safe.z, safe.yaw, 0); placed(0.5); return true;
  }

  function simStep(drive: DriveInput) {
    stepEvents.length = 0;
    remember();
    const d = race.controlsLocked ? PARKED : drive;
    car.step(STEP, d, boosting, emit); if (mend()) return;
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
    events.splice(0, seen); mend();
    const { drive, ui, device } = input.poll(dt, car.state.speed);
    const menu = screens.open;
    if (menu) screens.handle(ui);
    else {
      if (hud.mapOpen) { if (ui.start || ui.cancel || ui.toggleMap) { hud.toggleMap(); swallow = true; } else hud.handleMap(drive, ui, dt); }
      else if (ui.toggleMap) hud.toggleMap();
      else if (ui.start) { paused = true; screens.showPause(race.state); }
      if (ui.reset && !hud.mapOpen && !waiting) respawn();
      if (ui.toggleTuning) panel.toggle();
    }
    if (ui.mute) audio.setMuted(muted = !muted);
    if (!menu && !hud.mapOpen && ui.confirm && !waiting && race.canStart(car)) startRace();
    // the button that closed a menu is also boost or handbrake: wait until it has been let go
    if (swallow) { if (drive.boost || drive.handbrake) drive.boost = drive.handbrake = false; else swallow = false; }
    // the ground ahead may still be on its way: better to stand still than to fall through
    const loading = waiting || !world.loaded(car.state.pos.x, car.state.pos.z, 150), frozen = loading || paused || hud.mapOpen || (menu && started && race.state.phase !== 'finished');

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
    if (loading) edgeRest = Math.max(edgeRest, 0.1);
    else if (atEdge() && edgeRest <= 0) turnAround();
    else if (stuckFor > 3 || indoors(dt)) respawn(false);
    else if (wet > 0.55) respawn();
    if ((streetTimer -= dt) <= 0) { streetTimer = 0.15; const r = world.nearestRoad(s.pos.x, s.pos.y, s.pos.z, 16); place = placeAt(places, s.pos.x, s.pos.z); const name = r ? world.graph.edges[r.edge].name : ''; if (name) street = name; else if (!r) street = ''; }
    for (const e of events) react(e);
    if (showFinishIn > 0 && !frozen && !menu && (showFinishIn -= dt) <= 0) screens.showFinish(race.state);

    // ── interpolate ──
    const a = clamp(acc / STEP, 0, 1); copyCar(s, shown);
    shown.pos.x = lerp(prevPos.x, s.pos.x, a); shown.pos.y = lerp(prevPos.y, s.pos.y, a); shown.pos.z = lerp(prevPos.z, s.pos.z, a);
    quatNlerp(prevQuat, s.quat, a, shown.quat); shown.yaw = prevYaw + wrapAngle(s.yaw - prevYaw) * a;

    frame.dt = frozen ? 0 : dt * T.timeScale; frame.time = simTime; frame.device = device; frame.street = street; frame.place = place; frame.paused = frozen;
    let cu = menu ? NO_UI : ui;
    if (!started) { cu = { ...NO_UI, lookX: 0.55 + 0.25 * Math.sin(performance.now() / 9000) }; }
    const camFrame = frozen ? frame : { ...frame, dt };
    chase.update(camFrame, cu, world);
    flash = damp(flash, 0, 7, dt);
    seen = events.length; if (!render) return;
    carView.update(frame); fx.update(frame, chase.camera); trafficView.update(traffic.cars, acc - STEP); stuntsView.update(frame, stunts);
    worldView.update(chase.camera, shown.pos, dt);
    raceView.update(frame); hud.update(frame);
    panel.update(frame); audio.update(frame);
    noWay -= dt; loadingFor = loading ? loadingFor + real : 0; if (worldView.outdated) staleFor += real;
    const stale = staleFor > 0 && (staleFor < 10 || loadingFor > 0.12 || noWay > 0);        // said once, and again whenever it gets in the way
    say(menu ? '' : stale ? RENEWED : loadingFor > 0.12 ? 'Loading map' : noWay > 0 ? 'That part of the map could not be loaded' : started && device === 'keyboard' && !document.hasFocus() ? 'Click the game to use the keyboard' : '');
    const fast = smoothstep(30, 92, s.speed);
    if (hud.mapOpen && !menu && worldView.settled) return;        // nothing of it can be seen behind the map, and nothing is on its way to the graphics card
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
  if (!manual) renderer.setAnimationLoop(now => { const real = (now - last) / 1000; last = now; if (real <= 0) return; if (!hud.mapOpen) quality.frame(real, post.gpuMs, cpuMs); const t = performance.now(); tick(real); cpuMs = damp(cpuMs, performance.now() - t, 2, real); });
  addEventListener('visibilitychange', () => { if (document.hidden && started && !paused && !screens.open) { paused = true; screens.showPause(race.state); } });
  Object.assign(window, { __game: { post, quality, worldView, car, world, traffic, boost, race, stunts, chase, renderer, scene, tick, respawn, startRace, startFrom, driveFrom, turnAround, isLoading: () => waiting, T, frame, screens, hud, panel, begin: () => { screens.hide(); started = true; paused = false; } } });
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
