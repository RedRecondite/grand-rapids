/**
 * Dev page for the HUD: /tools/hudview.html?s=<state>&device=gamepad. No 3D, a scripted car on the test grid. Without ?s it plays a loop.
 * ?at=x,z,yaw puts the car on the real road graph (public/map/world.bin.gz) instead, for the maps: states drive, dest, countymap, picked, citymap.
 */
import { Surface, type Landmark, type Place, type WorldSim, type CarState, type Frame, type GameEvent, type PlayerCar, type RaceDef, type StuntLayout, type UiInput } from '../src/contracts';
import { TestWorld } from '../src/sim/testWorld';
import { RACES, SPAWNS, STUNTS } from '../src/game/layout';
import { placeAt } from '../src/game/places';
import { RaceSystem } from '../src/game/race';
import { Hud } from '../src/ui/hud';
import { Screens } from '../src/ui/screens';
import { applyPreset } from '../src/sim/tuning';
import { CountySim } from '../src/world/countySim';
import { inflate, parseWorld } from '../src/world/mapFile';

const q = new URLSearchParams(location.search), state = q.get('s') ?? 'play', root = document.getElementById('ui')!;
const at = q.get('at')?.split(',').map(Number), real = at && new CountySim(parseWorld(await inflate(new Uint8Array(await (await fetch('/map/world.bin.gz')).arrayBuffer()))));
const world: WorldSim = real ?? new TestWorld();
// Real names, to see real lengths
const NAMES = ['Monroe Avenue Northwest', 'Lake Michigan Drive Northwest', 'US 131', 'Division Avenue South', 'Gerald R Ford Freeway', 'Pearl Street Northwest', 'Martin Luther King Jr. Street Southeast', 'Ottawa Avenue Northwest', 'M 45'];
if (!real) for (const e of world.graph.edges) { const m = /^(\d+) (\w)/.exec(e.name)!; e.name = NAMES[(+m[1] * 2 + (m[2] === 'A' ? 1 : 0)) % NAMES.length]; if (+m[1] === 9 && m[2] === 'A') { e.cls = 'motorway'; e.deck = true; } }
const layout: StuntLayout = real ? STUNTS : {
  ramps: [[60, -120, 0], [-120, -40, -1.57], [240, -300, 1]].map(([x, z, yaw], i) => ({ x, y: 0, z, yaw, length: 10, width: 6, height: 2, name: `Jump ${i}` })),
  gates: [[-60, -60], [130, -200], [300, 60]].map(([x, z]) => ({ x, y: 0, z, yaw: 0.6, width: 6 })), billboards: [[40, -170], [-200, 100], [180, 30]].map(([x, z]) => ({ x, y: 0, z, yaw: 0, width: 10, height: 5, bottom: 3 })),
};
const def: RaceDef = { id: 'dev', name: 'Dev', start: { x: 0, y: 0, z: 0, yaw: 0, label: 'Rosa Parks Circle' }, finish: { x: 480, y: 0, z: -480, radius: 14, label: 'Belknap Lookout' }, gold: 75, silver: 90, bronze: 110 };
const car: CarState = { pos: { x: 0, y: 0, z: 30 }, vel: { x: 0, y: 0, z: 0 }, quat: { x: 0, y: 0, z: 0, w: 1 }, yaw: 0, yawRate: 0, speed: 0, forwardSpeed: 0, slipAngle: 0, drifting: false, driftTime: 0, grounded: true, airTime: 0, boosting: false, throttle: 0, brake: 0, steer: 0, gear: 1, rpm: 0.2, surface: Surface.Road, wheels: [], stun: 0 };
const player: PlayerCar = { state: car, kick() {}, teleport(x, y, z, yaw) { Object.assign(car.pos, { x, y, z }); car.yaw = yaw; car.speed = 0; } };
const races = real ? RACES : [def], race = new RaceSystem(world, races, { get: () => 71.42, set() {} });
const sights: Landmark[] = real ? real.landmarks : [{ name: 'Van Andel Arena', x: 120, y: 0, z: 240, h: 30 }, { name: 'Amway Grand Plaza', x: -240, y: 0, z: -120, h: 90 }, { name: 'Belknap Lookout', x: 470, y: 0, z: -500, h: 20 }], places: Place[] = real?.places ?? [];
const hud = new Hud(root, world, sights, layout, { places, races, spawns: real ? SPAWNS : [], outline: real?.world.edge, water: real?.world.water });
const screens = new Screens(root, { onResume: log('resume'), onStartRace: log('race'), onCancelRace: log('cancel'), onReset: log('reset'), onPreset: id => { applyPreset(id); log(id)(); }, onSpawn: id => log(id)(), onMap: log('map') });
Object.assign(screens, { races, spawns: real ? SPAWNS : [], about: q.get('about') ?? '' });
hud.mapActions = { setDestination: (x, z, label) => race.setDestination(player, x, z, label), clearDestination: () => race.clearDestination(), driveFrom: (x, z) => { calls.push(`drive ${x.toFixed()},${z.toFixed()}`); }, spawn: id => log(id)(), close: () => hud.toggleMap() };
const calls: string[] = []; function log(n: string) { return () => { calls.push(n); }; }
const events: GameEvent[] = [], frame: Frame = { dt: 1 / 60, time: 0, car, input: { steer: 0, throttle: 0, brake: 0, handbrake: false, boost: false }, device: (q.get('device') ?? 'gamepad') as Frame['device'], boost: { amount: 0.62, active: false, chain: 0, oncomingTime: 0 }, traffic: [], race: race.state, events, street: 'Monroe Avenue Northwest', paused: false };

if (at) { const r = world.nearestRoad(at[0], 0, at[1], 3000)!, e = world.graph.edges[r.edge]; car.yaw = Math.cos(r.yaw - (at[2] ?? 0)) > 0 ? r.yaw : r.yaw + Math.PI; Object.assign(car.pos, { x: r.x, y: r.y, z: r.z }); frame.street = e.name; frame.place = placeAt(places, r.x, r.z); }
const speed = (v: number) => { car.speed = car.forwardSpeed = v; car.vel.x = -Math.sin(car.yaw) * v; car.vel.z = -Math.cos(car.yaw) * v; car.gear = v < 1 ? 1 : Math.min(6, 1 + Math.floor(v / 15)); car.rpm = v < 1 ? 0.15 : 0.35 + (v % 15) / 24; };
/** Run n 60 Hz frames with the car moving straight ahead. */
const run = (n: number) => { for (let i = 0; i < n; i++) { car.pos.x += car.vel.x / 60; car.pos.z += car.vel.z / 60; race.step(1 / 120, player, e => events.push(e)); race.step(1 / 120, player, e => events.push(e)); hud.update(frame); events.length = 0; } };
const racing = () => { race.start(player); run(181); run(60); };
const S: Record<string, () => void> = {
  start: () => { car.pos.z = 8; run(40); },
  cruise: () => { speed(58); run(40); },
  awards: () => { speed(80); frame.boost.active = true; frame.boost.chain = 2; frame.boost.amount = 0.8; run(230); car.drifting = true; car.driftTime = 1; frame.boost.oncomingTime = 2.4; run(60); events.push({ type: 'nearMiss', x: 0, y: 0, z: 0, oncoming: true, chain: 4 }); run(2); },
  jump: () => { speed(62); events.push({ type: 'land', impact: 5, airTime: 1.4, clean: 1 }, { type: 'jump', name: 'Pearl Street Bridge', distance: 62, airTime: 1.4, best: true }, { type: 'smash', x: 40, y: 0, z: -170, kind: 'billboard', total: 12, found: 3 }, { type: 'boostChain', count: 3 }); frame.boost.amount = 1; run(12); },
  countdown: () => { race.start(player); run(70); },
  go: () => { race.start(player); run(200); },
  race: () => { racing(); speed(66); run(30); },
  turnfar: () => { racing(); const m = race.planner.maneuvers.find(m => m.dir !== 'straight')!; race.planner.maneuvers.splice(0, 0); teleportTo(m.at - 230); speed(70); run(8); },
  turnnear: () => { racing(); const m = race.planner.maneuvers.filter(m => m.dir !== 'straight')[1]; teleportTo(m.at - 75); speed(70); frame.boost.active = true; run(10); },
  highway: () => { speed(88); frame.street = 'Gerald R Ford Freeway'; car.pos.x = 360; frame.boost.active = true; frame.boost.amount = 1; run(40); },
  map: () => { racing(); run(20); hud.toggleMap(); run(10); },
  drive: () => { speed(+(q.get('v') ?? 30)); run(90); },
  dest: () => { const [x, z] = (q.get('to') ?? '9111,-17165').split(',').map(Number); race.setDestination(player, x, z); speed(+(q.get('v') ?? 30)); run(90); },
  countymap: () => { run(2); hud.toggleMap(); run(2); },
  picked: () => { S.dest(); hud.toggleMap(); run(2); },
  loading: () => { run(1); screens.loading(0.4, 'Reading the street grid'); },
  title: () => { run(1); screens.showTitle(); },
  pause: () => { racing(); screens.showPause(race.state); },
  pausefree: () => { run(1); screens.showPause(race.state); },
  finish: () => { racing(); Object.assign(race.state, { time: 71.42, medal: 'gold', phase: 'finished', best: 71.42 }); run(2); screens.showFinish(race.state); },
  finishnone: () => { racing(); Object.assign(race.state, { time: 128.07, medal: 'none', phase: 'finished', best: 83.9 }); run(2); screens.showFinish(race.state); },
};
function teleportTo(at: number) { const p = race.planner; let i = 0; while (p.cum[i + 1] < at) i++; car.pos.x = p.pts[i * 3]; car.pos.z = p.pts[i * 3 + 2]; car.yaw = Math.atan2(-(p.pts[i * 3 + 3] - p.pts[i * 3]), -(p.pts[i * 3 + 5] - p.pts[i * 3 + 2])); p.seg = i; p.along = p.cum[i]; }
function play() { // endless loop for watching motion
  let t = 0; race.start(player); const tick = () => { t += 1 / 60; const r = race.state.route; if (race.state.phase === 'racing' && r.length > 8) { const dx = r[6] - car.pos.x, dz = r[7] - car.pos.z; car.yaw = Math.atan2(-dx, -dz); speed(55 + 20 * Math.sin(t)); } if (race.state.phase === 'finished') { race.start(player); speed(0); } frame.boost.active = t % 6 > 3; frame.boost.amount = t % 6 > 3 ? 1 - (t % 3) / 3 : (t % 3) / 3; run(1); requestAnimationFrame(tick); }; tick();
}
(S[state] ?? play)();
if (state !== 'play' && !screens.open) { const hold = { ...frame, dt: 0 }; const idle = () => { hud.update(hold); requestAnimationFrame(idle); }; idle(); }
const none: UiInput = { reset: false, start: false, back: false, confirm: false, cancel: false, up: false, down: false, left: false, right: false, toggleTuning: false, toggleMap: false, nextCamera: false, mute: false, lookBack: false, lookX: 0, lookY: 0 };
Object.assign(window, { hud, none, screens, race, car, frame, run, calls, press: (k: keyof UiInput) => screens.handle({ ...none, [k]: true }), states: Object.keys(S) });
