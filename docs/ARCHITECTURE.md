# Architecture

Browser prototype: TypeScript, Three.js, Vite. Goal: find out how driving the real Grand Rapids *feels*. Greybox visuals.

```
src/contracts.ts   types every module shares (coordinate conventions are documented there)
src/core/          small maths helpers
src/sim/           the simulation. No three.js / DOM imports, runs headless in Node, fixed 120 Hz step
src/world/         reads assets/map.bin.gz; implements WorldSim (physics queries) and builds the meshes
src/view/          camera, car, traffic, stunts, particles, speed blur
src/game/          race logic and route finding
src/ui/            HUD, minimap, menus, tuning panel (plain DOM/canvas)
src/input/ src/audio/
src/main.ts        wiring and frame loop: poll input -> N fixed sim steps -> interpolate -> views -> render
tools/map/         Python pipeline from OpenStreetMap + USGS elevation to assets/map.bin.gz (see MAP_FORMAT.md)
```

## Module interfaces (class names and signatures are fixed)

| File | Exports |
|---|---|
| `src/sim/vehicle.ts` | `class Vehicle implements PlayerCar { constructor(world: WorldSim); step(dt, input: DriveInput, boosting: boolean, emit: Emit): void }` |
| `src/sim/boost.ts` | `class BoostSystem { state: BoostState; step(dt, player: PlayerCar, input: DriveInput, world: WorldSim, stepEvents: readonly GameEvent[], emit: Emit): boolean }` returns whether boost burns this step; also awards boost from `stepEvents` |
| `src/sim/traffic.ts` | `class TrafficSystem { cars: TrafficCar[]; constructor(world: WorldSim, seed?: number); step(dt, player: PlayerCar, emit: Emit): void; reset(player) }` |
| `src/sim/stunts.ts` | `class StuntWorld implements WorldSim { constructor(base: WorldSim, layout: StuntLayout) }` (adds ramps to ground/walls); `class StuntSystem { constructor(layout, world); gatesDown: boolean[]; billboardsDown: boolean[]; step(dt, player, emit); reset() }` |
| `src/game/race.ts` | `class RaceSystem { state: RaceState; constructor(world: WorldSim, def: RaceDef); step(dt, player: PlayerCar, emit); start(player); cancel() ; readonly controlsLocked: boolean }` |
| `src/game/layout.ts` | `STUNTS: StuntLayout`, `RACE: RaceDef`, `SPAWN: {x,y,z,yaw}` hand-placed on the real map |
| `src/world/loadWorld.ts` | `loadWorld(onProgress: (f: number, label: string) => void): Promise<{ sim: WorldSim; view: WorldView; landmarks: Landmark[] }>`; `WorldView { group: THREE.Group; attach(scene): void /* lights, sky, fog */; update(camera, focus: V3, dt): void }` |
| `src/view/trafficView.ts` | `class TrafficView { group; update(cars, leftover: number): void }` (`leftover` = seconds to extrapolate) |
| `src/view/stuntsView.ts` | `class StuntsView { group; constructor(layout); update(frame: Frame, sys: StuntSystem): void }` |
| `src/view/carView.ts` | `class CarView { group; update(frame: Frame): void }` |
| `src/view/fx.ts` | `class Fx { group; constructor(); update(frame: Frame, camera): void }` smoke, sparks, skid marks, boost flames, debris, dust, splash |
| `src/view/post.ts` | `class Post { constructor(renderer); setSize(w,h); render(scene, camera, p: { blur: number /*0..1*/, boost: number /*0..1*/, flash: number }): void }` |
| `src/view/camera.ts` | `class ChaseCamera { camera: THREE.PerspectiveCamera; update(frame, ui: UiInput, world: WorldSim) }` |
| `src/ui/hud.ts` | `class Hud { constructor(root: HTMLElement, world: WorldSim, landmarks: Landmark[], layout: StuntLayout); update(frame: Frame): void }` incl. minimap |
| `src/ui/screens.ts` | `class Screens { constructor(root, cb: { onResume, onStartRace, onCancelRace, onReset, onPreset(id) }); loading(f,label); showTitle(); showPause(); hide(); readonly open: boolean; handle(ui: UiInput): void; showFinish(race: RaceState) }` |
| `src/ui/tuningPanel.ts` | `class TuningPanel { constructor(root); toggle(); readonly open: boolean; onRespawn?: () => void }` |
| `src/input/input.ts` | `class GameInput implements InputSystem { constructor(canvasRoot: HTMLElement) }` |
| `src/audio/audio.ts` | `class GameAudio { unlock(): void; update(frame: Frame): void; setMuted(b) }` |

Live tuning values: `import { T } from src/sim/tuning.ts`, read `T.xxx` every step (never cache).
Distances the player should read as "Burnout": near miss < 1.6 m gap, city traffic 13 m/s, player 60-90 m/s.
