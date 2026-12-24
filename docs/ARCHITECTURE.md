# Architecture

Browser prototype: TypeScript, Three.js, Vite. Goal: find out how driving the real Grand Rapids *feels*. Greybox visuals.

```
src/contracts.ts   types every module shares (coordinate conventions are documented there)
src/core/          small maths helpers
src/sim/           the simulation. No three.js / DOM imports, runs headless in Node, fixed 120 Hz step
src/world/         reads the map tiles; implements WorldSim (physics queries), builds the meshes, streams both around the car
src/view/          camera, car, traffic, stunts, particles, speed blur
src/game/          race logic and route finding
src/ui/            HUD, minimap, menus, tuning panel (plain DOM/canvas)
src/input/ src/audio/
src/main.ts        wiring and frame loop: poll input -> N fixed sim steps -> interpolate -> views -> render
tools/map/         Python pipeline from OpenStreetMap + USGS elevation to public/map/*.bin.gz and assets/city.pack (see MAP_FORMAT.md)
```

## Module interfaces

What the modules offer each other. `readonly` and defaults are left out where they do not matter to the caller.

| File | Exports |
|---|---|
| `src/sim/vehicle.ts` | `class Vehicle implements PlayerCar { state: CarState; constructor(world: WorldSim); step(dt, input: DriveInput, boosting: boolean, emit: Emit); kick(dvx, dvy, dvz, dYawRate?); teleport(x, y, z, yaw, speed?) }`; `makeCarState()` |
| `src/sim/boost.ts` | `class BoostSystem { state: BoostState; reset(); step(dt, player: PlayerCar, input: DriveInput, world: WorldSim, stepEvents: readonly GameEvent[], emit: Emit): boolean }` returns whether boost burns this step; also awards boost from `stepEvents` |
| `src/sim/traffic.ts` | `class TrafficSystem { cars: SimTrafficCar[]; activeCount: number; constructor(world: WorldSim, seed?); step(dt, player: PlayerCar, emit: Emit); reset(player); clearAround(x, y, z, yaw, ahead, behind) }`. Cars live within 550 m of the player, in open country up to 1150 m. How many depends on the roads around: about 70 in town, more along a freeway, a handful in open country (`COUNTRY`). Those a freeway has room for stay off the streets beside it |
| `src/sim/stunts.ts` | `class StuntWorld implements WorldSim { constructor(base: WorldSim, layout: StuntLayout) }` (adds ramps to ground and walls); `class StuntSystem { constructor(layout, world: WorldSim); gatesDown, billboardsDown: boolean[]; gatesFound, billboardsFound: number; bestJump(ramp); settled: number; step(dt, player, emit); reset() }`. A ramp, gate or billboard starts to exist once the ground under it has come; `settled` counts them |
| `src/sim/roadIndex.ts` | `roadIndex(graph: RoadGraph): RoadIndex { query(minX, minZ, maxX, maxZ, visit: (edge) => void); nearest(x, z, maxDist, filter?) }`, one per graph, shared by traffic, maps and races |
| `src/game/race.ts` | `class RaceSystem { state: RaceState; races; planner: RoutePlanner; controlsLocked: boolean; constructor(world: WorldSim, races: readonly RaceDef[], store?: BestStore); step(dt, player, emit); canStart(player); start(player, def?); cancel(); setDestination(player, x, z, label?): boolean; clearDestination() }`; `nearStart`, `medalFor` |
| `src/game/route.ts` | `class RoutePlanner { constructor(world: WorldSim); setGoal(x, y, z): boolean; plan(x, y, z, yaw): boolean; track(x, y, z): number; remaining(out: Float32Array): number; maneuvers; length; eta }`, over the whole county graph |
| `src/game/places.ts` | `placeAt(places, x, z): string` the town or township to name at a point; `towns(places)` |
| `src/game/layout.ts` | `STUNTS: StuntLayout`, `RACES: readonly RaceDef[]` (`RACE` in the city, `LONG_RACE` to Rockford), `SPAWN`, `SPAWNS: { id, name, x, y, z, yaw }[]`, hand-placed on the real map |
| `src/view/trafficView.ts` | `class TrafficView { group; update(cars, leftover: number) }` (`leftover` = seconds to extrapolate) |
| `src/view/stuntsView.ts` | `class StuntsView { group; constructor(layout); prepare(sys: StuntSystem); update(frame: Frame, sys: StuntSystem) }` |
| `src/view/raceView.ts` | `class RaceView { group; constructor(races: readonly RaceDef[], world: WorldSim); update(frame: Frame) }` start and finish marks |
| `src/view/carView.ts` | `class CarView { group; update(frame: Frame) }` |
| `src/view/fx.ts` | `class Fx { group; constructor(); update(frame: Frame, camera) }` smoke, sparks, skid marks, boost flames, debris, dust, splash |
| `src/view/post.ts` | `class Post { constructor(renderer); setSize(w, h); setQuality(q); resolution: number; gpuMs: number \| null; prewarm(); trackCar(pos, camera); render(scene, camera, p: { blur: number /*0..1*/, boost: number /*0..1*/, flash: number }) }` |
| `src/view/quality.ts` | `QUALITY`, `class QualityGovernor` picks the picture quality from measured frame times |
| `src/view/camera.ts` | `class ChaseCamera { camera: THREE.PerspectiveCamera; mode; snap(); addTrauma(a); update(frame, ui: UiInput, world: WorldSim) }` |
| `src/ui/hud.ts` | `class Hud { constructor(root: HTMLElement, world: WorldSim, landmarks: Landmark[], layout: StuntLayout, more?: { places, races, spawns, outline, water }); stunts: StuntProgress \| null; mapActions: MapActions; mapOpen: boolean; toggleMap(); handleMap(drive, ui, dt); update(frame: Frame) }` incl. minimap (`minimap.ts`) |
| `src/ui/fullMap.ts` | `class FullMap`, the full-screen map, made by `Hud`; `MapActions { setDestination(x, z, label): boolean; clearDestination(); driveFrom(x, z); spawn(id); close() }` is what it asks of `main.ts` |
| `src/ui/mapLines.ts` | `class MapLines { constructor(graph, rank); work(ms, rank?): boolean; trace(path, cls, look, deck, x0, z0, x1, z1, tol): boolean }` the roads strung into long lines without the points that do not show at a scale, for `FullMap` |
| `src/ui/screens.ts` | `class Screens { constructor(root, cb: { onResume, onStartRace(id?), onSpawn(id), onMap, onCancelRace, onReset, onPreset(id) }); races; spawns; about: string; remedy: { label, act } \| null /* a button beside `about` */; loading(f, label); showTitle(); showPause(race?: RaceState); showFinish(race: RaceState); hide(); open: boolean; handle(ui: UiInput) }` |
| `src/ui/tuningPanel.ts` | `class TuningPanel { constructor(root); toggle(); update(frame?); open: boolean; onRespawn?: () => void }` |
| `src/ui/credit.ts` | `credit(parent)` the map credit that has to be on screen |
| `src/input/input.ts` | `class GameInput implements InputSystem { constructor(canvasRoot: HTMLElement); gamepadBlocked: boolean; padName: string }` |
| `src/audio/audio.ts` | `class GameAudio { locked: boolean; unlock(); update(frame: Frame); setMuted(b) }` |

## The streamed world

The road graph of the whole county is in memory from the start, so routes, maps and traffic see all of it. Ground, walls and meshes come in 1440 m tiles.

| File | Exports |
|---|---|
| `src/world/mapFile.ts` | `openPack(bytes): Pack` (a `Map<string, Uint8Array>` with `build`); `parseWorld(buf: ArrayBuffer): WorldFile`; `parseTile(buf: ArrayBuffer): TileFile`; `inflate(bytes)`; `readBytes(url, init?, quiet?)` gives up after `quiet` ms without a single byte (20 s, 45 s for the world file), however long the whole takes. Errors that say more: `NoSuchFile` (the server answers that it has none), `OtherVersion` (a format this page does not read). No three.js, no DOM, runs in workers and Node |
| `src/world/beside.ts` | `fetchCounty(base, build, again?, alone?): Promise<{ world: WorldFile \| null; rest: Rest }>` the world file beside the page, asked for again like a tile; `Rest = 'here' \| 'none' \| 'failed' \| 'outdated'`; `mapUrl(base, name, build)` |
| `src/world/tileSim.ts` | `class TileSim { constructor(tile: TileFile, index?: TileIndex) }` ground, decks, roofs and walls of one tile, in its local coordinates |
| `src/world/countySim.ts` | `class CountySim implements WorldSim { constructor(world: WorldFile); world; places: Place[]; landmarks: Landmark[]; add(t: TileSim); remove(i, j); has(i, j); exists(i, j) }` sends each query to the tile it belongs to (and its neighbours near a tile line), owns the search for the nearest road |
| `src/world/nodeWorld.ts` | for tests and tools in Node: `loadCity(file?): CountySim` (everything in `assets/city.pack`, synchronous), `loadCounty(dir?): CountySim` (the whole graph, no ground yet), `loadAround(sim, x, z, radius, dir?)` adds tiles from `public/map` or `dir`. `PACK` and `MAP` in the environment name another pack and folder |
| `src/world/loadWorld.ts` | `loadWorld(onProgress: (f: number, label: string) => void): Promise<{ sim: CountySim; view: WorldView; landmarks: Landmark[]; places: Place[]; rest: Rest }>`; `county(build, again?)` asks once more later on |
| | `WorldView { group: THREE.Group; attach(scene) /* lights, sky, fog */; setQuality(viewFar, shadow); prewarm(renderer, scene); update(camera, focus: V3, dt); ensure(x, z, onProgress?): Promise<void>; leave(); wholeCounty: boolean; outdated: boolean; settled: boolean }` |

`ensure` resolves once the car can stand at (x, z) and the view around is built. It is called before every teleport out of the loaded area and rejects when there is no map at the place or its tiles
cannot be had; the car stays where it is then, and a race or a destination is only dropped once the tiles are there. `leave()` gives up one that is still waiting. `wholeCounty` is false when only the built-in pack is reachable, e.g. opened from disk:
then the pack's own `world.bin.gz` is used, a smaller graph with its own playable edge.

Behind them: `edge.ts` (playable edge) and `roads.ts` (nearest road) serve `CountySim`. `stream.ts` decides which tiles to have. `builder.ts` runs `buildTile.ts` in `tileWorker.ts`; it makes the arrays
with `ground.ts`, `structures.ts`, `props.ts` and `field.ts` (shade near buildings) into `meshBuf.ts`. `tiles.ts` gives them to the graphics card bit by bit, with the shaders of `materials.ts`.
`bridgeStyles.ts` (river bridges) and `labels.ts` (landmark signs) run on the page. Colours, distances and the texture of the traffic signs are shared by worker and page through `styles.ts`.
Mesh arrays are released once they are on the card, so a lost WebGL context needs a reload of the page.

`WorldView.update` keeps the tiles around the focus loaded, nearest and ahead first, and drops far ones. Parsing and mesh building run in the worker; the page hands at most 1 MB or 14 meshes per frame
to the graphics card while driving. If the player still reaches ground that is not there (`!world.loaded(x, z, 150)`), `main.ts` holds the simulation and says so.

When something goes wrong:

- A tile that does not arrive is asked for again after 1.5 s, then 3 s, then every 5 s, and at once when the browser says it is online again. So is the world file while the game starts, four times at most (`stream.ts`:
  `pause`, `patience`). Then the game begins with the built-in centre, says that the rest of the county could not be loaded, and has a "Try again" button on the title screen and in the pause menu. A page that is opened as a
  file, or a server without a `map/` folder (404, or a web page instead), counts as a page that only has the centre: no second try.
- A tile of another build than the world file (the server got a new map while the page was open), or any map file of another format version, is not asked for again. `outdated` becomes true and the game says "The map has been updated. Reload the page."
- `builder.ts` keeps every job until it is answered and asks the worker every 2 s whether it is still there. If there is no worker, or it fails or stays silent, the same code goes on on the page, open jobs first.

Live tuning values: `import { T } from src/sim/tuning.ts`, read `T.xxx` every step (never cache).
Distances the player should read as "Burnout": near miss < 1.6 m gap, city traffic 13 m/s, player 60-90 m/s.
