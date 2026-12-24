# Running, building, hosting

## Play it here

```
npm install
npm run dev            # http://localhost:5173, reloads while you edit
npm run build          # writes dist/
npx vite preview       # the built game, http://localhost:4173
```

The page carries central Grand Rapids inside it (`assets/city.pack`). The rest of Kent County comes from the folder `map/` beside the page, one tile at a time.
Without that folder, or when `dist/index.html` is opened as a file, the game runs with the centre alone and says so on the title screen. When the folder is there but does not come through, the
title screen says that the rest of the county could not be loaded and offers to try again.

The county tiles in `public/map/` (160 MB) are not in git. A fresh copy of the project has the city only, from `assets/city.pack`, until the folder is copied over or built with the commands below.

## Host it

Copy all of `dist/` to any static web server: `index.html` and `map/`. Nothing runs on the server.

- Serve `map/*.bin.gz` as they are. The game unpacks them itself. If the server adds `Content-Encoding: gzip` the browser unpacks them first, which works too.
- Tiles are asked for with `?v=<build>`, so they may be cached for ever. `index.html` and `map/world.bin.gz` should be checked for a new version each time (`Cache-Control: no-cache`).
- Always replace `index.html` and `map/` together. Tiles of another build are refused. Whoever has the page open while the map is replaced keeps the tiles that are loaded, then reads "The map has been updated. Reload the page."
- A page whose `map/` is of another format version than it reads starts with the centre alone, says "The map has been updated. Reload the page." and has a button for it.
- When the connection drops, the game stops at the edge of what is loaded and goes on by itself when tiles come again.
- `npm run map:verify` prints the size of the map: the world file, all tiles, the mean and the largest tile.

## Build the map

Needs Python (used with 3.14) with `numpy scipy shapely mapbox_earcut pillow osmium`; `map:detail` and the LiDAR steps also need `laspy lazrs`.

| Step | What it does | When to run it again |
|---|---|---|
| `npm run map:fetch` | downloads the sources into `tools/map/raw/` (not in git, about 2 GB) | for newer data |
| `npm run map:extract` | cuts them down to the county | after a fetch |
| `npm run map:detail` | measures the hand-checked neighbourhoods; the results are in git | when an area is added |
| `npm run map:county` | solves the road network and its heights, once for the whole county | after changes to roads or bridges |
| `python3 tools/map/fetch_extra.py` | downloads the FEMA outlines, the road inventory and the LiDAR (about 40 GB) | once |
| `python3 tools/map/survey/grid.py`, then `houses.py`, then `crowns.py` in the same folder | measures ground, buildings and trees in the LiDAR (hours; each carries on where it stopped) | once; `crowns.py rank` (minutes) after `map:county` or new houses |
| `npm run map:build` | writes `public/map/` and `assets/city.pack` | after any change to the pipeline |
| `npm run map:verify` | checks both, exit code 1 if anything is broken | after every build |

| `npm run map:layout` | plays every jump, shortcut, billboard and start on the new map (10 s), exit code 1 if one does not work | after every build |

Only a part: `python3 tools/map/build.py --tiles i0,j0,ni,nj`, and the same option for `verify.py` and `render.py`. A tile is 1440 m wide; downtown is tile 8,26.

### Jumps, shortcuts, billboards and starts

They are placed by hand in `src/game/layout.ts`, 57 in all, and new buildings or heights can spoil one. `npm run map:layout` prints a line for each: `ok`, `HEIGHT` (it works, because the game takes the ground's own
height, but the number in the file is old) or `WRONG` with the reasons. Under the last two stands the line that would be right, ready to paste into `layout.ts` in place of the old one; look at a new place in the game before
keeping it. A ramp has to work at 45, 60 and 80 m/s, a gate has to close its opening and let the car through both ways, a billboard needs a jump that hits it. `tests/layout.test.ts` asks the same of the map in the page.

```
npm run map:layout                                                    # assets/city.pack, and public/map/ for what lies outside the city
PACK=x/city.pack MAP=x/map npm run map:layout                         # another map; these two in front of npx vitest run work as well
npm run map:layout -- --also other.pack                               # new places have to work on this second map too
npm run map:layout -- layout.json && python3 tools/level/overview.py pictures layout.json      # seen from above
```

### What the checks of the map say

`verify.py` tells three things apart. `FAIL` is a broken promise and sets the exit code. `OVER` is a note: worth a look, not wrong by itself. `PASS` is the rest. Every line
gives the worst places with coordinates and the nearest street. Look at such a place with

```
python3 tools/map/render.py out.png --at x,z,radius --lines --names
python3 tools/map/render.py out.png --place "Ada"        # a place, a street, or "A & B" for a crossing
python3 tools/map/render.py out.png --overview           # the whole county
```

## Look at the game without playing it

These need Chrome or Chromium, and Playwright (`npm i -D playwright-core`, or `PLAYWRIGHT_CORE=/folder/with/the/package`). `CHROME=/path/to/chrome` picks the browser, `SOFT=1` draws without the graphics card.

```
npm run build
node tools/play.mjs out title downtown boost             # pictures of fixed scenes
node tools/keytest.mjs                                   # does every way of starting lead to a car that drives?
node tools/flyover.mjs out                               # pictures all over the county, then 60 s at 90 m/s with frame times, memory and tile loads
node tools/worldshots.mjs - out shots.json               # the bare world from any point, without a build
```

Two more run in Node alone, without a browser:

```
node tools/worldcheck.mjs all                            # drives every road without a car: steps, holes, walls across the road, low bridges (city = the pack, or x,z,radius)
node tools/level/run.mjs tools/level/routes.ts rosaparks-rockford    # ways to run a race, with the times of a bot
```

They all take another map than the one in `public/map/`: `flyover.mjs`, `worldcheck.mjs` and `routes.ts` with `--map FOLDER`, `play.mjs` with `MAP=FOLDER` in front. `worldcheck.mjs --pack FILE` checks another pack.

Frame times only mean something on a machine that is not busy with other work; `flyover.mjs` says when it is.

## Sources and licences

| Source | Used for | Terms |
|---|---|---|
| OpenStreetMap, through the Geofabrik extract of Michigan | roads, buildings, land use, names | ODbL 1.0. The game has to show "© OpenStreetMap contributors" with a link; it does so on the menus and the map (`src/ui/credit.ts`). The files in `map/` and `city.pack` are derived from the database: whoever publishes them has to offer them under the ODbL |
| USGS 3DEP elevation | heights | public domain |
| FEMA / ORNL USA Structures | outlines of buildings OpenStreetMap does not have | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Asks for the name, a link to the licence and a word that the data was changed; all three are in the credit line (`src/ui/credit.ts`) |
| Michigan Department of Transportation, road inventory (MIRE) | what controls each arm of a junction: lights, stop and yield signs | public record, no restrictions on use; named out of courtesy |
| USGS LiDAR of Kent County, 2016 programme | heights of trees and roofs | public domain |
| USGS National Land Cover Database | woods and fields OpenStreetMap does not know | public domain |
| USDA NAIP aerial photos, the same LiDAR | the neighbourhoods in `tools/map/detail/` | public domain |

`tools/map/fetch_extra.py` downloads the FEMA outlines, the road inventory and the LiDAR of the whole county (about 40 GB). The credit line sits on the title screen and on the full-screen map; whoever takes the map elsewhere has to take it along.
