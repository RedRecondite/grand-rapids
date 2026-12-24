# Map build and file format (version 3: Kent County in tiles)

`tools/map/build.py` turns `tools/map/raw/*` (OSM, USGS elevation, land cover, and aerial photos and LiDAR for the hand-checked
neighbourhoods; see `fetch.py`, `fetch_detail.py`, `extract.py`) into

| File | What |
|---|---|
| `public/map/world.bin.gz` | everything global: road graph, names, places, landmarks, the playable outline, which tiles exist |
| `public/map/t_I_J.bin.gz` | one 1440 m tile: ground, surfaces, bridges, walls, buildings, props. Streamed around the car |
| `assets/city.pack` | the part built into the page itself: the central tiles, byte for byte the same files, and a `world` file cut down to them |

`tools/map/pack.py` is the only writer and the reference reader; `src/world/mapFile.ts` reads the same thing in the game.
A page opened by double-click has only the pack. A page served beside `map/` starts from the pack and streams the rest of the county.
`build` in every header is one hash per build; files of different builds are never mixed.

Coordinates as in `src/contracts.ts` (metres, Y up, +X east, +Z south, origin Rosa Parks Circle 42.96555,-85.67140; local
equirectangular projection).

## Principles

1. **One height solve for all roads.** Sample every drivable edge every ~8 m. Unknown = height of each sample
   (shared at junction nodes). Sparse least squares: smoothness (second differences, stronger for faster roads),
   data term to the smoothed DEM (zero weight on bridges, reduced close to abutments), agreement between nearby
   parallel at-grade carriageways / ramps at merges, and iterated inequality constraints
   `upper - lower >= 6.0 m` wherever one road crosses over another (use OSM `layer`/`bridge`/`tunnel`;
   raise the deck or lower the underpass, whichever is smoother). Grades must be plausible for the class.
2. **Terrain conforms to roads, never the reverse.** Terrain grid vertices near an at-grade road take the road
   height (flat across the road), blending out to the DEM over ~15 m. Under/near decks the terrain follows whatever
   runs beneath, and must never poke through a deck or block the opening under it.
3. **At-grade surfaces are draped.** Road/sidewalk/etc. polygons are 2D unions, clipped to the terrain grid triangles, so
   every piece is exactly coplanar with the terrain triangle under it. They carry x,z only; y = terrain(x,z).
4. **Bridges are separate deck meshes** with explicit heights, side barriers, and an overlap of several metres onto
   the ground approach at each end so there is no gap, step or dip driving on or off. Barriers never close off the
   ends, or a place where a ramp joins or leaves the deck.
5. Junction corners are rounded by morphological closing of the road union (radius ~8 m) so cars can carry speed. Where unpaved and paved roads meet, the whole junction is
   gravel and only the corners between two or more paved roads are asphalt; asphalt that meets a through road of gravel ends at its side.
6. Buildings make room for the widened roads and sidewalks (`buildings.py`): a small one steps aside as a whole, by a few metres at most, or its wings get smaller along their own axes and keep their roofs;
   a large flat one is cut to shape. What stands wholly on a road and finds no room is left out.
7. Nothing stands on a drivable surface, tracks and the last metres before the end of the map included: poles, silos, trees, lamps, signals and signs move a few metres aside, get smaller or are dropped.
   Nor does a tree stand where it would hide a sign or a traffic light from the driver who arrives.
8. The elevation data has a few errors of its own. `extract.py dem` mends them in `raw/cache/dem.npy`, so that the build and `verify.py` see the same ground, and logs every place:
   single pixels over 3 m above or below all their neighbours, and closed pits over 10 m deep with walls steeper than 2.5 (no gravel pit in the county has them). Pits are filled from the ground around them.

## The lattice

Tile (i,j) covers `x = -11588 + i*1440 ... +1440`, `z = -38253 + j*1440 ... +1440`, i 0..29, j 0..42. That is all of Kent County and at
least 1.7 km around it. Constants: `common.py`, and `lattice` in the world header. A tile is 15 x 15 chunks of 96 m, a chunk is 16 x 16
terrain cells of 6 m. The surface raster is 2 m. All positions inside a tile file are **tile-local** metres (0..1440, y absolute).

**Ownership.** Everything is stored exactly once, in the tile that contains its reference point: a drape or deck triangle by its centroid
(neither ever crosses a tile line: drapes are cut at chunks, the deck lattice nests in chunks), a wall by its midpoint, a building by the centroid
of its ring, a prop or solid by its position. Buildings and walls may therefore reach outside their tile, by at most `overhang` metres (world
header, one number for all tiles). A query near a tile line asks the neighbour too.

**Seams.** Terrain vertices on a tile line are stored in both tiles with the same height, and every tile carries one more ring of vertices
around itself, so normals agree across the line. Deck normals and outline flags are computed before cutting and stored.

**Outside the county** the tiles are just as real (roads and houses of Ottawa, Newaygo, ... within view). The playable area is `edge` in the world header: the
county line moved out by about 80 m, because several roads run along it. Graph edges outside carry a flag; nothing routes or respawns there.

## Container

`gzip( u32 headerByteLength | UTF-8 JSON header, space padded so the data starts 4-byte aligned | data )`

`header.sections = { name: { dtype, offset, count, enc?, plane?, zig? } }`. `offset` = bytes from the start of data (4-byte aligned), `count` = elements,
`dtype` in `u8|i8|u16|i16|u32|i32|f32`, little endian. A missing section is empty. To decode a section, in this order:

1. `plane: 1`: stored as all lowest bytes, then all second bytes, ... Put the bytes of each element back together.
2. `zig: 1` (only together with a `delta:` or `grid:` coding of 2-byte integers): the stored differences are folded so that small ones of either sign have a zero high byte:
   `a[i] = (a[i] >>> 1) ^ -(a[i] & 1)`, on the unsigned 16-bit value, result taken modulo 65536.
3. `enc` (integer types only; all arithmetic wraps at the element's width, which typed arrays do by themselves):
   - `"delta:S"`: `for (i = S; i < n; i++) a[i] += a[i - S]`, running over the whole section.
   - `"grid:W"`: `for (i = W; i < n; i++) a[i] += a[i - W]`, then `for (i = 1; i < n; i++) a[i] += a[i - 1]`.
   - `"next"`: index coding: `next = 0; for each i: if ((a[i] = next - a[i]) === next) next++`. In `drapeIdx`, `next` starts from 0 again at every drape.
     Only valid when vertices are numbered in order of first use (0, then at most one more than the highest so far). `pack.py` renumbers decks and deck paint itself and
     refuses anything else that breaks the rule; drapes must arrive that way.

The gzip member is an ordinary one, but every byte plane is a deflate stream of its own with the strategy that suits it best. A reader notices nothing of that.

`city.pack` = `u32 headerByteLength | JSON { version: 3, build, files: [{ name, offset, size }] }, padded | bytes`. Not compressed: the members `world.bin.gz` and
`t_I_J.bin.gz` already are. `offset` counts from the end of the padded header.

## Tile file

Header: `{ version: 3, kind: "tile", build, i, j, x, z, yBase, drapes, deckChunks, sections }` (`x`,`z` = the tile's north-west corner).

### Ground
- `terrainH` u16, 243 x 243: vertex (a,b), a and b from -1 to 241, is at `a*6, b*6`, index `(b+1)*243 + (a+1)`, `y = yBase + v*0.01`. Quads split along
  the diagonal **(a,b)->(a+1,b+1)**: triangles `(a,b),(a,b+1),(a+1,b+1)` and `(a,b),(a+1,b+1),(a+1,b)`. Drape clipping, rendering and physics all use this split.
  Within 20 m of roads and buildings heights are in steps of 1 cm, elsewhere of 4 cm.
- `landcover` u8, 243 x 243, same vertices: 0 grass, 1 urban ground, 2 park, 3 water, 4 woods, 5 farmland, 6 wetland, 7 bare earth.
- `tint` u8, 243 x 243 x 3, optional: ground colour (sRGB) per vertex taken from the aerial photo; replaces the landcover colour. Only in detail areas.
  0,0,0 = no photo here, the landcover colour stays: so a tile that is only partly in a detail area looks like its neighbours along the tile line.
- `surface` u8, 720 x 720 cells of 2 m, row by row from the corner: `Surface` of the at-grade surface at the cell centre.

### Drapes (at-grade surfaces)
- `drapeXZ` u16 pairs: metres from the chunk corner = `v * 96 / 4369` (closed interval 0..4369; 2.2 cm; all but the paint uses every fourth step inside a terrain cell). `drapeIdx` u16, local to the drape.
- `drapes`: list of `[layer, cx, cz, nv, ni]`, `cx, cz` 0..14, in storage order: vertices and indices of one follow those of the one before.
  Triangles counter-clockwise seen from above. `layer` is an index into `LAYERS`, which is also the draw order. Every surface but water and pools goes
  on under those drawn later that touch it, to the end of the terrain triangle (30 cm along a chunk line): what is drawn later covers it, and no grass shows between them.
  The surface raster names what is on top. The triangles of a drape run in strips, each sharing an edge with the one before where possible: that makes `drapeIdx` small.

  | # | name | surface | |
  |---|---|---|---|
  | 0 | `water` | Water | |
  | 1 | `sand` | Grass | bare earth, ball infields, playground bark |
  | 2 | `parking` | Parking | asphalt lots |
  | 3 | `drive` | Parking | concrete driveways, patios, aprons |
  | 4 | `path` | Path | |
  | 5 | `sidewalk` | Sidewalk | |
  | 6 | `gravel` | Road | unpaved roads, no markings |
  | 7 | `road` | Road | |
  | 8 | `highway` | Road | differs from road only in tint |
  | 9 | `white` | - | lane dashes, edge lines, stop lines, teeth where one gives way, crosswalks at lights |
  | 10 | `yellow` | - | double centre lines |
  | 11 | `pool` | Water | swimming pools |

### Decks (bridges)
- `deckPos` f32 xyz, `deckN` i16 pairs (nx, nz times 32767; ny = sqrt of the rest), `deckIdx` u32, triangles counter-clockwise from above, driving surface only.
- `deckSide` u8 per triangle: bit k set = edge k -> k+1 is on the outline of the whole deck (gets a slab side).
- `deckChunks`: header list `[cx, cz, ni]`, in storage order.
- `deckPaintPos` f32 xyz, `deckPaintIdx` u32, `deckPaintColor` u8 per vertex (0 white, 1 yellow): markings on decks, already lifted 3 cm.
- `deckEdges` f32 `ax,ay,az,bx,by,bz`: outline pieces that carry a side barrier. Only where the ground beside the deck lies more than ~0.75 m lower.
- `piers` f32 `x, z, y0, y1, halfWidth`: support columns, never on a road.

### Walls that are not buildings
- `walls` f32 `ax,az,bx,bz,y0,y1,kind,ends` (`WallKind`), including highway medians (Barrier, on the ground), pier sides and abutment faces (kind Building, not
  meant to be drawn: the pier or slope is), and one wall per deck edge barrier (y0 = deck-1.0, y1 = deck+1.1; sloping edges are split so that the error stays under
  0.3 m). `ends`: which ends stand free, not continued by another wall (1 = a, 2 = b), computed before cutting.

### Buildings
- `bldXZ` u16 pairs: `metres = v/32 - 256`. Open ring, counter-clockwise from above, simplified, holes dropped.
- `bldInfo` f32 x 10 per building: `vStart, vCount, y0, height, kind, seed, roof, rise, wall, cover`. `y0` = lowest terrain under it - 0.5; `height` from y0 to the eaves;
  `kind` 0 house, 1 commercial, 2 industrial, 3 tower, 4 landmark; `seed` 0..1.
  `roof` 0 automatic (hipped on a house with four corners, else flat), 1 flat, 2 gable, 3 hipped, 4 shed, 5 cone (everything rises to the middle of the ring).
  Gable, hip and shed need exactly four corners; the ridge runs parallel to edge 0 -> 1 (a shed falls towards edge 0 -> 1). `rise` = metres from eaves to ridge (0 = automatic).
  `wall`, `cover` = colour 0xRRGGBB of the walls and the roof, or -1 for automatic.
  A house of several wings is several records whose rings overlap; they share kind, seed and colours, and the wings of a detail area have colours of their own.
- Where they come from: `survey/houses.py` lists every building of the county with its wings, eaves and roofs, measured in the LiDAR survey of 2017/18 (nine of ten; the rest take after their neighbours).
  Outlines are OpenStreetMap's, or FEMA USA Structures' where that has none. Tags of OpenStreetMap add names, colours and materials. In the area of a detail file its own houses stand instead.
- Eaves are where they really are above the ground. Where a road has raised or lowered the ground around a building, the whole building goes with it (the middle of the difference along its walls).
- Silos, tanks and water towers that `props.py` draws from the map are `solids`, not buildings; they take the height the survey measured.

### Props
- `treeXZ` u16 pairs as bldXZ, `treeInfo` u8 x 4: `height / 0.25 m, crown radius / 0.1 m, kind (0 broadleaf, 1 conifer, 2 shrub), tint`. They stand on the terrain. In Morton order, fewer than 65,536.
  Tint 0 = the game picks a green like that of the neighbours, 252 = dark red leaves. Where the LiDAR survey reached they are the crowns it measured, all of them: 8,000 in a usual tile, 27,000 in the densest.
  A stem in the way of a road, sidewalk or house steps aside up to 9 m before it is dropped. Landcover 4 follows the measured canopy; `survey/crowns.py` and `trees.py` have the details.
  `tint` 0..249 runs from dark blue-green to light yellow-green, 250..255 = dark red leaves (garden maples).
- `lamps` f32 `x,y,z,yaw` (arm points along yaw, over the road); `signals` f32 `x,y,z,yaw`: a pole for every arm on which traffic arrives at a junction with lights
  (`nodeFlags` 1), as a rule on the far side at the right, the mast arm along yaw over the road. None on a drivable road.
- `signs` f32 `x,y,z,yaw,kind`: post signs at junctions, `kind` 1 stop, 2 stop with an "all way" plate, 3 yield. The face looks along yaw (same convention as `signals`: direction
  `(sin yaw, cos yaw)` in x, z), towards the driver who has to stop, at his right, on the terrain beside the road (never on a deck). Scenery without collision; optional section.
  Which arm has which sign, stop line or light is worked out by `tools/map/survey/controls.py` for the solved roads; `build.py` solves it again by itself when the roads have changed.
- `solids` f32 x 9, simple coloured bodies for what makes a real place recognisable (playground, shelter, pylon, fence, mailbox, parked car):
  `shape, x, y, z, yaw, sx, sy, sz, colour`. Shapes: 0 box and 1 cylinder (x,y,z = middle of the base, size sx,sy,sz, turned by yaw), 2 ball (same),
  3 beam (from x,y,z to sx,sy,sz, thickness in `yaw`). Drawn only, no collision; what should stop a car also gets a `walls` row.

## World file

Header: `{ version: 3, kind: "world", build, lattice: { x0, z0, size, nx, nz }, widthScale, overhang, bounds: { minX, maxX, minZ, maxZ }, names, classes, places, landmarks, edge, sections }`.
Absolute coordinates. `bounds` = box of `edge`.
- `edge`: `[[x, z, x, z, ...], ...]`: ring of the playable area, counter-clockwise from above, open. The pack's own world file has the rectangle of its tiles here.
- `places`: `[{ name, kind, x, z }]`, kind `city | village | township | suburb | hamlet`: for the map and the HUD. `landmarks`: `[{ name, x, y, z, h }]`.
- `tileSize` u32, nx*nz, row by row: bytes of `t_I_J.bin.gz`, 0 = no such tile.
- Nodes, in Morton order: `nodeX`, `nodeZ` i32 (1/16 m), `nodeY` i32 (1/64 m), `nodeFlags` u8 (1 = traffic lights, the junctions where the tiles have `signals`).
- Edges, sorted by a then b: `edgeA`, `edgeB` u32, `edgeName` u32 (into `names`, 0 = ""), `edgeWidth` u16 (cm), `edgeLanes`, `edgeCls` (into `classes`), `edgeSpeed` (1/4 m/s) u8,
  `edgeFlags` u8 (1 one-way a->b, 2 on a deck, 4 outside the playable area, 8 unpaved), `edgePts` u16 = points of the polyline, both ends included.
- `ptX`, `ptZ` (1/16 m), `ptY` (1/64 m) i16: only the points **between** the ends, all edges in a row. Each is stored as the change of the step: with P[0] = node a (in the same units),
  step[-1] = 0, `step[k] = step[k-1] + stored`, `P[k] = P[k-1] + step[k]`. The last point is node b exactly.

- `waterXZ` i16 pairs, absolute, in units of 2 m, and `waterStart` u32 (first point of each ring, plus one final entry = number of points): rivers and lakes for the full-screen map only,
  simplified, islands as rings of their own (fill with the even-odd rule). Rings are open. Optional.

The graph is the largest connected component plus anything reachable from it only. Public roads, named service roads and alleys; tunnels under buildings and parking aisles are left out.
Nodes of degree 2 between identical edges are merged.

## Detail areas

`tools/map/detail/NAME.json.gz` describes a neighbourhood as it really is, measured from public-domain aerial photos (USDA NAIP) and LiDAR (USGS). `detail.py` makes it, the build
reads it. Inside its `area` it replaces OSM buildings, generated trees and driveways:
`{ name, area: [[x,z],...], buildings: [{ ring, eave, rise, roof, kind, wall, cover }], trees: [[x, z, height, radius, kind, tint],...], surfaces: { layer: [[ring, hole, ...], ...] },
solids: [[shape, x, dy, z, yaw, sx, sy, sz, colour],...] (dy above the ground; for a beam also its end), walls: [[ax,az,bx,bz,h],...], tint: { x0, z0, nx, nz, rgb: base64 } on terrain vertices }`.
Coordinates are absolute game metres, a ring is a list of `[x, z]`. `eave` = metres from the lowest ground under the ring to the eaves. The build still trims buildings and trees where the game's wider roads need the room.

## Checks

`tools/map/verify.py` reads a finished map, or only `city.pack`, and compares it with itself, the road graph and the elevation data. Exit code 0 = good, 1 = at least one hard check failed. `OVER` is
printed for notes, and for hard checks with a few spots nobody can see or feel: `LET` in `verify.py` names the largest size and how many of them a block of 4 x 4 tiles may have for each of these checks and why, and every excused
place is printed. Never excused: missing ground, terrain above a deck, walls, buildings or bodies in a lane, cracks wider than 3 cm in a road.
