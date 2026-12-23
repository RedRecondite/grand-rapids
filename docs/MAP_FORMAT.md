# Map build and file format

`tools/map/build.py` turns `tools/map/raw/*` (OSM + USGS 3DEP elevation, see `fetch.py`) into
`assets/map.bin.gz`. `src/world/mapFile.ts` reads it. Coordinates as in `src/contracts.ts`
(metres, Y up, +X east, +Z south, origin Rosa Parks Circle 42.96555,-85.67140; local equirectangular projection).

`python3 tools/map/build.py [--width-scale 1.5] [--out assets/map.bin.gz]`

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
5. Junction corners are rounded by morphological closing of the road union (radius ~8 m) so cars can carry speed.
6. Buildings are cut back where widened roads + sidewalks overlap them; slivers dropped.

## Container

`gzip( u32 headerByteLength | UTF-8 JSON header, space padded so the data starts 4-byte aligned | data )`

Header: `{ version:1 or 2, widthScale, bounds:{minX,maxX,minZ,maxZ}, grid:{nx,nz,cell,x0,z0,yBase}, chunk:96, sections:{name:{dtype,offset,count}}, drapes:[...], landmarks:[...], graph:{...} }`
`offset` = bytes from the start of data (4-byte aligned), `count` = elements, `dtype` in `u8|u16|i16|u32|f32`, little endian.

### Packed sections (file version 2)
A plain build is 10 MB, a packed one 6 MB, so four sections are stored as differences. Everything else is unchanged.
`version` is 2 when they are packed and 1 when not (`build.py --plain`); a reader that handles 2 needs only this, run once after the
sections are wrapped (all arithmetic wraps at 16 bits, which `Uint16Array` does by itself):

```ts
if (h.version >= 2) {
  const unplane = (a: Uint16Array) => {            // stored as all low bytes, then all high bytes
    const b = new Uint8Array(a.buffer, a.byteOffset, a.byteLength).slice(), n = a.length;
    for (let i = 0; i < n; i++) a[i] = b[i] | b[n + i] << 8;
  };
  unplane(terrainH); unplane(drapeXZ); unplane(drapeIdx);
  const T = terrainH, X = drapeXZ, I = drapeIdx, nx = grid.nx;
  for (let i = nx; i < T.length; i++) T[i] += T[i - nx];                 // undo the row difference, then the column difference
  for (let i = 1; i < T.length; i++) T[i] += T[i - 1];
  for (let i = 2; i < X.length; i++) X[i] += X[i - 2];                   // running over the whole section
  for (let i = 0; i < X.length; i++) X[i] *= 15;                         // positions are multiples of 15/65535 of a chunk (2.2 cm)
  for (const d of drapes) for (let k = d.i0, next = 0; k < d.i0 + d.ni; k++) if ((I[k] = next - I[k]) === next) next++;
  for (let k = 0, next = 0; k < deckIdx.length; k++) if ((deckIdx[k] = next - deckIdx[k]) === next) next++;
}
```

### Terrain
- `grid`: vertex (i,j) is at `x0+i*cell, z0+j*cell`, index `j*nx+i`. `cell` = 6 (divides `chunk` = 96).
- `terrainH` u16: `y = yBase + v*0.01`. Quads split along the diagonal **(i,j)→(i+1,j+1)**: triangles
  `(i,j),(i,j+1),(i+1,j+1)` and `(i,j),(i+1,j+1),(i+1,j)`. Everything (drape clipping, rendering, physics) uses this split.
- `landcover` u8 per vertex, for tint: 0 grass, 1 urban ground, 2 park, 3 water, 4 woods.

### Surface raster
- `surface` u8 at `surfaceGrid:{nx,nz,cell:2,x0,z0}` (header), cell value = `Surface` enum of the at-grade surface at the cell centre.

### Drapes (at-grade surfaces)
- `drapeXZ` u16 pairs: `x = chunkX0 + v*96/65535` (closed interval), same for z. `drapeIdx` u16, local to the entry.
- `drapes`: list of `{layer, cx, cz, v0, nv, i0, ni}`; chunk origin = `grid.x0 + cx*96`, `grid.z0 + cz*96`; `v0` in vertices, `i0` in indices.
  Triangles counter-clockwise seen from above (normal +Y). Layers in draw order:
  `water, parking, path, sidewalk, road, highway, white, yellow` (`road`/`highway` differ only in tint; `white`/`yellow` = paint:
  lane dashes, solid edge lines on highways, double-yellow centre lines on two-way streets, stop bars and crosswalks at signals).

### Decks (bridges)
- `deckPos` f32 xyz, `deckIdx` u32, triangles CCW from above, driving surface only.
- `deckChunks`: header list `{cx,cz,i0,ni}`; `deckPaintPos/deckPaintIdx` + `deckPaintColor` u8 per vertex (0 white 1 yellow) for markings on decks, already lifted 3 cm.
- `deckEdges` f32 `ax,ay,az,bx,by,bz` : outline segments that carry a side barrier. Only where the ground beside the deck lies more than ~0.75 m lower.
- `piers` f32 `x, z, y0, y1, halfWidth`: support columns, never on a road.

### Walls that are not buildings
- `walls` f32 `ax,az,bx,bz,y0,y1,kind` (`WallKind`), including highway medians (Barrier, on the ground), pier sides and abutment faces (kind Building, not meant to be drawn: the pier or slope is), and one wall per deck edge barrier (y0 = deck-1.0, y1 = deck+1.1; split sloping edges so that error stays under 0.3 m).

### Buildings
- `bldXZ` f32 ring vertices (open ring, CCW from above, simplified, holes dropped), `bldInfo` f32 per building:
  `vStart, vCount, y0, height, kind(0 house,1 commercial,2 industrial,3 tower,4 landmark), seed 0..1`. y0 = lowest terrain under it - 0.5.

### Props
- `trees` f32 `x,y,z,scale`; `lamps` f32 `x,y,z,yaw` (arm points along yaw, over the road); `signals` f32 `x,y,z,yaw`. None on a drivable road.

### Graph (`header.graph`)
- `nodes:[[x,y,z,signal01],...]`, `edges:[[a,b,width,lanes,oneway01,clsIndex,nameIndex,speed,deck01,ptStart,ptCount],...]`,
  `names:[...]`, `classes:[...]`; `graphPts` f32 xyz section (`ptStart/ptCount` in points). Largest connected component plus anything reachable from it only.
  Drivable public roads only; tunnels under buildings and parking aisles excluded, named service roads and alleys included.
  Degree-2 nodes with identical attributes are merged.
- `landmarks:[{name,x,y,z,h}]`
