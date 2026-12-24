/** Physics queries over the whole county: each goes to the tile it falls in, and to the neighbours when it is close to a tile line. No three.js. */
import { Surface, type GroundHit, type Landmark, type NearestRoad, type Place, type RoadEdge, type RoadGraph, type Wall, type WorldSim } from '../contracts';
import { Edge } from './edge';
import type { Bounds, WorldFile } from './mapFile';
import { RoadIndex } from './roads';
import type { TileSim } from './tileSim';

export class CountySim implements WorldSim {
  readonly bounds: Bounds;
  readonly graph: RoadGraph;
  readonly places: Place[];
  readonly landmarks: Landmark[];
  private readonly tiles: (TileSim | null)[];
  private readonly roads: RoadIndex;
  private readonly edge: Edge;

  constructor(readonly world: WorldFile) {
    this.bounds = world.bounds; this.graph = world.graph; this.places = world.places; this.landmarks = world.landmarks;
    this.tiles = new Array(world.lattice.nx * world.lattice.nz).fill(null);
    this.roads = new RoadIndex(world); this.edge = new Edge(world.edge, world.bounds);
  }

  add(t: TileSim) { this.tiles[t.j * this.world.lattice.nx + t.i] = t; }
  remove(i: number, j: number) { this.tiles[j * this.world.lattice.nx + i] = null; }
  has(i: number, j: number): boolean { return this.tile(i, j) !== null; }
  tile(i: number, j: number): TileSim | null { const L = this.world.lattice; return i >= 0 && j >= 0 && i < L.nx && j < L.nz ? this.tiles[j * L.nx + i] : null; }
  /** Whether the map has such a tile at all, loaded or not. */
  exists(i: number, j: number): boolean { const L = this.world.lattice; return i >= 0 && j >= 0 && i < L.nx && j < L.nz && this.world.tileSize[j * L.nx + i] > 0; }
  /** Every loaded tile. */
  *loadedTiles(): Iterable<TileSim> { for (const t of this.tiles) if (t) yield t; }
  /** The loaded tile that (x,z) falls in. */
  at(x: number, z: number): TileSim | null { const L = this.world.lattice; return this.tile(Math.floor((x - L.x0) / L.size), Math.floor((z - L.z0) / L.size)); }

  edgeDistance(x: number, z: number): number { return this.edge.distance(x, z); }

  loaded(x: number, z: number, radius: number): boolean {
    if (!this.at(x, z)) return false;
    // Walls reach over from the tiles next door. A tile that the map does not have is nothing to wait for.
    const L = this.world.lattice, r = radius + this.world.overhang, i1 = Math.floor((x + r - L.x0) / L.size), j1 = Math.floor((z + r - L.z0) / L.size);
    for (let j = Math.floor((z - r - L.z0) / L.size); j <= j1; j++) for (let i = Math.floor((x - r - L.x0) / L.size); i <= i1; i++) if (!this.has(i, j) && this.exists(i, j)) return false;
    return true;
  }

  /** Height of the bare ground, or -Infinity where no tile is loaded. */
  terrainY(x: number, z: number): number { const t = this.at(x, z); return t ? t.terrainY(x - t.x, z - t.z) : -Infinity; }

  groundAt(x: number, z: number, yRef: number, out: GroundHit): boolean {
    const L = this.world.lattice, i = Math.floor((x - L.x0) / L.size), j = Math.floor((z - L.z0) / L.size);
    if (!(i >= 0 && j >= 0 && i < L.nx && j < L.nz)) return false;
    const t = this.tiles[j * L.nx + i]; if (!t) return false;
    t.groundAt(x - t.x, z - t.z, yRef, out);
    // Only a car well above the street can be over a roof, so everyday driving never pays for this.
    if (yRef > out.y + 3.5) {
      const roof = this.roofAt(x, z, yRef, i, j);
      if (roof > out.y) { out.y = roof; out.nx = out.nz = 0; out.ny = 1; out.surface = Surface.Parking; }
    }
    return true;
  }

  private roofAt(x: number, z: number, yRef: number, i: number, j: number): number {
    const L = this.world.lattice, o = this.world.overhang, lx = x - L.x0 - i * L.size, lz = z - L.z0 - j * L.size; let best = -Infinity;
    for (let b = lz < o ? j - 1 : j, b1 = lz > L.size - o ? j + 1 : j; b <= b1; b++) for (let a = lx < o ? i - 1 : i, a1 = lx > L.size - o ? i + 1 : i; a <= a1; a++) {
      const t = this.tile(a, b); if (!t) continue;
      const y = t.roofAt(x - t.x, z - t.z, yRef); if (y > best) best = y;
    }
    return best;
  }

  wallsNear(minX: number, minZ: number, maxX: number, maxZ: number, visit: (w: Wall) => void): void {
    const L = this.world.lattice, o = this.world.overhang, i0 = Math.floor((minX - o - L.x0) / L.size), i1 = Math.floor((maxX + o - L.x0) / L.size), j1 = Math.floor((maxZ + o - L.z0) / L.size);
    for (let j = Math.floor((minZ - o - L.z0) / L.size); j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const t = this.tile(i, j); if (t) t.wallsNear(minX - t.x, minZ - t.z, maxX - t.x, maxZ - t.z, visit);
    }
    this.edge.wallsNear(minX, minZ, maxX, maxZ, visit);
  }

  nearestRoad(x: number, y: number, z: number, maxDist: number, filter?: (e: RoadEdge) => boolean): NearestRoad | null { return this.roads.nearest(x, y, z, maxDist, filter); }
}
