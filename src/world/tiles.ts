/** The city is drawn in square tiles: big enough for few draw calls, small enough to cull. */
import * as THREE from 'three';
import type { MapFile } from './mapFile';

export interface Tile { group: THREE.Group; x: number; z: number; /** called every frame with the distance from the camera to the tile (0 inside it) */ onDistance: ((d: number) => void)[] }

export class Tiles {
  readonly size: number; readonly nx: number; readonly nz: number;
  private readonly x0: number; private readonly z0: number;
  private readonly list: Tile[] = [];

  constructor(map: MapFile, chunksPerTile: number, private readonly parent: THREE.Group) {
    const g = map.grid;
    this.size = map.chunk * chunksPerTile; this.x0 = g.x0; this.z0 = g.z0;
    this.nx = Math.ceil((g.nx - 1) * g.cell / this.size); this.nz = Math.ceil((g.nz - 1) * g.cell / this.size);
  }
  get count() { return this.nx * this.nz; }
  index(x: number, z: number) {
    const i = Math.floor((x - this.x0) / this.size), j = Math.floor((z - this.z0) / this.size);
    return Math.max(0, Math.min(this.nz - 1, j)) * this.nx + Math.max(0, Math.min(this.nx - 1, i));
  }
  at(t: number): Tile {
    let tile = this.list[t];
    if (!tile) {
      const group = new THREE.Group();
      group.matrixAutoUpdate = false; this.parent.add(group);
      tile = this.list[t] = { group, x: this.x0 + (t % this.nx + 0.5) * this.size, z: this.z0 + (Math.floor(t / this.nx) + 0.5) * this.size, onDistance: [] };
    }
    return tile;
  }
  /** Level of detail and draw distance; frustum culling is left to three.js. */
  update(x: number, z: number, far: number) {
    const h = this.size / 2;
    for (const t of this.list) {
      if (!t) continue;
      const dx = Math.max(0, Math.abs(x - t.x) - h), dz = Math.max(0, Math.abs(z - t.z) - h), d = Math.sqrt(dx * dx + dz * dz);
      t.group.visible = d < far;
      if (d < far) for (const f of t.onDistance) f(d);
    }
  }
}
