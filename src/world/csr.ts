type Add = (cell: number, item: number) => void;

/** Uniform grid of item lists in two typed arrays, so lookups in the physics hot path allocate nothing and a worker can hand the grid over. */
export class CsrGrid {
  constructor(readonly x0: number, readonly z0: number, readonly cell: number, readonly nx: number, readonly nz: number, readonly start: Uint32Array, readonly items: Uint32Array) {}

  /** `each` must call `add(cell, item)` in the same way both times it is run (count pass, then fill pass). */
  static build(x0: number, z0: number, cell: number, nx: number, nz: number, each: (grid: CsrGrid, add: Add) => void): CsrGrid {
    const n = nx * nz, start = new Uint32Array(n + 1), shape = new CsrGrid(x0, z0, cell, nx, nz, start, start);
    each(shape, c => { start[c + 1]++; });
    for (let c = 0; c < n; c++) start[c + 1] += start[c];
    const fill = start.slice(), items = new Uint32Array(start[n]);
    each(shape, (c, item) => { items[fill[c]++] = item; });
    return new CsrGrid(x0, z0, cell, nx, nz, start, items);
  }

  ix(x: number) { const i = Math.floor((x - this.x0) / this.cell); return i < 0 ? 0 : i >= this.nx ? this.nx - 1 : i; }
  iz(z: number) { const j = Math.floor((z - this.z0) / this.cell); return j < 0 ? 0 : j >= this.nz ? this.nz - 1 : j; }

  /** Every cell that the segment may touch (conservative by a hair, never misses one). What lies beyond the grid counts to its border cells. */
  segment(ax: number, az: number, bx: number, bz: number, add: (cell: number) => void) {
    const j0 = this.iz(Math.min(az, bz)), j1 = this.iz(Math.max(az, bz)), dz = bz - az;
    for (let j = j0; j <= j1; j++) {
      let xa = ax, xb = bx;
      if (j0 < j1) {
        // The border rows reach out to infinity, like the clamping above.
        const zt = this.z0 + j * this.cell, t0 = ((j ? zt : Math.min(az, bz)) - az) / dz, t1 = ((j < this.nz - 1 ? zt + this.cell : Math.max(az, bz)) - az) / dz;
        const lo = Math.max(0, Math.min(t0, t1)), hi = Math.min(1, Math.max(t0, t1));
        if (lo <= hi) { xa = ax + (bx - ax) * lo; xb = ax + (bx - ax) * hi; }
      }
      const i0 = this.ix(Math.min(xa, xb) - 0.01), i1 = this.ix(Math.max(xa, xb) + 0.01);
      for (let i = i0; i <= i1; i++) add(j * this.nx + i);
    }
  }
}
