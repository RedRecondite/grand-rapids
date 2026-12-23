/** Uniform grid of item lists in two typed arrays, so lookups in the physics hot path allocate nothing. */
export class CsrGrid {
  readonly start: Uint32Array;
  readonly items: Uint32Array;

  /** `each` must call `add(cell, item)` in the same way both times it is run (count pass, then fill pass). */
  constructor(readonly x0: number, readonly z0: number, readonly cell: number, readonly nx: number, readonly nz: number,
    each: (grid: CsrGrid, add: (cell: number, item: number) => void) => void) {
    const n = nx * nz, count = new Uint32Array(n + 1);
    this.start = count;
    this.items = new Uint32Array(0);
    each(this, c => { count[c + 1]++; });
    for (let c = 0; c < n; c++) count[c + 1] += count[c];
    const fill = count.slice(), items = new Uint32Array(count[n]);
    each(this, (c, item) => { items[fill[c]++] = item; });
    this.items = items;
  }

  ix(x: number) { const i = Math.floor((x - this.x0) / this.cell); return i < 0 ? 0 : i >= this.nx ? this.nx - 1 : i; }
  iz(z: number) { const j = Math.floor((z - this.z0) / this.cell); return j < 0 ? 0 : j >= this.nz ? this.nz - 1 : j; }

  /** Every cell that the segment may touch (conservative by a hair, never misses one). */
  segment(ax: number, az: number, bx: number, bz: number, add: (cell: number) => void) {
    const j0 = this.iz(Math.min(az, bz)), j1 = this.iz(Math.max(az, bz)), dz = bz - az;
    for (let j = j0; j <= j1; j++) {
      let xa = ax, xb = bx;
      if (Math.abs(dz) > 1e-6) {
        const zt = this.z0 + j * this.cell, t0 = (zt - az) / dz, t1 = (zt + this.cell - az) / dz;
        const lo = Math.max(0, Math.min(t0, t1)), hi = Math.min(1, Math.max(t0, t1));
        // Segments beyond the grid are clamped into its border rows, where the slab clip would be empty.
        if (lo <= hi) { xa = ax + (bx - ax) * lo; xb = ax + (bx - ax) * hi; }
      }
      const i0 = this.ix(Math.min(xa, xb) - 0.01), i1 = this.ix(Math.max(xa, xb) + 0.01);
      for (let i = i0; i <= i1; i++) add(j * this.nx + i);
    }
  }
}
