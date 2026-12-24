/** Which tiles to have: keeps those around the car, nearest and ahead first, drops far ones, asks again when a download fails, unless that is hopeless. Knows nothing of files or meshes. */
import type { Lattice } from './mapFile';

export interface Want { x: number; z: number; radius: number }
export interface StreamJobs { /** start loading; answered by `arrived` or `failed` */ load(i: number, j: number): void; /** forget a loaded tile */ drop(i: number, j: number): void }

/** Tiles on their way at a time: enough to keep the line busy, few enough that a turn of the car changes the order soon. */
const FLYING = 4;
/** Metres a tile may be further away than it had to be to get loaded, so that driving along a line does not load and drop it over and over. */
const LINGER = 700;
const RETRY_FIRST = 1.5, RETRY_MOST = 5;
/** Seconds to wait before asking again for something that has failed `tries` times in a row. */
export const pause = (tries: number) => Math.min(RETRY_MOST, RETRY_FIRST * 2 ** (tries - 1));
/** Failures in a row after which the player is told instead of kept waiting, and how many are enough once he has waited LONG (ms). */
const GIVE_UP = 4, GIVE_UP_LATE = 2, LONG = 40_000;
export const patience = (waited: number) => (waited > LONG ? GIVE_UP_LATE : GIVE_UP);

export class Streamer {
  private readonly flying = new Set<number>();
  private readonly here = new Set<number>();
  private readonly trouble = new Map<number, { tries: number; at: number }>();
  private readonly hopeless = new Set<number>();
  constructor(private readonly lattice: Lattice, private readonly exists: (i: number, j: number) => boolean, private readonly jobs: StreamJobs) {}

  /** Metres from a point to a tile, 0 inside. */
  distance(i: number, j: number, x: number, z: number): number {
    const L = this.lattice, x0 = L.x0 + i * L.size, z0 = L.z0 + j * L.size;
    return Math.hypot(Math.max(x0 - x, 0, x - x0 - L.size), Math.max(z0 - z, 0, z - z0 - L.size));
  }

  /** `wants`: the most urgent place first. (hx, hz) = where the car is heading, any length up to 1. `now` in seconds. */
  update(wants: Want[], hx: number, hz: number, now: number): void {
    const L = this.lattice, n = L.nx;
    for (const k of this.here) { const i = k % n, j = (k - i) / n; if (wants.every(w => this.distance(i, j, w.x, w.z) > w.radius + LINGER)) { this.here.delete(k); this.jobs.drop(i, j); } }
    for (const k of this.trouble.keys()) { const i = k % n, j = (k - i) / n; if (wants.every(w => this.distance(i, j, w.x, w.z) > w.radius)) this.trouble.delete(k); }
    if (this.flying.size >= FLYING) return;
    const todo: { k: number; cost: number }[] = [], seen = new Set<number>();
    wants.forEach((w, order) => {
      for (let j = Math.floor((w.z - w.radius - L.z0) / L.size); j <= (w.z + w.radius - L.z0) / L.size; j++) for (let i = Math.floor((w.x - w.radius - L.x0) / L.size); i <= (w.x + w.radius - L.x0) / L.size; i++) {
        const k = j * n + i; if (i < 0 || j < 0 || i >= n || j >= L.nz || seen.has(k) || this.here.has(k) || this.flying.has(k) || this.hopeless.has(k) || !this.exists(i, j)) continue;
        const d = this.distance(i, j, w.x, w.z); if (d > w.radius || (this.trouble.get(k)?.at ?? 0) > now) continue;
        const cx = L.x0 + (i + 0.5) * L.size - w.x, cz = L.z0 + (j + 0.5) * L.size - w.z, ahead = (cx * hx + cz * hz) / (Math.hypot(cx, cz) || 1);
        seen.add(k); todo.push({ k, cost: order * 1e5 + d * (1 - 0.45 * ahead) });
      }
    });
    todo.sort((a, b) => a.cost - b.cost);
    for (const { k } of todo) { if (this.flying.size >= FLYING) break; this.flying.add(k); const i = k % n; this.jobs.load(i, (k - i) / n); }
  }

  /** A tile came. It counts as loaded from now on, until `drop`. */
  arrived(i: number, j: number): void { const k = j * this.lattice.nx + i; this.flying.delete(k); this.trouble.delete(k); this.here.add(k); }
  failed(i: number, j: number, now: number): void {
    const k = j * this.lattice.nx + i, tries = (this.trouble.get(k)?.tries ?? 0) + 1; this.flying.delete(k);
    this.trouble.set(k, { tries, at: now + pause(tries) });
  }
  /** A tile that no further try will bring. */
  refused(i: number, j: number): void { const k = j * this.lattice.nx + i; this.flying.delete(k); this.trouble.delete(k); this.hopeless.add(k); }
  isRefused(i: number, j: number): boolean { return this.hopeless.has(j * this.lattice.nx + i); }
  /** Something has changed, a connection for example: ask again for everything that failed, at once, and count from the start. */
  forgive(): void { this.trouble.clear(); }
  /** How often in a row a tile could not be had. */
  tries(i: number, j: number): number { return this.trouble.get(j * this.lattice.nx + i)?.tries ?? 0; }
}
