/** Physics queries over the real map. No three.js. groundAt and wallsNear are hot: no allocation in either. */
import { Surface, WallKind, type GroundHit, type NearestRoad, type RoadEdge, type RoadGraph, type Wall, type WorldSim } from '../contracts';
import { CsrGrid } from './csr';
import { STRIDE, type MapFile } from './mapFile';

const DECK_CELL = 8, WALL_CELL = 16, ROAD_CELL = 32;
/** Distance from the edge of the map to the invisible wall that keeps cars on it. */
const EDGE_INSET = 8;
/** A deck this far below the terrain still counts as on top: approaches are laid over the ground they join. */
const DECK_TIE = 0.06;
/** Floats per deck triangle: origin xz, inverse 2x2, then (value at a, per-u, per-v) for y, nx, nz. */
const TRI = 15;

/** Unit normals of the terrain grid as nx,nz pairs (ny follows), from central differences. */
export function terrainNormals(map: MapFile): Float32Array {
  const { nx, nz, cell } = map.grid, H = map.terrainH, out = new Float32Array(nx * nz * 2);
  for (let j = 0, k = 0; j < nz; j++) for (let i = 0; i < nx; i++, k++) {
    const l = i > 0 ? k - 1 : k, r = i < nx - 1 ? k + 1 : k, u = j > 0 ? k - nx : k, d = j < nz - 1 ? k + nx : k;
    const sx = (H[r] - H[l]) * 0.01 / ((r - l) * cell), sz = (H[d] - H[u]) * 0.01 / ((d - u) / nx * cell);
    const inv = 1 / Math.hypot(sx, 1, sz);
    out[k * 2] = -sx * inv; out[k * 2 + 1] = -sz * inv;
  }
  return out;
}

/** For each deck vertex, the first vertex at the same place (the mesh may be stored unwelded). */
export function weldDeck(map: MapFile): Uint32Array {
  const P = map.deckPos, n = P.length / 3, weld = new Uint32Array(n), seen = new Map<string, number>();
  for (let v = 0; v < n; v++) {
    const key = `${Math.round(P[v * 3] * 50)},${Math.round(P[v * 3 + 1] * 20)},${Math.round(P[v * 3 + 2] * 50)}`;
    const w = seen.get(key);
    if (w === undefined) { seen.set(key, v); weld[v] = v; } else weld[v] = w;
  }
  return weld;
}

/** Area-weighted normals of the deck mesh, averaged across vertices at the same place. */
export function deckNormals(map: MapFile): Float32Array {
  const P = map.deckPos, I = map.deckIdx, n = P.length / 3, weld = weldDeck(map), N = new Float32Array(n * 3);
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    let x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    if (y < 0) { x = -x; y = -y; z = -z; }
    for (let k = 0; k < 3; k++) { const w = weld[I[t + k]] * 3; N[w] += x; N[w + 1] += y; N[w + 2] += z; }
  }
  for (let v = 0; v < n; v++) {
    const w = weld[v] * 3;
    if (w === v * 3) { const l = Math.hypot(N[w], N[w + 1], N[w + 2]); if (l > 1e-9) { N[w] /= l; N[w + 1] /= l; N[w + 2] /= l; } else N[w + 1] = 1; }
    else { N[v * 3] = N[w]; N[v * 3 + 1] = N[w + 1]; N[v * 3 + 2] = N[w + 2]; }
  }
  return N;
}

export class MapWorldSim implements WorldSim {
  readonly bounds: { minX: number; maxX: number; minZ: number; maxZ: number };
  readonly graph: RoadGraph;
  readonly walls: Wall[] = [];
  /** Shared with the renderer so that shading and suspension agree. */
  readonly terrainN: Float32Array;
  readonly deckN: Float32Array;

  private readonly deckTri: Float32Array;
  private readonly deckGrid: CsrGrid;
  private readonly wallGrid: CsrGrid;
  private readonly wallSeen: Uint32Array;
  private readonly roofGrid: CsrGrid;
  private wallQuery = 0;
  private readonly segEdge: Uint32Array;
  private readonly segPt: Uint32Array;
  private readonly segS: Float32Array;
  private readonly roadGrid: CsrGrid;

  /** Flags guard-rail ends that no other rail continues, so that a car can slip past them. */
  private markFreeEnds(walls: Wall[]) {
    const count = new Map<string, number>(), key = (x: number, z: number) => `${Math.round(x * 4)},${Math.round(z * 4)}`;
    const bump = (x: number, z: number) => { const k = key(x, z); count.set(k, (count.get(k) ?? 0) + 1); };
    const shared = (x: number, z: number) => { let n = 0; for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) n += count.get(`${Math.round(x * 4) + i},${Math.round(z * 4) + j}`) ?? 0; return n; };
    for (const w of walls) if (w.kind === WallKind.Barrier) { bump(w.ax, w.az); bump(w.bx, w.bz); }
    for (const w of walls) if (w.kind === WallKind.Barrier) {
      const own = Math.hypot(w.bx - w.ax, w.bz - w.az) < 0.6 ? 2 : 1;      // a tiny piece sees both of its own ends
      w.ends = (shared(w.ax, w.az) <= own ? 1 : 0) | (shared(w.bx, w.bz) <= own ? 2 : 0);
    }
  }

  constructor(readonly map: MapFile) {
    const g = map.grid, maxX = g.x0 + (g.nx - 1) * g.cell, maxZ = g.z0 + (g.nz - 1) * g.cell;
    this.bounds = { minX: Math.max(g.x0, map.bounds.minX), maxX: Math.min(maxX, map.bounds.maxX), minZ: Math.max(g.z0, map.bounds.minZ), maxZ: Math.min(maxZ, map.bounds.maxZ) };
    this.graph = map.graph;
    this.terrainN = terrainNormals(map);
    this.deckN = deckNormals(map);
    const hash = (cell: number, each: (grid: CsrGrid, add: (cell: number, item: number) => void) => void) =>
      new CsrGrid(g.x0, g.z0, cell, Math.ceil((maxX - g.x0) / cell), Math.ceil((maxZ - g.z0) / cell), each);

    this.deckTri = this.buildDeckTris();
    this.deckGrid = hash(DECK_CELL, (grid, add) => this.hashDecks(grid, add));

    this.buildWalls();
    this.wallSeen = new Uint32Array(this.walls.length);
    this.wallGrid = hash(WALL_CELL, (grid, add) => this.walls.forEach((w, i) => grid.segment(w.ax, w.az, w.bx, w.bz, c => add(c, i))));

    const { bldXZ: XZ, bldInfo: B } = map;
    this.roofGrid = hash(WALL_CELL, (grid, add) => {
      for (let o = 0; o < B.length; o += STRIDE.bld) {
        let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
        for (let k = B[o] * 2, e = k + B[o + 1] * 2; k < e; k += 2) { x0 = Math.min(x0, XZ[k]); x1 = Math.max(x1, XZ[k]); z0 = Math.min(z0, XZ[k + 1]); z1 = Math.max(z1, XZ[k + 1]); }
        for (let j = grid.iz(z0); j <= grid.iz(z1); j++) for (let i = grid.ix(x0); i <= grid.ix(x1); i++) add(j * grid.nx + i, o);
      }
    });

    let segs = 0;
    for (const e of this.graph.edges) segs += e.pts.length / 3 - 1;
    this.segEdge = new Uint32Array(segs); this.segPt = new Uint32Array(segs); this.segS = new Float32Array(segs);
    let k = 0;
    this.graph.edges.forEach((e, i) => {
      let s = 0;
      for (let p = 0; p + 5 < e.pts.length; p += 3, k++) {
        this.segEdge[k] = i; this.segPt[k] = p; this.segS[k] = s;
        s += Math.hypot(e.pts[p + 3] - e.pts[p], e.pts[p + 4] - e.pts[p + 1], e.pts[p + 5] - e.pts[p + 2]);
      }
    });
    this.roadGrid = hash(ROAD_CELL, (grid, add) => {
      for (let q = 0; q < segs; q++) { const P = this.graph.edges[this.segEdge[q]].pts, p = this.segPt[q]; grid.segment(P[p], P[p + 2], P[p + 3], P[p + 5], c => add(c, q)); }
    });
  }

  /** Terrain height on the rendered triangles. Clamps outside the grid. */
  terrainY(x: number, z: number): number {
    const g = this.map.grid, H = this.map.terrainH, nx = g.nx;
    const u = (x - g.x0) / g.cell, v = (z - g.z0) / g.cell;
    let i = u | 0, j = v | 0;
    if (i < 0) i = 0; else if (i > nx - 2) i = nx - 2;
    if (j < 0) j = 0; else if (j > g.nz - 2) j = g.nz - 2;
    const fx = u - i, fz = v - j, k = j * nx + i, h00 = H[k], h11 = H[k + nx + 1];
    const h = fz >= fx ? h00 + fz * (H[k + nx] - h00) + fx * (h11 - H[k + nx]) : h00 + fx * (H[k + 1] - h00) + fz * (h11 - H[k + 1]);
    return g.yBase + h * 0.01;
  }

  /** Terrain height and smooth normal, ignoring decks. For draping meshes; groundAt repeats it inline for speed. */
  terrainAt(x: number, z: number, out: { y: number; nx: number; ny: number; nz: number }) {
    const g = this.map.grid, N = this.terrainN, nx = g.nx;
    const u = (x - g.x0) / g.cell, v = (z - g.z0) / g.cell;
    const i = Math.max(0, Math.min(nx - 2, Math.floor(u))), j = Math.max(0, Math.min(g.nz - 2, Math.floor(v)));
    const fx = u - i, fz = v - j, k = (j * nx + i) * 2, m = fz >= fx ? k + nx * 2 : k + 2, e = k + nx * 2 + 2;
    const w0 = 1 - Math.max(fx, fz), w1 = Math.min(fx, fz), wm = 1 - w0 - w1;
    out.y = this.terrainY(x, z);
    out.nx = N[k] * w0 + N[m] * wm + N[e] * w1; out.nz = N[k + 1] * w0 + N[m + 1] * wm + N[e + 1] * w1;
    out.ny = Math.sqrt(Math.max(0, 1 - out.nx * out.nx - out.nz * out.nz));
  }

  groundAt(x: number, z: number, yRef: number, out: GroundHit): boolean {
    const b = this.bounds;
    if (!(x >= b.minX && x <= b.maxX && z >= b.minZ && z <= b.maxZ)) return false;

    const g = this.map.grid, H = this.map.terrainH, N = this.terrainN, nx = g.nx;
    const u = (x - g.x0) / g.cell, v = (z - g.z0) / g.cell;
    let i = u | 0, j = v | 0;
    if (i > nx - 2) i = nx - 2;
    if (j > g.nz - 2) j = g.nz - 2;
    const fx = u - i, fz = v - j, k = j * nx + i, k11 = k + nx + 1;
    // Barycentric weights on whichever half of the quad we are in; the diagonal runs (0,0)-(1,1).
    const lower = fz >= fx, km = lower ? k + nx : k + 1;
    const w0 = 1 - (lower ? fz : fx), w1 = lower ? fx : fz, wm = 1 - w0 - w1;
    let y = g.yBase + (H[k] * w0 + H[km] * wm + H[k11] * w1) * 0.01;
    let nX = N[k * 2] * w0 + N[km * 2] * wm + N[k11 * 2] * w1, nZ = N[k * 2 + 1] * w0 + N[km * 2 + 1] * wm + N[k11 * 2 + 1] * w1;

    const dg = this.deckGrid, cell = dg.iz(z) * dg.nx + dg.ix(x), D = this.deckTri;
    const terrainOk = y <= yRef;
    let top = terrainOk ? y - DECK_TIE : -Infinity, deck = -1, du = 0, dv = 0;
    for (let q = dg.start[cell], e = dg.start[cell + 1]; q < e; q++) {
      const t = dg.items[q] * TRI, px = x - D[t], pz = z - D[t + 1];
      const s = D[t + 2] * px + D[t + 3] * pz, r = D[t + 4] * px + D[t + 5] * pz;
      if (s < -1e-4 || r < -1e-4 || s + r > 1.0001) continue;
      const h = D[t + 6] + s * D[t + 7] + r * D[t + 8];
      if (h > yRef || h <= top) continue;
      top = h; deck = t; du = s; dv = r;
    }
    if (deck >= 0) {
      if (!terrainOk || top > y) y = top;
      nX = D[deck + 9] + du * D[deck + 10] + dv * D[deck + 11];
      nZ = D[deck + 12] + du * D[deck + 13] + dv * D[deck + 14];
      out.surface = Surface.Deck;
    } else {
      const s = this.map.surfaceGrid, si = ((x - s.x0) / s.cell) | 0, sj = ((z - s.z0) / s.cell) | 0;
      out.surface = si >= 0 && si < s.nx && sj >= 0 && sj < s.nz ? this.map.surface[sj * s.nx + si] : Surface.Grass;
    }
    // Only a car well above the street can be over a roof, so everyday driving never pays for this.
    if (yRef > y + 3.5) {
      const roof = this.roofAt(x, z, yRef);
      if (roof > y) { out.y = roof; out.nx = out.nz = 0; out.ny = 1; out.surface = Surface.Parking; return true; }
    }
    out.y = y; out.nx = nX; out.nz = nZ;
    const n2 = 1 - nX * nX - nZ * nZ;
    out.ny = n2 > 0 ? Math.sqrt(n2) : 0;
    return true;
  }

  /** Highest flat roof at or below yRef over (x,z), or -Infinity. */
  private roofAt(x: number, z: number, yRef: number): number {
    const g = this.roofGrid, c = g.iz(z) * g.nx + g.ix(x), XZ = this.map.bldXZ, B = this.map.bldInfo; let best = -Infinity;
    for (let q = g.start[c], e = g.start[c + 1]; q < e; q++) {
      const o = g.items[q], top = B[o + 2] + B[o + 3]; if (top > yRef || top <= best) continue;
      const v0 = B[o] * 2, v1 = v0 + B[o + 1] * 2; let inside = false;
      for (let k = v0, p = v1 - 2; k < v1; p = k, k += 2) if ((XZ[k + 1] > z) !== (XZ[p + 1] > z) && x < (XZ[p] - XZ[k]) * (z - XZ[k + 1]) / (XZ[p + 1] - XZ[k + 1]) + XZ[k]) inside = !inside;
      if (inside) best = top;
    }
    return best;
  }

  wallsNear(minX: number, minZ: number, maxX: number, maxZ: number, visit: (w: Wall) => void): void {
    const g = this.wallGrid, i0 = g.ix(minX), i1 = g.ix(maxX), j0 = g.iz(minZ), j1 = g.iz(maxZ), walls = this.walls, seen = this.wallSeen;
    // Taken once, so that a nested query from inside `visit` cannot disturb this one's stamp.
    const stamp = this.wallQuery = (this.wallQuery + 1) >>> 0;
    for (let j = j0; j <= j1; j++) for (let c = j * g.nx + i0, ce = j * g.nx + i1; c <= ce; c++) {
      for (let q = g.start[c], e = g.start[c + 1]; q < e; q++) {
        const id = g.items[q];
        if (seen[id] === stamp) continue;
        seen[id] = stamp;
        const w = walls[id];
        if ((w.ax < minX && w.bx < minX) || (w.ax > maxX && w.bx > maxX) || (w.az < minZ && w.bz < minZ) || (w.az > maxZ && w.bz > maxZ)) continue;
        visit(w);
      }
    }
  }

  nearestRoad(x: number, y: number, z: number, maxDist: number, filter?: (e: RoadEdge) => boolean): NearestRoad | null {
    const g = this.roadGrid, ci = g.ix(x), cj = g.iz(z), edges = this.graph.edges;
    let best = Infinity, bq = -1, bt = 0, bd = 0;
    const rMax = Math.max(g.nx, g.nz);
    for (let r = 0; r <= rMax; r++) {
      // Anything in ring r is at least this far away.
      const reach = (r - 1) * g.cell;
      if (reach > maxDist || reach > best) break;
      for (let j = cj - r; j <= cj + r; j++) {
        if (j < 0 || j >= g.nz) continue;
        const step = j === cj - r || j === cj + r || r === 0 ? 1 : 2 * r;
        for (let i = ci - r; i <= ci + r; i += step) {
          if (i < 0 || i >= g.nx) continue;
          const c = j * g.nx + i;
          for (let q = g.start[c], e = g.start[c + 1]; q < e; q++) {
            const id = g.items[q], edge = edges[this.segEdge[id]];
            if (filter && !filter(edge)) continue;
            const P = edge.pts, p = this.segPt[id], ax = P[p], az = P[p + 2], dx = P[p + 3] - ax, dz = P[p + 5] - az, l2 = dx * dx + dz * dz;
            let t = l2 > 0 ? ((x - ax) * dx + (z - az) * dz) / l2 : 0;
            if (t < 0) t = 0; else if (t > 1) t = 1;
            const ex = x - ax - dx * t, ez = z - az - dz * t, d = Math.sqrt(ex * ex + ez * ez);
            if (d > maxDist || d >= best) continue;
            const dy = Math.abs(y - (P[p + 1] + (P[p + 4] - P[p + 1]) * t));
            const score = dy > 4 ? d + 50 + (dy - 4) * 10 : d + dy * 0.1; // the other level of an overpass is a last resort
            if (score < best) { best = score; bq = id; bt = t; bd = d; }
          }
        }
      }
    }
    if (bq < 0) return null;
    const edge = this.segEdge[bq], P = edges[edge].pts, p = this.segPt[bq], dx = P[p + 3] - P[p], dy = P[p + 4] - P[p + 1], dz = P[p + 5] - P[p + 2];
    return { edge, dist: bd, s: this.segS[bq] + bt * Math.hypot(dx, dy, dz), x: P[p] + dx * bt, y: P[p + 1] + dy * bt, z: P[p + 2] + dz * bt, yaw: Math.atan2(-dx, -dz) };
  }

  private buildDeckTris(): Float32Array {
    const P = this.map.deckPos, I = this.map.deckIdx, N = this.deckN, n = I.length / 3, D = new Float32Array(n * TRI);
    for (let k = 0; k < n; k++) {
      const a = I[k * 3] * 3, b = I[k * 3 + 1] * 3, c = I[k * 3 + 2] * 3, o = k * TRI;
      const ux = P[b] - P[a], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vz = P[c + 2] - P[a + 2], det = ux * vz - uz * vx;
      const inv = Math.abs(det) > 1e-6 ? 1 / det : 0;
      D[o] = inv ? P[a] : 1e9; D[o + 1] = P[a + 2]; // slivers are parked where no query can hit them
      D[o + 2] = inv ? vz * inv : 1; D[o + 3] = -vx * inv; D[o + 4] = -uz * inv; D[o + 5] = ux * inv;
      D[o + 6] = P[a + 1]; D[o + 7] = P[b + 1] - P[a + 1]; D[o + 8] = P[c + 1] - P[a + 1];
      D[o + 9] = N[a]; D[o + 10] = N[b] - N[a]; D[o + 11] = N[c] - N[a];
      D[o + 12] = N[a + 2]; D[o + 13] = N[b + 2] - N[a + 2]; D[o + 14] = N[c + 2] - N[a + 2];
    }
    return D;
  }

  private hashDecks(g: CsrGrid, add: (cell: number, item: number) => void) {
    const P = this.map.deckPos, I = this.map.deckIdx, h = g.cell / 2 + 0.01;
    for (let k = 0; k < I.length / 3; k++) {
      const a = I[k * 3] * 3, b = I[k * 3 + 1] * 3, c = I[k * 3 + 2] * 3;
      const X = [P[a], P[b], P[c]], Z = [P[a + 2], P[b + 2], P[c + 2]];
      const i0 = g.ix(Math.min(...X)), i1 = g.ix(Math.max(...X)), j0 = g.iz(Math.min(...Z)), j1 = g.iz(Math.max(...Z));
      const wind = (X[1] - X[0]) * (Z[2] - Z[0]) - (Z[1] - Z[0]) * (X[2] - X[0]) < 0 ? -1 : 1;
      for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
        // Skip cells wholly outside one edge: long thin deck triangles would otherwise fill their bounding box.
        const cx = g.x0 + (i + 0.5) * g.cell, cz = g.z0 + (j + 0.5) * g.cell;
        let out = false;
        if (i1 > i0 && j1 > j0) for (let e = 0; e < 3 && !out; e++) {
          const f = (e + 1) % 3, ex = X[f] - X[e], ez = Z[f] - Z[e];
          out = wind * (ex * (cz - Z[e]) - ez * (cx - X[e])) < -h * (Math.abs(ex) + Math.abs(ez));
        }
        if (!out) add(j * g.nx + i, k);
      }
    }
  }

  private buildWalls() {
    const { bldXZ: XZ, bldInfo: B, walls: W } = this.map, walls = this.walls;
    for (let o = 0; o < B.length; o += STRIDE.bld) {
      const v0 = B[o], n = B[o + 1], y0 = B[o + 2], y1 = y0 + B[o + 3];
      for (let k = 0; k < n; k++) {
        const a = (v0 + k) * 2, b = (v0 + (k + 1) % n) * 2;
        walls.push({ ax: XZ[a], az: XZ[a + 1], bx: XZ[b], bz: XZ[b + 1], y0, y1, kind: WallKind.Building, solid: true });
      }
    }
    for (let o = 0; o < W.length; o += STRIDE.wall)
      walls.push({ ax: W[o], az: W[o + 1], bx: W[o + 2], bz: W[o + 3], y0: W[o + 4], y1: W[o + 5], kind: W[o + 6] });
    const { minX, maxX, minZ, maxZ } = this.bounds, l = minX + EDGE_INSET, r = maxX - EDGE_INSET, t = minZ + EDGE_INSET, b = maxZ - EDGE_INSET;
    const P = [l, t, l, b, r, b, r, t];
    this.markFreeEnds(walls);
    for (let k = 0; k < 8; k += 2) walls.push({ ax: P[k], az: P[k + 1], bx: P[(k + 2) % 8], bz: P[(k + 3) % 8], y0: -1e4, y1: 1e4, kind: WallKind.Boundary });
  }
}
