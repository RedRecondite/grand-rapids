import { existsSync, readFileSync } from 'node:fs';
import { gunzipSync, gzipSync } from 'node:zlib';
import { beforeAll, describe, expect, it } from 'vitest';
import { Surface, WallKind, type GroundHit, type Wall } from '../src/contracts';
import { inflate, parseMap } from '../src/world/mapFile';
import { MapWorldSim } from '../src/world/worldSim';

/** Writes the container described in docs/MAP_FORMAT.md. */
function encode(header: Record<string, unknown>, data: Record<string, Uint8Array | Uint16Array | Uint32Array | Float32Array>): ArrayBuffer {
  const sections: Record<string, unknown> = {}, parts: Uint8Array[] = [];
  let offset = 0;
  for (const [name, a] of Object.entries(data)) {
    const dtype = a instanceof Uint8Array ? 'u8' : a instanceof Uint16Array ? 'u16' : a instanceof Uint32Array ? 'u32' : 'f32';
    sections[name] = { dtype, offset, count: a.length };
    const padded = new Uint8Array(Math.ceil(a.byteLength / 4) * 4);
    padded.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    parts.push(padded); offset += padded.length;
  }
  let json = JSON.stringify({ ...header, sections });
  while ((new TextEncoder().encode(json).length + 4) % 4) json += ' ';
  const head = new TextEncoder().encode(json), out = new Uint8Array(4 + head.length + offset);
  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  let p = 4 + head.length;
  for (const part of parts) { out.set(part, p); p += part.length; }
  return out.buffer;
}

/**
 * 192 x 192 m centred on 0,0. A street runs north-south at x=0; a bridge crosses it east-west at z=0, x -40..40,
 * 8 m up, sloping by 2 m along its length. One building at 30..50, 30..50.
 */
function synthetic(): ArrayBuffer {
  const n = 33, cell = 6, x0 = -96, z0 = -96, terrainH = new Uint16Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) terrainH[j * n + i] = 1000 + ((i * 37 + j * 91) % 50);
  const sn = 96, surface = new Uint8Array(sn * sn);
  for (let j = 0; j < sn; j++) for (let i = 46; i < 50; i++) surface[j * sn + i] = Surface.Road;
  const graphPts = [-0, 0.2, -90, 0, 0.2, 0, 0, 0.2, 90, -40, 7, 0, 40, 9, 0];
  return encode({
    version: 1, widthScale: 1.5, bounds: { minX: -96, maxX: 96, minZ: -96, maxZ: 96 }, chunk: 96,
    grid: { nx: n, nz: n, cell, x0, z0, yBase: -10 }, surfaceGrid: { nx: sn, nz: sn, cell: 2, x0, z0 },
    drapes: [], deckChunks: [{ cx: 0, cz: 0, i0: 0, ni: 6 }], landmarks: [{ name: 'Test Tower', x: 40, y: 0, z: 40, h: 20 }],
    graph: {
      nodes: [[0, 0.2, -90, 0], [0, 0.2, 90, 1], [-40, 7, 0, 0], [40, 9, 0, 0]], names: ['', 'Under Street', 'Over Avenue'],
      classes: ['motorway', 'residential'],
      edges: [[0, 1, 12, 2, 0, 1, 1, 13, 0, 0, 3], [2, 3, 12, 2, 1, 0, 2, 25, 1, 3, 2]],
    },
  }, {
    terrainH, landcover: new Uint8Array(n * n), surface,
    deckPos: new Float32Array([-40, 7, -6, -40, 7, 6, 40, 9, 6, 40, 9, -6]), deckIdx: new Uint32Array([0, 1, 2, 0, 2, 3]),
    deckEdges: new Float32Array([-40, 7, -6, 40, 9, -6]),
    walls: new Float32Array([-40, -6, 40, -6, 6, 10, WallKind.Barrier]),
    bldXZ: new Float32Array([30, 30, 30, 50, 50, 50, 50, 30]), bldInfo: new Float32Array([0, 4, -1, 20, 1, 0.5]),
    graphPts: new Float32Array(graphPts),
  });
}

const hit = (): GroundHit => ({ y: 0, nx: 0, ny: 0, nz: 0, surface: 0 });

describe('synthetic map', () => {
  const map = parseMap(synthetic()), sim = new MapWorldSim(map), g = hit();
  const H = (i: number, j: number) => -10 + map.terrainH[j * 33 + i] * 0.01;

  it('reads gzip and raw bytes alike', async () => {
    const raw = synthetic();
    expect((await inflate(new Uint8Array(raw))).byteLength).toBe(raw.byteLength);
    expect((await inflate(new Uint8Array(gzipSync(new Uint8Array(raw))))).byteLength).toBe(raw.byteLength);
  });

  it('interpolates terrain on the documented diagonal', () => {
    const at = (i: number, j: number, fx: number, fz: number) => { sim.groundAt(-96 + (i + fx) * 6, -96 + (j + fz) * 6, 3, g); return g.y; };
    expect(at(5, 7, 0, 0)).toBeCloseTo(H(5, 7), 6);
    expect(at(5, 7, 0.5, 0.5)).toBeCloseTo((H(5, 7) + H(6, 8)) / 2, 6);
    expect(at(5, 7, 0.25, 0.75)).toBeCloseTo(0.25 * H(5, 7) + 0.5 * H(5, 8) + 0.25 * H(6, 8), 6);
    expect(at(5, 7, 0.75, 0.25)).toBeCloseTo(0.25 * H(5, 7) + 0.5 * H(6, 7) + 0.25 * H(6, 8), 6);
    expect(sim.terrainY(-60.5, 13.1)).toBeCloseTo((sim.groundAt(-60.5, 13.1, 3, g), g.y), 9);
  });

  it('finds the street under the bridge and the deck on it', () => {
    expect(sim.groundAt(0, 1, 1.2, g)).toBe(true);
    expect(g.surface).toBe(Surface.Road); expect(g.y).toBeLessThan(1);
    expect(sim.groundAt(0, 1, 9.2, g)).toBe(true);
    expect(g.surface).toBe(Surface.Deck); expect(g.y).toBeCloseTo(8, 4);
    expect(g.nx).toBeCloseTo(-2 / 80 / Math.hypot(1, 2 / 80), 4); expect(Math.hypot(g.nx, g.ny, g.nz)).toBeCloseTo(1, 6);
    sim.groundAt(20, -3, 9.2, g); expect(g.y).toBeCloseTo(8.5, 4);
    sim.groundAt(0, 6.5, 9.2, g); expect(g.surface).toBe(Surface.Road);   // just off the side
    sim.groundAt(0, 1, 7.9, g); expect(g.surface).toBe(Surface.Road);     // deck is above yRef
    expect(sim.groundAt(97, 0, 5, g)).toBe(false);
    expect(sim.groundAt(NaN, 0, 5, g)).toBe(false);
  });

  it('falls back to the terrain when it is above yRef', () => {
    expect(sim.groundAt(-60, 40, -50, g)).toBe(true);
    expect(g.y).toBeCloseTo(sim.terrainY(-60, 40), 6);
  });

  it('visits each nearby wall once and no others', () => {
    const near = (a: number, b: number, c: number, d: number) => { const l: Wall[] = []; sim.wallsNear(a, b, c, d, w => l.push(w)); return l; };
    expect(near(-2, -8, 2, -4).map(w => w.kind)).toEqual([WallKind.Barrier]);
    expect(near(28, 35, 32, 40).map(w => w.kind)).toEqual([WallKind.Building]);
    expect(near(25, 25, 55, 55)).toHaveLength(4);
    expect(near(-20, 20, -10, 30)).toHaveLength(0);
    expect(near(-95, -5, -85, 5).map(w => w.kind)).toEqual([WallKind.Boundary]);
  });

  it('picks the road on the right level', () => {
    expect(sim.nearestRoad(1, 0.2, 0.5, 30)?.edge).toBe(0);
    const over = sim.nearestRoad(1, 8, 0.5, 30)!;
    expect(over.edge).toBe(1); expect(over.y).toBeCloseTo(8.025, 3); expect(over.s).toBeCloseTo(41 * Math.hypot(80, 2) / 80, 3);
    expect(over.yaw).toBeCloseTo(-Math.PI / 2, 6);
    expect(sim.nearestRoad(3, 0, 60, 30)!.dist).toBeCloseTo(3, 6);
    expect(sim.nearestRoad(3, 0, 60, 2)).toBeNull();
    expect(sim.nearestRoad(1, 0.2, 0.5, 30, e => e.cls === 'motorway')?.edge).toBe(1);
  });
});

const FILE = new URL('../assets/map.bin.gz', import.meta.url);
describe.skipIf(!existsSync(FILE))('real map', () => {
  // The body of a skipped suite still runs, so the file is only touched in beforeAll.
  let sim: MapWorldSim; const g = hit();
  beforeAll(() => { const b = gunzipSync(readFileSync(FILE)); sim = new MapWorldSim(parseMap(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer)); });

  it('puts ground under every road centreline at the height of the road', () => {
    let bad = 0, n = 0;
    for (const e of sim.graph.edges) for (let k = 0; k < e.pts.length; k += 3) {
      n++;
      if (!sim.groundAt(e.pts[k], e.pts[k + 2], e.pts[k + 1] + 1.2, g) || Math.abs(g.y - e.pts[k + 1]) > 1) bad++;
    }
    expect(n).toBeGreaterThan(1000);
    expect(bad / n).toBeLessThan(0.01);
  });

  it('answers ground queries fast enough for 120 Hz physics', () => {
    const e = sim.graph.edges, N = 200_000, q = new Float64Array(3000);
    for (let i = 0; i < 1000; i++) { const p = e[(i * 97) % e.length].pts; q[i * 3] = p[0] + (i % 7) - 3; q[i * 3 + 1] = p[1] + 1.2; q[i * 3 + 2] = p[2] + (i % 5) - 2; }
    const run = () => { const t = performance.now(); for (let i = 0; i < N; i++) { const k = (i % 1000) * 3; sim.groundAt(q[k], q[k + 2], q[k + 1], g); } return (performance.now() - t) / N * 1000; };
    run();
    const us = Math.min(run(), run(), run());
    console.log(`groundAt ${us.toFixed(3)} us`);
    expect(us).toBeLessThan(4); // target is 2; the margin is for busy test machines
  });
});
