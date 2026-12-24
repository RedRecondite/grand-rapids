import { existsSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import { Surface, WallKind, type GroundHit, type Wall } from '../src/contracts';
import { revive, TileBuilder, type BuiltTile, type FromBuilder } from '../src/world/buildTile';
import { CountySim } from '../src/world/countySim';
import { FIELD_N } from '../src/world/field';
import { fetchCounty } from '../src/world/beside';
import { inflate, NoSuchFile, NS, NV, openPack, OtherVersion, parseTile, parseWorld, readBytes, Roof, Sign } from '../src/world/mapFile';
import { loadCity, PACK_FILE } from '../src/world/nodeWorld';
import { Streamer } from '../src/world/stream';
import { TileSim } from '../src/world/tileSim';

type Arr = Uint8Array | Int16Array | Uint16Array | Int32Array | Uint32Array | Float32Array;
const TYPE = (a: Arr) => (a instanceof Float32Array ? 'f' : a instanceof Int16Array || a instanceof Int32Array ? 'i' : 'u') + a.BYTES_PER_ELEMENT * 8;
/** Writes the container described in docs/MAP_FORMAT.md. `coding` = [enc, plane, zig] of some sections; index coding starts afresh every `restart` numbers. */
function encode(header: Record<string, unknown>, data: Record<string, Arr>, coding: Record<string, [string | undefined, boolean, boolean?]> = {}, restart: number[] = []): ArrayBuffer {
  const sections: Record<string, unknown> = {}, parts: Uint8Array[] = []; let offset = 0;
  for (const [name, plain] of Object.entries(data)) {
    const [enc, plane, zig] = coding[name] ?? [undefined, false], a = plain.slice(), w = a.BYTES_PER_ELEMENT, [how, arg] = enc?.split(':') ?? [], S = +arg;
    if (how === 'delta') for (let i = a.length - 1; i >= S; i--) a[i] -= a[i - S];
    if (how === 'grid') { for (let i = a.length - 1; i >= 1; i--) a[i] -= a[i - 1]; for (let i = a.length - 1; i >= S; i--) a[i] -= a[i - S]; }
    if (how === 'next') { let i = 0; for (const n of restart) for (let next = 0, e = i + n; i < e; i++) { const v = a[i]; a[i] = next - v; if (v === next) next++; } }
    if (zig) for (let i = 0; i < a.length; i++) { const v = a[i] << 16 >> 16; a[i] = v << 1 ^ v >> 15; }
    const raw = new Uint8Array(a.buffer, a.byteOffset, a.byteLength), padded = new Uint8Array(Math.ceil(raw.length / 4) * 4);
    if (plane) for (let k = 0; k < raw.length; k++) padded[k % w * a.length + Math.floor(k / w)] = raw[k]; else padded.set(raw);
    sections[name] = { dtype: TYPE(a), offset, count: a.length, ...(enc ? { enc } : {}), ...(plane ? { plane: 1 } : {}), ...(zig ? { zig: 1 } : {}) }; parts.push(padded); offset += padded.length;
  }
  let json = JSON.stringify({ version: 3, ...header, sections }); while ((json.length + 4) % 4) json += ' ';
  const head = new TextEncoder().encode(json), out = new Uint8Array(4 + head.length + offset); new DataView(out.buffer).setUint32(0, head.length, true); out.set(head, 4);
  let p = 4 + head.length; for (const part of parts) { out.set(part, p); p += part.length; }
  return out.buffer;
}

/** Rolling ground, the same on both sides of every line. */
const land = (x: number, z: number) => Math.round((5 + 2 * Math.sin(x / 90) * Math.cos(z / 70)) * 100) / 100;
const X0 = -1440, Z0 = -720;
interface Extra { surface?: (x: number, z: number) => number; sections?: Record<string, Arr>; header?: Record<string, unknown>; restart?: number[]; zig?: boolean }
/** Tile i of a row of three: the lattice starts at (-1440, -720), so the first two meet at x = 0. */
function tileBytes(i: number, extra: Extra = {}): ArrayBuffer {
  const x = X0 + i * 1440, z = Z0, H = new Uint16Array(NV * NV), surface = new Uint8Array(NS * NS);
  for (let b = 0; b < NV; b++) for (let a = 0; a < NV; a++) H[b * NV + a] = Math.round(land(x + (a - 1) * 6, z + (b - 1) * 6) * 100);
  for (let b = 0; b < NS; b++) for (let a = 0; a < NS; a++) surface[b * NS + a] = extra.surface?.(x + a * 2 + 1, z + b * 2 + 1) ?? Surface.Grass;
  return encode({ kind: 'tile', build: 'test', i, j: 0, x, z, yBase: 0, drapes: [], deckChunks: [], ...extra.header }, { terrainH: H, landcover: new Uint8Array(NV * NV), surface, ...extra.sections },
    { terrainH: [`grid:${NV}`, true, extra.zig], drapeXZ: ['delta:2', true, extra.zig], drapeIdx: ['next', true], deckN: ['delta:2', true, extra.zig], deckPos: [undefined, true], bldXZ: ['delta:2', true, extra.zig] }, extra.restart);
}
const bld = (...m: number[]) => Uint16Array.from(m, v => (v + 256) * 32);
/**
 * West tile: a street runs north-south at x = -720; a bridge crosses it east-west at z = 0, x -760..-680, at 18 m, sloping by 2 m along its length.
 * A building at -690..-670, 30..50, and one that reaches 10 m over the line at x = 0.
 */
const west = (zig = false) => tileBytes(0, {
  zig,
  surface: x => Math.abs(x + 720) < 4 ? Surface.Road : Surface.Grass, header: { deckChunks: [[7, 7, 6]], drapes: [[7, 7, 7, 4, 6], [9, 7, 7, 3, 3]] }, restart: [6, 3],
  sections: {
    drapeXZ: new Uint16Array([2100, 0, 2100, 300, 2500, 300, 2500, 0, 2200, 0, 2200, 200, 2300, 200]), drapeIdx: new Uint16Array([0, 1, 2, 0, 2, 3, 0, 1, 2]),
    deckPos: new Float32Array([680, 17, 714, 680, 17, 726, 760, 19, 726, 760, 19, 714]), deckN: new Int16Array(8).map((_, k) => k % 2 ? 0 : Math.round(-32767 * 0.025 / Math.hypot(1, 0.025))), deckIdx: new Uint32Array([0, 1, 2, 0, 2, 3]), deckSide: new Uint8Array([3, 6]),
    deckEdges: new Float32Array([680, 17, 726, 760, 19, 726]), walls: new Float32Array([680, 714, 760, 714, 16, 20, WallKind.Barrier, 3]),
    bldXZ: bld(750, 750, 750, 770, 770, 770, 770, 750, 1430, 800, 1430, 820, 1450, 820, 1450, 800), bldInfo: new Float32Array([0, 4, 2, 20, 1, 0.5, 0, 0, -1, -1, 4, 4, 2, 9, 0, 0.5, Roof.Gable, 3, 0xaa8866, 0x554433]),
    treeXZ: bld(100, 100, 200, 300), treeInfo: new Uint8Array([40, 30, 0, 100, 60, 20, 1, 50]), lamps: new Float32Array([712, 5, 600, 1]), signs: new Float32Array([715, 6, 600, 0, Sign.Stop, 100, 6, 100, 1, Sign.AllWay, 110, 6, 100, 2, Sign.Yield, 120, 6, 100, 2, 9]), solids: new Float32Array([0, 90, 5, 90, 0, 2, 1, 3, 0xff0000, 3, 90, 5, 95, 0.1, 95, 7, 95, 0xff]),
  },
});
/** Two streets of the west tile, one on the bridge; the playable area ends 50 m before the edges of the map, and has a notch in the south. */
function worldBytes(): ArrayBuffer {
  const nodes = [[-720, 5, -600], [-720, 5, 600], [-760, 17, 0], [-680, 19, 0]], pts = [[0, 0, 0], [-0, 0, 0]], names = ['', 'Under Street', 'Over Avenue'];
  return encode({
    kind: 'world', build: 'test', lattice: { x0: X0, z0: Z0, size: 1440, nx: 3, nz: 1 }, widthScale: 1.5, overhang: 12, bounds: { minX: -1390, maxX: 2830, minZ: -670, maxZ: 670 }, names, classes: ['motorway', 'residential'],
    places: [{ name: 'Testville', kind: 'city', x: 0, z: 0 }], landmarks: [{ name: 'Test Tower', x: 40, y: 0, z: 40, h: 20 }], edge: [[-1390, -670, -1390, 670, 700, 670, 700, 300, 1000, 300, 1000, 670, 2830, 670, 2830, -670]],
  }, {
    tileSize: new Uint32Array([9, 9, 0]), nodeX: Int32Array.from(nodes, n => n[0] * 16), nodeZ: Int32Array.from(nodes, n => n[2] * 16), nodeY: Int32Array.from(nodes, n => n[1] * 64), nodeFlags: new Uint8Array([0, 1, 0, 0]),
    edgeA: new Uint32Array([0, 2]), edgeB: new Uint32Array([1, 3]), edgeName: new Uint32Array([1, 2]), edgeWidth: new Uint16Array([1200, 1200]), edgeLanes: new Uint8Array([2, 2]), edgeCls: new Uint8Array([1, 0]), edgeSpeed: new Uint8Array([52, 100]), edgeFlags: new Uint8Array([8, 3]), edgePts: new Uint16Array([3, 2]),
    ptX: new Int16Array([pts[0][0]]), ptY: new Int16Array([0]), ptZ: new Int16Array([600 * 16]),
  }, { nodeX: ['delta:1', true], nodeZ: ['delta:1', true], nodeY: ['delta:1', true], edgeA: ['delta:1', true] });
}

const hit = (): GroundHit => ({ y: 0, nx: 0, ny: 0, nz: 0, surface: 0 });
const county = () => { const s = new CountySim(parseWorld(worldBytes())); s.add(new TileSim(parseTile(west()))); s.add(new TileSim(parseTile(tileBytes(1)))); return s; };

describe('a made-up county of three tiles', () => {
  const sim = county(), g = hit();
  const near = (a: number, b: number, c: number, d: number) => { const l: Wall[] = []; sim.wallsNear(a, b, c, d, w => l.push(w)); return l; };

  it('reads gzip and raw bytes alike, and nothing else', async () => {
    const raw = west();
    expect((await inflate(new Uint8Array(raw))).byteLength).toBe(raw.byteLength);
    expect((await inflate(new Uint8Array(gzipSync(new Uint8Array(raw))))).byteLength).toBe(raw.byteLength);
    expect(() => parseTile(new TextEncoder().encode('<!doctype html><title>404</title>').buffer)).toThrow('not a map file'); expect(() => parseTile(worldBytes())).toThrow();
  });

  it('undoes every coding', () => {
    const t = parseTile(west());
    expect([...t.drapeIdx]).toEqual([0, 1, 2, 0, 2, 3, 0, 1, 2]); expect([...t.drapeXZ.subarray(0, 8)]).toEqual([2100, 0, 2100, 300, 2500, 300, 2500, 0]);
    expect(t.drapes.map(d => [d.layer, d.v0, d.i0])).toEqual([['road', 0, 0], ['white', 4, 6]]); expect([...t.bldXZ.subarray(0, 4)]).toEqual([750, 750, 750, 770]);
    expect(t.terrainH[5 * NV + 9] / 100).toBeCloseTo(land(-1440 + 48, -720 + 24), 2); expect(t.deckPos[3]).toBe(680);
    const w = sim.world, e = sim.graph.edges[0]; expect([...e.pts]).toEqual([-720, 5, -600, -720, 5, 0, -720, 5, 600]); expect(e.speed).toBe(13); expect(e.unpaved).toBe(true); expect(e.outside).toBeFalsy(); expect(sim.graph.edges[1].oneway && sim.graph.edges[1].deck).toBe(true);
    expect(w.places[0].name).toBe('Testville'); expect(sim.graph.nodes[1].edges).toEqual([0]);
  });

  it('reads folded differences to the same numbers, and files without them', () => {
    const plain = parseTile(west()), folded = parseTile(west(true)); expect(folded).toEqual(plain);
    // every 16-bit difference there is, signed and unsigned, there and back
    const all = Int16Array.from({ length: 65536 }, (_, k) => k - 32768), un = new Uint16Array(all.buffer.slice(0)), W = 243;
    const back = parseWorld(encode({ kind: 'world', build: 'z', lattice: { x0: 0, z0: 0, size: 1440, nx: 1, nz: 1 }, names: [''], classes: [] }, { waterXZ: all, waterStart: new Uint32Array([0, 3, 32768]) }, { waterXZ: ['delta:2', true, true], waterStart: ['delta:1', true] }));
    expect(back.water!.xz.length).toBe(65536); expect(back.water!.xz.every((v, k) => v === 2 * all[k])).toBe(true); expect([...back.water!.start]).toEqual([0, 3, 32768]);
    const H = un.slice(0, W * 200).map(v => Math.imul(v, 40503)), t = parseTile(encode({ kind: 'tile', build: 'z', drapes: [], deckChunks: [] }, { terrainH: H }, { terrainH: [`grid:${W}`, true, true] })); expect(t.terrainH).toEqual(H);
    expect(() => parseTile(encode({ kind: 'tile', build: 'z', drapes: [], deckChunks: [] }, { landcover: new Uint8Array([1, 2]) }, { landcover: ['delta:1', false, true] }))).toThrow('zig');
  });

  it('does without the sections that a file need not have', () => {
    expect(sim.world.water).toBeNull(); const t = parseTile(tileBytes(1)); expect([t.signs.length, t.lamps.length, t.tint.length]).toEqual([0, 0, 0]);
  });

  it('interpolates terrain on the documented diagonal', () => {
    const H = (i: number, j: number) => land(-1440 + i * 6, -720 + j * 6), at = (i: number, j: number, fx: number, fz: number) => { sim.groundAt(-1440 + (i + fx) * 6, -720 + (j + fz) * 6, 9, g); return g.y; };
    expect(at(5, 7, 0, 0)).toBeCloseTo(H(5, 7), 6); expect(at(5, 7, 0.5, 0.5)).toBeCloseTo((H(5, 7) + H(6, 8)) / 2, 6);
    expect(at(5, 7, 0.25, 0.75)).toBeCloseTo(0.25 * H(5, 7) + 0.5 * H(5, 8) + 0.25 * H(6, 8), 6); expect(at(5, 7, 0.75, 0.25)).toBeCloseTo(0.25 * H(5, 7) + 0.5 * H(6, 7) + 0.25 * H(6, 8), 6);
    expect(sim.terrainY(-60.5, 13.1)).toBeCloseTo((sim.groundAt(-60.5, 13.1, 9, g), g.y), 9);
  });

  it('finds the street under the bridge and the deck on it', () => {
    expect(sim.groundAt(-720, 1, 8, g)).toBe(true); expect(g.surface).toBe(Surface.Road); expect(g.y).toBeLessThan(8);
    expect(sim.groundAt(-720, 1, 19.2, g)).toBe(true); expect(g.surface).toBe(Surface.Deck); expect(g.y).toBeCloseTo(18, 4);
    expect(g.nx).toBeCloseTo(-0.025 / Math.hypot(1, 0.025), 4); expect(Math.hypot(g.nx, g.ny, g.nz)).toBeCloseTo(1, 4);
    sim.groundAt(-700, -3, 19.2, g); expect(g.y).toBeCloseTo(18.5, 4);
    sim.groundAt(-720, 6.5, 19.2, g); expect(g.surface).toBe(Surface.Road);   // just off the side
    sim.groundAt(-720, 1, 17.9, g); expect(g.surface).toBe(Surface.Road);     // deck is above yRef
    expect(sim.groundAt(-780, 40, -50, g)).toBe(true); expect(g.y).toBeCloseTo(sim.terrainY(-780, 40), 6);
    expect(sim.groundAt(1500, 0, 50, g)).toBe(false); expect(sim.groundAt(-1441, 0, 50, g)).toBe(false); expect(sim.groundAt(NaN, 0, 5, g)).toBe(false);
  });

  it('runs on without a step across the line between two tiles', () => {
    const h = hit();
    for (let z = -700; z < 700; z += 7.3) {
      sim.groundAt(-1e-4, z, 9, g); sim.groundAt(1e-4, z, 9, h);
      if (z < 75 || z > 105) { expect(Math.abs(g.y - h.y)).toBeLessThan(1e-3); expect(Math.hypot(g.nx - h.nx, g.nz - h.nz)).toBeLessThan(1e-3); }
    }
  });

  it('lets a building that leans over the line stop and carry a car on the other side', () => {
    expect(near(5, 85, 12, 95).map(w => w.kind)).toEqual([WallKind.Building]);
    sim.groundAt(5, 90, 30, g); expect(g.y).toBeCloseTo(11, 4); expect(g.surface).toBe(Surface.Parking);        // eaves, whatever the roof above looks like
    sim.groundAt(5, 90, 10, g); expect(g.y).toBeLessThan(8);
    sim.groundAt(15, 90, 30, g); expect(g.y).toBeLessThan(8);
  });

  it('visits each nearby wall once and no others', () => {
    expect(near(-722, -8, -718, -4).map(w => [w.kind, w.ends])).toEqual([[WallKind.Barrier, 3]]);
    expect(near(-692, 35, -688, 40).map(w => w.kind)).toEqual([WallKind.Building]); expect(near(-695, 25, -665, 55)).toHaveLength(4); expect(near(-740, 20, -730, 30)).toHaveLength(0);
  });

  it('knows how far it is to the end of the playable area and walls it off', () => {
    expect(sim.edgeDistance(-1380, 0)).toBeCloseTo(10, 4); expect(sim.edgeDistance(-1400, 0)).toBeCloseTo(-10, 4); expect(sim.edgeDistance(690, 500)).toBeCloseTo(10, 4); expect(sim.edgeDistance(850, 200)).toBeCloseTo(100, 4); expect(sim.edgeDistance(850, 400)).toBeCloseTo(-100, 4); expect(sim.edgeDistance(0, 0)).toBeGreaterThanOrEqual(500);
    const w = near(-1395, -5, -1375, 5); expect(w.map(q => q.kind)).toEqual([WallKind.Boundary]); expect(w[0].ax).toBeCloseTo(w[0].bx, 6); expect(w[0].ax).toBeGreaterThan(-1390); expect(w[0].ax).toBeLessThan(-1375);
    expect(near(800, 250, 850, 320).map(q => q.kind)).toEqual([WallKind.Boundary]);
  });

  it('says what is loaded', () => {
    const s = county(); expect(s.loaded(-700, 0, 150)).toBe(true); expect(s.loaded(-50, 0, 150)).toBe(true);
    s.remove(1, 0); expect(s.has(1, 0)).toBe(false); expect(s.loaded(-700, 0, 150)).toBe(true); expect(s.loaded(-50, 0, 150)).toBe(false); expect(s.loaded(50, 0, 1)).toBe(false); expect(s.groundAt(50, 0, 9, g)).toBe(false);
    expect(s.loaded(-1400, 0, 150)).toBe(true);        // there is nothing to wait for beyond the edge of the map
  });

  it('picks the road on the right level', () => {
    expect(sim.nearestRoad(-719, 5, 0.5, 30)?.edge).toBe(0);
    const over = sim.nearestRoad(-719, 18, 0.5, 30)!;
    expect(over.edge).toBe(1); expect(over.y).toBeCloseTo(18.025, 3); expect(over.s).toBeCloseTo(41 * Math.hypot(80, 2) / 80, 3); expect(over.yaw).toBeCloseTo(-Math.PI / 2, 6);
    expect(sim.nearestRoad(-717, 5, 60, 30)!.dist).toBeCloseTo(3, 6); expect(sim.nearestRoad(-717, 5, 60, 2)).toBeNull();
    expect(sim.nearestRoad(-719, 5, 0.5, 30, e => e.cls === 'motorway')?.edge).toBe(1);
  });
});

describe('the tile builder', () => {
  const said: FromBuilder[] = []; let a: BuiltTile;
  beforeAll(async () => {
    const b = new TileBuilder(m => said.push(m)), near = (1 << 4) | (1 << 5); // west tile: only itself and the one to its right
    await b.handle({ type: 'load', i: 0, j: 0, build: 'test', near, bytes: new Uint8Array(west()) }); await b.handle({ type: 'load', i: 1, j: 0, build: 'test', near: (1 << 3) | (1 << 4), bytes: new Uint8Array(tileBytes(1)) });
    await b.handle({ type: 'load', i: 1, j: 0, build: 'other', near: 0, bytes: new Uint8Array(tileBytes(1)) }); await b.handle({ type: 'load', i: 1, j: 0, build: 'test', near: 0, bytes: new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]) });
    await b.handle({ type: 'load', i: 1, j: 0, build: 'test', near: 0, bytes: new Uint8Array(encode({ kind: 'tile', version: 4, build: 'test' }, {})) });
    a = said[0] as BuiltTile;
  });

  it('answers with tiles, with better light once the neighbours are there, and with failures', () => { expect(said.map(m => [m.type, m.i])).toEqual([['tile', 0], ['tile', 1], ['field', 0], ['failed', 1], ['failed', 1], ['failed', 1]]); });
  it('tells a tile of another map, or of another format, from one that is broken', () => { expect(said.slice(3).map(m => m.type === 'failed' && m.outdated)).toEqual([true, false, true]); });

  it('makes sound meshes', () => {
    let tris = 0;
    for (const b of a.blocks) for (const m of [b.drapes?.mesh, b.decks, b.paint, b.structures, b.solids]) if (m) {
      const n = m.pos.length / 3; expect(m.nrm.length).toBe(n * 4); expect(m.col.length).toBe(n * 4); expect(m.idx.every(i => i < n)).toBe(true); expect(m.pos.every(Number.isFinite)).toBe(true); tris += m.idx.length / 3;
      for (let k = 0; k < m.pos.length; k += 3) expect(Math.hypot(m.pos[k] - m.sphere[0], m.pos[k + 1] - m.sphere[1], m.pos[k + 2] - m.sphere[2])).toBeLessThanOrEqual(m.sphere[3] + 1e-3);
    }
    expect(tris).toBeGreaterThan(80); expect(a.blocks.reduce((s, b) => s + (b.trees?.at.length ?? 0) / 4, 0)).toBe(2); expect(a.blocks[4].drapes!.solid).toBe(6);
  });

  it('sorts the signs into their squares and leaves out kinds it does not know', () => {
    const all = a.blocks.flatMap((b, k) => (b.signs ? [[k, b.signs.at.length / 4, ...b.signs.look!.filter((_, i) => i % 4 === 0)]] : [])); expect(all).toEqual([[0, 2, Sign.AllWay, Sign.Yield], [4, 1, Sign.Stop]]);
    expect([...a.blocks[4].signs!.at]).toEqual([715, 6, 600, 0]); expect(a.tile.signs.length).toBe(0);
  });

  it('turns every roof the right way up', () => {
    const m = a.blocks[5].structures!, up: number[] = []; // the gabled house on the line
    for (let k = 0; k < m.idx.length; k += 3) { const [p, q, r] = [0, 1, 2].map(e => m.idx[k + e] * 3), P = m.pos, ny = (P[q + 2] - P[p + 2]) * (P[r] - P[p]) - (P[q] - P[p]) * (P[r + 2] - P[p + 2]); if (Math.min(P[p + 1], P[q + 1], P[r + 1]) > 10 && Math.max(P[p + 1], P[q + 1], P[r + 1]) > 13.9) { up.push(Math.sign(ny)); expect(Math.sign(ny) * m.nrm[m.idx[k] * 4 + 1]).toBeGreaterThanOrEqual(0); } }
    expect(up.filter(s => s > 0)).toHaveLength(4); expect(Math.max(...m.pos.filter((_, k) => k % 3 === 1))).toBeCloseTo(14, 4);
  });

  it('casts the shadow of the house over the line', () => {
    const f = said[1] as BuiltTile, bare = (q: Uint16Array, x: number, z: number) => q[(Math.floor(z / 3) * FIELD_N + Math.floor(x / 3)) * 2];
    // the sun is in the west-south-west, so the shade falls to the east-north-east; half floats of one sign compare like whole numbers
    expect(bare(f.field, 13.5, 805)).not.toBe(bare(f.field, 13.5, 400)); expect(f.field.length).toBe(FIELD_N * FIELD_N * 2);
  });

  it('hands over lookup tables that work after the journey', () => {
    const m = structuredClone(a), s = new TileSim(m.tile, revive(m.index)), g = hit(), t = new TileSim(parseTile(west()));
    for (let k = 0; k < 400; k++) { const x = (k * 37.7) % 1440, z = (k * 91.3) % 1440; s.groundAt(x, z, 30, g); const y = g.y; t.groundAt(x, z, 30, g); expect(y).toBe(g.y); }
    expect(m.tile.treeXZ.length).toBe(0);
  });
});

describe('streaming', () => {
  const L = { x0: 0, z0: 0, size: 1440, nx: 20, nz: 20 };
  function rig(exists = (_i: number, _j: number) => true) {
    const asked: string[] = [], here = new Set<string>(), flying: [number, number][] = [], s = new Streamer(L, exists, { load: (i, j) => { asked.push(`${i},${j}`); flying.push([i, j]); }, drop: (i, j) => { here.delete(`${i},${j}`); } });
    return { s, asked, here, flying, land: () => { const f = flying.shift(); if (f) { here.add(f.join()); s.arrived(f[0], f[1]); } return !!f; } };
  }
  const at = (x: number, z: number, radius = 3000) => [{ x, z, radius }];

  it('takes the tile under the car first, then those ahead, a few at a time', () => {
    const r = rig(); r.s.update(at(10.5 * 1440, 10.5 * 1440), 1, 0, 0);
    expect(r.asked[0]).toBe('10,10'); expect(r.asked[1]).toBe('11,10'); expect(r.flying.length).toBeLessThanOrEqual(4);
    while (r.land()) r.s.update(at(10.5 * 1440, 10.5 * 1440), 1, 0, 0);
    expect(r.here.size).toBe(new Set(r.asked).size); expect(r.asked.indexOf('12,10')).toBeLessThan(r.asked.indexOf('8,10'));
    for (const k of r.here) { const [i, j] = k.split(',').map(Number); expect(r.s.distance(i, j, 10.5 * 1440, 10.5 * 1440)).toBeLessThanOrEqual(3000); }
  });

  it('never leaves a hole around a car at full speed, never asks twice, and drops what is far behind', () => {
    const r = rig(), z = 10.3 * 1440; let most = 0;
    for (let k = 0; k < 4; k++) while (r.s.update(at(3000, z), 1, 0, 0), r.land());
    for (let t = 0; t < 200; t += 0.25) {
      const x = 3000 + 95 * t; r.s.update(at(x, z), 1, 0, t); r.land();
      for (const dx of [0, 1400]) expect(r.here.has(`${Math.floor((x + dx) / 1440)},10`)).toBe(true); most = Math.max(most, r.here.size);
      for (const k of r.here) { const [i, j] = k.split(',').map(Number); expect(r.s.distance(i, j, x, z)).toBeLessThan(3000 + 900); }
    }
    expect(new Set(r.asked).size).toBe(r.asked.length); expect(most).toBeLessThan(45);
  });

  it('does not load and drop over and over at a line', () => {
    const r = rig(), go = (x: number) => { r.s.update(at(x, 14400), 0, 0, 0); while (r.land()) r.s.update(at(x, 14400), 0, 0, 0); };
    go(14300); go(14500); const n = r.asked.length; for (let k = 0; k < 20; k++) go(k % 2 ? 14300 : 14500); expect(r.asked.length).toBe(n);
  });

  it('asks again after a failure, less and less often, and goes on with the others meanwhile', () => {
    const r = rig(), p = at(10.5 * 1440, 10.5 * 1440, 100), times: number[] = [];
    for (let t = 0; t < 100; t += 0.1) { r.s.update(p, 0, 0, t); if (r.flying.length) { r.flying.length = 0; times.push(t); r.s.failed(10, 10, t); } }
    const gaps = times.slice(1).map((t, k) => t - times[k]); expect(gaps[0]).toBeLessThan(2.5); for (let k = 1; k < gaps.length; k++) expect(gaps[k]).toBeGreaterThanOrEqual(gaps[k - 1] - 0.2); expect(gaps.at(-1)).toBeLessThan(5.2); expect(r.s.tries(10, 10)).toBe(times.length);
    r.s.update(at(10.5 * 1440, 10.5 * 1440, 3000), 0, 0, 100.05); expect(r.flying.length).toBeGreaterThan(0); expect(r.flying.some(f => f.join() === '10,10')).toBe(false);
  });

  it('starts afresh when it is told that things have changed, and never asks for what is hopeless', () => {
    const r = rig(), p = at(10.5 * 1440, 10.5 * 1440, 100); for (let k = 0; k < 5; k++) { r.s.update(p, 0, 0, k * 10); r.flying.length = 0; r.s.failed(10, 10, k * 10); }
    r.s.update(p, 0, 0, 40.1); expect(r.flying).toHaveLength(0); r.s.forgive(); expect(r.s.tries(10, 10)).toBe(0); r.s.update(p, 0, 0, 40.2); expect(r.flying).toEqual([[10, 10]]);
    r.s.refused(10, 10); r.flying.length = 0; r.s.forgive(); for (let t = 41; t < 200; t++) r.s.update(p, 0, 0, t); expect(r.flying).toHaveLength(0); expect(r.s.isRefused(10, 10)).toBe(true);
    r.s.update(at(10.5 * 1440, 10.5 * 1440, 3000), 0, 0, 201); expect(r.flying).toHaveLength(4);
  });

  it('puts the place of a jump before the place of the car, and leaves out what the map does not have', () => {
    const r = rig((i, j) => i !== 5 || j !== 5); r.s.update([...at(2.5 * 1440, 2.5 * 1440), ...at(15.5 * 1440, 15.5 * 1440)], 0, 0, 0); expect(r.asked[0]).toBe('2,2'); expect(r.asked.every(k => +k.split(',')[0] < 8)).toBe(true);
    const q = rig((i, j) => i !== 5 || j !== 5); while (q.s.update(at(5.5 * 1440, 5.5 * 1440), 0, 0, 0), q.land()); expect(q.asked).not.toContain('5,5'); expect(q.asked).toContain('5,6');
  });
});

describe.skipIf(!existsSync(PACK_FILE))('the real city', () => {
  // The body of a skipped suite still runs, so the file is only touched in beforeAll.
  let sim: CountySim; const g = hit(), h = hit();
  beforeAll(() => { sim = loadCity(); });
  /** Points along the roads that have ground under them. */
  const inside = (x: number, z: number) => sim.at(x, z) !== null;

  it('puts ground under every road centreline at the height of the road', () => {
    let bad = 0, n = 0;
    for (const e of sim.graph.edges) for (let k = 0; k < e.pts.length; k += 3) if (inside(e.pts[k], e.pts[k + 2])) {
      n++; if (!sim.groundAt(e.pts[k], e.pts[k + 2], e.pts[k + 1] + 1.2, g) || Math.abs(g.y - e.pts[k + 1]) > 1) bad++;
    }
    expect(n).toBeGreaterThan(1000); expect(bad / n).toBeLessThan(0.01);
  });

  it('has no step in the ground where tiles meet', () => {
    const L = sim.world.lattice; let worst = 0, bent = 0, n = 0;
    for (const t of sim.loadedTiles()) for (const [i, j, along] of [[t.i + 1, t.j, 0], [t.i, t.j + 1, 1]]) if (sim.has(i, j)) for (let s = 0.7; s < L.size; s += 5.3) {
      const x = along ? t.x + s : t.x + L.size, z = along ? t.z + L.size : t.z + s, y = Math.max(sim.terrainY(x, z), sim.terrainY(x - 1e-6, z - 1e-6));
      sim.groundAt(x - (along ? 0 : 1e-6), z - (along ? 1e-6 : 0), y + 0.5, g); sim.groundAt(x, z, y + 0.5, h); n++; worst = Math.max(worst, Math.abs(g.y - h.y)); bent = Math.max(bent, Math.hypot(g.nx - h.nx, g.nz - h.nz));
    }
    expect(n).toBeGreaterThan(1000); expect(worst).toBeLessThan(0.02); expect(bent).toBeLessThan(0.02);
  });

  it('answers ground and wall queries fast enough for 120 Hz physics', () => {
    const e = sim.graph.edges.filter(q => inside(q.pts[0], q.pts[2])), N = 200_000, q = new Float64Array(3000), none = () => {};
    for (let i = 0; i < 1000; i++) { const p = e[(i * 97) % e.length].pts; q[i * 3] = p[0] + (i % 7) - 3; q[i * 3 + 1] = p[1] + 1.2; q[i * 3 + 2] = p[2] + (i % 5) - 2; }
    const best = (f: (k: number) => void) => { const run = () => { const t = performance.now(); for (let i = 0; i < N; i++) f((i % 1000) * 3); return (performance.now() - t) / N * 1000; }; run(); return Math.min(run(), run(), run()); };
    const ground = best(k => { sim.groundAt(q[k], q[k + 2], q[k + 1], g); }), walls = best(k => { sim.wallsNear(q[k] - 3, q[k + 2] - 3, q[k] + 3, q[k + 2] + 3, none); });
    console.log(`groundAt ${ground.toFixed(3)} us, wallsNear ${walls.toFixed(3)} us`);
    expect(ground).toBeLessThan(4); expect(walls).toBeLessThan(4); // targets are 2; the margin is for busy test machines
  });
});

describe('downloads', () => {
  /** A server that sends `pieces`, one every `gap` ms, and then ends or falls silent. */
  async function serve(pieces: number, gap: number, ends: boolean) {
    const { createServer } = await import('node:http'); let asked = 0;
    const srv = createServer((_, r) => { asked++; r.writeHead(200); r.flushHeaders(); let k = 0; const t = setInterval(() => { if (k++ < pieces) r.write(new Uint8Array(1000).fill(k)); else { clearInterval(t); if (ends) r.end(); } }, gap); r.on('close', () => clearInterval(t)); });
    await new Promise<void>(f => srv.listen(0, '127.0.0.1', f)); return { url: `http://127.0.0.1:${(srv.address() as { port: number }).port}/`, close: () => { srv.closeAllConnections(); srv.close(); }, asked: () => asked };
  }
  it('takes a slow line, however long it needs in all', async () => { const s = await serve(10, 60, true); const b = await readBytes(s.url, undefined, 400); expect(b.length).toBe(10000); expect([b[0], b[9999]]).toEqual([1, 10]); s.close(); });
  it('gives up a connection that has gone silent, at the start or on the way', async () => {
    for (const pieces of [0, 3]) { const s = await serve(pieces, 20, false), t = performance.now(); await expect(readBytes(s.url, undefined, 300)).rejects.toThrow('no data'); expect(performance.now() - t).toBeGreaterThan(280); expect(performance.now() - t).toBeLessThan(1500); s.close(); }
  });
});

describe('the map folder beside the page', () => {
  const world = (build = 'test', version = 3) => new Uint8Array(encode({ kind: 'world', version, build, lattice: { x0: -720, z0: -720, size: 1440, nx: 1, nz: 1 }, names: [''], classes: [] }, {})), tile = (build: string) => new Uint8Array(encode({ kind: 'tile', build, drapes: [], deckChunks: [] }, {}));
  /** Answers with what `say` returns for a file and how often it was asked for: a status, bytes, or 'half' of them before the line goes dead. */
  async function ask(say: (file: string, n: number) => number | Uint8Array | 'half', alone = () => false) {
    const { createServer } = await import('node:http'), count: Record<string, number> = {}, tries: number[] = [];
    const srv = createServer((q, r) => {
      const f = q.url!.split('?')[0].slice(5), a = say(f, count[f] = (count[f] ?? 0) + 1); if (typeof a === 'number') { r.writeHead(a); r.end(); return; }
      const b = a === 'half' ? world() : a; r.writeHead(200, { 'content-length': b.length }); if (a === 'half') r.write(b.subarray(0, 40), () => q.socket.destroy()); else r.end(b);
    }); await new Promise<void>(f => srv.listen(0, '127.0.0.1', f));
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });        // the waits between two tries pass at once
    const { rest, world: w } = await fetchCounty(`http://127.0.0.1:${(srv.address() as { port: number }).port}/`, 'test', n => { tries.push(n); queueMicrotask(() => vi.advanceTimersByTime(5001)); }, alone);
    vi.useRealTimers(); srv.closeAllConnections(); srv.close(); expect(w === null).toBe(rest !== 'here'); return [rest, w?.build ?? null, tries.length, count['world.bin.gz']];
  }
  beforeAll(() => { vi.spyOn(console, 'info').mockImplementation(() => {}); }); afterAll(() => { vi.restoreAllMocks(); });
  it('is taken when it fits, at once or after a line that broke off', async () => {
    expect(await ask(() => world())).toEqual(['here', 'test', 0, 1]); expect(await ask((_, n) => (n === 1 ? 'half' : n === 2 ? 503 : world()))).toEqual(['here', 'test', 2, 3]);
    expect(await ask(f => (f === 'world.bin.gz' ? world('new') : tile('new')))).toEqual(['here', 'new', 0, 1]);
  });
  it('is known from a web page by more than its first byte', async () => {
    let build = 'b', w = world(build); while (w[0] !== 0x3c) w = world(build += 'b'); expect(await ask(f => (f === 'world.bin.gz' ? w : tile(build)))).toEqual(['here', build, 0, 1]);
  });
  it('counts as missing only when the server says so, or nothing can be asked', async () => {
    expect(await ask(() => 404)).toEqual(['none', null, 0, 1]); for (const t of ['<!doctype html>', '\n  <!doctype html>', '\ufeff<html>']) expect(await ask(() => new TextEncoder().encode(t))).toEqual(['none', null, 0, 1]); expect(await ask(() => 503, () => true)).toEqual(['none', null, 0, 1]);
    expect(await fetchCounty('file:///tmp/index.html', 'test')).toEqual({ world: null, rest: 'none' });
  });
  it('has failed after four tries, and when world and tiles do not belong together', async () => {
    expect(await ask(() => 'half')).toEqual(['failed', null, 3, 4]); expect(await ask(() => 500)).toEqual(['failed', null, 3, 4]);
    expect(await ask(f => (f === 'world.bin.gz' ? world('new') : tile('newer')))).toEqual(['failed', null, 3, 4]); expect(await ask(f => (f === 'world.bin.gz' ? world('new') : 404))).toEqual(['failed', null, 3, 4]);
  });
  it('is newer than the page when it is of another format', async () => { expect(await ask(() => world('test', 4))).toEqual(['outdated', null, 0, 1]); expect(() => parseWorld(world('test', 2).buffer)).toThrow(OtherVersion); expect(new NoSuchFile()).toBeInstanceOf(Error); });
});

it('opens a pack', () => {
  const body = new Uint8Array([1, 2, 3, 4, 5]); let json = JSON.stringify({ version: 3, build: 'b7', files: [{ name: 'a', offset: 0, size: 2 }, { name: 'b', offset: 2, size: 3 }] }); while ((json.length + 4) % 4) json += ' ';
  const b = new Uint8Array(4 + json.length + 5); new DataView(b.buffer).setUint32(0, json.length, true); b.set(new TextEncoder().encode(json), 4); b.set(body, 4 + json.length);
  const p = openPack(b); expect(p.build).toBe('b7'); expect([...p.get('b')!]).toEqual([3, 4, 5]); expect([...p.keys()]).toEqual(['a', 'b']);
});
