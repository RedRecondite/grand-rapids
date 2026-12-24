/**
 * A made-up county of the size of the real one for speed tests: a town of 110 m blocks in the south, a one-mile grid of country roads around it
 * (every fourth one a main road, some of them gravel) and a freeway from bottom to top. About 60,000 edges, 1.2 million points, all flat.
 */
import { Surface, type GroundHit, type NearestRoad, type RoadClass, type RoadEdge, type RoadGraph, type RoadNode, type WorldSim } from '../src/contracts';
import { roadIndex } from '../src/sim/roadIndex';

const TOWN = 170, BLOCK = 110, MILE = 1600, HALF_X = 19200, NORTH = -35200, SOUTH = 12800, HALF_TOWN = TOWN * BLOCK / 2;

export class BigWorld implements WorldSim {
  readonly bounds = { minX: -HALF_X, maxX: HALF_X, minZ: NORTH, maxZ: SOUTH };
  readonly graph: RoadGraph = { nodes: [], edges: [] };
  /** x of the freeway */ readonly freeway = 640;

  constructor() {
    const { nodes, edges } = this.graph, at = new Map<string, number>();
    const node = (x: number, z: number) => { const k = `${x},${z}`; let n = at.get(k); if (n === undefined) { at.set(k, n = nodes.length); nodes.push({ x, y: 0, z, edges: [] }); } return n; };
    const link = (a: number, b: number, cls: RoadClass, name: string, speed: number, lanes = 2, width = 13, more: Partial<RoadEdge> = {}) => {
      const A: RoadNode = nodes[a], B = nodes[b], len = Math.hypot(B.x - A.x, B.z - A.z), n = Math.max(1, Math.round(len / 8)), pts = new Float32Array((n + 1) * 3);
      for (let k = 0; k <= n; k++) { pts[k * 3] = A.x + (B.x - A.x) * k / n; pts[k * 3 + 2] = A.z + (B.z - A.z) * k / n; }
      A.edges.push(edges.length); B.edges.push(edges.length); edges.push({ a, b, pts, len, width, lanes, oneway: false, cls, name, speed, deck: false, ...more });
    };
    // town streets
    for (let j = 0; j <= TOWN; j++) for (let i = 0; i <= TOWN; i++) {
      const x = i * BLOCK - HALF_TOWN, z = j * BLOCK - HALF_TOWN, main = (k: number): [RoadClass, number, number, number] => (k % 8 === 0 ? ['primary', 15, 4, 22] : k % 4 === 0 ? ['tertiary', 13, 2, 16] : ['residential', 11, 2, 13]);
      const [c, v, l, w] = main(j), [c2, v2, l2, w2] = main(i);
      if (i < TOWN) link(node(x, z), node(x + BLOCK, z), c, `${j} Street`, v, l, w);
      if (j < TOWN) link(node(x, z), node(x, z + BLOCK), c2, `${i} Avenue`, v2, l2, w2);
    }
    // country: the lines of the mile grid outside town, tied to it where they meet its rim
    const out = (x: number, z: number) => Math.max(Math.abs(x), Math.abs(z)) > HALF_TOWN + 1, rim = (v: number) => Math.round((v + HALF_TOWN) / BLOCK) * BLOCK - HALF_TOWN;
    const road = (ax: number, az: number, bx: number, bz: number, k: number, name: string) => {
      const a = out(ax, az), b = out(bx, bz); if (!a && !b) return;
      const edge = (x: number, z: number, ok: boolean) => (ok ? node(x, z) : ax === bx ? node(rim(x), Math.sign(z || 1) * HALF_TOWN) : node(Math.sign(x || 1) * HALF_TOWN, rim(z)));
      link(edge(ax, az, a), edge(bx, bz, b), k % 4 === 0 ? 'secondary' : k % 2 ? 'residential' : 'tertiary', name, k % 4 ? (k % 2 ? 14 : 18) : 20, 2, 13, k % 4 && k % 2 ? { unpaved: true } : {});
    };
    for (let j = 0; NORTH + j * MILE <= SOUTH; j++) for (let i = 0; -HALF_X + i * MILE <= HALF_X; i++) {
      const x = -HALF_X + i * MILE, z = NORTH + j * MILE;
      if (x < HALF_X) road(x, z, x + MILE, z, j, `${j} Mile Road`);
      if (z < SOUTH) road(x, z, x, z + MILE, i, `${i} Line Avenue`);
    }
    // freeway: two carriageways with an interchange at every fourth mile road
    const F = this.freeway, exits: number[] = []; for (let j = 0; NORTH + j * MILE < -HALF_TOWN - 2000; j += 4) exits.push(NORTH + j * MILE + (j ? 0 : 40));
    const spot = (z: number) => { let e = -1; edges.forEach((q, i) => { if (q.cls === 'secondary' && nodes[q.a].z === z && nodes[q.b].z === z && Math.min(nodes[q.a].x, nodes[q.b].x) < F && Math.max(nodes[q.a].x, nodes[q.b].x) > F) e = i; }); return e; };
    for (const s of [1, -1]) {                       // northbound on the right (east), southbound on the left
      const x = F + s * 14, zs = [SOUTH, ...exits.slice(1).reverse().flatMap(z => [z + 450, z - 450]), NORTH], N = zs.map(z => node(x, z));
      for (let k = 0; k + 1 < N.length; k++) link(s > 0 ? N[k] : N[k + 1], s > 0 ? N[k + 1] : N[k], 'motorway', 'US-131', 29, 2, 14, { oneway: true });
      exits.slice(1).reverse().forEach((z, k) => {
        const c = spot(z); if (c < 0) return; const near = nodes[edges[c].a].x > nodes[edges[c].b].x === s > 0 ? edges[c].a : edges[c].b, before = N[1 + k * 2], after = N[2 + k * 2];
        const [off, on] = s > 0 ? [before, after] : [after, before]; link(off, near, 'ramp', '', 17, 1, 8, { oneway: true }); link(near, on, 'ramp', '', 17, 1, 8, { oneway: true });
      });
    }
  }

  edgeDistance(x: number, z: number) { const b = this.bounds; return Math.min(x - b.minX, b.maxX - x, z - b.minZ, b.maxZ - z); }
  loaded() { return true; }
  groundAt(_x: number, _z: number, _y: number, out: GroundHit) { out.y = 0; out.nx = out.nz = 0; out.ny = 1; out.surface = Surface.Road; return true; }
  wallsNear() {}
  nearestRoad(x: number, _y: number, z: number, max: number, filter?: (e: RoadEdge) => boolean): NearestRoad | null { return roadIndex(this.graph).nearest(x, z, max, filter); }
}
