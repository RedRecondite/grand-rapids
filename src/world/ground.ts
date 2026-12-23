/** Everything flat: terrain, the road layers draped on it, bridge decks and their markings. */
import * as THREE from 'three';
import { Surface } from '../contracts';
import { PAL } from '../view/palette';
import { G, type Materials } from './materials';
import type { DrapeLayer, MapFile } from './mapFile';
import { MeshBuf, rgb } from './meshBuf';
import type { Tiles } from './tiles';
import type { MapWorldSim } from './worldSim';

export const LAYERS: DrapeLayer[] = ['water', 'parking', 'path', 'sidewalk', 'road', 'highway', 'white', 'yellow'];
const LAYER_LOOK: Record<DrapeLayer, [colour: number, style: number]> = {
  water: [PAL.water, G.Water], parking: [PAL.parking, G.Parking], path: [PAL.path, G.Path], sidewalk: [PAL.sidewalk, G.Sidewalk],
  road: [PAL.road, G.Road], highway: [PAL.highway, G.Highway], white: [PAL.paintWhite, G.Paint], yellow: [PAL.paintYellow, G.Paint],
};
// The river bed is green like its banks: the water is a drape of its own, and blue corners would tint the slope above it.
const LANDCOVER = [PAL.grass, PAL.urban, PAL.park, PAL.park, PAL.woods].map(c => rgb(c));

function add(tiles: Tiles, t: number, buf: MeshBuf, mat: THREE.Material, order: number, name: string): THREE.Mesh {
  const m = new THREE.Mesh(buf.geometry(), mat);
  m.renderOrder = order; m.receiveShadow = true; m.name = name;
  tiles.at(t).group.add(m);
  return m;
}

export function buildTerrain(tiles: Tiles, sim: MapWorldSim, mats: Materials, t: number) {
  const { grid: g, terrainH: H, landcover: L } = sim.map, N = sim.terrainN, q = tiles.size / g.cell;
  const i0 = (t % tiles.nx) * q, j0 = Math.floor(t / tiles.nx) * q, i1 = Math.min(i0 + q, g.nx - 1), j1 = Math.min(j0 + q, g.nz - 1);
  if (i1 <= i0 || j1 <= j0) return;
  const buf = new MeshBuf(), w = i1 - i0 + 1;
  for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
    const k = j * g.nx + i, nx = N[k * 2], nz = N[k * 2 + 1];
    buf.paint(LANDCOVER[L[k]] ?? LANDCOVER[0], G.Terrain);
    buf.vert(g.x0 + i * g.cell, g.yBase + H[k] * 0.01, g.z0 + j * g.cell, nx, Math.sqrt(1 - nx * nx - nz * nz), nz);
  }
  // Three grids over the same corners: every cell, every 2nd, every 4th. From 500 m on a 6 m cell is a pixel high.
  const h = j1 - j0 + 1, from = [0, 0, 0, 0];
  [1, 2, 4].forEach((s, n) => {
    for (let j = 0; j < h - 1; j += s) for (let i = 0; i < w - 1; i += s) {
      const i2 = Math.min(i + s, w - 1), j2 = Math.min(j + s, h - 1), a = j * w + i, b = j2 * w + i, c = j2 * w + i2, d = j * w + i2;
      buf.tri(a, b, c); buf.tri(a, c, d);
    }
    from[n + 1] = buf.ni;
  });
  const m = add(tiles, t, buf, mats.terrain, 1, 'terrain');
  tiles.at(t).onDistance.push(d => { const n = d < 500 ? 0 : d < 1100 ? 1 : 2; m.geometry.setDrawRange(from[n], from[n + 1] - from[n]); });
}

/** A deck this close above the road it joins hides that road's markings; they are lifted onto it. */
const LIFT = 0.6;

/**
 * All layers of a tile share one mesh: within a draw call later triangles win, which gives the layer order for free.
 * Markings that a deck end covers go to `lifted` instead, for buildDecks.
 */
export function buildDrapes(tiles: Tiles, sim: MapWorldSim, mats: Materials, t: number, entries: number[], lifted: Map<number, MeshBuf>) {
  const map = sim.map, { grid: g, drapeXZ: XZ, drapeIdx: I } = map, k96 = map.chunk / 65535, buf = new MeshBuf(), hit = { y: 0, nx: 0, ny: 1, nz: 0, surface: 0 };
  const onDeck = (x: number, z: number) => sim.groundAt(x, z, sim.terrainY(x, z) + LIFT, hit) && hit.surface === Surface.Deck;
  let noPaint = 0;
  LAYERS.forEach(layer => {
    if (layer === 'white') noPaint = buf.ni;
    const [colour, style] = LAYER_LOOK[layer];
    buf.paint(rgb(colour), style);
    for (const id of entries) {
      const d = map.drapes[id];
      if (d.layer !== layer) continue;
      const cx = g.x0 + d.cx * map.chunk, cz = g.z0 + d.cz * map.chunk, base = buf.nv;
      for (let v = d.v0; v < d.v0 + d.nv; v++) {
        const x = cx + XZ[v * 2] * k96, z = cz + XZ[v * 2 + 1] * k96;
        sim.terrainAt(x, z, hit);
        buf.vert(x, hit.y, z, hit.nx, hit.ny, hit.nz);
      }
      for (let n = d.i0; n < d.i0 + d.ni; n += 3) {
        if (style === G.Paint) {
          const px = (k: number) => cx + XZ[(d.v0 + I[n + k]) * 2] * k96, pz = (k: number) => cz + XZ[(d.v0 + I[n + k]) * 2 + 1] * k96;
          // Any corner counts: the deck hides the part that lies under it, and a piece left out shows as a notch in the line.
          if (onDeck((px(0) + px(1) + px(2)) / 3, (pz(0) + pz(1) + pz(2)) / 3) || onDeck(px(0), pz(0)) || onDeck(px(1), pz(1)) || onDeck(px(2), pz(2))) {
            let up = lifted.get(t);
            if (!up) lifted.set(t, up = new MeshBuf());
            up.paint(rgb(colour), style);
            const v = [0, 1, 2].map(k => { onDeck(px(k), pz(k)); return up.vert(px(k), hit.y + 0.02, pz(k), hit.nx, hit.ny, hit.nz); });
            up.tri(v[0], v[1], v[2]);
            continue;
          }
        }
        buf.tri(base + I[n], base + I[n + 1], base + I[n + 2]);
      }
    }
  });
  if (!buf.ni) return;
  const m = add(tiles, t, buf, mats.drape, 3, 'drapes'), all = buf.ni;
  // Far away the markings are thinner than a pixel and only cost time and flicker.
  tiles.at(t).onDistance.push(d => { m.geometry.setDrawRange(0, d < 800 ? all : noPaint); m.visible = d < 800 || noPaint > 0; });
}

export function buildDecks(tiles: Tiles, sim: MapWorldSim, mats: Materials, paint: Map<number, MeshBuf>) {
  const map = sim.map, P = map.deckPos, N = sim.deckN, white = rgb(PAL.paintWhite), yellow = rgb(PAL.paintYellow);
  const tops = new Map<number, MeshBuf>();
  const tile = (all: Map<number, MeshBuf>, x: number, z: number) => { const t = tiles.index(x, z); let b = all.get(t); if (!b) all.set(t, b = new MeshBuf()); return b; };
  const I = map.deckIdx;
  for (let n = 0; n < I.length; n += 3) {
    const a = I[n] * 3, b = I[n + 1] * 3, c = I[n + 2] * 3;
    const buf = tile(tops, (P[a] + P[b] + P[c]) / 3, (P[a + 2] + P[b + 2] + P[c + 2]) / 3).paint(rgb(PAL.deck), G.Highway);
    buf.tri(buf.vert(P[a], P[a + 1], P[a + 2], N[a], N[a + 1], N[a + 2]), buf.vert(P[b], P[b + 1], P[b + 2], N[b], N[b + 1], N[b + 2]), buf.vert(P[c], P[c + 1], P[c + 2], N[c], N[c + 1], N[c + 2]));
  }
  const Q = map.deckPaintPos, J = map.deckPaintIdx, C = map.deckPaintColor;
  for (let n = 0; n < J.length; n += 3) {
    const a = J[n] * 3, b = J[n + 1] * 3, c = J[n + 2] * 3;
    const buf = tile(paint, (Q[a] + Q[b] + Q[c]) / 3, (Q[a + 2] + Q[b + 2] + Q[c + 2]) / 3).paint(C[J[n]] ? yellow : white, G.Paint);
    buf.tri(buf.vert(Q[a], Q[a + 1], Q[a + 2], 0, 1, 0), buf.vert(Q[b], Q[b + 1], Q[b + 2], 0, 1, 0), buf.vert(Q[c], Q[c + 1], Q[c + 2], 0, 1, 0));
  }
  tops.forEach((buf, t) => { add(tiles, t, buf, mats.deck, 2, 'decks').castShadow = true; });
  paint.forEach((buf, t) => { const m = add(tiles, t, buf, mats.deckPaint, 4, 'deck paint'); tiles.at(t).onDistance.push(d => { m.visible = d < 800; }); });
}
