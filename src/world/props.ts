/** Instanced trees, street lamps and signals, and the floating landmark names. */
import * as THREE from 'three';
import type { Landmark, V3 } from '../contracts';
import { clamp, smoothstep } from '../core/math';
import { PAL } from '../view/palette';
import { onBridge, type RiverBridge } from './bridgeStyles';
import { S, type Materials } from './materials';
import { STRIDE, type MapFile } from './mapFile';
import { MeshBuf, rgb } from './meshBuf';
import type { Tiles } from './tiles';

/** One lumpy crown on a stick, `detail` as for IcosahedronGeometry. Base at 0, about 7 m tall. */
function treeGeometry(detail: number): THREE.BufferGeometry {
  const buf = new MeshBuf(true), crown = new THREE.IcosahedronGeometry(1, detail).attributes.position;
  buf.paint(rgb(PAL.trunk), S.Plain).box(-0.17, -0.4, -0.17, 0.17, 3, 0.17);
  buf.paint(rgb(PAL.tree), S.Leaf);
  for (let k = 0; k < crown.count; k += 3) {
    const v = [0, 1, 2].map(i => {
      const x = crown.getX(k + i), y = crown.getY(k + i), z = crown.getZ(k + i), lump = 1 + 0.12 * Math.sin(x * 5 + y * 3) * Math.cos(z * 4);
      return buf.vert(x * 2.3 * lump, 4.6 + y * 2.6 * lump, z * 2.3 * lump, x, y, z);
    });
    buf.tri(v[0], v[1], v[2]);
  }
  return buf.geometry();
}
function lampGeometry(): THREE.BufferGeometry {
  const b = new MeshBuf(true).paint(rgb(PAL.lamp), S.Plain);
  b.box(-0.09, -0.3, -0.09, 0.09, 8.4, 0.09); b.box(-0.06, 8.25, -2.6, 0.06, 8.4, 0);
  b.paint(rgb(0xf4efe2), S.Plain).box(-0.16, 8.12, -2.9, 0.16, 8.3, -2.2);
  return b.geometry();
}
function signalGeometry(): THREE.BufferGeometry {
  const b = new MeshBuf(true).paint(rgb(PAL.lamp, 0.75), S.Plain);
  b.box(-0.13, -0.3, -0.13, 0.13, 6.6, 0.13); b.box(-0.08, 6.2, -6.4, 0.08, 6.36, 0);
  for (const z of [-3.2, -6]) {
    b.paint(rgb(0xd9a62e), S.Plain).box(-0.2, 5.5, z - 0.2, 0.2, 6.7, z + 0.2);
    for (const [y, c] of [[6.45, 0xd8483a], [6.1, 0xe0b040], [5.75, 0x4fb06a]]) b.paint(rgb(c), S.Plain).box(-0.24, y - 0.11, z - 0.11, 0.24, y + 0.11, z + 0.11);
  }
  return b.geometry();
}

/** `clear`: bridges whose steel stands where the lamp posts would. */
export function buildProps(tiles: Tiles, map: MapFile, mats: Materials, clear: RiverBridge[]) {
  const near = treeGeometry(1), far = treeGeometry(0);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), p = new THREE.Vector3(), s = new THREE.Vector3();
  const spread = (data: Float32Array, geo: THREE.BufferGeometry, name: string, place: (o: number) => void, lod: (m: THREE.InstancedMesh, d: number) => void) => {
    const by = new Map<number, number[]>();
    for (let o = 0; o < data.length; o += STRIDE.prop) { if (name === 'lamps' && clear.some(b => onBridge(b, data[o], data[o + 2]))) continue; const t = tiles.index(data[o], data[o + 2]); const l = by.get(t); if (l) l.push(o); else by.set(t, [o]); }
    by.forEach((list, t) => {
      const mesh = new THREE.InstancedMesh(geo, mats.prop, list.length); mesh.customDepthMaterial = mats.propDepth;
      list.forEach((o, i) => { place(o); mesh.setMatrixAt(i, m4.compose(p, q, s)); });
      mesh.castShadow = mesh.receiveShadow = true; mesh.name = name;
      mesh.computeBoundingSphere();
      tiles.at(t).group.add(mesh);
      tiles.at(t).onDistance.push(d => lod(mesh, d));
    });
  };
  const T = map.trees, L = map.lamps, X = map.signals;
  spread(T, near, 'trees', o => { p.set(T[o], T[o + 1], T[o + 2]); const h = T[o] * 13.7 + T[o + 2] * 7.1; q.setFromAxisAngle(up, h); s.setScalar(T[o + 3]); s.y *= 0.9 + 0.25 * Math.abs(Math.sin(h * 3)); },
    (m, d) => { m.geometry = d < 40 ? near : far; m.visible = d < 1700; });
  spread(L, lampGeometry(), 'lamps', o => { p.set(L[o], L[o + 1], L[o + 2]); q.setFromAxisAngle(up, L[o + 3]); s.setScalar(1); }, (m, d) => { m.visible = d < 350; });
  spread(X, signalGeometry(), 'signals', o => { p.set(X[o], X[o + 1], X[o + 2]); q.setFromAxisAngle(up, X[o + 3]); s.setScalar(1); }, (m, d) => { m.visible = d < 450; });
}

/** Landmark names that hang over the skyline at a constant reading size. */
export class Labels {
  readonly group = new THREE.Group();
  private readonly items: { sprite: THREE.Sprite; aspect: number; at: V3 }[] = [];

  constructor(landmarks: Landmark[]) {
    for (const l of landmarks) {
      const c = document.createElement('canvas'), g = c.getContext('2d')!, font = '600 44px system-ui, sans-serif';
      g.font = font;
      c.width = Math.ceil(g.measureText(l.name).width) + 48; c.height = 84;
      g.font = font; g.textBaseline = 'middle';
      g.fillStyle = 'rgba(28,32,38,0.72)'; g.beginPath(); g.roundRect(0, 0, c.width, 72, 14); g.fill();
      g.beginPath(); g.moveTo(c.width / 2 - 10, 71); g.lineTo(c.width / 2 + 10, 71); g.lineTo(c.width / 2, 84); g.fill();
      g.fillStyle = '#f4f1ea'; g.fillText(l.name, 24, 38);
      const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace;
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, depthWrite: false, fog: false }));
      sprite.center.set(0.5, 0); sprite.visible = false;
      this.group.add(sprite);
      this.items.push({ sprite, aspect: c.width / c.height, at: { x: l.x, y: l.y + Math.max(l.h, 14) + 10, z: l.z } });
    }
  }

  update(cam: THREE.Vector3) {
    for (const { sprite, aspect, at } of this.items) {
      const d = Math.hypot(at.x - cam.x, at.z - cam.z), a = smoothstep(70, 130, d) * (1 - smoothstep(900, 1300, d));
      sprite.visible = a > 0.01;
      if (!sprite.visible) continue;
      const h = clamp(d, 120, 900) * 0.022;
      sprite.position.set(at.x, at.y, at.z); sprite.scale.set(h * aspect, h, 1); sprite.material.opacity = a * 0.9;
    }
  }
}
