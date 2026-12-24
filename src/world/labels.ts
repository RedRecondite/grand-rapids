/** Landmark names that hang over the skyline at a constant reading size. */
import * as THREE from 'three';
import type { Landmark } from '../contracts';
import { clamp, smoothstep } from '../core/math';

const FAR = 1300;

export class Labels {
  readonly group = new THREE.Group();
  private readonly items: { l: Landmark; top: number; sprite: THREE.Sprite | null }[];

  constructor(landmarks: Landmark[]) {
    this.group.name = 'labels'; this.items = landmarks.map(l => ({ l, top: l.y + Math.max(l.h, 14) + 10, sprite: null }));
    this.paint(' ').visible = false;         // one is always there, or the shader would go with the last sign and be compiled again for the next
  }

  update(cam: THREE.Vector3) {
    for (const it of this.items) {
      const d = Math.hypot(it.l.x - cam.x, it.l.z - cam.z), a = d < FAR ? smoothstep(70, 130, d) * (1 - smoothstep(900, FAR, d)) : 0;
      // Hundreds of them in the county: a sign is painted when it first comes into sight and thrown away far off.
      if (it.sprite && d > 2 * FAR) { it.sprite.material.map!.dispose(); it.sprite.material.dispose(); this.group.remove(it.sprite); it.sprite = null; }
      if (it.sprite) it.sprite.visible = a > 0.01;
      if (a <= 0.01) continue;
      const s = it.sprite ??= this.paint(it.l.name), h = clamp(d, 120, 900) * 0.022;
      s.position.set(it.l.x, it.top, it.l.z); s.scale.set(h * s.userData.aspect, h, 1); s.material.opacity = a * 0.9;
    }
  }

  private paint(name: string): THREE.Sprite {
    const c = document.createElement('canvas'), g = c.getContext('2d')!, font = '600 44px system-ui, sans-serif';
    g.font = font; c.width = Math.ceil(g.measureText(name).width) + 48; c.height = 84;
    g.font = font; g.textBaseline = 'middle';
    g.fillStyle = 'rgba(28,32,38,0.72)'; g.beginPath(); g.roundRect(0, 0, c.width, 72, 14); g.fill();
    g.beginPath(); g.moveTo(c.width / 2 - 10, 71); g.lineTo(c.width / 2 + 10, 71); g.lineTo(c.width / 2, 84); g.fill();
    g.fillStyle = '#f4f1ea'; g.fillText(name, 24, 38);
    const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, depthWrite: false, fog: false }));
    sprite.center.set(0.5, 0); sprite.userData.aspect = c.width / c.height; this.group.add(sprite); return sprite;
  }
}
