import { describe, expect, it } from 'vitest';
import { CAR } from '../src/contracts';
import { buildCar } from '../src/view/fxCarMesh';
import { FXU, S, smokePool } from '../src/view/fxParticles';
import { SkidMarks } from '../src/view/fxSkid';
import { smokeAtlas } from '../src/view/fxTextures';

describe('car mesh', () => {
  it('is finite, stays close to the collision box and inside the triangle budget', () => {
    const c = buildCar(); expect(c.tris).toBeLessThan(6500);
    for (const g of [c.paint, c.trim, c.glass, c.runLamps, c.brakeLamps, c.headLamps]) {
      g.computeBoundingBox(); const b = g.boundingBox!;
      expect(Number.isFinite(b.min.x + b.max.y)).toBe(true);
      expect(b.max.x).toBeLessThan(CAR.halfWidth + 0.06); expect(b.max.z).toBeLessThan(CAR.halfLength + 0.1); expect(-b.min.z).toBeLessThan(CAR.halfLength + 0.1);
      expect(b.min.y).toBeGreaterThan(0.1); expect(b.max.y).toBeLessThan(CAR.height + 0.05);
    }
  });
});

describe('ring buffers', () => {
  it('uploads exactly what was spawned, also across the wrap', () => {
    const p = smokePool(10, smokeAtlas(8)); FXU.uTime.value = 5;
    const buf = (p.mesh.geometry.getAttribute('iA') as unknown as { data: { updateRanges: { start: number; count: number }[]; onUploadCallback(): void } }).data;
    S.life = 1; for (let i = 0; i < 7; i++) p.spawn(); p.flush();
    expect(buf.updateRanges).toEqual([{ start: 0, count: 140 }]); expect(p.mesh.visible).toBe(true); buf.onUploadCallback();
    for (let i = 0; i < 5; i++) p.spawn(); p.flush();
    expect(buf.updateRanges.map(r => [r.start, r.count]).sort((a, b) => a[0] - b[0])).toEqual([[0, 40], [140, 60]]); buf.onUploadCallback();
    FXU.uTime.value = 7; p.flush(); expect(p.mesh.visible).toBe(false);
  });
  it('breaks the skid ribbon when a wheel lifts or teleports', () => {
    const s = new SkidMarks(50), segs = () => s.mesh.geometry.drawRange.count / 6;
    for (let i = 0; i <= 10; i++) s.wheel(0, 0, 0, i, 0, 1, 0, 1, 0.3, 0);
    expect(segs()).toBe(10); s.wheel(0, 0, 0, 11, 0, 1, 0, 0, 0.3, 0); s.wheel(0, 0, 0, 12, 0, 1, 0, 1, 0.3, 0); expect(segs()).toBe(10);
    s.wheel(0, 0, 0, 80, 0, 1, 0, 1, 0.3, 0); expect(segs()).toBe(10);
    for (let i = 0; i < 90; i++) s.wheel(1, i, 0, 0, 0, 1, 0, 1, 0.3, 0); expect(segs()).toBe(50);
  });
});
