import { afterEach, describe, expect, it, vi } from 'vitest';
import type { FromBuilder, ToBuilder } from '../src/world/buildTile';

/** Stands in for the browser's worker: takes messages and does what the test says. */
class FakeWorker {
  static last: FakeWorker; got: (ToBuilder | 'there?')[] = []; alive = true; answers = true;
  onmessage: ((e: { data: unknown }) => void) | null = null; onerror: ((e: { preventDefault(): void }) => void) | null = null; onmessageerror: (() => void) | null = null;
  constructor() { FakeWorker.last = this; }
  postMessage(m: ToBuilder | 'there?') { this.got.push(m); if (m === 'there?' && this.answers) this.onmessage?.({ data: 'here' }); }
  terminate() { this.alive = false; }
}
vi.mock('../src/world/tileWorker?worker&inline', () => ({ default: FakeWorker }));
const { Builder } = await import('../src/world/builder');

// Bytes that are no tile: the builder on the page then answers 'failed', which is enough to see that it took over.
const load = (i: number): ToBuilder => ({ type: 'load', i, j: 0, build: 'x', near: 0, bytes: new Uint8Array(8) });
const start = () => { vi.useFakeTimers(); const said: FromBuilder[] = [], b = new Builder(m => said.push(m)); return { said, b, w: FakeWorker.last }; };
const names = (l: FromBuilder[]) => l.map(m => `${m.type} ${m.i}`);
afterEach(() => { vi.useRealTimers(); });

describe('the way to the tile builder', () => {
  it('leaves a worker that is busy for minutes alone, as long as it says it is there', async () => {
    const { said, b, w } = start(); b.post(load(1)); await vi.advanceTimersByTimeAsync(180_000);
    expect(b.threaded).toBe(true); expect(w.alive).toBe(true); expect(said).toEqual([]);
    w.onmessage!({ data: { type: 'failed', i: 1, j: 0, error: '', outdated: false } }); const n = w.got.length; await vi.advanceTimersByTimeAsync(20_000); expect(w.got.length).toBe(n);
  });
  it('builds on the page, open jobs first, when the worker goes silent', async () => {
    const { said, b, w } = start(); b.post(load(1)); b.post(load(2)); w.onmessage!({ data: { type: 'failed', i: 1, j: 0, error: '', outdated: false } }); w.answers = false;
    await vi.advanceTimersByTimeAsync(11_000); expect(b.threaded).toBe(true); await vi.advanceTimersByTimeAsync(5_000); expect(b.threaded).toBe(false); expect(w.alive).toBe(false);
    b.post(load(3)); await vi.advanceTimersByTimeAsync(1_000); vi.useRealTimers(); await vi.waitFor(() => expect(names(said)).toEqual(['failed 1', 'failed 2', 'failed 3']));
  });
  it('does the same at once when the worker breaks', async () => {
    const { said, b, w } = start(); b.post(load(1)); w.onerror!({ preventDefault() {} }); expect(b.threaded).toBe(false);
    await vi.advanceTimersByTimeAsync(500); vi.useRealTimers(); await vi.waitFor(() => expect(names(said)).toEqual(['failed 1']));
  });
});
