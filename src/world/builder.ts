/** The way to the tile builder: a worker where the browser allows one, otherwise the same code on the page. */
import { TileBuilder, type FromBuilder, type ToBuilder } from './buildTile';
import TileWorker from './tileWorker?worker&inline';

type Load = Extract<ToBuilder, { type: 'load' }>;
/** Seconds between two questions whether the worker is still there, and how many in a row may stay unanswered. A tile takes a slow phone about 3 s. */
const ASK = 2, SILENT = 6;

export class Builder {
  private worker: Worker | null = null;
  private here: TileBuilder | null = null;
  /** What a builder on the page would have to be told again: the bridges, and the tiles that are not back yet. */
  private bridges: ToBuilder | null = null;
  private readonly open = new Map<string, Load>();
  private silent = 0; private timer: ReturnType<typeof setInterval> | undefined;
  private queue: Promise<void> = Promise.resolve();

  constructor(private readonly receive: (m: FromBuilder) => void) {
    try {
      const w = this.worker = new TileWorker();
      w.onmessage = (e: MessageEvent<FromBuilder | 'here'>) => { this.silent = 0; if (e.data !== 'here') this.answer(e.data); };
      // Its own failures come back as messages. Anything else means that it did not start or is broken.
      w.onerror = e => { e.preventDefault(); this.stayHere(); }; w.onmessageerror = () => this.stayHere();
    } catch { this.stayHere(); }
  }
  get threaded() { return this.here === null; }

  post(m: ToBuilder) {
    if (m.type === 'bridges') this.bridges = m; else if (m.type === 'load') this.open.set(`${m.i},${m.j}`, m);
    if (this.here) { this.handle(m); return; }
    this.worker!.postMessage(m);
    if (m.type === 'load') this.timer ??= setInterval(() => this.ask(), ASK * 1000);
  }

  private answer(m: FromBuilder) {
    if (m.type !== 'field') this.open.delete(`${m.i},${m.j}`);
    if (!this.open.size) { clearInterval(this.timer); this.timer = undefined; }
    this.receive(m);
  }
  /** While tiles are on their way: a worker can also go without a word. Counted in questions, not in time, so that a computer waking up does not count as silence. */
  private ask() { if (++this.silent > SILENT) this.stayHere(); else this.worker!.postMessage('there?'); }

  /** From now on tiles are built on the page, beginning with those the worker still owes. */
  private stayHere() {
    if (this.here) return;
    clearInterval(this.timer); this.timer = undefined; this.worker?.terminate(); this.worker = null; this.here = new TileBuilder(m => this.answer(m));
    if (this.bridges) this.handle(this.bridges); for (const m of this.open.values()) this.handle(m);
  }
  /** One at a time, with a chance to draw in between. */
  private handle(m: ToBuilder) { this.queue = this.queue.then(() => new Promise<void>(r => setTimeout(r, 30))).then(() => this.here!.handle(m)); }
}
