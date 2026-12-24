import { buffersOf, TileBuilder, type FromBuilder, type ToBuilder } from './buildTile';

const page = self as unknown as { postMessage(m: FromBuilder | 'here', transfer?: Transferable[]): void; onmessage: ((e: MessageEvent<ToBuilder | 'there?'>) => void) | null };
const builder = new TileBuilder(m => page.postMessage(m, [...buffersOf(m)]));
page.onmessage = e => { if (e.data === 'there?') page.postMessage('here'); else void builder.handle(e.data); };
