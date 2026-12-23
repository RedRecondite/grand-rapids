/** Dev page: the tuning panel over a fake street, plus a live dump of what GameInput reports. Handy for checking an unusual gamepad. */
import type { Frame } from '../src/contracts';
import { GameInput } from '../src/input/input';
import { T } from '../src/sim/tuning';
import { TuningPanel } from '../src/ui/tuningPanel';

const input = new GameInput(document.getElementById('app')!), panel = new TuningPanel(document.getElementById('ui')!), out = document.getElementById('out')!;
if (!location.hash.includes('closed')) panel.toggle();
panel.onRespawn = () => { log.unshift('respawn'); };
const log: string[] = []; let last = performance.now(), sim = 0;
(function tick() {
  requestAnimationFrame(tick);
  const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000); last = now; sim += dt;
  const r = input.poll(dt, 40), a = sim * 0.6, v = 52;
  if (r.ui.toggleTuning) panel.toggle();
  for (const [k, on] of Object.entries(r.ui)) if (on === true && k !== 'lookBack') log.unshift(k); log.length = Math.min(log.length, 14);
  panel.update({ dt, time: sim, paused: false, car: { speed: v, slipAngle: 0.4, vel: { x: Math.cos(a) * v, y: 0, z: Math.sin(a) * v } } } as unknown as Frame);
  out.textContent = `${r.device} ${input.padName || '(no pad touched yet)'} blocked=${input.gamepadBlocked}\nsteer ${r.drive.steer.toFixed(2)}  gas ${r.drive.throttle.toFixed(2)}  brake ${r.drive.brake.toFixed(2)}  handbrake ${r.drive.handbrake}  boost ${r.drive.boost}\nlook ${r.ui.lookX.toFixed(2)} ${r.ui.lookY.toFixed(2)}  back ${r.ui.lookBack}\n\n${log.join('\n')}`;
})();
Object.assign(window, { T, panel, input });
