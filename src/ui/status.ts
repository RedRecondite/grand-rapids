/** Facts the menus and HUD show that no Frame carries. Input, audio and the tuning panel keep their own part up to date. */
import type { InputDevice } from '../contracts';

const coarse = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches && !matchMedia('(any-hover: hover)').matches;
/** Best guess before the first input. */
export const LIKELY: InputDevice = coarse ? 'touch' : 'keyboard';
export const status = {
  device: LIKELY as InputDevice,
  gamepadBlocked: false,
  /** a pad is connected and has been touched */ gamepadReady: false,
  soundLocked: () => false,
  tuning: null as { readonly open: boolean; toggle(): void } | null,
  /** D-pad, with auto-repeat, for the tuning panel */ nav: { up: false, down: false, left: false, right: false },
};
/** The one thing that needs doing outside the game itself, if any. A gamepad press does not count as permission to play sound. */
export function notice(menu: boolean): string {
  if (status.device === 'gamepad') return status.soundLocked() ? 'Press any key or click for sound' : '';
  if (!menu || status.device === 'touch') return '';
  return status.gamepadBlocked ? 'Gamepads are blocked on this page. To use one, open the game in its own tab' : status.gamepadReady ? '' : 'Using a gamepad? Press any button on it';
}
