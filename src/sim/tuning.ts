/**
 * Every number that shapes how the game feels, in one flat object. The in-game panel (press T) is generated
 * from TUNING_SCHEMA, so adding a row here is all it takes to expose a new knob.
 */
export interface Knob { key: TuningKey; label: string; group: string; min: number; max: number; step: number; def: number; unit: string; help: string }

const K = <const T extends string>(group: string, key: T, label: string, def: number, min: number, max: number, step: number, unit: string, help: string) =>
  ({ group, key, label, def, min, max, step, unit, help });

const rows = [
  K('Engine', 'topSpeed', 'Top speed', 67, 35, 110, 1, 'm/s', 'Speed the car settles at on full throttle without boost'),
  K('Engine', 'accel', 'Launch acceleration', 19, 6, 40, 0.5, 'm/s²', 'Push off the line. Fades to zero at top speed'),
  K('Engine', 'brake', 'Brake strength', 34, 10, 70, 1, 'm/s²', 'Deceleration at full brake'),
  K('Engine', 'coast', 'Coasting drag', 3.2, 0, 12, 0.2, 'm/s²', 'Slow-down with nothing pressed'),
  K('Engine', 'grassDrag', 'Grass drag', 5, 0, 20, 0.5, 'm/s²', 'Extra slow-down off the pavement'),
  K('Boost', 'boostSpeed', 'Boost top speed', 90, 50, 140, 1, 'm/s', 'Speed the car settles at while boosting'),
  K('Boost', 'boostAccel', 'Boost push', 21, 5, 60, 1, 'm/s²', 'Extra acceleration while boosting'),
  K('Boost', 'boostKick', 'Boost kick', 3.5, 0, 12, 0.5, 'm/s', 'Instant speed added the moment boost lights'),
  K('Boost', 'boostDuration', 'Full bar lasts', 7, 2, 20, 0.5, 's', 'Time to burn a full bar'),
  K('Boost', 'boostEarn', 'Earn rate', 1, 0, 4, 0.1, 'x', 'Multiplies everything that fills the bar'),
  K('Steering', 'turnLow', 'Turn rate, low speed', 2.3, 0.8, 4, 0.05, 'rad/s', 'Fastest turn-in around 15 m/s'),
  K('Steering', 'turnHigh', 'Turn rate, top speed', 0.62, 0.2, 1.6, 0.02, 'rad/s', 'Fastest turn-in at top speed'),
  K('Steering', 'turnResponse', 'Turn-in response', 7.5, 2, 20, 0.5, '1/s', 'How quickly the nose follows the stick'),
  K('Steering', 'turnReturn', 'Straighten response', 11, 2, 25, 0.5, '1/s', 'How quickly the nose settles when you let go'),
  K('Grip', 'grip', 'Sideways grip', 11, 2, 25, 0.5, '1/s', 'How fast sideways slide is killed when not drifting'),
  K('Grip', 'gripLimit', 'Grip limit', 46, 15, 90, 1, 'm/s²', 'Hardest cornering force before the car runs wide'),
  K('Grip', 'slideKeep', 'Speed kept in turns', 0.85, 0, 1, 0.05, '', 'How much of the scrubbed sideways speed is fed back forward'),
  K('Drift', 'driftEntry', 'Drift entry', 0.5, 0.1, 1, 0.05, '', 'Steering needed with the brake tap to break loose. Lower = easier'),
  K('Drift', 'driftAngle', 'Drift angle', 0.62, 0.2, 1.2, 0.02, 'rad', 'Slide angle at full steering into the drift'),
  K('Drift', 'driftTurn', 'Drift turn rate', 1.12, 0.4, 2.5, 0.02, 'rad/s', 'How hard the path bends in a full drift'),
  K('Drift', 'driftCounter', 'Counter-steer range', 0.8, 0, 1.4, 0.05, '', 'How far steering out opens up the drift line'),
  K('Drift', 'driftResponse', 'Drift response', 4.2, 1, 12, 0.2, '1/s', 'How quickly the slide angle follows the stick'),
  K('Drift', 'driftDrag', 'Drift speed loss', 3, 0, 15, 0.5, 'm/s²', 'Speed bled while sliding (throttle fights it)'),
  K('Drift', 'driftExit', 'Drift exit snap', 4.5, 1, 12, 0.5, '1/s', 'How quickly grip returns when the drift ends'),
  K('Handbrake', 'handbrakeTurn', 'Handbrake turn', 2.9, 1, 5, 0.1, 'rad/s', 'Rotation with the handbrake at city speeds'),
  K('Handbrake', 'handbrakeDecel', 'Handbrake slow-down', 13, 0, 40, 1, 'm/s²', 'Speed lost with the handbrake'),
  K('Body', 'gravity', 'Gravity', 21, 9.8, 45, 0.5, 'm/s²', 'Higher = heavier, shorter jumps'),
  K('Body', 'springFreq', 'Suspension stiffness', 2.6, 1, 6, 0.1, 'Hz', 'Low = soft and floaty, high = go-kart'),
  K('Body', 'springDamp', 'Suspension damping', 0.62, 0.1, 1.5, 0.02, '', 'Under 0.5 keeps bouncing after bumps'),
  K('Body', 'bodyRoll', 'Body roll', 1, 0, 3, 0.1, 'x', 'Lean in corners'),
  K('Body', 'bodyPitch', 'Body pitch', 1, 0, 3, 0.1, 'x', 'Squat and dive'),
  K('Body', 'airSteer', 'Air steering', 0.9, 0, 3, 0.1, 'rad/s', 'Yaw control in the air'),
  K('Impacts', 'wallBounce', 'Wall bounce', 0.18, 0, 1, 0.02, '', 'Rebound off walls'),
  K('Impacts', 'wallScrub', 'Wall speed loss', 0.55, 0, 1, 0.05, '', 'Share of speed lost in a head-on hit. Glancing hits lose far less'),
  K('Impacts', 'wallAssist', 'Wall deflection', 0.75, 0, 1, 0.05, '', 'How much the car is turned along the wall for you'),
  K('Camera', 'camDist', 'Distance', 5.6, 3, 12, 0.1, 'm', 'Behind the car'),
  K('Camera', 'camHeight', 'Height', 1.75, 0.6, 5, 0.05, 'm', 'Above the ground'),
  K('Camera', 'camPitch', 'Look-ahead height', 1.0, 0, 3, 0.05, 'm', 'Height of the point the camera aims at'),
  K('Camera', 'camYawLag', 'Swing', 5.2, 1.5, 20, 0.1, '1/s', 'Lower = the car swings further across the screen'),
  K('Camera', 'camVelBlend', 'Follow travel, not nose', 0.6, 0, 1, 0.05, '', '1 = camera looks where the car is going, showing the drift angle'),
  K('Camera', 'fovBase', 'FOV at rest', 62, 40, 90, 1, '°', 'Vertical field of view, standing still'),
  K('Camera', 'fovSpeed', 'FOV gain with speed', 16, 0, 40, 1, '°', 'Added at top speed'),
  K('Camera', 'fovBoost', 'FOV gain with boost', 11, 0, 30, 1, '°', 'Added while boosting'),
  K('Camera', 'camPull', 'Boost pull-back', 0.9, 0, 4, 0.1, 'm', 'Camera falls back when accelerating hard'),
  K('Camera', 'shake', 'Shake', 1, 0, 3, 0.1, 'x', 'Speed rumble and impact shake'),
  K('Effects', 'blur', 'Speed blur', 1, 0, 2.5, 0.1, 'x', 'Radial blur at speed and in boost'),
  K('Effects', 'timeScale', 'Game speed', 1, 0.25, 1.5, 0.05, 'x', 'Whole simulation. Handy for slow-motion checks'),
  K('World', 'trafficDensity', 'Traffic', 1, 0, 3, 0.1, 'x', 'Number of cars around you'),
  K('World', 'trafficSpeed', 'Traffic speed', 1, 0.3, 2, 0.05, 'x', 'How fast traffic drives'),
] as const;

export type TuningKey = (typeof rows)[number]['key'];
export type Tuning = Record<TuningKey, number>;
export const TUNING_SCHEMA: readonly Knob[] = rows;

export const defaultTuning = (): Tuning => Object.fromEntries(rows.map(r => [r.key, r.def])) as Tuning;

/** Presets list only what differs from the defaults. */
export const PRESETS: { id: string; name: string; blurb: string; values: Partial<Tuning> }[] = [
  { id: 'paradise', name: 'Paradise', blurb: 'The default: heavy, planted, tap the brake to drift', values: {} },
  { id: 'loose', name: 'Loose', blurb: 'Big easy slides, Ridge Racer style', values: { driftEntry: 0.25, driftAngle: 0.82, driftTurn: 1.35, driftDrag: 1.5, driftResponse: 3.4, driftExit: 3, grip: 7.5, gripLimit: 38, camVelBlend: 0.75, camYawLag: 4.2 } },
  { id: 'grounded', name: 'Grounded', blurb: 'More weight, brake for corners, Forza Horizon style', values: { topSpeed: 62, boostSpeed: 80, accel: 14, boostAccel: 13, brake: 28, turnHigh: 0.46, turnResponse: 5.5, gripLimit: 30, slideKeep: 0.6, driftEntry: 0.75, driftAngle: 0.45, driftDrag: 6, bodyRoll: 1.6, bodyPitch: 1.6, springFreq: 2.0, gravity: 16, wallScrub: 0.75, fovSpeed: 11, fovBoost: 6 } },
];

/** Live object shared by every system. Mutated in place by the panel. */
export const T: Tuning = defaultTuning();
export function applyPreset(id: string) { Object.assign(T, defaultTuning(), PRESETS.find(p => p.id === id)?.values ?? {}); }
