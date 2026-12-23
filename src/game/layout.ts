import type { RaceDef, StuntLayout } from '../contracts';
// Placeholder until the level pass places things on the real map.
export const SPAWN = { x: 0, y: 0, z: 0, yaw: 0 };
export const STUNTS: StuntLayout = { ramps: [], gates: [], billboards: [] };
export const RACE: RaceDef = { id: 'r1', name: 'Test', start: { x: 0, y: 0, z: 0, yaw: 0, label: 'Start' }, finish: { x: 480, y: 0, z: -480, radius: 14, label: 'Finish' }, gold: 60, silver: 75, bronze: 95 };
