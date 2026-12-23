/** Start and finish of the race in the world: a light column to aim for from far away and a chequered arch on the road. */
import * as THREE from 'three';
import { Surface, type Frame, type GroundHit, type RaceDef, type WorldSim } from '../contracts';
import { PAL } from './palette';

const beamMat = () => new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, fog: false,
  uniforms: { color: { value: new THREE.Color(PAL.race) }, fade: { value: 1 } },
  vertexShader: 'varying float h; void main(){ h = uv.y; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: 'uniform vec3 color; uniform float fade; varying float h; void main(){ gl_FragColor = vec4(color, fade * 0.55 * pow(1.0 - h, 1.6)); }',
});

function chequers(): THREE.CanvasTexture {
  const c = document.createElement('canvas'); c.width = 512; c.height = 64; const g = c.getContext('2d')!;
  for (let i = 0; i < 32; i++) for (let j = 0; j < 4; j++) { g.fillStyle = (i + j) % 2 ? '#15191e' : '#f6f4ee'; g.fillRect(i * 16, j * 16, 16, 16); }
  g.fillStyle = '#12b5cb'; g.fillRect(156, 0, 200, 64); g.fillStyle = '#fff'; g.font = '800 46px "Barlow Condensed", "Arial Narrow", sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('FINISH', 256, 35);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}

export class RaceView {
  readonly group = new THREE.Group();
  private start = new THREE.Group(); private finish = new THREE.Group();
  private startBeam: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>; private finishBeam: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>;

  constructor(private def: RaceDef, world: WorldSim) {
    const hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };
    const ground = (x: number, y: number, z: number) => (world.groundAt(x, z, y + 1.5, hit) ? hit.y : y);
    const column = (r: number) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 160, 24, 1, true).translate(0, 80, 0), beamMat()); m.renderOrder = 20; return m; };
    this.startBeam = column(3); this.finishBeam = column(4);
    const ring = new THREE.Mesh(new THREE.RingGeometry(6.2, 7, 48).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: PAL.race, transparent: true, opacity: 0.9, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -6, polygonOffsetUnits: -6 }));
    ring.position.y = 0.12; ring.renderOrder = 19;
    const { start: s, finish: f } = def;
    this.start.position.set(s.x, ground(s.x, s.y, s.z), s.z); this.start.add(this.startBeam, ring);

    // the arch stands across the road the finish lies on
    const r = world.nearestRoad(f.x, f.y, f.z, 40), yaw = r?.yaw ?? 0, w = Math.max(r ? world.graph.edges[r.edge].width + 2 : 16, 12);
    const x = r?.x ?? f.x, z = r?.z ?? f.z;
    this.finish.position.set(x, ground(x, f.y, z), z); this.finish.rotation.y = yaw;
    const steel = new THREE.MeshLambertMaterial({ color: 0x2a3036 }), post = new THREE.BoxGeometry(0.5, 8.4, 0.5).translate(0, 3.6, 0), panel = new THREE.PlaneGeometry(w, w / 8), tex = chequers();
    for (const side of [-1, 1]) { const p = new THREE.Mesh(post, steel); p.position.x = side * (w / 2 + 0.3); p.castShadow = true; this.finish.add(p); }
    // one face per side, so that the lettering reads right from both directions
    for (const turn of [0, Math.PI]) { const p = new THREE.Mesh(panel, new THREE.MeshBasicMaterial({ map: tex })); p.position.set(0, 6.6 + w / 16, turn ? -0.06 : 0.06); p.rotation.y = turn; this.finish.add(p); }
    this.finish.add(this.finishBeam);
    this.group.add(this.start, this.finish);
  }

  update(frame: Frame) {
    const p = frame.race.phase, { start, finish } = this.def, c = frame.car.pos;
    this.start.visible = p === 'free'; this.finish.visible = p !== 'free';
    // the column steps aside once you are there, so it never hides the road
    const near = (x: number, z: number) => Math.min(1, Math.max(0, (Math.hypot(c.x - x, c.z - z) - 18) / 60)) * (0.85 + 0.15 * Math.sin(frame.time * 3));
    this.startBeam.material.uniforms.fade.value = near(start.x, start.z); this.finishBeam.material.uniforms.fade.value = near(finish.x, finish.z);
  }
}
