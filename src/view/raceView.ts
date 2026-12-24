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

const column = (r: number) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 160, 24, 1, true).translate(0, 80, 0), beamMat()); m.renderOrder = 20; return m; };

export class RaceView {
  readonly group = new THREE.Group();
  private starts: { def: RaceDef; at: THREE.Group; beam: ReturnType<typeof column> }[];
  private finish = new THREE.Group(); private finishBeam = column(4); private posts: THREE.Mesh[] = []; private panels: THREE.Mesh[] = [];
  private pin = column(4); private hit: GroundHit = { y: 0, nx: 0, ny: 1, nz: 0, surface: Surface.Road };
  /** seconds until the marks are set on the ground again, which may only have been loaded since */ private wait = 0;

  constructor(races: readonly RaceDef[], private world: WorldSim) {
    const disc = new THREE.RingGeometry(6.2, 7, 48).rotateX(-Math.PI / 2), paint = new THREE.MeshBasicMaterial({ color: PAL.race, transparent: true, opacity: 0.9, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -6, polygonOffsetUnits: -6 });
    this.starts = races.map(def => {
      const at = new THREE.Group(), beam = column(3), ring = new THREE.Mesh(disc, paint); ring.position.y = 0.12; ring.renderOrder = 19;
      at.position.set(def.start.x, def.start.y, def.start.z); at.add(beam, ring); return { def, at, beam };
    });
    const steel = new THREE.MeshLambertMaterial({ color: 0x2a3036 }), post = new THREE.BoxGeometry(0.5, 8.4, 0.5).translate(0, 3.6, 0), panel = new THREE.PlaneGeometry(1, 1 / 8), chequer = new THREE.MeshBasicMaterial({ map: chequers() });
    for (let i = 0; i < 2; i++) {
      const p = new THREE.Mesh(post, steel), b = new THREE.Mesh(panel, chequer); p.castShadow = true; this.posts.push(p);
      // one face per side, so that the lettering reads right from both directions
      b.position.z = i ? -0.06 : 0.06; b.rotation.y = i * Math.PI; this.panels.push(b);
    }
    this.finish.add(...this.posts, ...this.panels, this.finishBeam);
    this.group.add(this.finish, this.pin, ...this.starts.map(s => s.at)); this.stand(races[0]);
  }

  private ground(x: number, y: number, z: number) { return this.world.groundAt(x, z, y + 1.5, this.hit) ? this.hit.y : y; }
  /** The arch stands across the road the finish lies on. */
  private stand(def: RaceDef) {
    const f = def.finish, r = this.world.nearestRoad(f.x, f.y, f.z, 40), w = Math.max(r ? this.world.graph.edges[r.edge].width + 2 : 16, 12), x = r?.x ?? f.x, z = r?.z ?? f.z;
    this.finish.position.set(x, this.ground(x, r?.y ?? f.y, z), z); this.finish.rotation.y = r?.yaw ?? 0;
    this.posts.forEach((p, i) => { p.position.x = (i ? 1 : -1) * (w / 2 + 0.3); }); for (const b of this.panels) { b.scale.setScalar(w); b.position.y = 6.6 + w / 16; }
  }

  update(frame: Frame) {
    const { phase, def, dest } = frame.race, free = phase === 'free', c = frame.car.pos;
    if ((this.wait -= frame.dt) <= 0) { this.wait = 1; if (!free) this.stand(def); for (const s of this.starts) s.at.position.y = this.ground(s.def.start.x, s.def.start.y, s.def.start.z); if (dest) this.pin.position.y = this.ground(dest.x, dest.y, dest.z); }
    // the column steps aside once you are there, so it never hides the road
    const fade = (x: number, z: number) => Math.min(1, Math.max(0, (Math.hypot(c.x - x, c.z - z) - 18) / 60)) * (0.85 + 0.15 * Math.sin(frame.time * 3));
    this.finish.visible = !free; this.finishBeam.material.uniforms.fade.value = fade(def.finish.x, def.finish.z);
    for (const s of this.starts) { s.at.visible = free; s.beam.material.uniforms.fade.value = fade(s.def.start.x, s.def.start.z); }
    this.pin.visible = !!dest; if (dest) { if (this.pin.position.x !== dest.x || this.pin.position.z !== dest.z) this.pin.position.set(dest.x, dest.y, dest.z); this.pin.material.uniforms.fade.value = fade(dest.x, dest.z); }
  }
}
