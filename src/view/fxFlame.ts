import * as THREE from 'three';
import { PAL } from './palette';
import { EXHAUST, TAIL_LAMP } from './fxCarMesh';
import { FXU, OUT_ADD } from './fxParticles';

/** Boost jets: nested additive cones per exhaust, soft at grazing angles, plus camera-facing glows. One draw each. */
export class Flames {
  readonly group = new THREE.Group();
  private readonly u = { uTime: FXU.uTime, uPower: { value: 0 }, uIgnite: { value: 0 }, uColor: { value: new THREE.Color(PAL.boost) }, uBrake: { value: 0 } };
  private readonly jets: THREE.Mesh; private readonly glow: THREE.Mesh;

  constructor() {
    // ── jets ── position = (cos, sin, v along the jet), info = (layer 0..2, which side)
    const pos: number[] = [], info: number[] = [], idx: number[] = [], SEG = 14, ROWS = 12;
    for (const side of [-1, 1]) for (let layer = 0; layer < 3; layer++) {
      const b = pos.length / 3;
      for (let r = 0; r <= ROWS; r++) for (let s = 0; s <= SEG; s++) { const a = s / SEG * Math.PI * 2; pos.push(Math.cos(a), Math.sin(a), r / ROWS); info.push(layer, side); }
      for (let r = 0; r < ROWS; r++) for (let s = 0; s < SEG; s++) { const k = b + r * (SEG + 1) + s; idx.push(k, k + 1, k + SEG + 1, k + 1, k + SEG + 2, k + SEG + 1); }
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('info', new THREE.Float32BufferAttribute(info, 2)); g.setIndex(idx);
    this.jets = new THREE.Mesh(g, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, uniforms: this.u,
      vertexShader: /* glsl */`
attribute vec2 info; uniform float uTime, uPower, uIgnite; varying vec3 vN, vV; varying float vT, vL;
float R(float v, float r) { return r * (.62 + 1.1 * v * (1. - v)) * pow(max(1. - v, 0.), .75); }
void main() {
  float l = info.x, v = position.z, sd = info.y * 3.7 + l;
  float flick = .86 + .1 * sin(uTime * 71. + sd) + .08 * sin(uTime * 113. + sd * 2.);
  float len = (l < .5 ? 2.2 : l < 1.5 ? 1.5 : .8) * uPower * flick * (1. + uIgnite * .8), r = (l < .5 ? .19 : l < 1.5 ? .125 : .07) * (.6 + .4 * uPower) * (1. + uIgnite * .9);
  float rad = R(v, r), dr = (R(v + .02, r) - rad) / (.02 * len);
  vec2 wob = vec2(sin(uTime * 47. + v * 7. + sd), cos(uTime * 39. + v * 8. + sd)) * .035 * v * v;
  vec3 p = vec3(info.y * ${EXHAUST[0]} + position.x * rad * 1.15 + wob.x, ${EXHAUST[1]} + position.y * rad + wob.y + v * v * len * .05, ${EXHAUST[2] - 0.05} + v * len);
  vec4 mv = modelViewMatrix * vec4(p, 1.); vN = normalize(normalMatrix * vec3(position.xy, -dr)); vV = -mv.xyz; vT = v; vL = l;
  gl_Position = projectionMatrix * mv;
}`,
      fragmentShader: /* glsl */`
uniform float uTime, uPower, uIgnite; uniform vec3 uColor; varying vec3 vN, vV; varying float vT, vL;
void main() {
  float face = abs(dot(normalize(vN), normalize(vV))), soft = pow(face, vL < .5 ? 2.1 : 1.2);
  float diamonds = vL < 1.5 ? 1. + .45 * cos(vT * 24. - uTime * 30.) * (1. - vT) : 1.;
  vec3 c = vL < .5 ? uColor * vec3(.35, .8, 1.6) * .8 : vL < 1.5 ? uColor * 1.7 : vec3(2.6, 3.2, 3.6);
  gl_FragColor = vec4(c * soft * diamonds * pow(1. - vT, 1.3) * smoothstep(0., .04, vT) * min(uPower * 1.5, 1.) * (1. + uIgnite), 1.);
  ${OUT_ADD}
}`,
    }));
    // ── glows ── centre + which: 0 exhaust, 1 tail lamp, 2 flat light pool on the road behind the car
    const c: number[] = [], gi: number[] = []; let k = 0;
    const add = (x: number, y: number, z: number, kind: number) => { for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { c.push(a, b, kind); (centre.push(x, y, z)); } gi.push(k, k + 1, k + 2, k, k + 2, k + 3); k += 4; };
    const centre: number[] = [];
    for (const s of [-1, 1]) { add(s * EXHAUST[0], EXHAUST[1], EXHAUST[2] + 0.12, 0); add(s * TAIL_LAMP[0], TAIL_LAMP[1], TAIL_LAMP[2] + 0.05, 1); }
    add(0, 0.05, EXHAUST[2] + 0.6, 2);
    const gg = new THREE.BufferGeometry(); gg.setAttribute('position', new THREE.Float32BufferAttribute(c, 3)); gg.setAttribute('centre', new THREE.Float32BufferAttribute(centre, 3)); gg.setIndex(gi);
    this.glow = new THREE.Mesh(gg, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, uniforms: this.u,
      vertexShader: /* glsl */`
attribute vec3 centre; uniform float uTime, uPower, uIgnite, uBrake; uniform vec3 uColor; varying vec2 vQ; varying vec3 vC; varying float vCore;
void main() {
  float kind = position.z; vCore = kind > 1.5 ? 0. : 1.6; float fl = .9 + .1 * sin(uTime * 83. + centre.x * 9.); vQ = position.xy; vec4 mv;
  if (kind > 1.5) { mv = modelViewMatrix * vec4(centre + vec3(position.x * 1.9, 0., position.y * 2.8), 1.); vC = uColor * .26 * uPower * fl * (1. + uIgnite); }
  else {
    mv = modelViewMatrix * vec4(centre, 1.); float behind = smoothstep(-.1, .5, dot(normalize(normalMatrix * vec3(0., 0., 1.)), normalize(-mv.xyz)));
    if (kind > .5) { vC = vec3(1.1, .07, .04) * uBrake * .62 * behind; mv.xy += position.xy * vec2(.62, .4); }
    else { vC = (uColor + .12) * (.75 + uIgnite * 1.4) * uPower * fl * behind; mv.xy += position.xy * (.42 + .5 * uIgnite) * (.7 + .3 * uPower); }
    mv.xyz *= 1. - .12 / max(length(mv.xyz), .2);                // nudge towards the eye so the bodywork does not cut it
  }
  gl_Position = projectionMatrix * mv;
}`,
      fragmentShader: /* glsl */`
varying vec2 vQ; varying vec3 vC; varying float vCore;
void main() { float d = max(1. - length(vQ), 0.); gl_FragColor = vec4(vC * (d * d * .8 + pow(d, 6.) * vCore), 1.);
  ${OUT_ADD}
}`,
    }));
    for (const m of [this.jets, this.glow]) { m.frustumCulled = false; m.renderOrder = 22; this.group.add(m); }
  }

  /** power 0..1 jet length, ignite 0..1 extra burst, brake 0..1 */
  update(power: number, ignite: number, brake: number): void {
    this.u.uPower.value = power; this.u.uIgnite.value = ignite; this.u.uBrake.value = brake;
    this.jets.visible = power > 0.01; this.glow.visible = power > 0.01 || brake > 0.01;
  }
}
