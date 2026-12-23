import * as THREE from 'three';
import { CAR, type Frame } from '../contracts';
import { clamp, damp } from '../core/math';
import { buildCar } from './fxCarMesh';
import { contactShadowTexture, reflectionTexture } from './fxTextures';

/** The player's car. Greybox, but with real wheels, lamps and a contact shadow so its motion is easy to read. */
export class CarView {
  readonly group = new THREE.Group();
  readonly tris: number;

  private readonly body = new THREE.Group();
  private readonly wheels: THREE.InstancedMesh;
  private readonly wheelsBlur: THREE.InstancedMesh;
  private readonly shadow: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private readonly run: THREE.MeshBasicMaterial;
  private readonly brakeMat: THREE.MeshBasicMaterial;
  private brakeGlow = 0;

  constructor() {
    const parts = buildCar(); this.tris = parts.tris;
    const envMap = reflectionTexture();
    const paint = new THREE.MeshStandardMaterial({ color: 0xdcbcae, vertexColors: true, roughness: 0.34, metalness: 0.0, envMap, envMapIntensity: 0.4 });
    const trim = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, metalness: 0.1, envMap, envMapIntensity: 0.5, side: THREE.DoubleSide });
    const glass = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.08, metalness: 0.0, envMap, envMapIntensity: 1.3 });
    this.run = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.brakeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const head = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.5, 1.45, 1.3) });
    const add = (g: THREE.BufferGeometry, m: THREE.Material, cast: boolean) => { const o = new THREE.Mesh(g, m); o.castShadow = cast; o.frustumCulled = false; this.body.add(o); return o; };
    add(parts.paint, paint, true); add(parts.trim, trim, true); add(parts.glass, glass, true);
    add(parts.runLamps, this.run, false); add(parts.brakeLamps, this.brakeMat, false); add(parts.headLamps, head, false);

    // Own materials: three re-derives the shader key each time one material goes from a plain to an instanced mesh and back.
    const rubber = trim.clone(), depth = new THREE.MeshDepthMaterial();
    const inst = (g: THREE.BufferGeometry) => {
      const o = new THREE.InstancedMesh(g, rubber, 4); o.customDepthMaterial = depth; o.instanceMatrix.setUsage(THREE.DynamicDrawUsage); o.castShadow = true; o.frustumCulled = false; this.body.add(o); return o;
    };
    this.wheels = inst(parts.wheel); this.wheelsBlur = inst(parts.wheelBlur);   // both visible until the first update, so both get warmed up

    this.shadow = new THREE.Mesh(new THREE.PlaneGeometry(CAR.halfWidth * 3, CAR.halfLength * 3).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ map: contactShadowTexture(), color: 0x08090c, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -6, polygonOffsetUnits: -6 }));
    this.shadow.frustumCulled = false; this.shadow.renderOrder = 2;
    this.group.add(this.body, this.shadow);
  }

  update(frame: Frame): void {
    const c = frame.car, dt = frame.dt;
    this.body.position.set(c.pos.x, c.pos.y, c.pos.z);
    this.body.quaternion.set(c.quat.x, c.quat.y, c.quat.z, c.quat.w);

    // ── wheels ──
    let ground = 0; const spinRate = Math.abs(c.forwardSpeed) / CAR.wheelRadius;
    const blur = spinRate > 75; this.wheels.visible = !blur; this.wheelsBlur.visible = blur;
    const mesh = blur ? this.wheelsBlur : this.wheels;
    for (let i = 0; i < 4; i++) {
      const w = c.wheels[i], left = i % 2 === 0, rear = i > 1;
      ground += w.y / 4;
      // tucked in a touch so tyres sit inside the arches; rears are wider
      E.set(0, w.steer, 0); Q.setFromEuler(E); Q2.setFromAxisAngle(X, -w.spin); Q.multiply(Q2); if (left) Q.multiply(FLIP);
      P.set((left ? -1 : 1) * (CAR.track / 2 - (rear ? 0.0 : 0.03)), CAR.wheelRadius + clamp(w.comp, -0.16, 0.1), (rear ? 1 : -1) * CAR.wheelBase / 2);
      S.set(rear ? 1.12 : 0.92, 1, 1);
      mesh.setMatrixAt(i, M.compose(P, Q, S));
    }
    mesh.instanceMatrix.needsUpdate = true;

    // ── lamps ── quick attack, slower release, like a filament
    const on = c.brake > 0.05 ? 1 : 0; this.brakeGlow = damp(this.brakeGlow, on, on ? 45 : 14, dt);
    const g = this.brakeGlow; this.run.color.setRGB(0.42 + g * 1.7, 0.02 + g * 0.07, 0.018 + g * 0.03); this.brakeMat.color.setRGB(0.09 + g * 2, 0.012 + g * 0.08, 0.012 + g * 0.04);

    // ── contact shadow ── lies on the road under the car, not on the body. Wheels report the ground height even in the air.
    const sh = this.shadow, lift = clamp((c.pos.y - ground) / 3.5, 0, 1); sh.visible = lift < 0.99;
    if (sh.visible) {
      sh.material.opacity = 0.78 * (1 - lift) * (1 - lift); sh.scale.setScalar(1 + lift * 0.5);
      const [fl, fr, rl, rr] = c.wheels;
      F.set(fl.x + fr.x - rl.x - rr.x, fl.y + fr.y - rl.y - rr.y, fl.z + fr.z - rl.z - rr.z); R.set(fr.x + rr.x - fl.x - rl.x, fr.y + rr.y - fl.y - rl.y, fr.z + rr.z - fl.z - rl.z);
      // a wheel hanging over a drop would tip the blob on its side, so keep the last sane plane then
      if (F.lengthSq() > 1 && R.lengthSq() > 1 && Math.abs(F.y) < 3 && Math.abs(R.y) < 1.8) {
        F.normalize(); N.crossVectors(R.normalize(), F).normalize(); R.crossVectors(F, N); M.makeBasis(R, N, F.negate()); sh.quaternion.setFromRotationMatrix(M);
      }
      sh.position.set(c.pos.x, ground + 0.025, c.pos.z);
    }
  }
}

const X = new THREE.Vector3(1, 0, 0), FLIP = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI);
const P = new THREE.Vector3(), S = new THREE.Vector3(), F = new THREE.Vector3(), R = new THREE.Vector3(), N = new THREE.Vector3();
const Q = new THREE.Quaternion(), Q2 = new THREE.Quaternion(), M = new THREE.Matrix4(), E = new THREE.Euler();
