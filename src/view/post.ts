import * as THREE from 'three';
import { CAR, type V3 } from '../contracts';

export interface PostParams { /** 0..1 speed blur (up to 2.5 when the slider is cranked) */ blur: number; /** 0..1 */ boost: number; /** 0..1 impact flash */ flash: number }

const TAPS = 9;

/**
 * Highlight half of Khronos Neutral: colours pass through untouched up to 0.76, so the picture matches PAL, and only
 * brighter values roll off towards white. The original also subtracts a toe, which turns dark asphalt blue-black.
 */
const TONE = /* glsl */`{
  float p = max(color.r, max(color.g, color.b)); if (p < .76) return color;
  float n = 1. - .0576 / (p - .52); return mix(color * (n / p), vec3(n), 1. - 1. / (.15 * (p - n) + 1.));
}`;
// the direct-to-canvas path goes through three's own hook for the same curve
THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace(
  /vec3 CustomToneMapping\( vec3 color \) \{ return color; \}/, 'vec3 CustomToneMapping( vec3 color ) { color *= toneMappingExposure; ' + TONE + ' }');

/**
 * Scene -> multisampled HDR target -> one full-screen pass: speed blur, fringe, vignette, flash, tone mapping, sRGB.
 */
export class Post {
  /** false = draw straight to the canvas, no blur or grading. For slow machines. */
  enabled = true;
  /** Where the car sits on screen (uv, centre xy + radius xy). Kept sharp. Updated by trackCar. */
  readonly carMask = new THREE.Vector4(0.5, 0.36, 0.17, 0.2);
  readonly target: THREE.WebGLRenderTarget;

  private readonly scene = new THREE.Scene();
  private readonly cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly size = new THREE.Vector2();
  private readonly u;

  constructor(private readonly renderer: THREE.WebGLRenderer) {
    // used by the direct path only; three skips tone mapping when drawing into a target
    renderer.toneMapping = THREE.CustomToneMapping; renderer.toneMappingExposure = 1; renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.target = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4, depthBuffer: true, stencilBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
    this.u = {
      tScene: { value: this.target.texture }, uBlur: { value: 0 }, uBoost: { value: 0 }, uFlash: { value: 0 }, uAspect: { value: 1.78 }, uCar: { value: this.carMask }, uExposure: { value: 1 },
    };
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    const m = new THREE.Mesh(g, new THREE.ShaderMaterial({
      depthTest: false, depthWrite: false, toneMapped: false, uniforms: this.u,
      vertexShader: 'varying vec2 vUv; void main() { vUv = position.xy * .5 + .5; gl_Position = vec4(position.xy, 0., 1.); }',
      fragmentShader: /* glsl */`
uniform sampler2D tScene; uniform float uBlur, uBoost, uFlash, uAspect, uExposure; uniform vec4 uCar; varying vec2 vUv;
float carMask(vec2 p) { vec2 d = (p - uCar.xy) / uCar.zw; return 1. - smoothstep(.72, 1.25, length(d)); }
vec3 tone(vec3 color) ${TONE}
void main() {
  // the picture streams out of a point just above the middle: the horizon, where the road goes
  vec2 dir = vUv - vec2(.5, .54); float r = length(dir * vec2(uAspect, 1.)) / length(vec2(uAspect, 1.) * .5);
  float keep = carMask(vUv), amount = (.012 + .09 * r) * smoothstep(.16, .95, r) * uBlur * (1. - keep);
  float fringe = uBoost * .0055 * smoothstep(.3, 1.1, r) * (1. - keep); vec3 col;
  if (amount > .0012) {
    // interleaved gradient noise hides the taps without swimming
    float j = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715)))); vec3 sum = vec3(0.), wt = vec3(0.);
    for (int i = 0; i < ${TAPS}; i++) {
      float t = (float(i) + j) / ${TAPS}.; vec2 p = vUv - dir * (t * amount * 2. + fringe);
      // taps that land on the car are dropped, or its paint would smear across the road
      float w = 1.0001 - carMask(p), k = (t - .5) * 1.3 * min(uBoost, 1.); vec3 cw = w * vec3(1. - k, 1., 1. + k);
      sum += min(texture2D(tScene, p).rgb, 6.) * cw; wt += cw;
    }
    col = sum / wt;
  } else if (fringe > .0003) col = vec3(texture2D(tScene, vUv + dir * fringe).r, texture2D(tScene, vUv).g, texture2D(tScene, vUv - dir * fringe).b);
  else col = texture2D(tScene, vUv).rgb;

  float vig = smoothstep(.35, 1.15, r); col *= 1. - vig * vig * (.14 + .3 * uBoost);
  col += vec3(.002, .008, .016) * uBoost * vig;
  col = mix(col, vec3(1.25, 1.2, 1.12), clamp(uFlash, 0., 1.) * (.42 + .3 * r));
  gl_FragColor = vec4(tone(col * uExposure), 1.);
  #include <colorspace_fragment>
}`,
    }));
    m.frustumCulled = false; this.scene.add(m);
  }

  /** CSS pixels; the renderer's pixel ratio is applied here. */
  setSize(w: number, h: number): void {
    const pr = this.renderer.getPixelRatio(); this.target.setSize(Math.max(1, Math.floor(w * pr)), Math.max(1, Math.floor(h * pr))); this.u.uAspect.value = w / Math.max(1, h);
  }

  /** Optional but recommended: call before render so the sharp area follows the car as it swings across the screen. */
  trackCar(pos: V3, camera: THREE.PerspectiveCamera): void {
    V.set(pos.x, pos.y + 0.62, pos.z).applyMatrix4(camera.matrixWorldInverse); const d = -V.z; if (d < 1) return;
    V.applyMatrix4(camera.projectionMatrix); const s = camera.projectionMatrix.elements[5] / d / 2;
    this.carMask.set(V.x * 0.5 + 0.5, V.y * 0.5 + 0.5, s * CAR.halfLength * 0.72 / camera.aspect, s * 1.25);
  }

  render(scene: THREE.Scene, camera: THREE.Camera, p: PostParams): void {
    const r = this.renderer;
    if (!this.enabled) { r.setRenderTarget(null); r.render(scene, camera); return; }
    r.getDrawingBufferSize(this.size); if (this.target.width < 8) { this.target.setSize(this.size.x, this.size.y); this.u.uAspect.value = this.size.x / this.size.y; }
    this.u.uBlur.value = Math.min(2.5, Math.max(0, p.blur)); this.u.uBoost.value = Math.min(1, Math.max(0, p.boost)); this.u.uFlash.value = p.flash; this.u.uExposure.value = r.toneMappingExposure;
    r.setRenderTarget(this.target); r.render(scene, camera); r.setRenderTarget(null); r.render(this.scene, this.cam);
  }

  dispose(): void { this.target.dispose(); }
}
const V = new THREE.Vector3();
