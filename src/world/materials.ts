/**
 * The three materials of the city. Detail is computed from world position in the shader, so geometry stays
 * tiny and there are no UVs. Every pattern fades to its average before it gets smaller than a pixel.
 */
import * as THREE from 'three';
import { mulberry32 } from '../core/math';
import { PAL } from '../view/palette';

/** Direction towards the sun: late afternoon, west-south-west. */
export const SUN_DIR = new THREE.Vector3(-0.68, 0.6, 0.42).normalize();
/** Radius around the shadow centre where the real shadow map hands over to the baked shadow field. */
export const SHADOW_RADIUS = 120;

/** Style codes for the ground material (alpha byte of aCol). */
export const enum G { Terrain = 0, Water = 1, Parking = 2, Path = 3, Sidewalk = 4, Road = 5, Highway = 6, Paint = 7 }
/** Style codes for the structure material. */
export const enum S { Plain = 0, Office = 1, House = 2, Industrial = 3, Roof = 4, Barrier = 5, Leaf = 6 }

export const uniforms = {
  uNoise: { value: null as THREE.Texture | null },
  uField: { value: null as THREE.Texture | null },          // R: height below which the sun is blocked, G: blurred skyline
  uFieldRect: { value: new THREE.Vector4(0, 0, 1, 1) },     // x0, z0, 1/width, 1/depth
  uFieldCell: { value: 3 },
  uShadowCentre: { value: new THREE.Vector3() },
  uTime: { value: 0 },
  uSunDir: { value: SUN_DIR },
  uSky: { value: new THREE.Color(PAL.sky) },
  uHorizon: { value: new THREE.Color(PAL.horizon) },
  uSunCol: { value: new THREE.Color(PAL.sun) },
};

const VERT_PARS = /* glsl */`
attribute vec4 aCol;
varying vec3 vWp; varying vec3 vWn; varying vec3 vCol; flat varying int vStyle;
#ifdef HAS_BASE
attribute float aBase; varying float vBase;
#endif
`;
const VERT_MAIN = /* glsl */`
#include <project_vertex>
{
  vec4 wp = vec4(transformed, 1.0); vec3 wn = objectNormal;
  vec3 tint = aCol.rgb;
  #ifdef USE_INSTANCING
    wp = instanceMatrix * wp; wn = mat3(instanceMatrix) * wn;
    float h = fract(sin(dot(instanceMatrix[3].xz, vec2(12.9898, 78.233))) * 43758.5453);
    if (int(aCol.a * 255.0 + 0.5) == 6) tint *= 0.86 + 0.24 * h;
  #endif
  vWp = wp.xyz; vWn = normalize(wn);
  vCol = pow(tint, vec3(2.2));
  vStyle = int(aCol.a * 255.0 + 0.5);
  #ifdef HAS_BASE
    vBase = aBase;
  #endif
}
`;

const FRAG_PARS = /* glsl */`
varying vec3 vWp; varying vec3 vWn; varying vec3 vCol; flat varying int vStyle;
#ifdef HAS_BASE
varying float vBase;
#endif
uniform sampler2D uNoise, uField; uniform vec4 uFieldRect; uniform float uFieldCell, uTime;
uniform vec3 uShadowCentre, uSunDir, uSky, uHorizon, uSunCol;
float grFarLit; float grSky;
/** 1 on lines every period metres, 0 between, fading out when too fine to draw. */
float gridLine(vec2 p, float period, float halfW) {
  vec2 fw = max(fwidth(p), 1e-4), d = (0.5 - abs(fract(p / period) - 0.5)) * period;
  vec2 l = (1.0 - smoothstep(vec2(halfW), vec2(halfW) + fw, d)) * (1.0 - smoothstep(period * 0.12, period * 0.4, fw));
  return max(l.x, l.y);
}
/** Coverage of the interval a..b within a repeating unit cell, box filtered over fw and converging on b-a. */
float bandAA(float v, float a, float b, float fw) {
  float f = fract(v), e = max(fw * 0.5, 1e-4);
  float c = smoothstep(a - e, a + e, f) - smoothstep(b - e, b + e, f);
  return mix(c, b - a, smoothstep(0.35, 0.8, fw));
}
`;
/** Runs after the shadow map code is available. */
const SHADOW_FN = /* glsl */`
#include <shadowmap_pars_fragment>
#if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
#if defined( SHADOWMAP_TYPE_PCF )
#define GR_SHADOW_SAMPLER sampler2DShadow
#else
#define GR_SHADOW_SAMPLER sampler2D
#endif
float grShadow( GR_SHADOW_SAMPLER m, vec2 size, float intensity, float bias, float radius, vec4 c ) {
  float w = smoothstep(${(SHADOW_RADIUS * 0.8).toFixed(1)}, ${(SHADOW_RADIUS * 0.97).toFixed(1)}, distance(vWp, uShadowCentre));
  if (w >= 1.0) return grFarLit;
  return mix(getShadow(m, size, intensity, bias, radius, c), grFarLit, w);
}
#endif
`;
const FIELD = /* glsl */`
{
  // Sampled one cell out from walls, so that a facade does not shade itself.
  vec2 f = texture2D(uField, (vWp.xz + vWn.xz * uFieldCell - uFieldRect.xy) * uFieldRect.zw).rg;
  grFarLit = smoothstep(-0.7, 0.7, vWp.y - f.r);
  grSky = 1.0 - 0.5 * smoothstep(0.0, 26.0, f.g - vWp.y);
}
`;

const GROUND_FRAG = /* glsl */`
#include <color_fragment>
${FIELD}
{
  vec3 c = vCol; vec2 p = vWp.xz;
  vec4 fine = texture2D(uNoise, p / 13.0), mid = texture2D(uNoise, p.yx / 47.0), wide = texture2D(uNoise, p / 310.0);
  if (vStyle == ${G.Road} || vStyle == ${G.Highway}) {
    // Speckle for the road right in front, repair patches and stains for the middle distance.
    c *= 0.72 + 0.3 * fine.r + 0.16 * mid.g + 0.3 * (mid.b - 0.5) + 0.14 * wide.g;
    c *= 1.0 - 0.35 * mid.a;
  } else if (vStyle == ${G.Paint}) {
    c *= 0.82 + 0.3 * fine.g;
    c = mix(c, vec3(0.16), 0.75 * smoothstep(260.0, 800.0, length(vViewPosition)));
  } else if (vStyle == ${G.Sidewalk}) {
    c *= 0.86 + 0.16 * fine.r + 0.1 * mid.g;
    c *= 1.0 - 0.2 * gridLine(p, 1.8, 0.025);
  } else if (vStyle == ${G.Parking}) {
    c *= 0.76 + 0.24 * fine.r + 0.2 * mid.g + 0.16 * (mid.b - 0.5);
    c *= 1.0 + 0.2 * gridLine(p, 6.0, 0.05);
  } else if (vStyle == ${G.Path}) {
    c *= 0.84 + 0.2 * fine.r + 0.1 * mid.g;
  } else if (vStyle == ${G.Terrain}) {
    c *= 0.66 + 0.28 * fine.g + 0.26 * mid.g + 0.18 * wide.g;
    c *= 1.0 - 0.1 * gridLine(p, 12.0, 0.06);
  }
  diffuseColor.rgb = c;
}
`;
const WATER = /* glsl */`
#include <emissivemap_fragment>
if (vStyle == ${G.Water}) {
  vec2 p = vWp.xz;
  vec2 r = texture2D(uNoise, p / 31.0 + uTime * vec2(0.012, 0.02)).rg + texture2D(uNoise, p.yx / 17.0 - uTime * vec2(0.021, 0.013)).gr - 1.0;
  vec3 v = normalize(cameraPosition - vWp), n = normalize(vec3(r.x * 0.16, 1.0, r.y * 0.16));
  float fres = 0.05 + 0.75 * pow(1.0 - max(dot(v, n), 0.0), 4.0);
  vec3 refl = reflect(-v, n);
  diffuseColor.rgb *= (0.8 + 0.4 * r.x) * (1.0 - fres);
  totalEmissiveRadiance += mix(uHorizon, uSky * 0.8, smoothstep(0.0, 0.5, refl.y)) * fres * 0.8
    + uSunCol * pow(max(dot(refl, uSunDir), 0.0), 220.0) * 2.0 * grFarLit;
}
`;

const STRUCT_FRAG = /* glsl */`
#include <color_fragment>
${FIELD}
{
  vec3 c = vCol; float h = vWp.y - vBase, t = dot(vWp.xz, vec2(-vWn.z, vWn.x));
  float grain = texture2D(uNoise, (abs(vWn.y) > 0.5 ? vWp.xz : vec2(t, vWp.y)) / 23.0).g;
  c *= 0.9 + 0.2 * grain;
  if (vStyle == ${S.Office}) {
    // Shop fronts at street level, then storeys: a stable ruler for both speed and scale.
    float ft = fwidth(t), fh = fwidth(h);
    float shop = bandAA(t / 6.0, 0.08, 0.92, ft / 6.0) * smoothstep(0.7, 0.8, h) * (1.0 - smoothstep(3.7, 3.8, h));
    float up = bandAA(t / 3.2, 0.2, 0.8, ft / 3.2) * bandAA((h - 4.6) / 3.8, 0.22, 0.78, fh / 3.8) * smoothstep(4.5, 4.7, h);
    c = mix(c, c * vec3(0.42, 0.47, 0.54), shop * 0.75 + up * 0.55);
  } else if (vStyle == ${S.House}) {
    float ft = fwidth(t), fh = fwidth(h);
    float win = bandAA(t / 3.6, 0.32, 0.68, ft / 3.6) * bandAA((h - 0.9) / 3.0, 0.25, 0.72, fh / 3.0) * step(0.9, h);
    c = mix(c, c * vec3(0.45, 0.48, 0.54), win * 0.6);
  } else if (vStyle == ${S.Industrial}) {
    c *= 1.0 - 0.2 * bandAA(t / 6.0, 0.0, 0.03, fwidth(t) / 6.0);
    c *= 1.0 - 0.12 * bandAA(h / 5.0, 0.0, 0.5, fwidth(h) / 5.0);
  } else if (vStyle == ${S.Barrier}) {
    c *= 1.0 - 0.4 * bandAA(t / 4.0, 0.0, 0.018, fwidth(t) / 4.0);
    c *= 1.0 - 0.1 * bandAA(t / 8.0, 0.0, 0.5, fwidth(t) / 8.0);
  }
  if (vStyle >= ${S.Office} && vStyle <= ${S.Industrial}) c *= mix(0.7, 1.0, smoothstep(-0.5, 5.0, h));
  diffuseColor.rgb = c;
}
`;

const LIGHTS = THREE.ShaderChunk.lights_fragment_begin.replace('getShadow( directionalShadowMap[ i ]', 'grShadow( directionalShadowMap[ i ]');
if (!LIGHTS.includes('grShadow(')) console.warn('world materials: three.js changed its light chunk, far shadows are off');
const AO = /* glsl */`
#include <aomap_fragment>
reflectedLight.indirectDiffuse *= grSky;
`;

function patch(mat: THREE.MeshLambertMaterial, key: string, colour: string, extra?: string) {
  mat.onBeforeCompile = s => {
    Object.assign(s.uniforms, uniforms);
    s.vertexShader = VERT_PARS + s.vertexShader.replace('#include <project_vertex>', VERT_MAIN);
    s.fragmentShader = s.fragmentShader.replace('void main() {', FRAG_PARS + 'void main() {')
      .replace('#include <color_fragment>', colour).replace('#include <lights_fragment_begin>', LIGHTS).replace('#include <aomap_fragment>', AO);
    // grShadow needs the varyings, so the shadow functions move below them.
    s.fragmentShader = s.fragmentShader.replace('#include <shadowmap_pars_fragment>', '').replace('void main() {', SHADOW_FN + 'void main() {');
    if (extra) s.fragmentShader = s.fragmentShader.replace('#include <emissivemap_fragment>', extra);
  };
  mat.customProgramCacheKey = () => key;
  return mat;
}

const ground = (offset: number, depthWrite: boolean) => patch(new THREE.MeshLambertMaterial({
  shadowSide: THREE.FrontSide, depthWrite, polygonOffset: offset !== 0, polygonOffsetFactor: -offset, polygonOffsetUnits: -offset * 4,
}), 'gr-ground', GROUND_FRAG, WATER);

/**
 * Coplanar layers never fight: drapes leave no depth behind, so each one is only ever compared with the terrain
 * it lies on, and among themselves the index order decides. Decks beat drapes where a bridge meets the ground.
 */
const structure = () => Object.assign(patch(new THREE.MeshLambertMaterial({ shadowSide: THREE.FrontSide }), 'gr-structure', STRUCT_FRAG), { defines: { HAS_BASE: '' } });
export const makeMaterials = () => ({
  terrain: ground(0, true),
  drape: ground(1, false),
  deck: ground(2, true),
  deckPaint: ground(3, false),
  // Sun-facing sides cast: with three's default (back faces) light leaks in along the foot of every shaded wall.
  structure: structure(),
  // Instanced things get their own: three re-derives the shader key whenever one material switches between the two kinds.
  prop: structure(), propDepth: new THREE.MeshDepthMaterial(),
});
export type Materials = ReturnType<typeof makeMaterials>;

/** Tiling noise. R: speckle, G: clouds, B: rectangular patches, A: cracks and seams. */
export function makeNoise(): THREE.DataTexture {
  const N = 512, px = new Uint8Array(N * N * 4), cloud = new Float32Array(N * N), r = mulberry32(7);
  for (let oct = 8, amp = 0.5; oct <= 64; oct *= 2, amp *= 0.62) {
    const lat = Float32Array.from({ length: oct * oct }, r), step = N / oct;
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const u = x / step, v = y / step, i = u | 0, j = v | 0, i1 = (i + 1) % oct, j1 = (j + 1) % oct;
      let fx = u - i, fy = v - j; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
      const a = lat[j * oct + i], b = lat[j * oct + i1], c = lat[j1 * oct + i], d = lat[j1 * oct + i1];
      cloud[y * N + x] += amp * (a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy - 0.5);
    }
  }
  for (let k = 0; k < N * N; k++) {
    px[k * 4] = 255 * Math.min(1, Math.max(0, 0.5 + (r() - 0.5) * 0.75 + cloud[k] * 0.4));
    px[k * 4 + 1] = 255 * Math.min(1, Math.max(0, 0.5 + cloud[k] * 1.25));
    px[k * 4 + 2] = 128;
  }
  for (let n = 0; n < 40; n++) {
    const w = 14 + r() * 70 | 0, h = 14 + r() * 70 | 0, x0 = r() * N | 0, y0 = r() * N | 0, v = 128 + (r() - 0.5) * 110;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const k = (((y0 + y) % N) * N + (x0 + x) % N) * 4;
      px[k + 2] = v; px[k + 3] = x === 0 || y === 0 || x === w - 1 || y === h - 1 ? 110 : 0;
    }
  }
  for (let n = 0; n < 9; n++) {
    let x = r() * N, y = r() * N, a = r() * 6.283;
    for (let s = 0; s < 150; s++) { a += (r() - 0.5) * 0.6; x += Math.cos(a); y += Math.sin(a); px[((((y | 0) % N + N) % N) * N + ((x | 0) % N + N) % N) * 4 + 3] = 150; }
  }
  const t = new THREE.DataTexture(px, N, N);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = true; t.anisotropy = 8; t.needsUpdate = true;
  return t;
}

export function makeSky(): THREE.Mesh {
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false, toneMapped: false, uniforms,
    vertexShader: /* glsl */`varying vec3 vDir; void main() { vDir = position; gl_Position = projectionMatrix * vec4(mat3(modelViewMatrix) * position, 1.0); gl_Position.z = gl_Position.w; }`,
    fragmentShader: /* glsl */`
      varying vec3 vDir; uniform vec3 uSky, uHorizon, uSunDir, uSunCol; uniform sampler2D uNoise; uniform float uTime;
      void main() {
        vec3 d = normalize(vDir); float up = max(d.y, 0.0), s = max(dot(d, uSunDir), 0.0);
        vec3 c = mix(uHorizon, uSky, 1.0 - exp(-up * 5.5));
        c = mix(c, uSky * vec3(0.52, 0.66, 0.86), smoothstep(0.15, 0.95, up));
        // Thin clouds: something to turn against when the streets are bare. The horizon stays exactly fog coloured.
        vec2 q = d.xz / (up + 0.14);
        float cl = textureLod(uNoise, q * 0.045 + uTime * 0.0004, 1.0).g * 0.65 + textureLod(uNoise, q.yx * 0.13, 1.0).g * 0.35;
        c = mix(c, uHorizon * 1.05, smoothstep(0.5, 0.78, cl) * 0.5 * smoothstep(0.03, 0.22, up));
        c += uSunCol * (0.2 * pow(s, 10.0) + 0.35 * pow(s, 90.0) + 3.0 * smoothstep(0.9993, 0.9997, s)) * smoothstep(0.0, 0.12, up);
        gl_FragColor = vec4(c, 1.0);
        #include <colorspace_fragment>
      }`,
  });
  const sky = new THREE.Mesh(new THREE.SphereGeometry(10, 32, 20), mat);
  sky.frustumCulled = false; sky.renderOrder = 10; /* after everything solid, at the far plane: only the open pixels are shaded */ sky.name = 'sky';
  return sky;
}
