/**
 * The materials of the world. Detail is computed from position in the shader, so geometry stays tiny and there are no UVs. Every pattern fades to
 * its average before it gets smaller than a pixel.
 *
 * Vertices are relative to the corner of their tile: 36 km from the origin, world coordinates would be too coarse for smooth motion and for
 * patterns of a few centimetres. So patterns use the position in the tile, with periods that divide 1440 m to run on across tile lines; light, shadow and fog
 * use the world position.
 */
import * as THREE from 'three';
import { mulberry32 } from '../core/math';
import { PAL } from '../view/palette';
import { Sign, TILE } from './mapFile';
import { FACES, FIELD_BASE, FIELD_CELL, FIELD_TILES, G, LEAFY, S, SIGN_H, SIGN_W, SUN, TREE_FADE, TREE_NEAR, TREE_POWER, TRUNKS_FAR } from './styles';

export const SUN_DIR = new THREE.Vector3(SUN.x, SUN.y, SUN.z);
/** Radius around the shadow centre where the real shadow map hands over to the baked shadow field. */
export const SHADOW_RADIUS = 120;

export const uniforms = {
  uNoise: { value: null as THREE.Texture | null },
  uSigns: { value: null as THREE.Texture | null },
  uField: { value: null as THREE.Texture | null },          // R: height below which the sun is blocked, G: blurred skyline
  uFieldRect: { value: new THREE.Vector3(0, 0, 1) },        // x0, z0, 1/size: repeats from there on
  uEye: { value: new THREE.Vector3() },                     // camera, also in the shadow pass
  uTreeFar: { value: 2000 },
  uShadowCentre: { value: new THREE.Vector3() },
  uTime: { value: 0 },
  uSunDir: { value: SUN_DIR },
  uSky: { value: new THREE.Color(PAL.sky) },
  uHorizon: { value: new THREE.Color(PAL.horizon) },
  uSunCol: { value: new THREE.Color(PAL.sun) },
};

const VERT_PARS = /* glsl */`
attribute vec4 aCol;
varying vec3 vLp; varying vec3 vWn; varying vec3 vCol; flat varying int vStyle;
#ifdef HAS_BASE
attribute float aBase; varying float vBase;
#endif
`;
/** Tiles are only ever moved, never turned: a normal is the same in the tile and in the world. */
const VERT_MAIN = /* glsl */`
#include <project_vertex>
vLp = transformed; vWn = normalize(objectNormal); vCol = pow(aCol.rgb, vec3(2.2)); vStyle = int(aCol.a * 255.0 + 0.5);
#ifdef HAS_BASE
  vBase = aBase;
#endif
`;
/** Lamps and signals: a point and a turn around the vertical. */
const POST_PARS = /* glsl */`
attribute vec4 aAt;
vec3 grTurn(vec3 p) { float c = cos(aAt.w), s = sin(aAt.w); return vec3(p.x * c + p.z * s, p.y, p.z * c - p.x * s); }
`;
const POST = { pars: POST_PARS, place: 'vec3 grP = grTurn(position) + aAt.xyz, grN = grTurn(normal), grTint = vec3(1.0);' };
/** Signs: one shape with every face, of which each sign keeps those of its kind. `vSign` = place in the picture and whether this is a front at all. */
const facePixel = (f: typeof FACES[keyof typeof FACES]) => `vec2(${f.px.toFixed(1)} + position.x * ${f.k.toFixed(1)}, ${f.py.toFixed(1)} - (position.y - ${f.y.toFixed(2)}) * ${f.k.toFixed(1)})`;
const SIGN = {
  pars: POST_PARS + /* glsl */`
attribute vec4 aLook; varying vec3 vSign;
`,
  place: /* glsl */`
int part = int(aCol.a * 255.0 + 0.5), kind = int(aLook.x * 255.0 + 0.5);
bool has = part == ${S.Stop} ? kind != ${Sign.Yield} : part == ${S.AllWay} ? kind == ${Sign.AllWay} : part == ${S.Yield} ? kind == ${Sign.Yield} : true;
vec3 grP = has ? grTurn(position) + aAt.xyz : aAt.xyz, grN = grTurn(normal), grTint = vec3(1.0);
vec2 px = part == ${S.Yield} ? ${facePixel(FACES.yield)} : part == ${S.AllWay} ? ${facePixel(FACES.allWay)} : ${facePixel(FACES.stop)};
vSign = vec3(px.x / ${SIGN_W.toFixed(1)}, 1.0 - px.y / ${SIGN_H.toFixed(1)}, part >= ${S.Stop} && normal.z > 0.5 ? 1.0 : 0.0);`,
};
/** One shape for every tree: a ball or cone of the size that was measured, on a stick. Trees further off are fewer (styles.ts) but a little wider, so that a wood stays closed. */
const TREE = {
  pars: /* glsl */`
attribute vec4 aAt, aLook; uniform vec3 uEye; uniform float uTreeFar;
void grTree(out vec3 p, out vec3 n, out vec3 tint) {
  float rank = aAt.w, high = aLook.x * 63.75, wide = aLook.y * 25.5, tone = aLook.w * 255.0; int kind = int(aLook.z * 255.0 + 0.5);
  vec2 at = aAt.xz + modelMatrix[3].xz; float d = distance(at, uEye.xz), h = fract(sin(dot(aAt.xz, vec2(12.9898, 78.233))) * 43758.5453);
  float share = min(1.0, pow(${TREE_NEAR.toFixed(1)} / max(d, 1.0), ${TREE_POWER})) * clamp((uTreeFar - d) / (uTreeFar * 0.2), 0.0, 1.0);
  float grown = clamp((share * ${TREE_FADE} - rank) * 10.0, 0.0, 1.0); wide *= pow(max(share, 0.05), -0.35);
  float c = cos(h * 40.0), s = sin(h * 40.0), lump = 1.0 + 0.13 * sin(position.x * 5.0 + position.y * 3.0 + h * 40.0) * cos(position.z * 4.0 + h * 17.0);
  p = position; n = normal; tint = vec3(1.0);
  if (int(aCol.a * 255.0 + 0.5) == ${S.Leaf}) {
    if (kind == 1) {
      float t = position.y * 0.5 + 0.5; vec2 out2 = length(position.xz) > 0.01 ? normalize(position.xz) : vec2(0.0);
      p = vec3(out2.x * wide * (1.0 - t) * lump, high * (0.09 + 0.91 * t), out2.y * wide * (1.0 - t) * lump); n = normalize(vec3(out2.x, 0.4 + 0.6 * t * t - step(t, 0.01) * 1.4, out2.y));
    } else {
      float low = kind == 2 ? -0.1 : kind == ${LEAFY} ? -0.02 : mix(0.25, 0.08, smoothstep(${(TRUNKS_FAR * 0.8).toFixed(1)}, ${TRUNKS_FAR.toFixed(1)}, d)), full = kind == ${LEAFY} && position.y < 0.0 ? pow(max(length(position.xz), 0.01), -0.5) : 1.0;
      p = vec3(position.x * wide * full, high * mix(low, 1.0, position.y * 0.5 + 0.5), position.z * wide * full) * vec3(lump, 1.0 + (lump - 1.0) * 0.4, lump);
    }
    tint = tone > 249.5 ? vec3(1.3, 0.55, 0.62) : mix(vec3(0.74, 0.88, 0.86), vec3(1.14, 1.1, 0.82), tone / 249.0); tint *= 0.88 + 0.24 * fract(h * 7.0);
    if (kind == 1) tint = mix(tint * vec3(0.8, 0.88, 0.95), vec3(0.6, 0.76, 0.78), 0.5);
  } else { float thick = kind == 2 ? 0.0 : 0.07 + 0.011 * high; p = vec3(position.x * thick, position.y * high * 0.5 - 0.4, position.z * thick); }
  p *= grown; p = vec3(p.x * c + p.z * s, p.y, p.z * c - p.x * s) + aAt.xyz; n = vec3(n.x * c + n.z * s, n.y, n.z * c - n.x * s);
}
`,
  place: 'vec3 grP, grN, grTint; grTree(grP, grN, grTint);',
};

const FRAG_PARS = /* glsl */`
varying vec3 vLp; varying vec3 vWn; varying vec3 vCol; flat varying int vStyle;
#ifdef HAS_BASE
varying float vBase;
#endif
#ifdef HAS_SIGN
varying vec3 vSign; uniform sampler2D uSigns;
#endif
uniform mat4 modelMatrix; uniform sampler2D uNoise, uField; uniform vec3 uFieldRect; uniform float uTime;
uniform vec3 uShadowCentre, uSunDir, uSky, uHorizon, uSunCol;
float grFarLit; float grSky; vec3 vWp;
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
  vWp = vLp + modelMatrix[3].xyz;
  vec2 f = texture2D(uField, (vWp.xz + vWn.xz * ${FIELD_CELL.toFixed(1)} - uFieldRect.xy) * uFieldRect.z).rg + ${FIELD_BASE.toFixed(1)};
  grFarLit = smoothstep(-0.7, 0.7, vWp.y - f.r);
  grSky = 1.0 - 0.5 * smoothstep(0.0, 26.0, f.g - vWp.y);
}
`;

const GROUND_FRAG = /* glsl */`
#include <color_fragment>
${FIELD}
{
  vec3 c = vCol; vec2 p = vLp.xz;
  vec4 fine = texture2D(uNoise, p / 14.4), mid = texture2D(uNoise, p.yx / 48.0), wide = texture2D(uNoise, p / 288.0);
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
  } else if (vStyle == ${G.Concrete}) {
    c *= 0.84 + 0.18 * fine.r + 0.14 * mid.g;
    c *= 1.0 - 0.16 * gridLine(p, 3.6, 0.03);
  } else if (vStyle == ${G.Gravel}) {
    c *= 0.62 + 0.36 * texture2D(uNoise, p.yx / 7.2).r + 0.2 * fine.r + 0.16 * mid.g;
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
  vec2 p = vLp.xz;
  vec2 r = texture2D(uNoise, p / 32.0 + uTime * vec2(0.012, 0.02)).rg + texture2D(uNoise, p.yx / 18.0 - uTime * vec2(0.021, 0.013)).gr - 1.0;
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
  vec3 c = vCol; float h = vWp.y - vBase, t = dot(vLp.xz, vec2(-vWn.z, vWn.x));
  float grain = texture2D(uNoise, (abs(vWn.y) > 0.5 ? vLp.xz : vec2(t, vLp.y)) / 24.0).g;
  c *= 0.9 + 0.2 * grain;
  if (vStyle == ${S.Office}) {
    // Shop fronts at street level, then storeys: a stable ruler for both speed and scale.
    float ft = fwidth(t), fh = fwidth(h);
    float shop = bandAA(t / 6.0, 0.08, 0.92, ft / 6.0) * smoothstep(0.7, 0.8, h) * (1.0 - smoothstep(3.7, 3.8, h));
    float up = bandAA(t / 3.2, 0.2, 0.8, ft / 3.2) * bandAA((h - 4.6) / 3.8, 0.22, 0.78, fh / 3.8) * smoothstep(4.5, 4.7, h);
    c = mix(c, c * vec3(0.42, 0.47, 0.54), shop * 0.75 + up * 0.55);
  } else if (vStyle == ${S.House}) {
    float ft = fwidth(t), fh = fwidth(h);
    float win = bandAA(t / 3.6, 0.32, 0.68, ft / 3.6) * bandAA((h - 0.6) / 3.0, 0.25, 0.72, fh / 3.0) * step(0.6, h);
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

const PROP_FRAG = /* glsl */`
#include <color_fragment>
${FIELD}
diffuseColor.rgb = vCol * (0.9 + 0.2 * texture2D(uNoise, (abs(vWn.y) > 0.5 ? vLp.xz : vec2(vLp.x + vLp.z, vLp.y)) / 24.0).g);
`;

const SIGN_FRAG = /* glsl */`
#include <color_fragment>
${FIELD}
diffuseColor.rgb = mix(vCol, texture2D(uSigns, vSign.xy).rgb, step(0.5, vSign.z));
`;

const LIGHTS = THREE.ShaderChunk.lights_fragment_begin.replace('getShadow( directionalShadowMap[ i ]', 'grShadow( directionalShadowMap[ i ]');
if (!LIGHTS.includes('grShadow(')) console.warn('world materials: three.js changed its light chunk, far shadows are off');
const AO = /* glsl */`
#include <aomap_fragment>
reflectedLight.indirectDiffuse *= grSky;
`;

type Placing = { pars: string; place: string };
/** Puts instances in their place, for the picture and for the shadow map alike. */
function placeInstances(vertex: string, by: Placing): string {
  return vertex.replace('void main() {', by.pars + 'void main() {' + by.place).replace('#include <beginnormal_vertex>', 'vec3 objectNormal = grN;').replace('#include <begin_vertex>', 'vec3 transformed = grP;');
}

function patch(mat: THREE.MeshLambertMaterial, key: string, colour: string, extra?: string, by?: Placing) {
  mat.onBeforeCompile = s => {
    Object.assign(s.uniforms, uniforms);
    s.vertexShader = VERT_PARS + s.vertexShader.replace('#include <project_vertex>', by ? VERT_MAIN + 'vCol *= pow(grTint, vec3(2.2));' : VERT_MAIN);
    if (by) s.vertexShader = placeInstances(s.vertexShader, by);
    s.fragmentShader = s.fragmentShader.replace('void main() {', FRAG_PARS + 'void main() {')
      .replace('#include <color_fragment>', colour).replace('#include <lights_fragment_begin>', LIGHTS).replace('#include <aomap_fragment>', AO);
    // grShadow needs the varyings, so the shadow functions move below them.
    s.fragmentShader = s.fragmentShader.replace('#include <shadowmap_pars_fragment>', '').replace('void main() {', SHADOW_FN + 'void main() {');
    if (extra) s.fragmentShader = s.fragmentShader.replace('#include <emissivemap_fragment>', extra);
  };
  mat.customProgramCacheKey = () => key;
  return mat;
}
/** Shadow of instances: three's own depth shader does not know where they stand. */
function depth(key: string, by: Placing) {
  const mat = new THREE.MeshDepthMaterial();
  mat.onBeforeCompile = s => { Object.assign(s.uniforms, uniforms); s.vertexShader = 'attribute vec4 aCol;\n' + placeInstances(s.vertexShader, by); };
  mat.customProgramCacheKey = () => key;
  return mat;
}

const ground = (offset: number, depthWrite: boolean) => patch(new THREE.MeshLambertMaterial({
  shadowSide: THREE.FrontSide, depthWrite, polygonOffset: offset !== 0, polygonOffsetFactor: -offset, polygonOffsetUnits: -offset * 4,
}), 'gr-ground', GROUND_FRAG, WATER);
// Sun-facing sides cast: with three's default (back faces) light leaks in along the foot of every shaded wall.
const lambert = () => new THREE.MeshLambertMaterial({ shadowSide: THREE.FrontSide });

/**
 * Coplanar layers never fight: drapes leave no depth behind, so each one is only ever compared with the terrain
 * it lies on, and among themselves the index order decides. Decks beat drapes where a bridge meets the ground.
 */
export const makeMaterials = () => ({
  terrain: ground(0, true),
  drape: ground(1, false),
  deck: ground(2, true),
  deckPaint: ground(3, false),
  structure: Object.assign(patch(lambert(), 'gr-structure', STRUCT_FRAG), { defines: { HAS_BASE: '' } }),
  tree: patch(lambert(), 'gr-tree', PROP_FRAG, undefined, TREE), treeDepth: depth('gr-tree-depth', TREE),
  post: patch(lambert(), 'gr-post', PROP_FRAG, undefined, POST), postDepth: depth('gr-post-depth', POST),
  sign: Object.assign(patch(lambert(), 'gr-sign', SIGN_FRAG, undefined, SIGN), { defines: { HAS_SIGN: '' } }), signDepth: depth('gr-sign-depth', SIGN),
});
export type Materials = ReturnType<typeof makeMaterials>;

/** The light field of the tiles around the camera: FIELD_TILES x FIELD_TILES slots, where tile (i, j) has slot (i mod n, j mod n). */
export function makeFieldTexture(): THREE.DataTexture {
  const n = FIELD_TILES * TILE / FIELD_CELL, t = new THREE.DataTexture(null, n, n, THREE.RGFormat, THREE.HalfFloatType);
  t.source.dataReady = false;       // room only, the tiles fill it
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true;
  return t;
}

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

/** The faces of the traffic signs, painted here: letters of the browser's own bold font, squeezed into the proportions of the real ones. */
export function makeSigns(): THREE.CanvasTexture {
  const c = document.createElement('canvas'), g = c.getContext('2d')!, red = '#b01c26', white = '#f4f4f0'; c.width = SIGN_W; c.height = SIGN_H;
  const shape = (f: typeof FACES[keyof typeof FACES], ring: number[][], fill: string) => { g.fillStyle = fill; g.beginPath(); for (const [x, y] of ring) g.lineTo(f.px + x * f.k, f.py - y * f.k); g.fill(); };
  const octagon = (r: number) => Array.from({ length: 8 }, (_, k) => { const a = (k + 0.5) * Math.PI / 4, q = r / Math.cos(Math.PI / 8); return [Math.cos(a) * q, Math.sin(a) * q]; });
  /** Text set to exactly this width and capital height (metres), its middle at height y. */
  const word = (f: typeof FACES[keyof typeof FACES], text: string, w: number, h: number, y: number, fill: string) => {
    g.font = '800 100px "Overpass","Highway Gothic","Roboto Condensed","Arial Narrow","Helvetica Neue",Arial,sans-serif'; g.textAlign = 'left'; g.textBaseline = 'alphabetic'; const m = g.measureText(text), l = m.actualBoundingBoxLeft, tw = l + m.actualBoundingBoxRight, th = m.actualBoundingBoxAscent;
    g.save(); g.translate(f.px - w / 2 * f.k, f.py - (y - h / 2) * f.k); g.scale(w * f.k / tw, h * f.k / th); g.fillStyle = fill; g.fillText(text, l, 0); g.restore();
  };
  // Around each face goes on what is at its edge, for the smaller versions of the picture that the graphics card makes.
  const S1 = FACES.stop, Y = FACES.yield, P = FACES.allWay;
  g.fillStyle = white; g.fillRect(0, 0, SIGN_W / 2, SIGN_H); g.fillStyle = red; g.fillRect(SIGN_W / 2, 0, SIGN_W / 2, SIGN_H);
  shape(S1, octagon(0.455), red); word(S1, 'STOP', 0.78, 0.36, 0, white);
  const inner = (k: number, up: number) => [[0, -Y.h / 2 * k + up], [Y.w / 2 * k, Y.h / 2 * k + up], [-Y.w / 2 * k, Y.h / 2 * k + up]];
  shape(Y, inner(0.62, 0.06), white); word(Y, 'YIELD', 0.4, 0.12, 0.24, red);
  g.strokeStyle = white; g.lineWidth = 4; g.strokeRect(P.px - P.w / 2 * P.k + 5, P.py - P.h / 2 * P.k + 5, P.w * P.k - 10, P.h * P.k - 10); word(P, 'ALL WAY', 0.66, 0.1, 0, white);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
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
