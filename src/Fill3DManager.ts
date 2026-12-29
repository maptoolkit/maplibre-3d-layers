import { MercatorCoordinate, LngLat } from 'maplibre-gl';
import type { CoveringTilesOptions, Map } from 'maplibre-gl';
import * as THREE from 'three';
import { createElevationSampler, createMercatorElevationSampler, exaggerationOf, terrainKeyOf, tileBounds } from './ElevationCache';
import type { ElevationSampler, SampleSource } from './ElevationCache';
import type { GeoBounds } from './ElevationCache';
import type { ExtrusionRequest, TileResult, TileSpec, AoResult, SkirtResult, FeatureTable, AoTables, TerrainAnchors } from './mvt3dGeometry';
import {
  AO_CELL_M,
  AO_NO_FACE,
  AO_TEXTURE_SHIFT,
  AO_TEXTURE_WIDTH,
  AO_UV_UNIT_M,
  SKIRT_LIFT_M,
  vertexColors,
} from './mvt3dGeometry';
import type { ColorEval, OpacityEval, PaintValue } from './paint';
import type { Evaluator } from './expression';
import { globalStateOf, watchGlobalState } from './globalState';
import type { FilterSpecification } from '@maplibre/maplibre-gl-style-spec';
import { TileHub } from './TileHub';
import type { PoolWorker, TileConsumer } from './TileHub';
import { dataZooms } from './dataZooms';
import { visibleRanges } from './cells';
import type { Cells } from './cells';
import type { PreloadCamera } from './Fill3DLayer';

/** What preload sets on a copy of MapLibre's transform (internal API). */
interface Transform {
  setCenter(center: LngLat): void;
  setZoom(zoom: number): void;
  setPitch(pitch: number): void;
  setBearing(bearing: number): void;
  setPadding(padding: { top: number; bottom: number; left: number; right: number }): void;
}

/** Wait this long (ms) at most for the source's layer list before loading tiles of every zoom level. */
const LAYER_ZOOMS_WAIT_MS = 1500;
/** Tiles are looked at for changed terrain (see terrainMoved) for at most this much of a frame (ms). */
const TERRAIN_CHECK_MS = 4;
/**
 * One tile is baked per frame while frames come at least this often (ms). Where
 * they take longer (a slow device, software rendering), one per frame would
 * leave the buildings off the terrain for seconds: as many as the time since
 * the step before has room for, and the time for checks grows with it.
 */
const BAKE_EVERY_MS = 50;

/** Remember this many tiles that turned out to hold nothing for the layer. */
const EMPTY_KEYS_MAX = 4096;

/** Vertices this close (metres) above a building's base count as its base. */
const BASE_EPSILON_M = 0.05;

/** Re-anchor the scene origin once the map centre drifts this far from it (metres). */
const REBASE_DISTANCE_M = 3000;

/**
 * While the map moves, look for tiles to load (and to drop) at most this often
 * (ms): a long flight or drag gets its buildings on the way, not only once the
 * move has ended.
 */
const MOVE_UPDATE_MS = 250;

/** Strength of the two fake-AO terms at intensity 1: darkening at the wall foot / in an inner corner. */
const AO_GROUND_WEIGHT = 0.6;
const AO_CORNER_WEIGHT = 0.5;

/** A tile's fake AO fades in over this long (ms) once its data has arrived. */
const AO_FADE_MS = 500;

// Replicates MapLibre's fill-extrusion vertex lighting (a flat directional ramp,
// NOT PBR) so the 3D meshes shade like the native fill-extrusion LOD1. Works in
// sRGB and outputs directly (no colour-management conversion), like MapLibre.
// `normal`/`color` are our per-vertex attributes in the (east, up, north) frame;
// u_lightpos is the style light mapped into that same frame (see syncLight()).
//
// Where a vertex stands is worked out here, not on the main thread: `position.y`
// is its height as the tile gives it, relative to its feature's base, and two
// small tables per tile say where that goes (see Fill3DManager.bake) — the
// terrain height per ground column, and per feature the height its base goes to.
// So new terrain data means sampling the terrain and writing those tables, not
// walking and uploading every vertex of the tile again.
//
// The tables hold the terrain WITHOUT its exaggeration; the exaggeration of the
// frame comes as a uniform. A terrain whose exaggeration changes (an animation
// that sets the terrain once per frame) moves every vertex in the same frame as
// the terrain surface, without writing a table.
const HEIGHT_VERTEX = /* glsl */ `
  attribute float column;  // the vertex's ground column
  attribute float feature;
  uniform highp sampler2D u_ground;   // per column: the terrain height (m, exaggeration 1); on the flat map the ground under rigid models
  // Per feature: (the height its base goes to at exaggeration 1, 1 for a rigid model,
  // the terrain height (exaggeration 1) the base moves with when the exaggeration changes).
  uniform highp sampler2D u_features;
  uniform float u_exaggeration;       // the terrain's exaggeration in this frame
  uniform float u_flat;               // 1: this tile stands on a map without terrain
  uniform float u_ao_reach;           // metres above its base up to which a vertex needs its height above the ground
  ivec2 heightTexel(float i) {
    int k = int(i + 0.5);
    return ivec2(k & ${AO_TEXTURE_WIDTH - 1}, k >> ${AO_TEXTURE_SHIFT});
  }
  // x: the vertex's height on the map, y: its height above the ground (m).
  vec2 heights() {
    highp float rel = position.y;
    highp float ground = texelFetch(u_ground, heightTexel(column), 0).r;
    highp vec3 f = texelFetch(u_features, heightTexel(feature), 0).rgb;
    bool rigid = f.y > 0.5;
    if (u_flat > 0.5) {
      // No terrain covers the wall feet sunk below the base: they come up to the map. A rigid model stays as built.
      highp float y = rigid ? rel : max(rel, 0.0);
      return vec2(y, rigid ? rel - ground : y);
    }
    // The ground scales with the exaggeration, a base moves with the ground it follows (exact at 1, see Fill3DManager.bake).
    ground *= u_exaggeration;
    highp float base = f.x + (u_exaggeration - 1.0) * f.z;
    // A vertex at the base follows the ground down where it drops below the base's height.
    bool foot = !rigid && rel <= ${BASE_EPSILON_M.toFixed(2)};
    highp float y = foot ? min(base, ground) + rel : rel + base;
    return vec2(y, foot || rel < u_ao_reach ? y - ground : rel);
  }
`;

const FILL3D_VERTEX = /* glsl */ `
  ${HEIGHT_VERTEX}
  attribute vec4 color;
  // Fake AO: the face's entry in the AO tables and
  // the position in its plane (units of AO_UV_UNIT_M), see innerEdges().
  attribute float aoface;
  attribute vec2 aouv;
  uniform vec3 u_lightpos;
  uniform float u_lightintensity;
  uniform vec3 u_lightcolor;
  uniform float u_opacity; // fill-3d-opacity when it's the same for every feature
  varying vec4 v_color;
  varying float v_aoh;
  // Not \`flat\`, although it is the same for a face's vertices: a flat varying
  // takes its value from one vertex of the triangle, GL from the last and
  // Direct3D from the first, and Chrome on Windows (ANGLE) emulates GL's choice
  // at a cost — measured on an Intel Arc: this one varying as flat made the
  // colour pass 1.4 ms slower (4.2 instead of 2.8 ms). Interpolating equal
  // values gives the value as well — except on sliver triangles, where the
  // interpolation itself gets inexact: single pixels near the horizon then read
  // another face's edges (20 of 809,100 pixels in a Vienna view, shade off by
  // 8 % at most; \`centroid\` does not change that).
  varying highp float v_aoface;
  varying highp vec2 v_aouv;
  void main() {
    vec2 h = heights();
    // In whole decimetres, as when this came per vertex from the main thread.
    v_aoh = clamp(floor(h.y * 10.0 + 0.5), -32766.0, 32766.0) * 0.1;
    v_aoface = aoface;
    v_aouv = aouv * ${AO_UV_UNIT_M};
    float luminance = dot(color.rgb, vec3(0.2126, 0.7152, 0.0722));
    vec3 base = color.rgb + 0.03; // MapLibre adds a small ambient
    // Our (east, up, north) frame is left-handed, so Newell normals come out
    // inward-facing — negate to get outward normals (roofs → up → lit like MapLibre).
    vec3 n = normalize(-normal);
    // fill-extrusion's wall normals point INTO the building (perp of the edge in
    // y-down tile space), so its walls are lit from the far side of the light.
    // Mirror the horizontal part to match; roofs (pointing up) are unaffected.
    n.xz = -n.xz;
    float directional = clamp(dot(n, u_lightpos), 0.0, 1.0);
    directional = mix(1.0 - u_lightintensity, max(1.0 - luminance + u_lightintensity, 1.0), directional);
    vec3 lit = clamp(
      base * directional * u_lightcolor,
      mix(vec3(0.0), vec3(0.3), 1.0 - u_lightcolor),
      vec3(1.0)
    );
    v_color = vec4(lit, color.a * u_opacity);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position.x, h.x, position.z, 1.0);
  }
`;

// Fake ambient occlusion: darken towards the wall foot and towards inner
// (concave) edges. Distances come per vertex; within a planar face they are
// linear, so the interpolated value is exact per fragment.
const AO_FUNCTIONS = /* glsl */ `
  uniform float u_ao_intensity;
  uniform float u_ao_tile; // 0..1: this tile's AO fading in once its AO data has arrived
  uniform float u_ao_radius;
  // 1 at the edge, falling off to 0 at the radius.
  float occlusion(float d) {
    float t = clamp(d / u_ao_radius, 0.0, 1.0);
    return (1.0 - t) * (1.0 - t);
  }
  // An inner edge (distance into the face, along from its start, along to its
  // end): the distance to the shared stretch, rounded beyond its ends. A
  // negative distance lies beyond the edge's line (a non-convex face).
  float edgeOcclusion(vec3 e) {
    if (e.x < 0.0) return 0.0;
    float beyond = max(max(-e.y, -e.z), 0.0);
    return occlusion(length(vec2(e.x, beyond)));
  }
`;

// The inner edges of the fragment's face near it, from the tile's AO tables
// (see AoTables): the face's grid cell lists them; each darkens by its distance
// (rounded beyond its ends), weighted by how much sky its opening angle hides
// (1 at 90°); the strongest wins. Plane positions need highp.
const AO_EDGES = /* glsl */ `
  uniform highp usampler2D u_ao_faces;
  uniform highp usampler2D u_ao_cells;
  uniform highp usampler2D u_ao_lists;
  uniform highp usampler2D u_ao_edges;
  varying highp float v_aoface; // not flat, see the vertex shader
  varying highp vec2 v_aouv;
  ivec2 aoTexel(int i) {
    return ivec2(i & ${AO_TEXTURE_WIDTH - 1}, i >> ${AO_TEXTURE_SHIFT});
  }
  // One edge's darkening at the fragment.
  float aoEdge(int e) {
    uvec4 q = texelFetch(u_ao_edges, aoTexel(e), 0);
    highp vec2 u = unpackSnorm2x16(q.z);
    vec2 lk = unpackHalf2x16(q.w); // signed length, strength
    highp vec2 d = v_aouv - vec2(uintBitsToFloat(q.x), uintBitsToFloat(q.y));
    highp float along = dot(d, u);
    highp float into = dot(d, sign(lk.x) * vec2(-u.y, u.x));
    return lk.y * edgeOcclusion(vec3(into, along, abs(lk.x) - along));
  }
  float innerEdges() {
    int face = int(v_aoface + 0.5);
    if (face >= ${AO_NO_FACE}) return 0.0;
    uvec4 h = texelFetch(u_ao_faces, aoTexel(face), 0);
    int nx = int(h.y & 65535u);
    int ny = int(h.y >> 16u);
    int firstEdge = int(h.w);
    float occ = 0.0;
    if (nx == 0) {
      // Few edges, no grid: check them all.
      for (int i = 0; i < ny; i++) occ = max(occ, aoEdge(firstEdge + i));
      return occ;
    }
    // Grid origin: two Int16 decimetres.
    highp vec2 origin = vec2(float(int(h.x << 16u) >> 16), float(int(h.x) >> 16)) * 0.1;
    ivec2 c = clamp(ivec2(floor((v_aouv - origin) / ${AO_CELL_M.toFixed(1)})), ivec2(0), ivec2(nx - 1, ny - 1));
    uint cell = texelFetch(u_ao_cells, aoTexel(int(h.z) + c.y * nx + c.x), 0).r;
    int first = int(cell >> 8u);
    int count = int(cell & 255u);
    for (int i = 0; i < count; i++) {
      occ = max(occ, aoEdge(firstEdge + int(texelFetch(u_ao_lists, aoTexel(first + i), 0).r)));
    }
    return occ;
  }
`;

const FILL3D_FRAGMENT = /* glsl */ `
  precision mediump float;
  ${AO_FUNCTIONS}
  ${AO_EDGES}
  varying vec4 v_color;
  varying float v_aoh;
  void main() {
    vec4 color = v_color;
    float ao = u_ao_intensity * u_ao_tile;
    if (ao > 0.0) {
      float ground = occlusion(max(v_aoh, 0.0));
      float corner = innerEdges();
      // The stronger term wins: an inner corner at the wall foot is no darker
      // than either alone (no doubling where edges meet).
      color.rgb *= 1.0 - ao * max(${AO_GROUND_WEIGHT.toFixed(2)} * ground, ${AO_CORNER_WEIGHT.toFixed(2)} * corner);
    }
    gl_FragColor = color;
  }
`;

// The ground skirt darkens what lies under it: most at the wall foot, fading out
// at the skirt radius, rounded beyond a strip's free ends. Where strips overlap
// only the strongest darkening counts (see SkirtMode).
const SKIRT_VERTEX = /* glsl */ `
  attribute vec2 coord; // in skirt radii: beyond a free end of the strip, out from the wall foot
  attribute float column; // the vertex's ground column, as in HEIGHT_VERTEX
  uniform highp sampler2D u_ground;
  uniform float u_exaggeration;
  uniform float u_flat;
  varying vec2 v_coord;
  void main() {
    v_coord = coord;
    int k = int(column + 0.5);
    // On the ground, lifted a little against z-fighting.
    float ground = u_flat > 0.5 ? 0.0 : texelFetch(u_ground, ivec2(k & ${AO_TEXTURE_WIDTH - 1}, k >> ${AO_TEXTURE_SHIFT}), 0).r * u_exaggeration;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position.x, ground + ${SKIRT_LIFT_M.toFixed(2)}, position.z, 1.0);
  }
`;

const SKIRT_FRAGMENT = /* glsl */ `
  precision mediump float;
  uniform float u_ao_intensity;
  uniform float u_ao_tile; // 0..1: this tile's AO fading in
  uniform float u_opacity;
  uniform int u_mode; // 0 multiply, 1 collect the darkest shade in alpha, 2 apply it
  varying vec2 v_coord;
  void main() {
    float t = clamp(length(v_coord), 0.0, 1.0); // distance from the foot, in radii
    float shade = 1.0 - u_ao_intensity * u_ao_tile * ${AO_GROUND_WEIGHT.toFixed(2)} * u_opacity * (1.0 - t) * (1.0 - t);
    gl_FragColor = u_mode == 0 ? vec4(vec3(shade), 1.0) : u_mode == 1 ? vec4(0.0, 0.0, 0.0, shade) : vec4(0.0, 0.0, 0.0, 1.0);
  }
`;

/**
 * How the skirt is blended over the map.
 *  - 'collect' then 'apply' (two passes): the first keeps per pixel the darkest
 *    shade in the framebuffer's alpha (MIN blending, colour untouched), the
 *    second multiplies the colour by it once and puts alpha back to 1 — so
 *    overlapping strips don't add up.
 *  - 'multiply' (one pass): colour × shade; overlaps darken further. The
 *    fallback for a canvas without an alpha channel.
 */
type SkirtMode = 'multiply' | 'collect' | 'apply';

function setSkirtMode(m: THREE.ShaderMaterial, mode: SkirtMode) {
  m.uniforms.u_mode.value = mode === 'multiply' ? 0 : mode === 'collect' ? 1 : 2;
  m.blendEquation = THREE.AddEquation;
  if (mode === 'multiply') {
    m.blendSrc = THREE.ZeroFactor; // colour = dst × shade
    m.blendDst = THREE.SrcColorFactor;
    m.blendEquationAlpha = THREE.AddEquation;
    m.blendSrcAlpha = THREE.ZeroFactor; // alpha kept
    m.blendDstAlpha = THREE.OneFactor;
  } else if (mode === 'collect') {
    m.blendSrc = THREE.ZeroFactor; // colour kept
    m.blendDst = THREE.OneFactor;
    m.blendEquationAlpha = THREE.MinEquation; // alpha = min(alpha, shade)
    m.blendSrcAlpha = THREE.OneFactor;
    m.blendDstAlpha = THREE.OneFactor;
  } else {
    m.blendSrc = THREE.ZeroFactor; // colour = dst × dst alpha (the darkest shade)…
    m.blendDst = THREE.DstAlphaFactor;
    m.blendEquationAlpha = THREE.AddEquation;
    m.blendSrcAlpha = THREE.OneFactor; // …then alpha = 1, so a second strip on
    m.blendDstAlpha = THREE.ZeroFactor; // the same pixel multiplies by 1
  }
}

// Scratch colours reused by syncLight() (called every frame).
const SCRATCH_COLOR = new THREE.Color();
const SCRATCH_SRGB = new THREE.Color();

/** The AO tables of a tile as textures (see AoTables). */
interface AoTextures {
  faces: THREE.DataTexture;
  cells: THREE.DataTexture;
  lists: THREE.DataTexture;
  edges: THREE.DataTexture;
}

/** What a buffer or texture holds (bytes), also once its copy in memory is given up (see uploadOnce). */
const BYTES = new WeakMap<object, number>();

/**
 * A buffer that is uploaded once and never written again: its copy in memory
 * is given up after the upload. three keeps the array of every attribute, as
 * it may have to upload it again — for a view of Vienna that was about 100 MB
 * of normals, colours, AO attributes and indices held twice.
 */
function uploadOnce(attribute: THREE.BufferAttribute): THREE.BufferAttribute {
  BYTES.set(attribute, (attribute.array as ArrayBufferView).byteLength);
  return attribute.onUpload(releaseArray);
}

function releaseArray(this: THREE.BufferAttribute) {
  (this as unknown as { array: null }).array = null;
}

/**
 * An index per vertex (its ground column, its feature) as an attribute the
 * vertex shader reads as a float. 32-bit integers would be bound as an integer
 * attribute, which a float input does not accept: they go as floats, exact up
 * to 2^24.
 */
function indexAttribute(index: Uint16Array | Uint32Array): THREE.BufferAttribute {
  return uploadOnce(new THREE.BufferAttribute(index instanceof Uint32Array ? new Float32Array(index) : index, 1));
}

/** A table as an integer texture of AO_TEXTURE_WIDTH-texel rows, read with texelFetch. */
function aoTexture(data: Uint32Array | Uint16Array, channels: 1 | 4): THREE.DataTexture {
  const short = data instanceof Uint16Array;
  const tex = new THREE.DataTexture(
    data,
    AO_TEXTURE_WIDTH,
    data.length / channels / AO_TEXTURE_WIDTH,
    channels === 4 ? THREE.RGBAIntegerFormat : THREE.RedIntegerFormat,
    short ? THREE.UnsignedShortType : THREE.UnsignedIntType,
  );
  tex.internalFormat = channels === 4 ? 'RGBA32UI' : short ? 'R16UI' : 'R32UI';
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function tablesAsTextures(t: AoTables): AoTextures {
  return { faces: aoTexture(t.faces, 4), cells: aoTexture(t.cells, 1), lists: aoTexture(t.lists, 1), edges: aoTexture(t.edges, 4) };
}

/** A tile's AO tables as textures; uploaded once, like its static buffers (see uploadOnce). */
function aoTextures(t: AoTables): AoTextures {
  const textures = tablesAsTextures(t);
  for (const tex of Object.values(textures) as THREE.DataTexture[]) {
    BYTES.set(tex, (tex.image.data as ArrayBufferView).byteLength);
    tex.onUpdate = () => {
      (tex.image as { data: unknown }).data = null;
    };
  }
  return textures;
}

/** Empty tables: integer samplers need integer textures bound, also for tiles without AO. */
function emptyAoTextures(): AoTextures {
  const row = (channels: number) => AO_TEXTURE_WIDTH * channels;
  return tablesAsTextures({ faces: new Uint32Array(row(4)), cells: new Uint32Array(row(1)), lists: new Uint16Array(row(1)), edges: new Uint32Array(row(4)) });
}

/** Where a tile's vertices stand: the tables its vertex shader reads (see HEIGHT_VERTEX), written by Fill3DManager.bake. */
interface Heights {
  /** Per ground column: the terrain height (exaggeration 1); on the flat map the ground under rigid models, 0 elsewhere. */
  ground: THREE.DataTexture;
  /**
   * Per feature, four floats: the height its base goes to at exaggeration 1, 1 for a rigid model,
   * the terrain height (exaggeration 1) the base moves with when the exaggeration changes, unused.
   */
  features: THREE.DataTexture;
  /** Written for a map without terrain. */
  flat: boolean;
  /** How many ground columns `ground` is written for. */
  columns: number;
}

/** Texels for `n` entries of a table that is read with heightTexel(): whole rows. */
function texels(n: number): number {
  return Math.max(1, Math.ceil(n / AO_TEXTURE_WIDTH)) * AO_TEXTURE_WIDTH;
}

/** A table of floats (1 or 4 per entry) as a texture of AO_TEXTURE_WIDTH-texel rows, read with texelFetch. */
function heightTexture(data: Float32Array, channels: 1 | 4): THREE.DataTexture {
  const tex = new THREE.DataTexture(data, AO_TEXTURE_WIDTH, data.length / channels / AO_TEXTURE_WIDTH, channels === 1 ? THREE.RedFormat : THREE.RGBAFormat, THREE.FloatType);
  tex.internalFormat = channels === 1 ? 'R32F' : 'RGBA32F';
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/** What the height samplers are bound to while no tile is: one row of zeros each. */
function emptyHeights(): Heights {
  return { ground: heightTexture(new Float32Array(texels(1)), 1), features: heightTexture(new Float32Array(texels(1) * 4), 4), flat: true, columns: 0 };
}

/** The uniforms of HEIGHT_VERTEX; the tables and `u_flat` are swapped per tile (bindTile), `u_exaggeration` set per frame (syncExaggeration). */
function heightUniforms(none: Heights, aoReach: number) {
  return {
    u_ground: { value: none.ground },
    u_features: { value: none.features },
    u_exaggeration: { value: 1 },
    u_flat: { value: 1 },
    u_ao_reach: { value: aoReach },
  };
}

function createFill3DMaterial(transparent: boolean, ao: AoTextures, heights: ReturnType<typeof heightUniforms>): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      ...heights,
      u_lightpos: { value: new THREE.Vector3(0.288, 0.996, 0.498) },
      u_lightintensity: { value: 0.5 },
      u_lightcolor: { value: new THREE.Vector3(1, 1, 1) },
      u_opacity: { value: 1 },
      u_ao_intensity: { value: 0 },
      u_ao_radius: { value: 3 },
      // Swapped per tile (bindAo).
      u_ao_tile: { value: 0 },
      u_ao_faces: { value: ao.faces },
      u_ao_cells: { value: ao.cells },
      u_ao_lists: { value: ao.lists },
      u_ao_edges: { value: ao.edges },
    },
    vertexShader: FILL3D_VERTEX,
    fragmentShader: FILL3D_FRAGMENT,
    // Backface culling (like fill-extrusion): only camera-facing outer faces
    // draw, so semi-transparent buildings don't show their inner/back walls.
    // BackSide is the outer shell here (source winding + scale(1,1,-1) reflection).
    side: THREE.BackSide,
    transparent,
    // A transparent layer draws after a depth pre-pass and blends only what lies
    // at that depth; an opaque one writes its own depth (see setPass).
    depthFunc: THREE.LessEqualDepth,
    depthWrite: !transparent,
  });
}

/** The depth pre-pass of a transparent layer: a program that only places the vertices. */
function createDepthMaterial(heights: ReturnType<typeof heightUniforms>): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: heights,
    vertexShader: `${HEIGHT_VERTEX} void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position.x, heights().x, position.z, 1.0); }`,
    fragmentShader: 'void main() {}',
    side: THREE.BackSide, // as the colour material
    colorWrite: false,
  });
}

function createSkirtMaterial(none: Heights): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      u_ground: { value: none.ground }, // per tile, like u_flat and u_ao_tile (see bindSkirt)
      u_exaggeration: { value: 1 }, // per frame (see syncExaggeration)
      u_flat: { value: 1 },
      u_ao_intensity: { value: 0 },
      u_ao_tile: { value: 0 }, // per tile, see bindSkirt
      u_opacity: { value: 1 },
      u_mode: { value: 0 },
    },
    vertexShader: SKIRT_VERTEX,
    fragmentShader: SKIRT_FRAGMENT,
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    // Darkens the map (and nothing else) under the skirt; see SkirtMode.
    blending: THREE.CustomBlending,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -8,
  });
}

/** Fake ambient occlusion settings (EXPERIMENTAL). */
export interface Fill3DAoConfig {
  /** 0..1 per frame (zoom / global state); 0 switches it off. */
  intensity: Evaluator<number>;
  /** Metres: how far up the wall foot and how far from an inner edge it reaches. */
  radius: number;
  /** Metres: width of the ground skirt; 0 = no skirt. */
  groundRadius: number;
}

/** Source + paint config for the features. */
export interface Fill3DConfig {
  color: ColorEval;
  opacity: OpacityEval;
  /** Whether opacity/color can be < 1 (→ the layer may blend; whether a frame does, see syncOpacity). */
  transparent: boolean;
  /** Id of the MapLibre vector source to read tiles from. */
  sourceId: string;
  /** Vector-tile layer name (the `source-layer`). */
  sourceLayer: string;
  /** Optional MapLibre filter expression, applied per feature in the worker. */
  filter?: FilterSpecification;
  /** Also extrude a layer of 2D footprints from the same tiles (EXPERIMENTAL). */
  extrusion?: ExtrusionRequest;
  ao: Fill3DAoConfig;
  /**
   * Overlapping skirts: only the strongest darkening counts (two passes via the
   * framebuffer's alpha channel). False for a canvas without alpha: they multiply.
   */
  skirtMax: boolean;
  /** At most this many tile workers (they start as tiles queue up). */
  workers: number;
  /** `fill-3d-color` / `fill-3d-opacity` as given to the layer: the worker evaluates them per tile. */
  colorSpec?: PaintValue<string>;
  opacitySpec?: PaintValue<number>;
  /** Keep up to this many bytes of tiles that left the view (0: none). */
  cacheBytes: number;
}

/** Scene anchor in mercator + the metric at its latitude. */
export interface SceneOrigin {
  x: number;
  y: number;
  z: number;
  s: number;
}

/** The terrain height at a rigid model's anchor (exaggeration 1) and the tiles whose pieces of it stand there. */
interface RigidHeight {
  lng: number;
  lat: number;
  height: number;
  /** The zoom of the DEM tile it was sampled from, -1 for MapLibre's fallback (SampleSource). */
  zoom: number;
  tiles: Set<TileEntry>;
  /** The pass (Fill3DManager.rigidPass) that sampled it last. */
  pass: number;
}

interface TileEntry {
  state: 'loading' | 'ready' | 'empty';
  /** Tile NW corner in mercator (for placing the mesh relative to the origin). */
  tileMx: number;
  tileMy: number;
  /** meterInMercatorCoordinateUnits at the tile latitude (set once parsed). */
  tileScale?: number;
  /** Geographic bounds of the tile — used to rebake only tiles a changed DEM
   *  tile actually overlaps. */
  bounds: GeoBounds;
  mesh?: THREE.Mesh;
  geometry?: THREE.BufferGeometry;
  skirtMesh?: THREE.Mesh;
  skirtGeometry?: THREE.BufferGeometry;
  /** The tile's AO tables (inner edges), bound before its mesh draws. */
  ao?: AoTextures;
  /** Whether any of its vertices carries an alpha below 1 (see colorAttribute). */
  translucent?: boolean;
  /** When the tile's AO data arrived (ms), while it
   *  fades in; and how far it has faded in (0..1; undefined: no AO data yet). */
  aoSince?: number;
  aoFade?: number;
  /** The request's number at the {@link TileHub}. */
  seq?: number;
  /** Its AO data comes in a message of its own (`aoLater`) and is not in yet (`aoDue`). */
  aoLater?: boolean;
  aoDue?: boolean;
  /** What the tile holds in memory (bytes), once it is ready. */
  bytes?: number;
  /** The terrain and paint states (see terrainEpoch, colorEpoch) its heights and colours were made for. */
  terrainEpoch?: number;
  colorEpoch?: number;
  /** How many vertices it has. */
  vertices?: number;
  /** Where its vertices stand (see bake). */
  heights?: Heights;
  /**
   * What the heights are worked out from: x, z per ground column; the bounding
   * spheres of the geometry and the skirt as the tile gives them (heights
   * relative to the feature bases); the flat map's ground under rigid models
   * per column; the terrain height at the centre per feature, where the last
   * bake used it (else NaN). New terrain data under the tile only means new
   * heights if it changes what `heights` holds (see terrainMoved).
   */
  columnXZ?: Float32Array;
  /** Per ground column of the geometry: 1 where a vertex needs the terrain height there (the skirt's columns all do). */
  needed?: Uint8Array;
  sphere?: Float32Array;
  skirtSphere?: Float32Array;
  /** Where the triangles of the geometry and the skirt are, to draw only those in view (see cull). */
  cells?: Cells;
  skirtCells?: Cells;
  /** How far the vertices of the geometry and of the skirt go up from their own heights: lowest, highest, each (see placeBounds). */
  lift?: [number, number, number, number];
  rigidGround?: Float32Array;
  centreCache?: Float32Array;
  /** The features' vertex spans, and — only if the paint has to be evaluated again on a global-state change — their properties. */
  table?: FeatureTable;
  properties?: Record<string, unknown>[];
  /** The wall feet per group of touching buildings (see anchorFits). */
  anchors?: TerrainAnchors;
  /** What its bounding spheres are placed from, for any exaggeration (see placeBounds). */
  rise?: Rise;
}

/**
 * How far a tile's vertices go up from the heights the tile gives them, in
 * terms of the terrain's exaggeration `e` (see bake, placeBounds). A base goes
 * to `to + (e − 1) · follows` (see HEIGHT_VERTEX): over the features the lowest
 * of those is concave in `e` and the highest convex, so between 0 and 1 they
 * stay on the safe side of the line between their values at 0 and at 1, and
 * beyond 1 of the line from 1 with the steepest and flattest `follows`.
 */
interface Rise {
  /** Over the features: the lowest and highest height a base goes to at exaggeration 0 and 1. */
  low0: number;
  high0: number;
  low1: number;
  high1: number;
  /** Over the features: the lowest and highest terrain height (exaggeration 1) a base moves with. */
  followsLow: number;
  followsHigh: number;
  /** The lowest and highest terrain height (exaggeration 1) under the tile's ground columns. */
  groundLow: number;
  groundHigh: number;
  /** The exaggeration the spheres were placed for. */
  at: number;
}

/**
 * Streams `buildings3d` tiles for the current viewport, parses/triangulates them
 * off-thread, and adds one merged mesh per tile to the shared three.js scene.
 *
 * Geometry is stored TILE-LOCALLY (metres from each tile's NW corner) so it is
 * independent of the scene origin. Each mesh is positioned relative to the
 * current {@link origin}; when the map centre drifts too far, the origin is
 * re-anchored and every mesh repositioned — no re-parsing. This keeps float32
 * precision high anywhere on earth (e.g. flying Vienna → Berlin).
 *
 * Vertical placement: the worker emits feature-base-relative heights, and they
 * stay that way in the buffers; the vertex shader puts them onto the map from
 * two tables per tile that this class writes (see bake) — the terrain height
 * per ground column and where each feature's base goes: per group of touching
 * buildings fitted to their wall feet, else to the terrain at the feature's
 * centre. The tables are written anew when new DEM tiles under a tile change
 * its ground, or the map's terrain is switched on, off or to another source;
 * they hold the terrain without its exaggeration, which the vertex shader
 * applies per frame, so a new exaggeration alone writes nothing. Without terrain the meshes sit
 * on the flat map, nothing below it: the source sinks ground walls 10 m for
 * slopes (see bake).
 *
 * Loading: tiles come through the source's {@link TileHub} (one fetch and one
 * worker pass per tile for all layers of the source), only from the zoom levels
 * that can hold something for this layer (see dataZooms). A tile that leaves
 * the view is kept, hidden, within `cacheBytes` and shown again without
 * loading; {@link preload} loads a view ahead into that store.
 */
export class Fill3DManager implements TileConsumer {
  /** Current scene anchor; read by the layer to build the projection matrix. */
  origin: SceneOrigin;

  private readonly map: Map;
  private readonly scene: THREE.Scene;
  private readonly group: THREE.Group;
  /** Ground skirts; drawn in the colour pass only, after the buildings' depth. */
  private readonly skirtGroup: THREE.Group;
  private readonly skirtMaterial: THREE.ShaderMaterial;
  private readonly tileClip = new THREE.Matrix4();
  /** The layer's `terrainSourceId`; without one the map's terrain is followed (see onTerrain). */
  private readonly terrainSourceOption?: string;
  private terrainSourceId: string;
  /** The map's terrain source the tiles were baked for ('' without terrain), to tell a switch from a new exaggeration (see onTerrain). */
  private terrainKey: string;
  private hub?: TileHub;
  private consumerId = 0;
  /** The view's tiles are being loaded: the source and the zoom levels of its layers are known. */
  private started = false;
  /** The tile zoom levels this layer has anything at (undefined: all of the source's). */
  private zooms?: [number, number];
  /** No zoom level has anything for this layer. */
  private nothing = false;
  /** The source is not there: nothing will ever load. */
  private failed = false;
  private disposed = false;
  /** The tiles of the view. */
  private readonly tiles = new globalThis.Map<string, TileEntry>();
  /**
   * Tiles outside the view, hidden: those that left it (oldest first) and
   * those loaded ahead (see preload). Ready ones count against `cacheBytes`.
   */
  private readonly kept = new globalThis.Map<string, TileEntry>();
  private keptBytes = 0;
  private cacheBytes: number;
  /** Loaded ahead for the view to come: not given up for memory until it has been shown or another view is loaded ahead. */
  private pins = new Set<string>();
  /** Tiles that hold nothing for this layer: not loaded again. */
  private readonly emptyKeys = new Set<string>();
  /**
   * The terrain height a rigid model stands on, one per anchor for every tile: the
   * source splits a landmark that reaches far beyond its tile at the tile edges, and
   * each piece comes in its own tile with the same anchor. A tile sampling the anchor
   * for itself would stand its piece on whatever DEM was loaded when it baked — and
   * only tiles under newly arrived DEM are baked again — so the pieces stepped at the
   * seams. Here a tile takes the height the other pieces stand on, and a new height
   * moves all of them in the same step (see terrainMoved, rebakeStep).
   */
  private readonly rigidHeights = new globalThis.Map<string, RigidHeight>();
  /** Tiles whose rigid models' anchor height changed while another piece was baked: baked in the same step. */
  private readonly rigidFollowers = new Set<TileEntry>();
  /** Counted up per bake / terrain check: an anchor is sampled once per pass, not once per face of its model. */
  private rigidPass = 0;
  private bakingFollowers = false;
  /** Counted up when the terrain / the paint's global state changes: a kept tile is brought up to date when it is shown again. */
  private terrainEpoch = 0;
  private colorEpoch = 0;
  /** The paint reads global state per feature: it is evaluated again when that changes (needs the features' properties). */
  private readonly repaints: boolean;
  private readonly material: THREE.ShaderMaterial;
  /** Whether the current frame blends (set by syncOpacity; starts as the material is created). */
  private blends: boolean;
  private readonly depthMaterial: THREE.ShaderMaterial;
  /** Empty AO tables, bound for tiles without inner edges. */
  private readonly aoEmpty: AoTextures;
  /** Bound while no tile's height tables are (see Heights). */
  private readonly noHeights: Heights;
  /**
   * Fake AO needs a vertex's height above the ground only where it can reach:
   * up to its radius above the base, plus headroom for the ground falling away on a slope.
   */
  private readonly aoReach: number;
  private readonly config: Fill3DConfig;
  private readonly onData: (ev: unknown) => void;
  private readonly onMoveEnd: () => void;
  private readonly onMove: () => void;
  /** When update() last ran (ms), for the throttle while the map moves. */
  private lastUpdate = -Infinity;
  /** The look at the view that is due once a series of `moveend`s has ended. */
  private moveEndTimer?: ReturnType<typeof setTimeout>;
  private readonly onTerrain: () => void;
  private readonly onContextRestored: () => void;
  private onSourceData?: (ev: unknown) => void;
  private readonly unwatchGlobalState: () => void;
  private recolorRafId?: number;

  // Terrain DEM tiles stream in as a burst of `data` events. Instead of a full
  // rebake per event, we accumulate the changed tiles' bounds and flush ONE
  // rebake on the next animation frame, touching only overlapping building tiles.
  private pendingDemRegions: GeoBounds[] = [];
  private rebakeRafId?: number;
  /** When the rebake step before ran, or the first one was asked for (ms). */
  private lastRebake = 0;
  /** Tiles whose terrain may have changed: checked, and baked anew if it has, one tile per frame. */
  private readonly rebakeQueue = new Set<TileEntry>();

  // Read from the MapLibre vector source once its TileJSON has loaded.
  private tileTemplate?: string;
  private minzoom?: number;
  private maxzoom?: number;

  constructor(
    map: Map,
    scene: THREE.Scene,
    sceneOrigin: LngLat,
    terrainSourceOption: string | undefined,
    config: Fill3DConfig,
  ) {
    this.map = map;
    this.scene = scene;
    this.terrainSourceOption = terrainSourceOption;
    this.terrainSourceId = terrainSourceOption ?? map.getTerrain()?.source ?? '';
    this.terrainKey = terrainKeyOf(map);
    this.config = config;
    this.cacheBytes = config.cacheBytes;
    this.origin = toOrigin(sceneOrigin);

    this.group = new THREE.Group();
    scene.add(this.group);
    this.skirtGroup = new THREE.Group();
    scene.add(this.skirtGroup);

    // Shades like MapLibre's fill-extrusion (flat directional ramp). Per-vertex
    // sRGB colour (fill-3d-color) + alpha (fill-3d-opacity) via the `color` attr.
    this.aoEmpty = emptyAoTextures();
    this.noHeights = emptyHeights();
    const aoReach = (this.aoReach = this.aoEnabled ? config.ao.radius + 10 : -1e9);
    this.material = createFill3DMaterial(config.transparent, this.aoEmpty, heightUniforms(this.noHeights, aoReach));
    this.blends = config.transparent;
    this.depthMaterial = createDepthMaterial(heightUniforms(this.noHeights, aoReach));
    this.material.uniforms.u_ao_radius.value = config.ao.radius;
    this.skirtMaterial = createSkirtMaterial(this.noHeights);


    // DEM tiles stream in → re-bake feature heights against the new terrain.
    this.onData = (ev) => {
      const e = ev as {
        sourceId?: string;
        tile?: { tileID?: { canonical?: { x: number; y: number; z: number } } };
      };
      if (e.sourceId === this.terrainSourceId && e.tile) {
        const c = e.tile.tileID?.canonical;
        if (!c) return;
        this.pendingDemRegions.push(tileBounds(c.x, c.y, c.z));
        this.scheduleRebake();
      }
    };
    this.onMoveEnd = () => {
      // A camera that is set on every frame ends a move on every frame: such a
      // series is looked at as often as a move in progress (see onMove), and
      // once more when it has ended.
      const wait = MOVE_UPDATE_MS - (performance.now() - this.lastUpdate);
      if (wait > 0) {
        this.moveEndTimer ??= setTimeout(() => {
          this.moveEndTimer = undefined;
          if (this.disposed) return;
          this.maybeRebase();
          this.update();
        }, wait);
        return;
      }
      this.maybeRebase();
      this.update();
    };
    this.onMove = () => {
      if (performance.now() - this.lastUpdate < MOVE_UPDATE_MS) return;
      this.maybeRebase();
      this.update();
    };
    // Terrain switched on, off or to another source: the heights are stale, and
    // without terrain the sunk wall bases must come up to the map (see bake). It
    // may be the first terrain since the layer was added: its DEM tiles are the
    // ones to follow from here on (see onData). The same source set again — with
    // another exaggeration, or the same — leaves the tables as they are: they
    // hold the terrain without its exaggeration, the vertex shader applies it
    // per frame (see syncExaggeration). MapLibre does not reload the DEM tiles then.
    this.onTerrain = () => {
      const key = terrainKeyOf(map);
      if (key && key === this.terrainKey) {
        map.triggerRepaint();
        return;
      }
      this.terrainKey = key;
      this.terrainSourceId = this.terrainSourceOption ?? map.getTerrain()?.source ?? '';
      this.terrainEpoch++;
      this.rebakeAll();
    };
    map.on('data', this.onData);
    map.on('moveend', this.onMoveEnd);
    map.on('move', this.onMove);
    map.on('terrain', this.onTerrain);
    // A restored WebGL context has none of the buffers, and those given up after
    // their upload (see uploadOnce) cannot be uploaded again: the tiles are loaded anew.
    this.onContextRestored = () => this.reload();
    map.on('webglcontextrestored', this.onContextRestored);

    // `["global-state", …]`: a per-feature value is baked into the vertices, so
    // re-bake it; a feature-constant opacity is a uniform read every frame.
    const { color, opacity } = config;
    const baked = [...color.globalStateRefs, ...(opacity.featureConstant ? [] : opacity.globalStateRefs)];
    this.repaints = baked.length > 0;
    this.unwatchGlobalState = watchGlobalState(map, [...baked, ...opacity.globalStateRefs], () => {
      if (baked.length) this.scheduleRecolor();
      else map.triggerRepaint();
    });

    this.initSource();
  }

  /**
   * Read the tile URL template + zoom range from the (already-added) MapLibre
   * vector source `config.sourceId`, waiting for its TileJSON to load. We fetch
   * the ORIGINAL tiles ourselves rather than reading MapLibre's tile bytes,
   * because above `maxzoom` MapLibre overzooms tiles — re-slicing/re-encoding
   * only the style-consumed layers and dropping our `buildings3d` layer entirely.
   */
  private initSource() {
    const id = this.config.sourceId;

    const tryRead = (): boolean => {
      const src = this.map.getSource(id) as unknown as
        | { tiles?: string[]; minzoom?: number; maxzoom?: number }
        | undefined;
      if (!src) return false;
      // Known once the source's TileJSON has been read. Not `map.isSourceLoaded`:
      // that also waits for every tile MapLibre itself loads from the source
      // for the view, one to two seconds on a view full of buildings.
      const template = src.tiles?.[0];
      if (!template || src.minzoom == null || src.maxzoom == null) return false;
      this.tileTemplate = template;
      this.minzoom = src.minzoom;
      this.maxzoom = src.maxzoom;
      return true;
    };

    if (!this.map.getSource(id)) {
      console.error(`Fill3DLayer: source '${id}' not found — add it before the layer`);
      this.failed = true;
      return;
    }
    if (tryRead()) {
      this.start();
      return;
    }
    this.onSourceData = (ev) => {
      if ((ev as { sourceId?: string }).sourceId !== id) return;
      if (tryRead()) {
        this.map.off('sourcedata', this.onSourceData!);
        this.onSourceData = undefined;
        this.start();
      }
    };
    this.map.on('sourcedata', this.onSourceData);
  }

  /**
   * The source is known: join its {@link TileHub} and find the zoom levels the
   * layer has anything at (the source's layer list is waited for, briefly),
   * then load the view.
   */
  private start() {
    this.hub = TileHub.for(this.map, this.config.sourceId);
    this.consumerId = this.hub.attach(this, this.config.workers);
    const go = () => {
      if (this.started || this.disposed) return;
      this.started = true;
      this.update();
    };
    const timer = setTimeout(go, LAYER_ZOOMS_WAIT_MS);
    void this.hub.layerZooms().then((layers) => {
      clearTimeout(timer);
      if (this.disposed) return;
      const c = this.config;
      this.zooms = dataZooms(layers, c.sourceLayer, c.filter, c.extrusion, this.minzoom!, this.maxzoom!);
      this.nothing = !this.zooms;
      if (this.started) this.update(); // came late: tiles of other zoom levels are given up
      else go();
    });
  }

  /** The tile workers (the source's, shared by its layers) with what each still has to answer. */
  get pool(): readonly PoolWorker[] {
    return this.hub?.pool ?? [];
  }

  /** Whether a tile of this zoom level can hold anything for the layer. */
  private hasData(z: number): boolean {
    return !this.nothing && (!this.zooms || (z >= this.zooms[0] && z <= this.zooms[1]));
  }

  /**
   * Load the ORIGINAL tiles covering the current view (clamped to the source's
   * zoom range) and retire tiles that left the view. Uses `coveringTiles` so above
   * `maxzoom` we fetch the canonical maxzoom tile (not MapLibre's overzoomed,
   * re-encoded one). Same tile URLs as MapLibre → deduped by the browser cache.
   *
   * In a pitched view MapLibre covers the distance with tiles of lower zoom
   * levels. Those the layer has nothing at are left out — the covering itself
   * stays the source's, so the layer still ends where its zoom levels end.
   */
  update() {
    if (!this.started || this.tileTemplate == null || this.minzoom == null || this.maxzoom == null) return;
    this.lastUpdate = performance.now();

    const wanted = new Set<string>();
    for (const id of this.map.coveringTiles({
      tileSize: 512,
      minzoom: this.minzoom,
      maxzoom: this.maxzoom,
      roundZoom: false,
      terrain: this.map.terrain,
    } as CoveringTilesOptions)) {
      const { x, y, z } = id.canonical;
      if (!this.hasData(z)) continue;
      const key = `${z}/${x}/${y}`;
      wanted.add(key);
      if (!this.tiles.has(key)) this.showTile(key, x, y, z);
    }

    for (const [key, entry] of this.tiles) {
      if (wanted.has(key)) continue;
      this.tiles.delete(key);
      this.retire(key, entry);
    }
  }

  /**
   * Load the tiles a camera would show, without showing them: they wait,
   * hidden, until the map gets there (see `kept`) and are then on screen without
   * loading. A further call replaces the view loaded ahead. Returns how many of
   * the view's tiles were not there yet; 0 also when nothing can be loaded ahead
   * (no tile cache, or MapLibre's internals this needs are not there).
   */
  preload(camera: PreloadCamera): number {
    if (!this.started || this.cacheBytes <= 0 || this.tileTemplate == null) return 0;
    let ids: { canonical: { x: number; y: number; z: number } }[];
    try {
      // MapLibre has no API for the tiles of a view the camera is not at: a
      // copy of its transform is set to that camera and handed to coveringTiles.
      const map = this.map as unknown as { transform?: { clone(): Transform }; _camera?: { transform?: { clone(): Transform } } };
      const tr = (map._camera?.transform ?? map.transform)!.clone();
      const c = camera.center;
      tr.setCenter(Array.isArray(c) ? new LngLat(c[0], c[1]) : new LngLat(c.lng, c.lat));
      tr.setZoom(camera.zoom);
      tr.setPitch(camera.pitch ?? 0);
      tr.setBearing(camera.bearing ?? 0);
      if (camera.padding) tr.setPadding({ top: 0, bottom: 0, left: 0, right: 0, ...camera.padding });
      ids = this.map.coveringTiles.call({ transform: tr, _camera: { transform: tr } } as unknown as Map, {
        tileSize: 512,
        minzoom: this.minzoom,
        maxzoom: this.maxzoom,
        roundZoom: false,
        terrain: this.map.terrain,
      } as CoveringTilesOptions);
    } catch {
      return 0;
    }
    const pins = new Set<string>();
    let asked = 0;
    for (const { canonical: { x, y, z } } of ids) {
      if (!this.hasData(z)) continue;
      const key = `${z}/${x}/${y}`;
      if (this.tiles.has(key) || this.emptyKeys.has(key)) continue;
      pins.add(key);
      if (this.kept.has(key)) continue;
      this.loadTile(key, x, y, z, this.kept);
      asked++;
    }
    this.pins = pins;
    this.trim();
    return asked;
  }

  /**
   * Whether the view is complete and at rest: every tile of it is loaded, has
   * its AO data (faded in), stands on the terrain as it is and has the colours
   * of the global state as it is, and no look at the view is due. Tiles loaded
   * ahead (see preload) do not count.
   */
  isIdle(): boolean {
    if (this.disposed || this.failed) return true;
    if (!this.started || this.moveEndTimer !== undefined || this.recolorRafId !== undefined) return false;
    if (this.rebakeRafId !== undefined || this.rebakeQueue.size > 0 || this.pendingDemRegions.length > 0) return false;
    for (const entry of this.tiles.values()) {
      if (entry.state === 'loading' || entry.aoDue || entry.aoSince !== undefined) return false;
    }
    return true;
  }

  /** How many bytes of tiles outside the view are kept (see `kept`); less gives up kept tiles at once. */
  setCacheBytes(bytes: number) {
    this.cacheBytes = Math.max(0, bytes);
    this.trim();
  }

  /** Give up every tile, shown and kept, and load the view again. */
  private reload() {
    for (const entry of this.tiles.values()) this.freeTile(entry);
    this.tiles.clear();
    for (const entry of this.kept.values()) this.freeTile(entry);
    this.kept.clear();
    this.keptBytes = 0;
    this.pins.clear();
    this.rebakeQueue.clear();
    this.rigidHeights.clear();
    this.rigidFollowers.clear();
    this.update();
  }

  /** A tile enters the view: from the kept ones, known to be empty, or to be loaded. */
  private showTile(key: string, x: number, y: number, z: number) {
    const kept = this.kept.get(key);
    if (kept) {
      this.kept.delete(key);
      this.pins.delete(key);
      this.tiles.set(key, kept);
      if (kept.state !== 'ready') return; // loaded ahead and still on its way: shown when it arrives
      this.keptBytes -= kept.bytes ?? 0;
      if (this.map.terrain) {
        // Onto the terrain as this view loads it, so in the next frame: right now
        // the map still holds the terrain tiles of the view it comes from (coarser
        // ones for this place, as a rule), and tiles it takes from its cache
        // arrive without a `data` event.
        this.rebakeQueue.add(kept);
        this.scheduleRebake();
        // Its pieces of rigid models must not show for that frame beside the other pieces on another height.
        if (this.rigidStale(kept)) this.bake(kept);
      } else if (kept.terrainEpoch !== this.terrainEpoch) {
        this.bake(kept);
      }
      if (kept.colorEpoch !== this.colorEpoch) this.recolor(kept);
      this.show(kept);
      this.map.triggerRepaint();
      return;
    }
    if (this.emptyKeys.has(key)) {
      const pow = 2 ** z;
      this.tiles.set(key, { state: 'empty', tileMx: x / pow, tileMy: y / pow, bounds: tileBounds(x, y, z) });
      return;
    }
    this.loadTile(key, x, y, z, this.tiles);
  }

  /** A tile left the view: kept (hidden) if it is ready and there is a tile cache, else given up. */
  private retire(key: string, entry: TileEntry) {
    const keep = this.cacheBytes > 0;
    if (entry.state === 'empty') {
      if (keep) this.rememberEmpty(key);
      return;
    }
    if (entry.state !== 'ready' || !keep) {
      this.freeTile(entry);
      return;
    }
    this.hide(entry);
    this.kept.set(key, entry);
    this.keptBytes += entry.bytes ?? 0;
    this.trim();
  }

  /**
   * Give up kept tiles, oldest first, until they fit `cacheBytes`. The view
   * loaded ahead stays even beyond that: it is about to be shown.
   */
  private trim() {
    if (this.keptBytes <= this.cacheBytes) return;
    for (const [key, entry] of this.kept) {
      if (entry.state !== 'ready' || this.pins.has(key)) continue;
      this.kept.delete(key);
      this.keptBytes -= entry.bytes ?? 0;
      this.freeTile(entry);
      if (this.keptBytes <= this.cacheBytes) return;
    }
  }

  private rememberEmpty(key: string) {
    if (this.emptyKeys.size >= EMPTY_KEYS_MAX) this.emptyKeys.clear();
    this.emptyKeys.add(key);
  }

  /** Put a ready tile's meshes into the scene / take them out (they keep their buffers). */
  private show(entry: TileEntry) {
    if (entry.mesh) this.group.add(entry.mesh);
    if (entry.skirtMesh) this.skirtGroup.add(entry.skirtMesh);
    this.placeMesh(entry);
  }

  private hide(entry: TileEntry) {
    if (entry.mesh) this.group.remove(entry.mesh);
    if (entry.skirtMesh) this.skirtGroup.remove(entry.skirtMesh);
  }

  /** Give a tile up for good: whatever of it is still on its way is called off, its buffers are freed. */
  private freeTile(entry: TileEntry) {
    for (const [key, rigid] of this.rigidHeights) {
      if (rigid.tiles.delete(entry) && !rigid.tiles.size) this.rigidHeights.delete(key);
    }
    if (entry.seq !== undefined) this.hub?.cancel(entry.seq);
    this.hide(entry);
    entry.geometry?.dispose();
    entry.skirtGeometry?.dispose();
    if (entry.ao) for (const t of Object.values(entry.ao)) t.dispose();
    entry.heights?.ground.dispose();
    entry.heights?.features.dispose();
  }

  /**
   * Bind what is a tile's own to the material that is about to draw its mesh
   * (the colour material, or the depth pre-pass's): its height tables, and for
   * the colour pass its AO tables.
   */
  private bindTile(entry: TileEntry, material: THREE.Material) {
    const shader = material as THREE.ShaderMaterial;
    const u = shader.uniforms;
    const h = entry.heights ?? this.noHeights;
    u.u_ground.value = h.ground;
    u.u_features.value = h.features;
    u.u_flat.value = h.flat ? 1 : 0;
    if (material === this.material) {
      const t = entry.ao ?? this.aoEmpty;
      u.u_ao_tile.value = entry.aoFade ?? 0;
      u.u_ao_faces.value = t.faces;
      u.u_ao_cells.value = t.cells;
      u.u_ao_lists.value = t.lists;
      u.u_ao_edges.value = t.edges;
    }
    shader.uniformsNeedUpdate = true;
  }

  /** The tile's ground heights and AO fade for its skirt, before the skirt draws. */
  private bindSkirt(entry: TileEntry) {
    const u = this.skirtMaterial.uniforms;
    const h = entry.heights ?? this.noHeights;
    u.u_ground.value = h.ground;
    u.u_flat.value = h.flat ? 1 : 0;
    u.u_ao_tile.value = entry.aoFade ?? 0;
    this.skirtMaterial.uniformsNeedUpdate = true;
  }

  /** A tile's ground skirt (not in the scene yet, see show). */
  private addSkirt(entry: TileEntry, skirt: SkirtResult) {
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', uploadOnce(new THREE.BufferAttribute(skirt.position, 3)));
    sg.setAttribute('coord', uploadOnce(new THREE.BufferAttribute(skirt.coord, 2, true)));
    sg.setAttribute('column', indexAttribute(skirt.column));
    sg.setIndex(uploadOnce(new THREE.BufferAttribute(skirt.index, 1)));
    const skirtMesh = new THREE.Mesh(sg, this.skirtMaterial);
    skirtMesh.frustumCulled = true;
    skirtMesh.onBeforeRender = () => this.bindSkirt(entry);
    entry.skirtMesh = skirtMesh;
    entry.skirtGeometry = sg;
  }

  /** What a tile is to be made of, as its worker needs to know it. */
  private spec(): TileSpec {
    const c = this.config;
    const ao = this.aoEnabled;
    return {
      sourceLayer: c.sourceLayer,
      filter: c.filter,
      extrusion: c.extrusion,
      skirtRadius: ao ? c.ao.groundRadius : 0,
      ao,
      aoLater: ao, // The geometry first, the AO data in a second message
      aoRadius: c.ao.radius,
      prep: {
        color: c.colorSpec,
        opacity: c.opacitySpec,
        zoom: this.map.getZoom(),
        globalState: { ...globalStateOf(this.map) },
        properties: this.repaints,
        aoReach: this.aoReach,
      },
    };
  }

  /** Ask the hub for a canonical tile — for the view (`tiles`) or ahead of it (`kept`). */
  private loadTile(key: string, x: number, y: number, z: number, into: globalThis.Map<string, TileEntry>) {
    const pow = 2 ** z;
    const entry: TileEntry = {
      state: 'loading',
      tileMx: x / pow,
      tileMy: y / pow,
      bounds: tileBounds(x, y, z),
      colorEpoch: this.colorEpoch,
    };
    into.set(key, entry);
    const url = this.tileTemplate!
      .replace('{z}', String(z))
      .replace('{x}', String(x))
      .replace('{y}', String(y));
    const spec = this.spec();
    entry.aoLater = spec.ao && spec.aoLater === true;
    entry.seq = this.hub!.request(this.consumerId, key, x, y, z, url, spec);
  }

  onTileFailed(key: string, seq: number) {
    const shown = this.tiles.get(key);
    const entry = shown ?? this.kept.get(key);
    if (entry?.state !== 'loading' || entry.seq !== seq) return;
    entry.state = 'empty';
    if (!shown) this.kept.delete(key); // loaded ahead: the view asks again
  }

  onTileParsed(result: TileResult) {
    const shown = this.tiles.get(result.key);
    const entry = shown ?? this.kept.get(result.key);
    if (!entry || entry.state !== 'loading' || entry.seq !== result.seq) return; // given up mid-flight

    // The worker has done the per-vertex work (the colours, the bounds): nothing of that here.
    const prepared = result.prepared;
    if (result.index.length === 0 || !prepared) {
      entry.state = 'empty';
      if (!shown) {
        this.kept.delete(result.key);
        this.rememberEmpty(result.key);
      }
      return;
    }

    entry.table = prepared.table;
    entry.properties = prepared.properties;
    entry.vertices = result.position.length / 3;
    entry.sphere = prepared.sphere;
    entry.skirtSphere = prepared.skirtSphere;
    entry.cells = prepared.cells;
    entry.skirtCells = prepared.skirtCells;
    entry.rigidGround = prepared.rigidGround;
    entry.needed = prepared.needed;

    // The heights in `position` stay relative to the features' bases: where they
    // go is the vertex shader's part (see bake), so nothing here is written again.
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', uploadOnce(new THREE.BufferAttribute(result.position, 3)));
    geometry.setAttribute('normal', uploadOnce(new THREE.BufferAttribute(result.normal, 3, true)));
    geometry.setAttribute('column', indexAttribute(result.column));
    geometry.setAttribute('feature', indexAttribute(prepared.feature));
    entry.geometry = geometry;
    if (entry.colorEpoch === this.colorEpoch) {
      geometry.setAttribute('color', uploadOnce(new THREE.BufferAttribute(prepared.color, 4, true)));
      entry.translucent = prepared.translucent;
    } else {
      this.recolor(entry); // the global state the worker's colours were made for has changed
    }
    // Without AO the worker sends none (the shader then reads a constant and skips the AO anyway).
    if (result.aoFace.length) {
      geometry.setAttribute('aoface', uploadOnce(new THREE.BufferAttribute(result.aoFace, 1)));
      geometry.setAttribute('aouv', uploadOnce(new THREE.BufferAttribute(result.aoUV, 2)));
      entry.aoFade = 1; // AO data in one go: nothing to fade in
    } else {
      entry.aoDue = entry.aoLater;
    }
    if (result.aoTables) entry.ao = aoTextures(result.aoTables);
    geometry.setIndex(uploadOnce(new THREE.BufferAttribute(result.index, 1)));

    const mesh = new THREE.Mesh(geometry, this.material);
    mesh.frustumCulled = true;
    mesh.onBeforeRender = (_renderer, _scene, _camera, _geometry, material) => this.bindTile(entry, material);

    if (result.skirt) this.addSkirt(entry, result.skirt);

    entry.state = 'ready';
    entry.tileScale = result.tileScale;
    entry.mesh = mesh;
    entry.columnXZ = result.columnXZ;
    entry.anchors = result.anchors;

    this.bake(entry);
    entry.bytes = bytesOf(entry);
    if (shown) {
      this.show(entry);
      this.map.triggerRepaint();
    } else {
      this.keptBytes += entry.bytes;
      this.trim();
    }
  }

  /**
   * The AO data of a tile that is on the map
   * already (or kept, hidden). Its vertices are the ones of the first pass (the
   * worker walks the tile again, for the AO), so the attributes go onto the
   * existing geometry; the AO then fades in (see syncAo).
   */
  onAoParsed(result: AoResult) {
    const shown = this.tiles.get(result.key);
    const entry = shown ?? this.kept.get(result.key);
    if (!entry || entry.state !== 'ready' || !entry.geometry || entry.vertices === undefined || entry.seq !== result.seq) return; // given up meanwhile
    entry.aoDue = false;
    if (result.aoFace.length !== entry.vertices || entry.aoFade !== undefined) {
      if (entry.aoFade === undefined) console.warn(`Fill3DLayer: AO data of tile ${result.key} does not fit its geometry — ignored`);
      return;
    }
    entry.geometry.setAttribute('aoface', uploadOnce(new THREE.BufferAttribute(result.aoFace, 1)));
    entry.geometry.setAttribute('aouv', uploadOnce(new THREE.BufferAttribute(result.aoUV, 2)));
    if (result.aoTables) entry.ao = aoTextures(result.aoTables);
    // The columns now include the skirt's (after the ones there were).
    entry.columnXZ = result.columnXZ;
    if (result.skirt) {
      this.addSkirt(entry, result.skirt);
      entry.skirtSphere = result.skirtSphere;
      entry.skirtCells = result.skirtCells;
    }
    entry.aoSince = performance.now();
    entry.aoFade = 0;
    // Only the new columns' heights are missing.
    this.bake(entry, 'columns');
    const bytes = bytesOf(entry);
    if (shown) {
      this.show(entry);
      this.map.triggerRepaint();
    } else {
      this.keptBytes += bytes - (entry.bytes ?? 0);
    }
    entry.bytes = bytes;
    if (!shown) this.trim();
  }

  /**
   * Evaluate fill-3d-color / fill-3d-opacity per feature into the tile's per-vertex RGBA
   * attribute, here on the main thread: whenever the global state the paint reads has
   * changed (the worker does it for an arriving tile, see vertexColors). `translucent`: whether any vertex
   * got an alpha below 1 (a colour with alpha, a per-feature opacity) — such a tile needs
   * blending whatever the opacity uniform says.
   */
  private recolor(entry: TileEntry) {
    if (!entry.geometry || entry.vertices === undefined || !entry.table) return;
    const { color, opacity } = this.config;
    const properties = entry.properties ?? NO_PROPERTIES;
    const colors = vertexColors(entry.vertices, entry.table, properties, color, opacity, this.map.getZoom(), globalStateOf(this.map));
    entry.geometry.setAttribute('color', uploadOnce(new THREE.BufferAttribute(colors.color, 4, true)));
    entry.translucent = colors.translucent;
    entry.colorEpoch = this.colorEpoch;
  }

  /**
   * Evaluate a feature-constant fill-3d-opacity for this frame (call each frame),
   * so zoom fades and global state apply smoothly. Returns the opacity in effect.
   *
   * Also decides whether this frame blends at all. A layer with a
   * `fill-3d-opacity` may be transparent, but while that opacity is 1 for every
   * feature (a pitch or zoom fade that has run its course) and no colour carries
   * an alpha, nothing is: the frame then draws like an opaque layer, in one pass
   * and writing its depth, without the depth pre-pass over all the geometry.
   */
  syncOpacity(): number {
    const { opacity } = this.config;
    const value = opacity.featureConstant
      ? opacity(this.map.getZoom(), {}, undefined, globalStateOf(this.map))
      : 1;
    this.material.uniforms.u_opacity.value = value;

    let blends = this.config.transparent && value < 1;
    if (this.config.transparent && !blends) {
      for (const entry of this.tiles.values()) {
        if (entry.translucent) { blends = true; break; }
      }
    }
    if (blends !== this.blends) {
      this.blends = blends;
      // Blending and depth writes are render state, not part of the program:
      // switching them needs no recompile.
      this.material.transparent = blends;
      this.material.depthWrite = !blends;
    }
    return value;
  }

  /** Re-bake the colours of the view's tiles after a global-state change (one per frame at most); kept tiles follow when they are shown. */
  private scheduleRecolor() {
    if (this.recolorRafId !== undefined) return;
    this.recolorRafId = requestAnimationFrame(() => {
      this.recolorRafId = undefined;
      this.colorEpoch++;
      for (const entry of this.tiles.values()) {
        if (entry.state === 'ready') this.recolor(entry);
      }
      this.map.triggerRepaint();
    });
  }

  /**
   * Whether this frame needs a depth pre-pass: only when it blends (see syncOpacity). The
   * pre-pass establishes the nearest surface per pixel; the colour pass then only
   * blends fragments at that depth — so interior/back walls of semi-transparent
   * buildings are hidden (like fill-extrusion's opaque-then-composite), while the
   * frontmost outer shell keeps its smooth per-feature alpha. An opaque layer
   * draws in one pass and writes its depth itself: a second pass over all the
   * geometry costs more than shading the fragments that end up hidden (measured
   * in Vienna on an Intel Arc: 3.9 instead of 5.0 ms for the layer).
   */
  get depthPrepass(): boolean {
    return this.blends;
  }

  /**
   * Set the scene up for one rendering pass. The depth pre-pass (see
   * {@link depthPrepass}) draws the buildings with a program that only places
   * the vertices.
   *
   * The skirts come after the buildings (they need their depth to hide behind
   * them, and write none): in the colour pass when they multiply, else in two
   * passes of their own (see {@link skirtPasses}).
   */
  setPass(pass: 'depth' | 'color' | 'skirtCollect' | 'skirtApply') {
    const skirtOnly = pass === 'skirtCollect' || pass === 'skirtApply';
    this.group.visible = !skirtOnly;
    this.scene.overrideMaterial = pass === 'depth' ? this.depthMaterial : null;
    const aoOn = this.material.uniforms.u_ao_intensity.value > 0;
    if (skirtOnly) {
      this.skirtGroup.visible = aoOn;
      setSkirtMode(this.skirtMaterial, pass === 'skirtCollect' ? 'collect' : 'apply');
    } else {
      this.skirtGroup.visible = pass === 'color' && aoOn && !this.config.skirtMax;
      setSkirtMode(this.skirtMaterial, 'multiply');
    }
  }

  /** Whether this frame needs the two skirt passes (strongest shade wins). */
  get skirtPasses(): boolean {
    return this.config.skirtMax && this.material.uniforms.u_ao_intensity.value > 0 && this.skirtGroup.children.length > 0;
  }

  /** Whether fake AO can be on at all (its intensity isn't a constant 0). */
  private get aoEnabled(): boolean {
    const i = this.config.ao.intensity;
    return !(i.featureConstant && i.globalStateRefs.size === 0 && i(0, {}) <= 0 && i(24, {}) <= 0);
  }

  /** Evaluate the fake-AO intensity for this frame (call each frame). */
  syncAo() {
    const value = Math.max(0, Math.min(1, this.config.ao.intensity(this.map.getZoom(), {}, undefined, globalStateOf(this.map))));
    this.material.uniforms.u_ao_intensity.value = value;
    this.skirtMaterial.uniforms.u_ao_intensity.value = value;
    this.skirtMaterial.uniforms.u_opacity.value = this.material.uniforms.u_opacity.value;

    // Tiles whose AO data has just arrived fade in.
    const now = performance.now();
    let fading = false;
    for (const entry of this.tiles.values()) {
      if (entry.aoSince === undefined) continue;
      entry.aoFade = Math.min(1, (now - entry.aoSince) / AO_FADE_MS);
      if (entry.aoFade < 1) fading = true;
      else entry.aoSince = undefined;
    }
    if (fading) this.map.triggerRepaint();
  }

  /**
   * The terrain's exaggeration for this frame (call each frame, before drawing):
   * the vertex shaders scale the heights by it, and the bounding spheres of the
   * tiles in view follow it, so a frame's culling sees where the vertices are.
   */
  syncExaggeration() {
    const e = exaggerationOf(this.map);
    this.material.uniforms.u_exaggeration.value = e;
    this.depthMaterial.uniforms.u_exaggeration.value = e;
    this.skirtMaterial.uniforms.u_exaggeration.value = e;
    for (const entry of this.tiles.values()) {
      if (entry.rise && entry.rise.at !== e) this.placeBounds(entry, e);
    }
  }

  /**
   * Have the tiles draw only what `projection` (scene to clip space) shows of
   * them (call each frame, before drawing): a tile reaches far beyond the
   * screen once the map is zoomed in, and every pass would draw all of it.
   */
  cull(projection: THREE.Matrix4) {
    for (const { mesh, skirtMesh, cells, skirtCells, lift } of this.tiles.values()) {
      if (!mesh || !cells || !lift) continue;
      mesh.updateWorldMatrix(true, false); // the scene is turned: its up is not the map's
      this.tileClip.multiplyMatrices(projection, mesh.matrixWorld);
      drawOnly(mesh, visibleRanges(cells, this.tileClip, lift[0], lift[1]));
      if (skirtMesh && skirtCells) drawOnly(skirtMesh, visibleRanges(skirtCells, this.tileClip, lift[2], lift[3]));
    }
  }

  /**
   * Sync the shader light with the map's style light + bearing (call each frame).
   * Mirrors MapLibre's fill-extrusion: `sphericalToCartesian(light.position)` in
   * (east, south, up); for anchor 'viewport' rotate the horizontal part by the
   * bearing; then map into our (east, up, north) frame → (x, z, -y).
   */
  syncLight() {
    const light = this.map.getLight() as {
      anchor?: 'map' | 'viewport';
      position?: [number, number, number];
      color?: string;
      intensity?: number;
    };
    const [r, az, polar] = light.position ?? [1.15, 210, 30];
    const a = ((az + 90) * Math.PI) / 180;
    const p = (polar * Math.PI) / 180;
    let east = r * Math.cos(a) * Math.sin(p);
    let south = r * Math.sin(a) * Math.sin(p);
    const up = r * Math.cos(p);

    if ((light.anchor ?? 'viewport') === 'viewport') {
      const b = (this.map.getBearing() * Math.PI) / 180;
      const c = Math.cos(b);
      const s = Math.sin(b);
      [east, south] = [east * c - south * s, east * s + south * c];
    }

    const u = this.material.uniforms;
    (u.u_lightpos.value as THREE.Vector3).set(east, up, -south); // → (east, up, north)
    u.u_lightintensity.value = light.intensity ?? 0.5;
    // Read the light colour back in sRGB (MapLibre's u_lightcolor is sRGB).
    SCRATCH_COLOR.set(light.color ?? '#ffffff').getRGB(SCRATCH_SRGB, THREE.SRGBColorSpace);
    (u.u_lightcolor.value as THREE.Vector3).set(SCRATCH_SRGB.r, SCRATCH_SRGB.g, SCRATCH_SRGB.b);
  }

  /** Position + scale a tile mesh relative to the current scene origin. */
  private placeMesh(entry: TileEntry) {
    if (!entry.mesh || entry.tileScale === undefined) return;
    const o = this.origin;
    // Tile geometry is in metres at the tile's latitude; the projection matrix
    // works in metres at the origin's latitude → correct with a uniform scale.
    for (const mesh of [entry.mesh, entry.skirtMesh]) {
      if (!mesh) continue;
      mesh.scale.setScalar(entry.tileScale / o.s);
      mesh.position.set(
        (entry.tileMx - o.x) / o.s, // east metres from origin
        0,
        (o.y - entry.tileMy) / o.s, // north metres from origin
      );
    }
  }

  /** Re-anchor the origin to the map centre if it has drifted too far. */
  private maybeRebase() {
    const om = MercatorCoordinate.fromLngLat(this.map.getCenter(), 0);
    const dEast = (om.x - this.origin.x) / this.origin.s;
    const dNorth = (om.y - this.origin.y) / this.origin.s;
    if (Math.hypot(dEast, dNorth) <= REBASE_DISTANCE_M) return;

    this.origin = { x: om.x, y: om.y, z: om.z, s: om.meterInMercatorCoordinateUnits() };
    for (const entry of this.tiles.values()) this.placeMesh(entry);
  }

  /**
   * Put a tile onto the map: write the two tables its vertex shader works the
   * heights out from (see HEIGHT_VERTEX) — the terrain height per ground column
   * and, per feature, the height its base goes to. Every vertex goes to its
   * base's height plus its own above the base, except that vertices at the base
   * follow the ground down where it drops below that — so the downhill walls of
   * a building on a slope reach the ground instead of floating. (fill-extrusion
   * sinks the base 10 m instead; these meshes aren't hidden by terrain, so that
   * would show.)
   *
   * Where the base goes: for a building in a group of touching buildings (the
   * source gives their heights in one frame) to its base height plus the group's
   * terrain fit (see anchorFits) — neighbours stay as they stand to each other in
   * the data; for any other building to the terrain height at its centre. A
   * rigid model (a landmark built against the terrain around its anchor) goes to
   * the terrain height at that anchor as one body, like a GltfLayer model: its
   * feet reach below the ground on purpose, nothing follows the ground down.
   *
   * All of it for the terrain at exaggeration 1; the vertex shader applies the
   * exaggeration of the frame. The ground scales with it. A base at a centre or
   * an anchor scales with the terrain there, exactly. A group's fit is a median
   * over its wall feet, which another exaggeration can hand to another foot: the
   * base moves with the ground under the foot that decides it at 1 — exact at 1,
   * off by a fraction of the ground's rise across the group in between. So an
   * animated exaggeration needs no bake, and a still one other than 1 stands as
   * close to the median as that.
   *
   * The source itself sinks the walls standing on a building's base 10 m below
   * it as a reserve for slopes (buildings3d `MTK_BUILDINGS3D_GROUND_DEPTH`): the
   * only vertices below the base. The terrain surface covers that reserve. The
   * flat map covers nothing, so without terrain those vertices come up to the
   * base — else every wall shows 10 m too deep on a pitched map. There the
   * ground table holds what the map shows under rigid models (their lowest
   * points, for the fake AO at their feet) and nothing is sampled.
   *
   * `how`: 'sampled' — terrainMoved has just sampled the terrain heights the
   * tile holds, they are used as they are; 'columns' — the tile only got more
   * ground columns (the skirt's, with its AO data): their heights are sampled
   * and nothing else is touched (terrain that has changed meanwhile is the
   * pending check's business).
   */
  private bake(entry: TileEntry, how: 'fresh' | 'sampled' | 'columns' = 'fresh') {
    const { geometry, table, columnXZ: xz, sphere } = entry;
    if (!geometry || !table || !xz || !sphere) return;
    entry.terrainEpoch = this.terrainEpoch;
    const flat = !this.map.terrain;
    const columns = xz.length / 2;
    const count = table.start.length;

    // The tables; the ground's grows with the columns.
    let h = entry.heights;
    const keep = how !== 'fresh' && !flat && h !== undefined && !h.flat;
    const columnsOnly = keep && how === 'columns' && entry.rise !== undefined;
    const known = keep ? Math.min(h!.columns, columns) : 0;
    if (!h || (h.ground.image.data as Float32Array).length < columns) {
      const grown = new Float32Array(texels(columns));
      if (h) {
        grown.set((h.ground.image.data as Float32Array).subarray(0, known));
        h.ground.dispose();
      }
      h = entry.heights = {
        ground: heightTexture(grown, 1),
        features: h?.features ?? heightTexture(new Float32Array(texels(count) * 4), 4),
        flat,
        columns,
      };
    }
    h.flat = flat;
    h.columns = columns;
    const ground = h.ground.image.data as Float32Array;
    const features = h.features.image.data as Float32Array;

    // How far the vertices go up from the heights they came with (for the bounds), and the ground's range;
    // with only new columns the features' part stays as it was.
    const rise: Rise = columnsOnly
      ? entry.rise!
      : { low0: 0, high0: 0, low1: 0, high1: 0, followsLow: 0, followsHigh: 0, groundLow: 0, groundHigh: 0, at: NaN };
    rise.groundLow = rise.groundHigh = 0;
    const needed = entry.needed;
    if (flat) {
      ground.fill(0);
      if (entry.rigidGround) ground.set(entry.rigidGround);
      for (let i = 0; i < count; i++) {
        features[i * 4] = 0;
        features[i * 4 + 1] = table.rigid[i];
        features[i * 4 + 2] = 0;
      }
    } else {
      // The terrain under a vertex, sampled once per ground column: a wall's top
      // and bottom, the roof above it and the skirt at its foot share one.
      // Only where a vertex needs it: the columns of roof points high above the ground are left out.
      if (known < columns) {
        const groundAt = createMercatorElevationSampler(this.map);
        const scale = entry.tileScale ?? 0;
        for (let c = known; c < columns; c++) {
          if (needed && c < needed.length && !needed[c]) continue;
          ground[c] = groundAt(entry.tileMx + xz[c * 2] * scale, entry.tileMy - xz[c * 2 + 1] * scale);
        }
      }
      let centres = entry.centreCache;
      if (!keep || !centres) centres = entry.centreCache = new Float32Array(count).fill(NaN);
      const source: SampleSource = { zoom: -1 };
      const elevationAt = createElevationSampler(this.map, source);
      this.rigidPass++;
      if (!columnsOnly) {
        const fits = entry.anchors ? anchorFits(entry.anchors, ground) : undefined;
        let low0 = Infinity;
        let high0 = -Infinity;
        let low1 = Infinity;
        let high1 = -Infinity;
        let followsLow = Infinity;
        let followsHigh = -Infinity;
        for (let i = 0; i < count; i++) {
          const a = fits && !table.rigid[i] && table.anchor[i] >= 0 ? table.anchor[i] * 2 : -1;
          const fit = a >= 0 ? fits![a] : NaN;
          if (fit === fit) {
            // The group's fit, and the ground under the foot that decides it.
            features[i * 4] = table.base[i] + fit;
            features[i * 4 + 2] = fits![a + 1];
          } else {
            // The terrain at the feature's centre; for a rigid model at its anchor, the one height all its pieces share.
            if (table.rigid[i]) centres[i] = this.rigidHeightOf(entry, table.lng[i], table.lat[i], elevationAt, source).height;
            else if (centres[i] !== centres[i]) centres[i] = elevationAt(table.lng[i], table.lat[i]);
            features[i * 4] = features[i * 4 + 2] = centres[i];
          }
          features[i * 4 + 1] = table.rigid[i];
          const to = features[i * 4];
          const follows = features[i * 4 + 2];
          const to0 = to - follows;
          if (to < low1) low1 = to;
          if (to > high1) high1 = to;
          if (to0 < low0) low0 = to0;
          if (to0 > high0) high0 = to0;
          if (follows < followsLow) followsLow = follows;
          if (follows > followsHigh) followsHigh = follows;
        }
        if (low1 <= high1) Object.assign(rise, { low0, high0, low1, high1, followsLow, followsHigh });
      }
      let groundLow = Infinity;
      let groundHigh = -Infinity;
      for (let c = 0; c < columns; c++) {
        if (needed && c < needed.length && !needed[c]) continue;
        const g = ground[c];
        if (g < groundLow) groundLow = g;
        if (g > groundHigh) groundHigh = g;
      }
      if (groundLow <= groundHigh) Object.assign(rise, { groundLow, groundHigh });
    }
    h.ground.needsUpdate = true;
    if (!columnsOnly) h.features.needsUpdate = true;
    entry.rise = rise;
    this.placeBounds(entry, exaggerationOf(this.map));
    if (this.rigidFollowers.size && !this.bakingFollowers) this.bakeRigidFollowers();
  }

  /**
   * The bounds of a tile at the exaggeration `e`: its own, raised by where its
   * vertices go (a foot may follow the ground below its base's height); see Rise.
   * At 1 they are those of the base heights as written.
   */
  private placeBounds(entry: TileEntry, e: number) {
    const { geometry, sphere, rise: r } = entry;
    if (!geometry || !sphere || !r) return;
    r.at = e;
    const low = e <= 1 ? (1 - e) * r.low0 + e * r.low1 : r.low1 + (e - 1) * r.followsLow;
    const high = e <= 1 ? (1 - e) * r.high0 + e * r.high1 : r.high1 + (e - 1) * r.followsHigh;
    const groundLow = e * r.groundLow;
    const groundHigh = e * r.groundHigh;
    geometry.boundingSphere = lifted(sphere, Math.min(low, groundLow), high, geometry.boundingSphere);
    entry.lift = [Math.min(low, groundLow), high, groundLow + SKIRT_LIFT_M, groundHigh + SKIRT_LIFT_M];
    if (entry.skirtGeometry && entry.skirtSphere) {
      entry.skirtGeometry.boundingSphere = lifted(
        entry.skirtSphere,
        groundLow + SKIRT_LIFT_M,
        groundHigh + SKIRT_LIFT_M,
        entry.skirtGeometry.boundingSphere,
      );
    }
  }

  /** The terrain was switched on, off or re-set: every tile of the view is baked anew (see rebakeStep). */
  private rebakeAll() {
    this.pendingDemRegions = [];
    for (const rigid of this.rigidHeights.values()) rigid.zoom = -Infinity; // another terrain: the next sample counts, whatever its zoom
    for (const entry of this.tiles.values()) {
      if (entry.state === 'ready') this.rebakeQueue.add(entry);
    }
    this.scheduleRebake();
  }

  /** Coalesce a burst of DEM `data` events into one look at the tiles on the next frame. */
  private scheduleRebake() {
    if (this.rebakeRafId !== undefined) return;
    this.lastRebake = performance.now();
    this.rebakeRafId = requestAnimationFrame(() => this.rebakeStep());
  }

  /**
   * Bring the tiles onto changed terrain: those that overlap a DEM tile that
   * has arrived (and those shown again from the kept ones) are queued, and each
   * frame one of them is baked anew, the nearest to the map centre first — but
   * only if the terrain under it has changed at all (see terrainMoved). Baking
   * every overlapping tile in the frame the DEM tile arrived in blocked a map in
   * motion again and again (Vienna with terrain, 2026-11-18: 13 tiles in one
   * frame, 45 frames a tour with over 100 ms of baking), and most of those
   * bakes moved no vertex: coarser terrain tiles keep arriving for ground the
   * tile stands on in finer ones.
   */
  private rebakeStep() {
    this.rebakeRafId = undefined;
    const regions = this.pendingDemRegions;
    this.pendingDemRegions = [];
    if (regions.length) {
      this.terrainEpoch++; // kept tiles are checked when they are shown again
      for (const entry of this.tiles.values()) {
        if (entry.state !== 'ready') continue;
        if (regions.some((r) => overlaps(r, entry.bounds))) this.rebakeQueue.add(entry);
        else if (!this.rebakeQueue.has(entry)) entry.terrainEpoch = this.terrainEpoch; // the changed terrain is not under this tile
      }
      // A rigid model's anchor may lie outside the tiles of its pieces, and they may all be hidden:
      // new terrain there moves them as well — the shown ones now, the hidden ones when shown again.
      const source: SampleSource = { zoom: -1 };
      let elevationAt: ElevationSampler | undefined;
      for (const rigid of this.rigidHeights.values()) {
        if (!regions.some((r) => r.west <= rigid.lng && rigid.lng <= r.east && r.south <= rigid.lat && rigid.lat <= r.north)) continue;
        elevationAt ??= createElevationSampler(this.map, source);
        this.setRigidHeight(rigid, elevationAt(rigid.lng, rigid.lat), source.zoom);
      }
      if (this.rigidFollowers.size) this.bakeRigidFollowers();
    }
    if (!this.rebakeQueue.size) return;

    const centre = MercatorCoordinate.fromLngLat(this.map.getCenter(), 0);
    const t0 = performance.now();
    const frame = t0 - this.lastRebake;
    let bakes = Math.max(1, Math.floor(frame / BAKE_EVERY_MS));
    const checks = Math.max(TERRAIN_CHECK_MS, frame / 4);
    let baked = false;
    while (this.rebakeQueue.size && bakes > 0 && performance.now() - t0 < checks) {
      let next: TileEntry | undefined;
      let nearest = Infinity;
      for (const entry of this.rebakeQueue) {
        const d = Math.hypot(entry.tileMx - centre.x, entry.tileMy - centre.y);
        if (d < nearest) {
          nearest = d;
          next = entry;
        }
      }
      this.rebakeQueue.delete(next!);
      if (next!.state !== 'ready' || next!.mesh?.parent !== this.group) continue; // left the view meanwhile
      if (!this.terrainMoved(next!)) {
        next!.terrainEpoch = this.terrainEpoch;
        continue;
      }
      this.bake(next!, 'sampled');
      baked = true;
      bakes--;
    }
    if (baked) this.map.triggerRepaint();
    if (this.rebakeQueue.size) {
      this.scheduleRebake();
      this.lastRebake = t0; // from step to step: the frame's length
    }
  }

  /**
   * Whether the terrain under a tile is another than the one it stands on:
   * every height its tables took from the terrain is sampled again and
   * compared, exactly. The samples are kept — the bake that follows a `true`
   * uses them (`sampled`). A few hundred points per tile instead were not
   * enough: finer terrain data moves the ground by metres at an embankment and
   * by nothing a street away, and the buildings there kept standing on the old one.
   */
  private terrainMoved(entry: TileEntry): boolean {
    const flat = !this.map.terrain;
    const h = entry.heights;
    const centres = entry.centreCache;
    const xz = entry.columnXZ;
    const table = entry.table;
    if (!h || h.flat !== flat) return true;
    if (flat) return false;
    if (!centres || !xz || !table || h.columns !== xz.length / 2) return true;
    const ground = h.ground.image.data as Float32Array;
    const groundAt = createMercatorElevationSampler(this.map);
    const source: SampleSource = { zoom: -1 };
    const elevationAt = createElevationSampler(this.map, source);
    const scale = entry.tileScale ?? 0;
    let moved = false;
    const needed = entry.needed;
    this.rigidPass++;
    for (let c = 0; c < h.columns; c++) {
      if (needed && c < needed.length && !needed[c]) continue;
      const was = ground[c];
      ground[c] = groundAt(entry.tileMx + xz[c * 2] * scale, entry.tileMy - xz[c * 2 + 1] * scale);
      if (ground[c] !== was) moved = true;
    }
    for (let i = 0; i < centres.length; i++) {
      const was = centres[i];
      if (was !== was) continue; // not used
      if (table.rigid[i]) {
        centres[i] = this.rigidHeightOf(entry, table.lng[i], table.lat[i], elevationAt, source).height;
      } else {
        centres[i] = elevationAt(table.lng[i], table.lat[i]);
      }
      if (centres[i] !== was) moved = true;
    }
    return moved;
  }

  /**
   * The shared anchor height of a rigid model (see rigidHeights); `entry` stands on
   * it from now on. Sampled once per pass (not per face), see setRigidHeight.
   */
  private rigidHeightOf(entry: TileEntry, lng: number, lat: number, elevationAt: ElevationSampler, source: SampleSource): RigidHeight {
    const key = `${lng},${lat}`;
    let rigid = this.rigidHeights.get(key);
    if (!rigid) {
      const height = elevationAt(lng, lat);
      rigid = { lng, lat, height, zoom: source.zoom, tiles: new Set(), pass: this.rigidPass };
      this.rigidHeights.set(key, rigid);
    } else if (rigid.pass !== this.rigidPass) {
      rigid.pass = this.rigidPass;
      this.setRigidHeight(rigid, elevationAt(lng, lat), source.zoom, entry);
    }
    rigid.tiles.add(entry);
    return rigid;
  }

  /**
   * A new sample of a shared anchor height. A sample from a rendered DEM tile
   * replaces the height — the model stands on the terrain as the map draws it at
   * the anchor, like every other feature. MapLibre's fallback (the anchor off the
   * rendered tiles: the anchor of a piece coming into view may lie off screen) does
   * not replace one from a rendered tile; it may come from coarser DEM or none.
   * Then the pieces in tiles other than `except` follow (bakeRigidFollowers;
   * hidden ones when shown again).
   */
  private setRigidHeight(rigid: RigidHeight, height: number, zoom: number, except?: TileEntry) {
    if (zoom < 0 && rigid.zoom >= 0) return;
    rigid.zoom = zoom;
    if (height === rigid.height) return;
    rigid.height = height;
    for (const other of rigid.tiles) if (other !== except) this.rigidFollowers.add(other);
  }

  /** Whether a tile's rigid models stand on another height than the one their anchors share now (a hidden tile missed a change). */
  private rigidStale(entry: TileEntry): boolean {
    const { table, centreCache: centres } = entry;
    if (!table || !centres || !this.map.terrain) return false;
    for (let i = 0; i < centres.length; i++) {
      if (!table.rigid[i]) continue;
      const rigid = this.rigidHeights.get(`${table.lng[i]},${table.lat[i]}`);
      if (rigid && rigid.height !== centres[i]) return true;
    }
    return false;
  }

  /**
   * Bake the tiles whose rigid models have just got a new anchor height (setRigidHeight,
   * while another piece was baked or terrain arrived at the anchor), so every piece
   * moves in the same frame. A hidden tile is brought up to date when it is shown
   * again (showTile).
   */
  private bakeRigidFollowers() {
    this.bakingFollowers = true;
    try {
      for (const entry of this.rigidFollowers) {
        this.rigidFollowers.delete(entry);
        if (entry.state !== 'ready' || entry.mesh?.parent !== this.group) continue;
        this.rebakeQueue.delete(entry);
        if (this.terrainMoved(entry)) this.bake(entry, 'sampled');
        entry.terrainEpoch = this.terrainEpoch;
      }
    } finally {
      this.bakingFollowers = false;
    }
    this.map.triggerRepaint();
  }

  /** Detach listeners, stop the worker and free all tile geometry. */
  dispose() {
    this.map.off('data', this.onData);
    this.map.off('moveend', this.onMoveEnd);
    this.map.off('move', this.onMove);
    this.map.off('terrain', this.onTerrain);
    this.map.off('webglcontextrestored', this.onContextRestored);
    if (this.onSourceData) this.map.off('sourcedata', this.onSourceData);
    if (this.rebakeRafId !== undefined) cancelAnimationFrame(this.rebakeRafId);
    if (this.recolorRafId !== undefined) cancelAnimationFrame(this.recolorRafId);
    if (this.moveEndTimer !== undefined) clearTimeout(this.moveEndTimer);
    this.unwatchGlobalState();
    this.disposed = true;
    for (const entry of this.tiles.values()) this.freeTile(entry);
    this.tiles.clear();
    for (const entry of this.kept.values()) this.freeTile(entry);
    this.kept.clear();
    this.rebakeQueue.clear();
    this.rigidHeights.clear();
    this.rigidFollowers.clear();
    this.hub?.detach(this.consumerId);
    this.scene.remove(this.group);
    this.scene.remove(this.skirtGroup);
    this.material.dispose();
    this.depthMaterial.dispose();
    for (const t of Object.values(this.aoEmpty)) t.dispose();
    this.noHeights.ground.dispose();
    this.noHeights.features.dispose();
    this.skirtMaterial.dispose();
  }
}

/**
 * Per group of touching buildings: how far the terrain lies above the source's
 * heights — the median of (terrain at a wall foot − the foot's height) over the
 * group's wall feet standing on the ground, weighted by the wall length each
 * stands for. The source's heights fit the terrain up to this offset (the
 * height datum) and what the terrain model misses of the ground's shape; the
 * median ignores feet where it misses most.
 *
 * Two floats per group: the fit (NaN for a group without feet on the ground)
 * and the terrain height at the foot that decides it — the base moves with that
 * ground when the exaggeration changes (see HEIGHT_VERTEX).
 */
function anchorFits(anchors: TerrainAnchors, ground: Float32Array): Float32Array {
  const groups = anchors.start.length - 1;
  const fits = new Float32Array(groups * 2);
  const diff = new Float32Array(anchors.column.length);
  for (let i = 0; i < diff.length; i++) diff[i] = ground[anchors.column[i]] - anchors.height[i];
  const bits = new Uint32Array(diff.buffer);
  for (let g = 0; g < groups; g++) {
    const start = anchors.start[g];
    const n = anchors.start[g + 1] - start;
    if (n > FIT_ORDER.length) {
      FIT_ORDER = new Uint32Array(n * 2);
      FIT_ORDER_2 = new Uint32Array(n * 2);
      FIT_KEYS = new Uint32Array(n * 2);
      FIT_KEYS_2 = new Uint32Array(n * 2);
    }
    let order = FIT_ORDER;
    // The group's feet by their difference, ascending, equal ones in their own order.
    let total = 0;
    for (let k = 0; k < n; k++) total += anchors.weight[start + k];
    if (n <= FIT_INSERTION_MAX) {
      // Most groups have a handful of feet: sorted by insertion.
      for (let k = 0; k < n; k++) {
        const i = start + k;
        const d = diff[i];
        let at = k;
        while (at > 0 && diff[order[at - 1]] > d) {
          order[at] = order[at - 1];
          at--;
        }
        order[at] = i;
      }
    } else {
      // A block of houses has hundreds: by radix, on the floats' bits made to
      // order like the numbers (four passes of a byte; back in `order` after
      // them). Array.sort with a comparison was most of a bake of a city tile.
      let keys = FIT_KEYS;
      let order2 = FIT_ORDER_2;
      let keys2 = FIT_KEYS_2;
      for (let k = 0; k < n; k++) {
        const b = bits[start + k];
        keys[k] = b & 0x80000000 ? ~b : b | 0x80000000;
        order[k] = start + k;
      }
      for (let shift = 0; shift < 32; shift += 8) {
        FIT_COUNT.fill(0);
        for (let k = 0; k < n; k++) FIT_COUNT[(keys[k] >>> shift) & 255]++;
        let at = 0;
        for (let b = 0; b < 256; b++) {
          const c = FIT_COUNT[b];
          FIT_COUNT[b] = at;
          at += c;
        }
        for (let k = 0; k < n; k++) {
          const to = FIT_COUNT[(keys[k] >>> shift) & 255]++;
          keys2[to] = keys[k];
          order2[to] = order[k];
        }
        [keys, keys2] = [keys2, keys];
        [order, order2] = [order2, order];
      }
    }
    let fit = NaN; // a group without feet: its buildings go to their centres
    let at = NaN;
    let sum = 0;
    for (let k = 0; k < n; k++) {
      const i = order[k];
      sum += anchors.weight[i];
      if (sum >= total / 2) {
        fit = diff[i];
        at = ground[anchors.column[i]];
        break;
      }
    }
    fits[g * 2] = fit;
    fits[g * 2 + 1] = at;
  }
  return fits;
}

/** Scratch of anchorFits: a group's feet in order, and for the radix sort their keys and the other halves. */
let FIT_ORDER = new Uint32Array(256);
let FIT_ORDER_2 = new Uint32Array(256);
let FIT_KEYS = new Uint32Array(256);
let FIT_KEYS_2 = new Uint32Array(256);
const FIT_COUNT = new Uint32Array(256);
/** Groups of at most this many feet are sorted by insertion. */
const FIT_INSERTION_MAX = 32;

/**
 * A bounding sphere the worker computed (x, y, z, radius) for the heights as a
 * tile gives them, around vertices that stand between `low` and `high` metres higher.
 */
function lifted(s: Float32Array, low: number, high: number, into?: THREE.Sphere | null): THREE.Sphere {
  const sphere = into ?? new THREE.Sphere();
  sphere.center.set(s[0], s[1] + (low + high) / 2, s[2]);
  sphere.radius = s[3] + (high - low) / 2;
  return sphere;
}

const NO_PROPERTIES: Record<string, unknown>[] = new Proxy([], { get: () => EMPTY_PROPERTIES }) as never;
const EMPTY_PROPERTIES: Record<string, unknown> = {};

/** Has a mesh draw these stretches of its index buffer (start, count …) and nothing else. */
function drawOnly(mesh: THREE.Mesh, ranges: number[]) {
  const { geometry } = mesh;
  const material = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
  geometry.clearGroups();
  if (ranges.length <= 2) {
    mesh.material = material;
    geometry.setDrawRange(ranges[0] ?? 0, ranges[1] ?? 0);
    return;
  }
  // three.js draws one group after the other, for a mesh with a list of materials.
  if (!Array.isArray(mesh.material)) mesh.material = [material];
  geometry.setDrawRange(0, Infinity);
  for (let i = 0; i < ranges.length; i += 2) geometry.addGroup(ranges[i], ranges[i + 1], 0);
}

/** What a ready tile holds in memory: its vertex and index buffers, the skirt's, the AO tables, and what baking reads. */
function bytesOf(entry: TileEntry): number {
  let bytes = 0;
  for (const g of [entry.geometry, entry.skirtGeometry]) {
    if (!g) continue;
    for (const a of Object.values(g.attributes)) bytes += BYTES.get(a) ?? (a.array as ArrayBufferView).byteLength;
    if (g.index) bytes += BYTES.get(g.index) ?? (g.index.array as ArrayBufferView).byteLength;
  }
  if (entry.ao) for (const t of Object.values(entry.ao)) bytes += BYTES.get(t) ?? 0;
  if (entry.heights) for (const t of [entry.heights.ground, entry.heights.features]) bytes += (t.image.data as ArrayBufferView).byteLength;
  for (const a of [entry.columnXZ, entry.needed, entry.centreCache, entry.rigidGround, entry.cells?.boxes, entry.skirtCells?.boxes]) bytes += a?.byteLength ?? 0;
  return bytes;
}

function toOrigin(lngLat: LngLat): SceneOrigin {
  const om = MercatorCoordinate.fromLngLat(lngLat, 0);
  return { x: om.x, y: om.y, z: om.z, s: om.meterInMercatorCoordinateUnits() };
}

/** Do two geographic bounding boxes intersect? (edge-touching counts.) */
function overlaps(a: GeoBounds, b: GeoBounds): boolean {
  return a.west <= b.east && a.east >= b.west && a.south <= b.north && a.north >= b.south;
}
