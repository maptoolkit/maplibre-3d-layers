# @maptoolkit/maplibre-3d-layers

Custom layers for [MapLibre GL JS](https://maplibre.org/) that render real 3D
geometry on top of a normal map, draped onto its terrain. No MapLibre fork — you
add them like any other layer.

| layer | renders |
|-------|---------|
| [`Fill3DLayer`](#fill3dlayer) | maptoolkit's `buildings3d` vector source as full 3D building meshes, shaded to match MapLibre's native `fill-extrusion` |
| [`GltfLayer`](#gltflayer) | a source's features as **glTF models** — one per point, spaced along lines, or scattered across polygons |

Both are configured in MapLibre style-spec shape (`source`, `filter`, `layout`,
`paint`) and evaluate their properties per feature with MapLibre's own expression
engine, so everything you already know about expressions applies.

## Install

`three` and `maplibre-gl` are **peer dependencies** — install them alongside:

```bash
npm install @maptoolkit/maplibre-3d-layers three maplibre-gl
```

```js
import { Fill3DLayer, GltfLayer } from '@maptoolkit/maplibre-3d-layers';
```

### Without a bundler

MapLibre GL JS 6 is ESM-only, so the no-bundler path is an ES-module import map.
A self-contained standalone build ships inside the package, so the import map
needs a **single** entry for `maplibre-gl`:

```html
<link href="https://cdn.jsdelivr.net/npm/maplibre-gl@6.8.0/dist/maplibre-gl.css" rel="stylesheet" />
<script type="importmap">
{ "imports": { "maplibre-gl": "https://cdn.jsdelivr.net/npm/maplibre-gl@6.8.0/dist/maplibre-gl.mjs" } }
</script>
<script type="module">
  import * as maplibregl from 'maplibre-gl';
  import { GltfLayer } from 'https://unpkg.com/@maptoolkit/maplibre-3d-layers/dist/maplibre-3d-layers.standalone.mjs';

  const map = new maplibregl.Map({ /* … */ });
  map.on('load', () => map.addLayer(new GltfLayer({ /* …options… */ })));
</script>
```

Two things to watch: use maplibre-gl's **raw dist path**
(`/dist/maplibre-gl.mjs`), not jsdelivr's `+esm` — the latter re-bundles
maplibre-gl and breaks it. And the standalone build carries its own copy of
three, so don't import three separately on the same page. Pin exact versions in
production.

---

## `Fill3DLayer`

Renders the `buildings3d` vector source as full 3D meshes.

Set it up in three steps:

1. add the vector source,
2. add a normal style layer that **consumes** that source, so MapLibre loads its
   tiles — a `fill-extrusion` on the 2D footprints (`buildings2d`) does the job
   and gives you a simple fallback at low zoom,
3. add `Fill3DLayer` on the `buildings3d` source-layer.

```js
import { Fill3DLayer } from '@maptoolkit/maplibre-3d-layers';

map.on('load', () => {
  // Terrain is optional; the layer picks it up on its own and drapes onto it.
  map.addSource('mtk-terrain', {
    type: 'raster-dem',
    url: 'https://tiles.maptoolkit.org/terrainrgb.json',
    encoding: 'terrarium',
    tileSize: 512,
  });
  map.setTerrain({ source: 'mtk-terrain' });

  map.addSource('buildings3d', {
    type: 'vector',
    url: 'https://dataconnector.maptoolkit.net/maptoolkit/buildings3d2.json?api_key=YOUR_KEY',
  });

  // Footprints — also what makes MapLibre load the source's tiles.
  map.addLayer({
    id: 'buildings-lod1',
    type: 'fill-extrusion',
    source: 'buildings3d',
    'source-layer': 'buildings2d',
    // A multi-part building's outline: its parts are drawn instead.
    filter: ['!=', ['get', 'extrude'], false],
    paint: {
      'fill-extrusion-height': ['get', 'height'],
      'fill-extrusion-color': '#fafafa',
      'fill-extrusion-opacity': 0.9,
    },
  });

  // Full 3D.
  map.addLayer(new Fill3DLayer({
    id: 'fill-3d',
    source: 'buildings3d',
    'source-layer': 'buildings3d',
    paint: {
      'fill-3d-color': ['match', ['get', 'type'], 'roof', '#b0483c', '#d9d4cc'],
      'fill-3d-opacity': 0.9,
    },
  }));
});
```

> Put the `fill-extrusion` on `buildings2d`, **never** on `buildings3d` — a
> native style layer cannot render the 3D source-layer and will produce garbage.

The 3D features come in one of two encodings, and the layer reads both (from
0.8.0): geometry type 0 with a third delta (the height) per vertex, and type 4,
the same geometry as a point table — every vertex of a feature once, the faces
as lists of vertex numbers, about a fifth smaller since a wall shares its
corners with its neighbours. The format is described at the top of
[`src/vectorTile3d.ts`](src/vectorTile3d.ts). Up to 0.7.0 the layer reads type
0 only and draws nothing of type 4.

The layer fetches the source's original tiles itself (above `maxzoom` MapLibre
would only hand it re-encoded, overzoomed ones). Those requests go through the
map's `transformRequest` like MapLibre's own, so credentials and headers set
there apply to them too, e.g. a session cookie with `credentials: 'include'`
instead of an `api_key` in the URL. It looks for the tiles of the view when a move ends and, while the map moves, every 250 ms, so a long flight or drag gets its buildings on the way.

**Vertical placement.** With terrain, buildings that touch go onto it together:
the source gives their heights in one frame and each building's base (its
lowest point), and the group is fitted to the terrain at all its wall feet
standing on the ground (the median of terrain height − foot height). Neighbours
so stay as they stand to each other in the data — a building stepping up a
slope isn't lifted by the terrain at its centre, and an inner edge sits on the
roof it belongs to. A building without a base height in the source's frame
(bodies generated from OSM, extrusions) sits on the terrain height of its
centre. Either way the vertices at a building's base follow the ground down on
a slope. The
source also sinks the walls standing on a building's base 10 m below it as a
reserve for slopes (buildings3d `MTK_BUILDINGS3D_GROUND_DEPTH`); the terrain
surface hides that reserve. Without terrain the meshes sit on the flat map,
which hides nothing below it, so the reserve is cut off at the base. Switching
the terrain on or off puts the loaded tiles onto the new ground (see
[Loading](#loading)); nothing is loaded again. A new exaggeration of the same
terrain (one `setTerrain` per frame, say, to let the relief grow) moves the
buildings in the same frame as the terrain surface, with no work besides the
draw: see [Loading](#loading). Landmarks are placed in their
own way, see [Landmarks](#landmarks-models-in-the-tiles).

### Options

| option | required | description |
|---|---|---|
| `id` | ✅ | MapLibre layer id |
| `source` | ✅ | id of a vector source already added to the map |
| `source-layer` | ✅ | vector-tile layer to read (e.g. `buildings3d`) |
| `filter` | — | MapLibre filter expression; features that fail are dropped |
| `terrainSourceId` | — | raster-dem source for elevation; defaults to the map's terrain, also one switched on or changed after the layer was added |
| `workers` | — | at most this many tile workers (default: half the logical processors, at least 1, at most 4). They start as tiles queue up; the layers of one source share them |
| `tileCache` | — | megabytes of tiles to keep, hidden, after they left the view (default `64`; `0` keeps nothing). See [Loading](#loading) |
| `layout.visibility` | — | `'visible'` (default) / `'none'` |
| `paint['fill-3d-color']` | — | colour, constant or expression (default white) |
| `paint['fill-3d-opacity']` | — | `0..1`, constant or expression (default `1`) |

Colour and opacity are evaluated per feature against its properties, the
current zoom and the map's [global state](#global-state). An opacity that is the
same for every feature (zoom and global state only) is evaluated every frame.

### Loading

Tiles are parsed and triangulated in web workers, several side by side (see
`workers`): each tile goes to an idle worker, or to a new one while the pool
may grow, else to the one with the least to do.

- **From the start.** A layer asks for the tiles of the view as soon as the
  source's TileJSON has been read; it does not wait for the tiles MapLibre itself
  loads from that source.
- **One load per tile.** All `Fill3DLayer`s on a source (the buildings and the
  landmarks, say) share a tile's fetch and its pass through a worker, which reads
  the tile once and builds each layer's geometry from it.
- **Only the zoom levels that hold something.** In a pitched view MapLibre covers
  the distance with tiles of lower zoom levels. The layer leaves out the levels
  where it has nothing to draw: where the source's TileJSON (`vector_layers`) does
  not list its `source-layer`, and where its `filter` cannot pass (comparisons of
  `["zoom"]` with a number, also inside `["all", …]`); likewise for `extrusion`.
  With `buildings3d` at zoom 15 only, that is about half of the tiles.
- **Prepared in the worker.** Colours and bounds come ready from the worker; the
  main thread wraps the buffers and never walks the vertices. Arriving tiles are put on the map one
  per frame — more where frames take longer than a sixtieth of a second, so a
  slow device does not wait a frame per tile.
- **Memory.** Every vertex buffer goes to the GPU once and is not held in memory
  after its upload (positions, normals, colours, AO attributes and tables,
  indices). What stays are small tables per tile: its ground points, its wall
  feet, its features. A Vienna view of 2.7 million vertices holds 10 MB of
  arrays instead of 129 MB.
- **Tiles are kept.** A tile that leaves the view stays in memory, hidden, within
  `tileCache` megabytes (oldest given up first), and is on screen without loading
  when the view comes back — after a pan back, a turn, a zoom out and in again.
  `layer.setTileCache(megabytes)` changes the size later. Tiles that turned out
  to hold nothing for the layer are remembered and not loaded again.
- **On terrain, tile by tile.** Where a vertex stands is worked out in the vertex
  shader: from its height as the tile gives it (above its building's base) and
  two small tables per tile — the terrain height at each of the tile's ground
  points, and the height each building's base goes to. Putting a tile onto the
  terrain means sampling the terrain and writing those tables; no vertex is
  walked or uploaded again. When terrain data arrives under a tile, the terrain
  is sampled again and compared, exactly; only a change rewrites the tables.
  Tiles are looked at one per frame, the nearest to the map centre first, also
  after the terrain was switched on or off or to another source. The tables
  hold the terrain without its exaggeration, which the vertex shader applies in
  every frame: a new exaggeration alone rewrites nothing. The ground scales
  with it, a building's base moves with the ground it stands on. For a group of
  touching buildings that is the ground under the wall foot that decides the
  group's fit at exaggeration 1 — exact at 1; at another exaggeration the
  group stands off the median of its feet by a fraction of the ground's rise
  across the group.
- **Loading ahead.** `layer.preload({ center, zoom, pitch, bearing, padding })`
  loads the tiles that camera would show, without showing them; when the map
  gets there (a jump, the end of a flight) they are on screen at once. The next
  call replaces the view loaded ahead; it may exceed `tileCache` until it has been
  shown. Returns the number of tiles it asked for (0 with `tileCache: 0`). It
  uses MapLibre internals (a copy of the map's transform); where they are missing
  it does nothing.

  ```js
  // a tour: while the camera circles one stop, load the next
  for (const layer of fill3dLayers) layer.preload({ center: next.center, zoom: 16.5, pitch: 60, bearing: 120 });
  ```
- **Done loading?** `layer.isIdle()` tells whether the layer shows its view
  completely and nothing of it is still changing: every tile loaded, its ambient
  occlusion in and faded in, everything on the terrain as it is. `await
  layer.whenIdle()` waits for that (it looks once per frame). Both speak for the
  layer alone, not for the rest of the map (see the map's `idle` event), and not
  for tiles loaded ahead.

  ```js
  // a still frame of a view: wait for the map and for the 3D layers
  map.jumpTo(view);
  await map.once('idle');
  await Promise.all(layers3d.map((layer) => layer.whenIdle()));
  ```

### Landmarks: models in the tiles

A feature that carries the numbers `anchor_lng` and `anchor_lat` is a model
built against the terrain around that point: a landmark that the tile build
wrote into the 3D layer face by face (Maptoolkit's `buildings3d` marks them
with `source: 'landmark'` and gives each face its `colour`). Such a feature is
placed as one rigid body, like a `GltfLayer` model:

- **With terrain** every vertex goes to its height in the model plus the
  terrain height at the anchor. Nothing is fitted to wall feet and no vertex
  follows the ground: the model's feet reach below the ground on purpose, and
  parts on lower ground than the anchor are below it in the model already.
- **Without terrain** nothing is cut off at the map. What lies below it shows
  through the flat map, and the fake AO at a wall foot starts at the model's
  own lowest point there.
- **One part.** All faces of the id are one building; they are not split into
  connected parts (a landmark is one id with tens of thousands of faces, which
  that search is not made for). It is drawn from the tile that holds the centre
  of its bounding box, so the tile build writes a landmark into that tile only.
- **Pieces across tiles.** A landmark that reaches far beyond that tile may
  come cut at the tile edges instead, each piece in its own tile with the same
  `id` and anchor: it then shows as soon as any of its tiles is loaded. Every
  piece is drawn from its own tile, and all pieces stand on one terrain height
  for their anchor: a tile does not sample the anchor for itself, it takes the
  height the other pieces stand on, and a new height (terrain arriving at the
  anchor) moves all pieces shown in the same frame. A sample from MapLibre's
  fallback — the anchor off the rendered terrain tiles, because it lies off
  screen — does not replace one from a rendered tile.

Give landmarks a layer of their own where they need other paint, or another
place among the style's layers, than the buildings — and leave them out of the
buildings' layer:

```js
const isLandmark = ['==', ['get', 'source'], 'landmark'];
map.addLayer(new Fill3DLayer({
  id: 'buildings-3d', source: 'buildings3d', 'source-layer': 'buildings3d',
  filter: ['!', isLandmark],
}));
map.addLayer(new Fill3DLayer({
  id: 'landmarks-3d', source: 'buildings3d', 'source-layer': 'buildings3d',
  filter: isLandmark,
  paint: { 'fill-3d-color': ['to-color', ['get', 'colour'], '#ffffff'] },
}));
```

The filter is applied before a feature's geometry is read, so the second layer
costs little on the tiles without a landmark.

### Experimental: fake ambient occlusion, extrusions, ground skirt

> Experimental: names and behaviour may still change. Try it on `ao.html`
> (`npm run dev`, then `/ao.html`); it takes the buildings' opacity from the
> style's 3D scene, or draws them opaque.

| option | default | description |
|---|---|---|
| `paint['fill-3d-ambient-occlusion-intensity']` | `0` (off) | `0..1`; constant, zoom or global-state expression (not per feature), evaluated every frame |
| `paint['fill-3d-ambient-occlusion-radius']` | `3` | metres: how far up the wall foot and out from an inner edge the darkening reaches |
| `paint['fill-3d-ambient-occlusion-ground-radius']` | `3` | metres: width of the darkened ground around the building feet; `0` = none |
| `extrusion` | — | `{ 'source-layer', filter?, height?, base? }`: also extrude a layer of 2D footprints from the same tiles (e.g. `buildings2d`); `height` defaults to `['get', 'height']`, `base` to `['coalesce', ['get', 'min_height'], 0]` |

- **Walls** darken towards their foot, and every face towards its inner
  (concave) edges: inner corners, roof valleys, walls rising from a lower roof.
  An inner edge is an edge two faces — of one building or of neighbours —
  share while each runs off to the front of the other: with exactly the same
  end points, or, for vertical edges, on the same column where they overlap
  (neighbours of different height). That needs tiles whose CityGML part is
  topologically clean, every contact of two faces an edge pair — as the
  buildings3d build makes it with its topology cleanup (vts,
  `MTK_BUILDINGS3D_TOPOLOGY=all`). On tiles
  as served today about a third of Vienna's inner edges get no darkening. OSM
  bodies and extrusions need no cleanup, except that a lower roof against a
  wall running on above it gets none. An inner edge darkens as much as the
  other face hides the sky: 1 + cos of the opening angle between the two
  faces, relative to a right angle — hardly at a shallow valley (0.13 at
  150°), half at 120°, as before at 90°, 1.7 times at 45°. A face darkens
  towards **all** its inner edges, however many: the worker lists them per
  tile in four small integer textures — per face a 4 m grid in its plane
  (faces with up to 4 edges: none, the fragment checks them all), per cell the edges whose reach
  (fill-3d-ambient-occlusion-radius) touches it — and each fragment checks the
  edges of its cell (1.6 on average in Vienna) exactly, from its position in
  the face's plane. Where foot and inner edge meet, the stronger of the two
  counts (no doubling).
- **Ground skirt:** a strip along every wall foot on the ground, draped on the
  terrain, mitred at corners and rounded at free ends. Wall feet facing each
  other (party walls, also where the neighbours split them differently) get
  none. Where strips overlap, only the strongest darkening counts: the skirt is
  drawn twice, first keeping the darkest shade per pixel in the framebuffer's
  alpha, then applying it once (a canvas without alpha falls back to
  multiplying). Add the layer below the labels, or they are darkened too.
- **Extrusions** replace a native `fill-extrusion` on the same footprints (hide
  that one). The footprints are clipped to the tile; roof and wall carry
  `type: 'roof' | 'wall'`, so `fill-3d-color` expressions work as on the 3D layer.
- **In two passes:** a tile shows its geometry first, without AO. Its worker
  keeps the parsed tile and, once no tile waits for its geometry, works out the
  inner edges, the AO attributes, the tables and the skirt for the vertices
  that are on the map already; the AO then fades in per tile (0.5 s). Measured
  on nine dense Vienna tiles, one thread: the geometry after about 2 s instead
  of about 5 s for a build in one go, the AO after about 5 s in all. The parsed
  tiles stay in memory until their AO pass — about 260 MB for those nine.
- **Cost:** with the intensity a constant `0` (the default) no inner edges
  are searched and no AO data is built or uploaded. With AO on, a vertex
  carries 8 more bytes (height above ground, face, plane position) and the
  tile its edge tables (dense Vienna tile ~1.4 MB), the worker searches the
  whole tile for inner edges; changing the AO radius rebuilds the tables,
  and terrain is sampled once per ground column (shared by a wall's top and
  bottom, the roof above and the skirt below), not per vertex. Per frame an
  opaque layer draws its buildings in one pass; a transparent one
  (`fill-3d-opacity` set) first lays down their depth, so that only the
  frontmost surface blends. Whether a layer is transparent is decided per frame:
  while its opacity is 1 for every feature (a zoom or pitch fade that has run its
  course) and no colour carries an alpha, it draws in the one pass of an opaque
  layer. Measured on an Intel Arc at 2560×1262 in dense
  Vienna, GPU time of the layer: 3.3 ms without AO, 4.0 ms with AO and skirt,
  5.1 ms with both when transparent — and 4.7 ms before, without AO, when
  every layer drew the pre-pass.
  `bench.html` compares all of this against `main` (`sh scripts/bench-baseline.sh`
  once), with the GPU time per pass where the browser has timer queries.
- **Known limits:** on steep, stepped terrain the skirt partly sinks into the
  ground (stripes). The extrusion expressions see the tile zoom and no global
  state. The intensity can't vary per feature.

---

## `GltfLayer`

Renders features as glTF models. Point features get one model each; lines get
models spaced along them; polygons get models scattered across them.

```js
import { GltfLayer } from '@maptoolkit/maplibre-3d-layers';

map.on('load', () => {
  map.addSource('vehicles', { type: 'geojson', data: feed });

  map.addLayer(new GltfLayer({
    id: 'vehicles-3d',
    source: 'vehicles',
    models: {
      bus:  'https://example.com/models/bus.glb',
      tram: 'https://example.com/models/tram.glb',
    },
    filter: ['==', ['get', 'in_service'], true],
    layout: {
      'model-id': ['match', ['get', 'route_type'], 0, 'tram', 'bus'],
    },
    paint: {
      'model-rotation': [0, 0, ['get', 'bearing']],   // heading, cw from north
      'model-scale': [1, 1, 1],
      'model-color': ['case', ['get', 'delayed'], '#ff5a3c', '#ffffff'],
      'model-opacity': ['interpolate', ['linear'], ['zoom'], 12, 0.25, 15, 1],
    },
  }));
});

// Live data: just push new positions, the layer follows.
setInterval(async () => map.getSource('vehicles').setData(await fetchFeed()), 2000);
```

It also works directly off a basemap's **own** vector source — no extra source,
just a filter. This plants a 3D tree on every `natural=tree` point, spaces trees
along every `tree_row`, and scatters them across every `wood` polygon:

```js
const MODELS = { leafy: '/models/tree1.glb', bushy: '/models/tree2.glb' };

// Vary every tree a little, so a row isn't a line of identical clones.
const SIZE = ['+', 0.7, ['/', ['%', ['id'], 9], 12]];   // 0.70 .. 1.37
const LOOK = {
  'model-scale': [SIZE, SIZE, SIZE],
  'model-rotation': [0, 0, ['%', ['id'], 360]],
};

// Single trees — Point geometry, one model each.
map.addLayer(new GltfLayer({
  id: 'trees-single',
  source: 'mtk',                     // the style's own vector source
  'source-layer': 'poi_label',
  filter: ['==', ['get', 'type'], 'tree'],
  minzoom: 15,
  models: MODELS,
  layout: { 'model-id': ['case', ['==', ['%', ['id'], 3], 0], 'bushy', 'leafy'] },
  paint: LOOK,
}));

// Tree rows (lines) AND woods (polygons) in ONE layer: 'model-placement'
// defaults to 'auto', so each feature is handled by its geometry type.
map.addLayer(new GltfLayer({
  id: 'trees-vegetation',
  source: 'mtk',
  'source-layer': 'natural',
  filter: ['in', ['get', 'type'], ['literal', ['tree_row', 'wood']]],
  minzoom: 15,
  models: MODELS,
  layout: {
    'model-id': ['case', ['==', ['%', ['id'], 3], 0], 'bushy', 'leafy'],
    'model-spacing': ['match', ['get', 'type'], 'tree_row', 9, 12],   // metres
  },
  paint: LOOK,
}));
```

That's all it takes, also for a dense forest on a strongly pitched map: by
default the layer places models only where they are on screen, keeps full
density near the camera and thins out towards the horizon, and draws distant
models as billboards — see [Performance and density](#performance-and-density).

### Options

| option | required | description |
|---|---|---|
| `id` | ✅ | MapLibre layer id |
| `source` | ✅ | id of a source already added to the map (`geojson` or `vector`) |
| `models` | ✅ | `{ id: url }` map of glTF/glb files; `layout['model-id']` picks one |
| `source-layer` | — | vector-tile layer to read; **required for vector sources** |
| `filter` | — | MapLibre filter expression; features that fail are dropped |
| `minzoom` / `maxzoom` | — | hidden below `minzoom` and at/above `maxzoom`; outside the range the layer costs nothing |
| `maxInstances` | — | instance budget (default `20000`); denser data is thinned out, far away first, see [Performance and density](#performance-and-density) |
| `avoid` | — | features that generated models keep clear of; default: the roads and buildings of a Maptoolkit basemap source, nothing on other sources, `[]` = nothing, see [Keeping clear of roads and buildings](#keeping-clear-of-roads-and-buildings) |
| `terrainSourceId` | — | raster-dem source for elevation; defaults to the map's terrain, also one switched on or changed after the layer was added |
| `doubleSided` | — | `false` draws front faces only, `true` both; default: automatic — front faces only for closed meshes, both for open ones such as leaf cards |
| `lighting` | — | `{ ambient, directional, environment }`, see [Lighting](#lighting) |
| `layout.visibility` | — | `'visible'` (default) / `'none'` |
| `layout['model-id']` | — | which entry of `models` a feature uses; defaults to the only model |
| `layout['model-placement']` | — | `'auto'` (default) / `'point'` / `'line'` / `'fill'`, see [Placement](#placement) |
| `layout['model-spacing']` | — | metres between models on lines and in polygons (default `25`) |
| `layout['model-thinning-distance']` | — | metres from the camera with full density; beyond, density halves every further such distance (default: ~2.5 km at z16, halving per zoom level; `Infinity` = off), see [Performance and density](#performance-and-density) |
| `layout['model-impostor-distance']` | — | metres from the camera beyond which models draw as billboards (default: ~800 m at z16, halving per zoom level; `Infinity` = off); the area a top-down view shows always stays full models, see [Performance and density](#performance-and-density) |
| `paint['model-scale']` | — | `[x, y, z]` factor on the model's own size (default `[1,1,1]`) |
| `paint['model-rotation']` | — | `[x, y, z]` degrees around `[east, north, up]`; `z` is a compass heading |
| `paint['model-translation']` | — | `[x, y, z]` metres along `[east, north, up]` (default `[0,0,0]`) |
| `paint['model-color']` | — | multiplied onto the model's own material colour (default: untinted) |
| `paint['model-opacity']` | — | multiplied onto the model's own alpha (default `1`) |

### Expressions

Every `layout` and `paint` value accepts a constant or a MapLibre expression over
`['zoom']`, the feature's properties, `['id']` and
[`['global-state', …]`](#global-state). The three-component properties
additionally accept **per-component** expressions, which is the only way to build
a vector out of values — the style spec itself has no syntax for it:

```js
'model-rotation': [0, 0, 90]                    // constant
'model-rotation': ['literal', [0, 0, 90]]       // an expression returning a 3-array
'model-rotation': [0, 0, ['get', 'bearing']]    // per-component
'model-scale': ['match', ['get', 'kind'],
   'tram', ['literal', [1, 1, 1]], ['literal', [2, 2, 2]]]
```

Properties are re-evaluated whenever the layer refreshes (see
[When instances update](#when-instances-update)), so zoom-driven values step at
the end of a zoom rather than continuously. The exception is a `model-opacity`
that is the same for every feature: it is evaluated every frame, so a zoom fade
is smooth.

### Sizing and orientation

`model-scale` is a **factor on the model's own size**, not an absolute size, and
its three components are `[width, height, length]` in the model's own frame.
Well-made glTF assets are modelled at real-world scale, so a 9 m tree at factor
`1` is 9 m tall, and the factor you want is `desired height / model height`:

```js
'model-scale': [1, 1, 1]       // as authored
'model-scale': 2.15            // shorthand: uniform on all three axes
'model-scale': [0.8, 1.6, 0.8] // slimmer and taller
```

A single number is shorthand for all three components, which is what you want
for plain "make it bigger".

Like everything else it can be data- or zoom-driven:

```js
'model-scale': (s => [s, s, s])(
  ['match', ['get', 'type'], 'tree_row', 1.3, 0.9]
)
```

Orientation follows the glTF convention that assets face **+Z** with their right
side at **−X**; the layer maps +Z to north and −X to east. So
`model-rotation: [0, 0, 0]` points a model north, and
`[0, 0, ['get', 'bearing']]` takes a plain compass bearing with no offset.
A georeferenced export with north at −Z and east at +X (Blender's glTF export of
a scene modelled east = +X, north = +Y) needs a 180° turn about the vertical
axis, in the file or as `model-rotation: [0, 0, 180]`. Up to 0.5.3 the layer
mapped +X to east and so drew every model mirrored.
`model-translation` is applied after rotation and scale — use its third component
to lift a model whose origin sits in its middle rather than at its feet.

### Placement

`layout['model-placement']` decides how a feature turns into models. `'auto'`,
the default, picks by geometry type — so **one layer can serve mixed geometry**
from the same source-layer:

| geometry | mode | result |
|---|---|---|
| `Point` / `MultiPoint` | `point` | one model per point; `model-spacing` unused |
| `LineString` / `MultiLineString` | `line` | a model every `model-spacing` metres along the line |
| `Polygon` / `MultiPolygon` | `fill` | models scattered across the area, holes left empty |

Setting it explicitly restricts the layer to that one mode; features whose
geometry doesn't match are skipped with a warning.

Models scattered across a polygon are **stable**: they keep their exact positions
while you pan and zoom, and they are irregular rather than laid out on a visible
grid. Along the edge a model may overhang by up to half the spacing, which keeps
the boundary looking natural rather than cut.

Models along a **line** hold their positions for as long as the source serves the
same geometry. If it hands over a more generalised version of the line at another
zoom, they are placed along the line it actually gets, and can shift.

Each generated model gets its **own stable `id`**, so `['%', ['id'], 9]` and
friends vary per model rather than per source feature — that is what keeps a tree
row from becoming a line of identical clones. Point features keep the id they
have in the source, so `['id']` still addresses the original feature there.

### Keeping clear of roads and buildings

A wood on the map usually runs on under the roads through it. On a **Maptoolkit
basemap source** (its TileJSON lists the layers `natural`, `road` and `building`)
models along lines and in polygons therefore keep clear of roads, railways, paths
and buildings by default, not of tunnels and squares. `avoid: []` switches that
off, and so does placing the models along `road` or in `building` itself.

For other sources, or other obstacles, `avoid` names them as vector-tile layers of
the **same source**:

```js
new GltfLayer({
  // …
  source: 'mtk',
  'source-layer': 'natural',
  avoid: [
    {
      'source-layer': 'road',
      filter: ['all', ['==', ['geometry-type'], 'LineString'], ['!=', ['get', 'crossing'], 'tunnel']],
      width: ['match', ['get', 'type'], 'motorway', 12, 'primary', 10, 'minor', 6, 'path', 2, 4],   // metres
    },
    { 'source-layer': 'building' },
  ],
});
```

| key | description |
|---|---|
| `source-layer` | vector-tile layer of the layer's own source (required) |
| `filter` | which of its features count (default: all lines and polygons) |
| `width` | width of line features in metres, constant or an expression (default `0`) |
| `margin` | metres kept clear beyond that width, or beyond a polygon's outline (default `0.5`, about the stem of a tree) |

- A model whose **anchor** lies on such a feature is left out; all others stay
  exactly where they are. A crown may still reach over a road.
- Models on point features are never left out: they stand where the data says.
- `width` is in metres on the ground, not the width the style draws, so the same
  models show at every zoom. Far away the tiles are more generalised, or lack
  small paths; there a model can go when you come closer.
- Vector sources only. Like the layer's own data, each `source-layer` needs a
  style layer that uses it, or MapLibre may not keep it in the tiles it cuts
  beyond the source's maxzoom.
- The expressions see the zoom of the tile and no global state.
- Each tile is indexed once, in steps spread over frames, and only where models
  are generated in or next to it.

### Performance and density

The defaults are tuned for dense vegetation on a strongly pitched map and
should rarely need changing. What the layer does on its own:

- **Only what's on screen.** Models are placed where the view meets the ground
  (plus a small margin at the sides and bottom), never across the whole
  bounding box of a rotated, pitched view. A large model (over 25 m) stays as
  long as any part of its box is on screen, not only its anchor: a 2 km bridge
  anchored at mid-span still shows at a tower, a tall tower whose foot is
  below the screen still shows its top. Its distance thinning counts from its
  nearest side.
- **Full density near the camera, thinner towards the horizon.** Up to
  `model-thinning-distance` from the camera everything is placed; beyond it the
  density halves every further `model-thinning-distance` — no hard edge.
- **A fixed budget, spent on the foreground.** If the view holds more than
  `maxInstances` models, the thinning distance shrinks, so far models go first.
  Which models remain is decided by a hash of their position: they sit exactly
  where they would at full density, and crossing the budget adds and removes
  models instead of rearranging them.
- **Billboards far away.** Beyond `model-impostor-distance` a model is only a few
  pixels tall, yet its full mesh would be most of the GPU cost. Each model is
  rendered once into a small texture, and distant instances show it on a
  camera-facing quad of two triangles. Colour and opacity carry over (a fade blends
  them like the full models); gloss and reflections don't, which is invisible at that size. Whatever a top-down view of
  the current zoom would show stays a full model, however far you tilt — so at
  0° pitch there are no billboards at all.
- **Cheap to draw.** Closed meshes skip their back faces, and materials only
  blend while `model-opacity` is actually below 1 (e.g. during a zoom fade-in).

With these defaults a forest of 20k trees at 72° pitch renders at 60 fps on a
MacBook Air.

`model-spacing` (metres, data- and zoom-driven) sets the density itself and is
the first thing to adjust for a different look.

#### Advanced tuning

All of these are optional; the defaults are shown.

```js
new GltfLayer({
  // …
  maxInstances: 20000,  // more = denser far away, but each rebuild (when a move ends) takes longer
  doubleSided: undefined, // true/false forces both/front faces instead of auto-detecting
  layout: {
    // full density up to this many metres from the camera; ~2.5 km at z16
    'model-thinning-distance': ['interpolate', ['exponential', 0.5], ['zoom'], 12, 40000, 20, 156.25],
    // billboards beyond this; ~800 m at z16, where a tree is ~20–30 px tall
    'model-impostor-distance': ['interpolate', ['exponential', 0.5], ['zoom'], 12, 12800, 20, 50],
  },
});
```

- Set `model-thinning-distance` to `Infinity` to thin uniformly instead (the whole
  view shares the budget, foreground included).
- Set `model-impostor-distance` to `Infinity` to always draw full meshes, e.g. for
  models whose look depends on the viewing angle; lower it for heavy models.
- Rendering cost of the full meshes is triangles × models near the camera, so
  prefer low-poly assets: a thousand copies of a 3.6k-triangle model render at
  60 fps, a thousand copies of a 109k-triangle showcase asset drop to 6 fps.

### Data sources

- **`geojson`** — the whole dataset is used, then narrowed to what's in view. No
  other layer is required, and the layer follows `setData()` / `updateData()`.
- **`vector`** — only features from tiles MapLibre has actually loaded are
  available, so **a normal style layer must consume the source**; otherwise the
  layer warns and stays empty. Pass `source-layer`.

### When instances update

The layer refreshes when the map stops moving and when the source's data changes
(once a burst of tiles has settled, and never mid-move). A camera that is set on
every frame (`jumpTo` in an animation loop, where every frame ends a move) does not
rebuild on every frame: while `moveend`s come less than 500 ms apart, the layer
rebuilds at most every 500 ms, only when the view shows something new (the centre
moved by more than 5 % of the canvas, the bearing by about 3°, the zoom by 0.07,
the pitch by 2°), and once more when they stop.
A terrain that is switched on, off or to another source rebuilds the instances
on the new heights. A new exaggeration of the same terrain rebuilds nothing: the
instances stand on the terrain at exaggeration 1, and the vertex shader raises
or lowers each with the ground under it in every frame, in step with the
terrain surface.
A rebuild does not block the frame it starts in: it takes at most 3 ms of a frame
and goes on in the next ones; the instances on screen stay until the new ones are
complete. The features of a tiled source are read once per tile, not on every
rebuild, and a newly loaded tile per slice (via MapLibre internals; where they
are missing, through `map.querySourceFeatures` as before). For point features
(single trees, say) a rebuild only decides which of them are on screen: where
they stand and what `model-id`, `model-rotation`, `model-scale`,
`model-translation`, `model-color` and a per-feature `model-opacity` give for
them is worked out once per feature and kept while its tile is loaded —
evaluated anew when the global state these expressions read changes, or the
zoom if one of them reads it. Instances generated along lines and inside
polygons (rows of trees, woods) are placed anew on every rebuild — which of
them a view shows depends on the view — but what the expressions give for an
instance is kept from one rebuild to the next, and a feature's geometry is
converted once.
`layer.isIdle()` tells whether the instances are those of the view as it is (the
models loaded, no rebuild due or in progress), `await layer.whenIdle()` waits for
that. Both speak for the layer alone: source tiles the map is still loading bring
more to place, so wait for the map's `idle` first.
Positions jump straight to their new location — there is no interpolation between
updates. `paint`, `layout` and `visibility` are read once when the layer is added;
custom layers have no `setPaintProperty`.

### Lighting

Direction and colour follow the style's `light` property (including
`anchor: 'viewport'`, which rotates with the bearing). The `lighting` option only
scales the magnitudes:

```js
lighting: { ambient: 1.5, directional: 2.5, environment: 0.7 }  // defaults
```

`environment` adds a soft all-round light that metallic and glossy materials need
in order to show anything at all; set it to `0` to switch it off.

---

## Global state

Both layers read MapLibre's global state, like native layers do: set a value with
`map.setGlobalStateProperty()` (or the style's root `state`) and read it with
`['global-state', name]`. MapLibre has no `['pitch']` expression, so camera-driven
styling feeds the camera in from outside:

```js
const syncPitch = () => map.setGlobalStateProperty('pitch', Math.round(map.getPitch()));
map.on('pitch', syncPitch);
syncPitch();

// Faded in by zoom, or by pitch when tilted — the same expression works for
// fill-extrusion-opacity, fill-3d-opacity and model-opacity.
const opacity = ['interpolate', ['linear'], ['zoom'],
  16, ['max', 0, ['/', ['global-state', 'pitch'], 85]],
  17, ['max', 0.3, ['/', ['global-state', 'pitch'], 85]]];
```

How fast a change shows:

- **Opacity that is the same for every feature** (`fill-3d-opacity`,
  `model-opacity` over zoom and global state only): every frame.
- **Other colour and opacity values** (`fill-3d-color`, `model-color`, or an
  opacity that also reads feature data): re-evaluated on the next frame after
  the global state changes.
- **Everything else on `GltfLayer`** (`filter`, `model-id`, scale, rotation,
  placement, …): on the next rebuild — right away while the map is still,
  otherwise when the move ends.

Keep the values coarse (e.g. whole degrees): every `setGlobalStateProperty` is a
style change. With terrain, many of them during an animation cost frames.

## Requirements

MapLibre GL JS **≥6** and three.js **≥0.160**, both peer dependencies. No special
bundler or worker configuration is needed.

All layers of this library on a map draw with one three.js renderer on the map's
WebGL context: the shader programs and the light environment of the glTF
materials are made once per map, not once per layer.

## Limitations

**`Fill3DLayer`**

- The `buildings3d` source-layer must not be consumed by a native style layer —
  put `fill-extrusion` on `buildings2d`.
- Meshes are not occluded by terrain in front of them.
- On a strongly pitched map, the nearest foreground may briefly stay flat.

**`GltfLayer`**

- No skinned meshes and no animations — skinned meshes are skipped with a warning.
- Models on a line can shift if the source serves a differently generalised
  version of that line at another zoom. Models in a polygon are unaffected.
- Draco- and KTX2-compressed glTF files are not supported yet.
- Billboards turn about the vertical axis only and are baked once per model from
  one side, so strongly asymmetric models look the same from every direction far
  away. Set `model-impostor-distance` to `Infinity` for those.
- No interpolation between source updates.

**Both**

- `paint`, `layout` and `visibility` are fixed once the layer has been added —
  drive changing values through [global state](#global-state).

## Development

```bash
npm install
npm run dev        # dev server with both demos
npm run typecheck
npm run build
```

`/` renders the `buildings3d` source over Vienna; `/gltf.html` plants 3D trees on
the maptoolkit basemap's own vegetation data. Both use maptoolkit endpoints; the
demo tree models come from [BabylonJS/Assets](https://github.com/BabylonJS/Assets)
(CC-BY-4.0).

## License

MIT
