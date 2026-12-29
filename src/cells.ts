/**
 * A tile covers more ground than the screen shows once the map is zoomed in, so
 * its triangles are kept sorted by where they are: in the cells of a square
 * grid, the cells along a Z-order curve. A square of cells is then one stretch
 * of the index buffer, and what the view does not reach is not drawn.
 */
import type { Matrix4 } from 'three';

/** Levels below the whole tile: 4 ** 4 = 256 cells, about 100 m wide for a z14 tile at 48° north. */
const LEVELS = 4;
const SIDE = 1 << LEVELS;
const CELLS = SIDE * SIDE;
/** All squares of cells, from the whole tile (0) to the cells; the four in square `i` are 4 * i + 1 to 4 * i + 4. */
const NODES = (4 * CELLS - 1) / 3;
const FIRST_CELL = NODES - CELLS;
/** A square with at most this many indices is drawn whole. */
const WHOLE = 1536;
/** Stretches closer than this many indices are drawn as one: a draw call costs more than these triangles. */
const GAP = 6000;
/** Metres around the boxes, for the rounding of the positions on the GPU. */
const PAD = 0.1;

export interface Cells {
  /** Per square of cells the box around its triangles: min x, y, z, max x, y, z. */
  boxes: Float32Array;
  /** Where each cell's indices start, and the end of the last. */
  start: Uint32Array;
}

/** The bits of a column or row, spread out to every second bit (see LEVELS). */
const SPREAD = Uint8Array.from({ length: SIDE }, (_, v) => {
  let out = 0;
  for (let b = 0; b < LEVELS; b++) out |= ((v >> b) & 1) << (2 * b);
  return out;
});

/** Sorts the triangles of `index` by cell, in place; within a cell they keep their order. */
export function sortIntoCells(position: Float32Array, index: Uint16Array | Uint32Array): Cells {
  let minX = Infinity, minZ = Infinity, maxX = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < position.length; i += 3) {
    const x = position[i], z = position[i + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const perX = SIDE / Math.max(maxX - minX, 1e-6);
  const perZ = SIDE / Math.max(maxZ - minZ, 1e-6);

  const triangles = index.length / 3;
  const cell = new Uint8Array(triangles);
  const start = new Uint32Array(CELLS + 1);
  const boxes = new Float32Array(NODES * 6);
  for (let n = 0; n < NODES; n++) {
    boxes.fill(Infinity, n * 6, n * 6 + 3);
    boxes.fill(-Infinity, n * 6 + 3, n * 6 + 6);
  }
  for (let t = 0; t < triangles; t++) {
    const a = index[t * 3] * 3, b = index[t * 3 + 1] * 3, c = index[t * 3 + 2] * 3;
    const col = Math.min(SIDE - 1, Math.floor(((position[a] + position[b] + position[c]) / 3 - minX) * perX));
    const row = Math.min(SIDE - 1, Math.floor(((position[a + 2] + position[b + 2] + position[c + 2]) / 3 - minZ) * perZ));
    const n = SPREAD[Math.max(0, col)] | (SPREAD[Math.max(0, row)] << 1);
    cell[t] = n;
    start[n + 1] += 3;
    const box = (FIRST_CELL + n) * 6;
    for (let k = 0; k < 3; k++) {
      const low = Math.min(position[a + k], position[b + k], position[c + k]);
      const high = Math.max(position[a + k], position[b + k], position[c + k]);
      if (low < boxes[box + k]) boxes[box + k] = low;
      if (high > boxes[box + 3 + k]) boxes[box + 3 + k] = high;
    }
  }
  for (let n = NODES - 1; n > 0; n--) {
    const up = ((n - 1) >> 2) * 6;
    for (let k = 0; k < 3; k++) {
      boxes[up + k] = Math.min(boxes[up + k], boxes[n * 6 + k]);
      boxes[up + 3 + k] = Math.max(boxes[up + 3 + k], boxes[n * 6 + 3 + k]);
    }
  }
  for (let n = 0; n < CELLS; n++) start[n + 1] += start[n];

  const from = index.slice();
  const next = start.slice();
  for (let t = 0; t < triangles; t++) {
    const to = next[cell[t]];
    next[cell[t]] += 3;
    index[to] = from[t * 3];
    index[to + 1] = from[t * 3 + 1];
    index[to + 2] = from[t * 3 + 2];
  }
  return { boxes, start };
}

const planes = new Float64Array(24);
let cells: Cells;
let low = 0;
let high = 0;
let ranges: number[] = [];

/**
 * The stretches of the index buffer (start, count, start, count …) with
 * everything `clip` (tile metres to clip space) shows, for vertices drawn
 * between `lowest` and `highest` metres above the heights in the boxes (those
 * below 0 come up to 0 on a map without terrain).
 */
export function visibleRanges(of: Cells, clip: Matrix4, lowest: number, highest: number): number[] {
  const m = clip.elements;
  // left, right, bottom, top, near, far: w ± x, w ± y, w ± z >= 0
  for (let p = 0; p < 6; p++) {
    const row = p >> 1;
    const sign = p & 1 ? -1 : 1;
    for (let k = 0; k < 4; k++) planes[p * 4 + k] = m[k * 4 + 3] + sign * m[k * 4 + row];
  }
  cells = of;
  low = lowest - PAD;
  high = highest + PAD;
  ranges = [];
  visit(0, 0, CELLS, 63);
  return ranges;
}

/** One square of cells (`first`, `count`), against the planes (bits) its parent is not wholly inside of. */
function visit(node: number, first: number, count: number, against: number) {
  const { boxes, start } = cells;
  const from = start[first];
  const indices = start[first + count] - from;
  if (!indices) return;
  const b = node * 6;
  const x0 = boxes[b] - PAD, y0 = boxes[b + 1] + low, z0 = boxes[b + 2] - PAD;
  const x1 = boxes[b + 3] + PAD, y1 = Math.max(boxes[b + 4], 0) + high, z1 = boxes[b + 5] + PAD;
  let left = against;
  for (let p = 0; p < 6; p++) {
    if (!(against & (1 << p))) continue;
    const x = planes[p * 4], y = planes[p * 4 + 1], z = planes[p * 4 + 2], w = planes[p * 4 + 3];
    // The corner farthest along the plane's normal, then the opposite one.
    if (x * (x > 0 ? x1 : x0) + y * (y > 0 ? y1 : y0) + z * (z > 0 ? z1 : z0) + w < 0) return;
    if (x * (x > 0 ? x0 : x1) + y * (y > 0 ? y0 : y1) + z * (z > 0 ? z0 : z1) + w >= 0) left &= ~(1 << p);
  }
  if (left && count > 1 && indices > WHOLE) {
    const quarter = count / 4;
    for (let c = 0; c < 4; c++) visit(node * 4 + 1 + c, first + c * quarter, quarter, left);
    return;
  }
  const last = ranges.length - 2;
  if (last >= 0 && from - (ranges[last] + ranges[last + 1]) <= GAP) ranges[last + 1] = from + indices - ranges[last];
  else ranges.push(from, indices);
}
