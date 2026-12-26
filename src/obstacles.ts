/**
 * What generated instances keep clear of (`avoid`): roads, buildings and the
 * like from the same vector tiles, so that a tree scattered over a wood does
 * not stand on the road through it.
 *
 * Pure geometry, like placement.ts. A tile's obstacles are indexed once, in tile
 * units, and tell whether one of them covers a position. The caller asks every
 * tile whose obstacles may reach the position ({@link TileObstacles.near}), so
 * the answer does not depend on which piece of a wood the position came from,
 * and the instances hold still.
 */

import { fromMercY, fromUnitX, fromUnitY, mercatorScale } from './placement';

/** One rule of `avoid`, compiled. */
export interface AvoidRule {
  sourceLayer: string;
  /** `props` are the feature's own, `type` its MVT geometry type. */
  filter: (zoom: number, feature: TileFeature) => boolean;
  /** Width of a line feature in metres. */
  width: (zoom: number, props: Record<string, unknown>, id?: string | number) => number;
  /** Metres kept clear beyond the line's width or the polygon's outline. */
  margin: number;
}

/** The parts of a `VectorTileFeature` that are read. */
export interface TileFeature {
  type: number;
  properties: Record<string, unknown>;
  id?: string | number;
  loadGeometry(): { x: number; y: number }[][];
}

export interface TileLayer {
  length: number;
  extent: number;
  feature(i: number): TileFeature;
}

/** A rectangle in mercator metres. */
export type Area = readonly [minX: number, minY: number, maxX: number, maxY: number];

/** Grid cells along each side of a tile: about 13 m each at z15 in mid latitudes. */
const CELLS = 64;
/** Half a cell's diagonal. */
const CELL_RADIUS = Math.SQRT1_2;
/** A polygon whose bounds touch at most this many cells (a house) is entered into all of them. */
const SMALL_SHAPE = 16;

/** While a tile is indexed, it takes a step after this many features. */
const FEATURE_STEP = 64;

/** Numbers per line segment in `segments`: both ends, and the distance kept, squared. */
const SEGMENT = 5;

/** Flat `[x0, y0, x1, y1, …]` in grid cells. */
type Ring = number[];

interface Shape {
  rings: Ring[];
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  margin: number;
}

/** The obstacles of one tile. */
export class TileObstacles {
  /** The tile in mercator metres. */
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  /** Whether {@link index} has run to its end. */
  ready = false;

  private readonly segments: number[] = [];
  private readonly shapes: Shape[] = [];
  /** Per grid cell what may cover it: a segment as its number, a shape as -1 - its number. */
  private cells: (number[] | undefined)[] = [];
  /** Cells a polygon covers entirely. */
  private full = new Uint8Array(0);
  /** How far an obstacle of this tile reaches at most, in mercator metres. */
  private reach = 0;

  constructor(
    x: number,
    y: number,
    private readonly z: number,
  ) {
    const n = 2 ** z;
    this.minX = fromUnitX(x / n);
    this.maxX = fromUnitX((x + 1) / n);
    this.maxY = fromUnitY(y / n);
    this.minY = fromUnitY((y + 1) / n);
  }

  /** Whether a position lies in the tile or as near to it as its obstacles reach. */
  near(x: number, y: number): boolean {
    const r = this.reach;
    return x >= this.minX - r && x <= this.maxX + r && y >= this.minY - r && y <= this.maxY + r;
  }

  /**
   * Read the tile's obstacles, as steps that can be spread over frames. Only what
   * comes near one of `areas` (where instances are placed) is kept, as most of a
   * town's buildings are nowhere near a wood, and what reaches across the tile's
   * edge: a tile's own copy of its surroundings can end closer than half a
   * motorway (MapLibre cuts tiles beyond the source's maxzoom that tightly).
   */
  *index(layers: Record<string, TileLayer>, rules: AvoidRule[], areas: Area[]): Generator<void, void, void> {
    const perMetre = mercatorScale(fromMercY((this.minY + this.maxY) / 2)) / (this.maxX - this.minX);
    this.cells = new Array(CELLS * CELLS);
    this.full = new Uint8Array(CELLS * CELLS);
    let count = 0;
    for (const rule of rules) {
      const layer = layers[rule.sourceLayer];
      if (!layer) continue;
      // All in grid cells, whatever the layer's extent.
      const scale = CELLS / layer.extent;
      const metre = perMetre * CELLS;
      const local = areas.map((a) => [this.u(a[0]), this.v(a[3]), this.u(a[2]), this.v(a[1])]);
      const wanted = ({ minX, minY, maxX, maxY }: Shape): boolean =>
        minX < 0 || minY < 0 || maxX > CELLS || maxY > CELLS || local.some((a) => a[0] <= maxX && a[2] >= minX && a[1] <= maxY && a[3] >= minY);
      for (let i = 0; i < layer.length; i++) {
        if (++count % FEATURE_STEP === 0) yield;
        const feature = layer.feature(i);
        if (feature.type === 1 || !rule.filter(this.z, feature)) continue;
        const isLine = feature.type === 2;
        const reach = (rule.margin + (isLine ? Math.max(0, rule.width(this.z, feature.properties, feature.id)) / 2 : 0)) * metre;
        const rings = feature.loadGeometry().map((points) => toRing(points, scale));
        // A feature may hold a whole quarter's houses: each is a shape of its own.
        for (const part of isLine ? rings.map((ring) => [ring]) : polygonsOf(rings)) {
          const shape = shapeOf(part, reach);
          if (!wanted(shape)) continue;
          this.reach = Math.max(this.reach, (reach / CELLS) * (this.maxX - this.minX));
          if (isLine) this.addLine(part[0], reach);
          else this.addShape(shape);
        }
      }
    }
    this.ready = true;
  }

  /** Whether an obstacle covers a position (mercator metres) in or just around the tile. */
  covers(mercX: number, mercY: number): boolean {
    const x = this.u(mercX);
    const y = this.v(mercY);
    const at = cellOf(y) * CELLS + cellOf(x);
    if (this.full[at]) return true;
    const cell = this.cells[at];
    if (!cell) return false;
    const s = this.segments;
    for (const item of cell) {
      if (item < 0) {
        const shape = this.shapes[-1 - item];
        if (x >= shape.minX && x <= shape.maxX && y >= shape.minY && y <= shape.maxY && inShape(shape, x, y)) return true;
      } else {
        const i = item * SEGMENT;
        if (distance2(x, y, s[i], s[i + 1], s[i + 2], s[i + 3]) < s[i + 4]) return true;
      }
    }
    return false;
  }

  /** Mercator metres to grid cells. */
  private u(x: number): number {
    return ((x - this.minX) / (this.maxX - this.minX)) * CELLS;
  }
  private v(y: number): number {
    return ((this.maxY - y) / (this.maxY - this.minY)) * CELLS;
  }

  private addLine(line: Ring, reach: number) {
    for (let i = 2; i < line.length; i += 2) {
      const n = this.segments.length / SEGMENT;
      this.segments.push(line[i - 2], line[i - 1], line[i], line[i + 1], reach * reach);
      this.eachCellNear(line[i - 2], line[i - 1], line[i], line[i + 1], reach, (x, y) => this.enter(n, x, y));
    }
  }

  private addShape(shape: Shape) {
    this.shapes.push(shape);
    const item = -this.shapes.length;
    const x0 = cellOf(shape.minX);
    const y0 = cellOf(shape.minY);
    const x1 = cellOf(shape.maxX);
    const y1 = cellOf(shape.maxY);
    // A large one is only tested in the cells along its outline.
    const outline = (x1 - x0 + 1) * (y1 - y0 + 1) > SMALL_SHAPE ? new Set<number>() : undefined;
    if (outline) {
      for (const ring of shape.rings) {
        for (let i = 2; i < ring.length; i += 2) {
          this.eachCellNear(ring[i - 2], ring[i - 1], ring[i], ring[i + 1], shape.margin, (x, y) => outline.add(y * CELLS + x));
        }
      }
    }
    for (let y = y0; y <= y1; y++) {
      // Between two cells on the outline all are inside or none.
      let inside: boolean | undefined;
      for (let x = x0; x <= x1; x++) {
        if (!outline || onEdge(x, y) || outline.has(y * CELLS + x)) {
          this.enter(item, x, y);
          inside = undefined;
        } else if ((inside ??= inShape(shape, x + 0.5, y + 0.5))) this.full[y * CELLS + x] = 1;
      }
    }
  }

  /** The cells within `reach` of a segment. Not all cells of its bounds: a long diagonal stretch passes by most of them. */
  private eachCellNear(ax: number, ay: number, bx: number, by: number, reach: number, visit: (x: number, y: number) => void) {
    const near = (reach + CELL_RADIUS) ** 2;
    const x0 = cellOf(Math.min(ax, bx) - reach);
    const x1 = cellOf(Math.max(ax, bx) + reach);
    const y1 = cellOf(Math.max(ay, by) + reach);
    for (let y = cellOf(Math.min(ay, by) - reach); y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (onEdge(x, y) || distance2(x + 0.5, y + 0.5, ax, ay, bx, by) < near) visit(x, y);
      }
    }
  }

  private enter(item: number, x: number, y: number) {
    (this.cells[y * CELLS + x] ??= []).push(item);
  }
}

/** The outermost cells also hold what lies beyond the tile's edge. */
const onEdge = (x: number, y: number): boolean => x === 0 || y === 0 || x === CELLS - 1 || y === CELLS - 1;
const cellOf = (v: number): number => Math.max(0, Math.min(CELLS - 1, Math.floor(v)));

function toRing(points: { x: number; y: number }[], scale: number): Ring {
  const ring: Ring = [];
  for (const p of points) ring.push(p.x * scale, p.y * scale);
  return ring;
}

/** A tile feature's rings per polygon: an outer ring, wound like the first one, and its holes. */
function polygonsOf(rings: Ring[]): Ring[][] {
  const polygons: Ring[][] = [];
  let outer = 0;
  for (const ring of rings) {
    let twice = 0;
    for (let i = 2; i < ring.length; i += 2) twice += ring[i - 2] * ring[i + 1] - ring[i] * ring[i - 1];
    if (!twice) continue;
    outer ||= Math.sign(twice);
    if (Math.sign(twice) === outer) polygons.push([ring]);
    else polygons[polygons.length - 1].push(ring);
  }
  return polygons;
}

function shapeOf(rings: Ring[], margin: number): Shape {
  const shape: Shape = { rings, minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity, margin };
  for (const ring of rings) {
    for (let i = 0; i < ring.length; i += 2) {
      shape.minX = Math.min(shape.minX, ring[i] - margin);
      shape.maxX = Math.max(shape.maxX, ring[i] + margin);
      shape.minY = Math.min(shape.minY, ring[i + 1] - margin);
      shape.maxY = Math.max(shape.maxY, ring[i + 1] + margin);
    }
  }
  return shape;
}

/** Inside a polygon (even-odd over all rings, so courtyards stay free) or within its margin. */
function inShape(shape: Shape, x: number, y: number): boolean {
  const near = shape.margin * shape.margin;
  let inside = false;
  for (const ring of shape.rings) {
    for (let i = 2; i < ring.length; i += 2) {
      const [ax, ay, bx, by] = [ring[i - 2], ring[i - 1], ring[i], ring[i + 1]];
      if (distance2(x, y, ax, ay, bx, by) < near) return true;
      if (ay > y !== by > y && x < ax + ((y - ay) / (by - ay)) * (bx - ax)) inside = !inside;
    }
  }
  return inside;
}

/** Squared distance from a point to a segment. */
function distance2(x: number, y: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax;
  const dy = by - ay;
  const l2 = dx * dx + dy * dy;
  const t = l2 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0;
  const ex = ax + t * dx - x;
  const ey = ay + t * dy - y;
  return ex * ex + ey * ey;
}
