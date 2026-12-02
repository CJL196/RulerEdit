import type { State, XY, XYZ, Ruler } from './types.ts';
import { t } from './i18n.ts';

export function resolvePixel(state: State, id: string, seen = new Set<string>()): XY | null {
  if (seen.has(id)) return null;
  seen.add(id);
  const point = state.points[id];
  if (!point) return null;
  return point.bind ? resolvePixel(state, point.bind, seen) : point.pixel;
}

export function lift(pixel: XY, depth: Float32Array, width: number, height: number, k: number[][]): XYZ | null {
  const [u, v] = pixel;
  if (![u, v].every(Number.isFinite) || u < 0 || v < 0 || u >= width || v >= height) return null;
  const ui = Math.min(width - 1, Math.floor(u + .5));
  const vi = Math.min(height - 1, Math.floor(v + .5));
  const z = depth[vi * width + ui];
  if (!Number.isFinite(z) || z <= 1e-8) return null;
  return [(u - k[0][2]) * z / k[0][0], (v - k[1][2]) * z / k[1][1], z];
}
export const distance = (a: XYZ, b: XYZ) => Math.hypot(...a.map((x, i) => x - b[i]));
export function project(p: XYZ, k: number[][]): XY {
  if (!p.every(Number.isFinite) || p[2] <= 1e-8) throw new Error(t('projectionError'));
  return [k[0][0] * p[0] / p[2] + k[0][2], k[1][1] * p[1] / p[2] + k[1][2]];
}
export function ruler(state: State, depth: Float32Array, width: number, height: number, k: number[][]): Ruler {
  if (!Number.isFinite(state.ratio) || state.ratio <= 0) throw new Error(t('positiveScale'));
  if (!Number.isFinite(state.alpha) || state.alpha < 0 || state.alpha > 1) throw new Error(t('anchorBounds'));
  if (state.kind === 'move' && state.alpha !== 0) throw new Error(t('moveAnchor'));
  const xyz: Record<string, XYZ> = {};
  for (const id of ['R0', 'R1', 'A', 'B', 'P']) {
    const pixel = resolvePixel(state, id);
    if (!pixel) throw new Error(t('placeMissing', id));
    const p = lift(pixel, depth, width, height, k);
    if (!p) throw new Error(t('retainedPoint', id));
    xyz[id] = p;
  }
  const referenceLength = distance(xyz.R0, xyz.R1);
  if (referenceLength < 1e-8) throw new Error(t('zeroReference'));
  const baseline = distance(xyz.A, xyz.B);
  if (baseline < 1e-8) throw new Error(t('axisCoincident'));
  const direction = xyz.B.map((x, i) => (x - xyz.A[i]) / baseline) as XYZ;
  const length = state.ratio * referenceLength;
  const endpoints = [
    xyz.P.map((x, i) => x - state.alpha * length * direction[i]),
    xyz.P.map((x, i) => x + (1 - state.alpha) * length * direction[i]),
  ] as [XYZ, XYZ];
  const pixels = endpoints.map(p => project(p, k)) as [XY, XY];
  return { xyz, endpoints, pixels, direction, referenceLength, length };
}

export function rulerPair(state: State, depth: Float32Array, width: number, height: number, k: number[][]) {
  const primary = ruler(state, depth, width, height, k);
  if (!state.companion) return { primary, companion: null };
  const other = state.companion, coupling = state.coupling;
  if (!coupling) throw new Error(t('noCoupling'));
  const secondaryState = { ...state, kind: other.kind, ratio: other.target_length_ratio_d,
    alpha: other.anchor_fraction, points: Object.fromEntries(Object.entries(other.pixels).map(([id, pixel]) => [id, { pixel }])) };
  const companion = ruler(secondaryState, depth, width, height, k);
  const move = state.kind === 'move' ? primary : companion;
  const resize = state.kind === 'resize' ? primary : companion;
  const delta = move.direction.map(value => value * move.length) as XYZ;
  if (coupling.transport_resize) {
    if (coupling.type !== 'translated_span') throw new Error(t('extentFixed'));
    resize.endpoints = resize.endpoints.map(point => point.map((value, i) => value + delta[i])) as [XYZ, XYZ];
    resize.pixels = resize.endpoints.map(point => project(point, k)) as [XY, XY];
  }
  const start = lift(coupling.source_start, depth, width, height, k);
  const end = lift(coupling.source_end, depth, width, height, k);
  if (!start || !end) throw new Error(t('couplingDepth'));
  const expected = [
    start.map((value, i) => value + (coupling.type === 'translated_span' ? delta[i] : 0)),
    end.map((value, i) => value + delta[i]),
  ] as [XYZ, XYZ];
  const error = Math.max(...resize.endpoints.map((point, i) => distance(point, expected[i])));
  if (error > Math.max(1e-7, move.referenceLength * .001)) throw new Error(t('conflictingRulers'));
  return { primary, companion };
}

export function validateBindings(state: State): boolean {
  return Object.entries(state.points).every(([id, point]) => !point || !!resolvePixel(state, id));
}

export function movePoint(state: State, id: string, pixel: XY, snapTo: string | null = null) {
  // Detach only the selected role. Other members keep their shared old location.
  const old = resolvePixel(state, id);
  for (const [other, point] of Object.entries(state.points)) {
    if (other !== id && point?.bind === id && old) state.points[other] = { pixel: [...old] };
  }
  const target = snapTo && snapTo !== id ? resolvePixel(state, snapTo) : null;
  state.points[id] = target ? { pixel: [...target], bind: snapTo } : { pixel: [...pixel] };
  if (!validateBindings(state)) {
    state.points[id] = { pixel: [...pixel] };
  }
}
