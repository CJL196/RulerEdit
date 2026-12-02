import test from 'node:test';
import assert from 'node:assert/strict';
import { lift, movePoint, project, resolvePixel, ruler, rulerPair, validateBindings } from '../src/geometry.ts';
import { initialState } from '../src/types.ts';

const width = 100, height = 80;
const depth = new Float32Array(width * height).fill(4);
const k = [[100, 0, 50], [0, 100, 40], [0, 0, 1]];
function state() {
  const result = initialState();
  result.points = { R0: { pixel: [10, 30] }, R1: { pixel: [40, 30] },
    A: { pixel: [20, 50] }, B: { pixel: [80, 50] }, P: { pixel: [20, 50], bind: 'A' } };
  return result;
}
function close(a: number, b: number, tolerance = 1e-7) { assert.ok(Math.abs(a - b) < tolerance, `${a} != ${b}`); }

test('dual final extent retains source exposure and rejects independently changed scale', () => {
  const s = state();
  s.kind = 'move'; s.alpha = 0; s.ratio = .4;
  s.points.B = { pixel: [50, 50] }; s.points.P = { pixel: [50, 50] };
  s.companion = { kind: 'resize', pixels: { R0: [10, 30], R1: [40, 30], A: [20, 50],
    B: [50, 50], P: [20, 50] }, target_length_ratio_d: 1.4, anchor_fraction: 0 };
  s.coupling = { type: 'final_extent', source_start: [20, 50], source_end: [50, 50],
    transport_resize: false, description: 'Fixed datum to drawer front' };
  const pair = rulerPair(s, depth, width, height, k);
  close(pair.companion!.pixels[1][0], 62);
  s.companion.target_length_ratio_d = .4;
  assert.throws(() => rulerPair(s, depth, width, height, k), /MOVE and RESIZE disagree/);
});
test('dual rigid span transports final endpoints without changing the source anchor', () => {
  const s = state();
  s.kind = 'move'; s.alpha = 0; s.ratio = .4;
  s.points.B = { pixel: [50, 50] }; s.points.P = { pixel: [50, 50] };
  s.companion = { kind: 'resize', pixels: { R0: [10, 30], R1: [40, 30], A: [20, 50],
    B: [50, 50], P: [20, 50] }, target_length_ratio_d: 1, anchor_fraction: 0 };
  s.coupling = { type: 'translated_span', source_start: [20, 50], source_end: [50, 50],
    transport_resize: true, description: 'Rigid desktop span moves with its assembly' };
  const before = structuredClone(s);
  const pair = rulerPair(s, depth, width, height, k);
  close(pair.companion!.pixels[0][0], 32);
  close(pair.companion!.pixels[1][0], 62);
  assert.deepEqual(s, before);
});
test('fraction shifts the ruler, retains P and AB, preserves length', () => {
  const s = state(), before = structuredClone(s.points);
  s.ratio = 1.7; s.alpha = .371;
  const r = ruler(s, depth, width, height, k);
  close(r.length / r.referenceLength, 1.7);
  for (let i = 0; i < 3; i++) close(r.xyz.P[i], r.endpoints[0][i] + s.alpha * (r.endpoints[1][i] - r.endpoints[0][i]));
  assert.deepEqual(s.points, before);
  const first = r.endpoints;
  s.alpha = .372;
  const next = ruler(s, depth, width, height, k);
  close(next.length, r.length);
  assert.notDeepEqual(next.endpoints, first);
  assert.deepEqual(next.xyz.P, r.xyz.P);
});
test('drag P detaches it and retains A/B and other merged roles', () => {
  const s = state();
  s.points.M = { pixel: [20, 50], bind: 'P' };
  movePoint(s, 'P', [33, 42]);
  assert.deepEqual(resolvePixel(s, 'A'), [20, 50]);
  assert.deepEqual(resolvePixel(s, 'B'), [80, 50]);
  assert.deepEqual(resolvePixel(s, 'M'), [20, 50]);
  assert.deepEqual(resolvePixel(s, 'P'), [33, 42]);
});
test('drag a merged root leaves attached roles at the old location', () => {
  const s = state();
  movePoint(s, 'A', [35, 50]);
  assert.deepEqual(resolvePixel(s, 'P'), [20, 50]);
  assert.deepEqual(resolvePixel(s, 'A'), [35, 50]);
});
test('explicit snap binds positions; subsequent standalone drag splits them', () => {
  const s = state();
  movePoint(s, 'P', [11, 30], 'R0');
  assert.deepEqual(resolvePixel(s, 'P'), [10, 30]);
  assert.equal(s.points.P!.bind, 'R0');
  movePoint(s, 'P', [12, 31]);
  assert.deepEqual(resolvePixel(s, 'R0'), [10, 30]);
  assert.equal(s.points.P!.bind, undefined);
});
test('invalid and missing center depths are not replaced by neighbors', () => {
  const data = depth.slice();
  data[30 * width + 10] = NaN;
  assert.equal(lift([10.2, 30.2], data, width, height, k), null);
  assert.throws(() => ruler(state(), data, width, height, k), /no center depth/);
});
test('nearest pixel center keeps requested floating point ray', () => {
  const data = depth.slice();
  data[30 * width + 11] = 7;
  const p = lift([10.5, 30.1], data, width, height, k)!;
  close(p[2], 7);
  close(p[0], (10.5 - 50) * 7 / 100);
  assert.deepEqual(project(p, k), [10.5, 30.1]);
});
test('MOVE enforces alpha=0, degenerate reference and axis rejected', () => {
  const s = state(); s.kind = 'move'; s.alpha = .3;
  assert.throws(() => ruler(s, depth, width, height, k), /MOVE/);
  s.alpha = 0; s.points.B = { pixel: [20, 50], bind: 'A' };
  assert.throws(() => ruler(s, depth, width, height, k), /direction is undefined/);
  s.points.B = { pixel: [70, 50] }; s.points.R1 = { pixel: [10, 30], bind: 'R0' };
  assert.throws(() => ruler(s, depth, width, height, k), /cannot have zero length/);
});
test('cycles and dangling aliases cannot resolve', () => {
  const s = state(); s.points.A = { pixel: [20, 50], bind: 'P' };
  assert.equal(validateBindings(s), false);
  assert.equal(resolvePixel(s, 'P'), null);
});
