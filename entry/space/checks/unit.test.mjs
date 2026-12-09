// node --test: the playhead spring, the advection rules, and the field.json probes re-sampled in JS.
// Staged field files come from the stage folder in HALO_SPACE_STAGE (data.js payload or data/ folder).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import zlib from 'node:zlib';
import { advect, hashU32, makeField, makeTracers, respawnSlot, sampleField, seededRandom } from '../field.js';
import { advancePlayhead, settled, stepSpring } from '../playhead.js';
import { ARROWS, neighbour, pick, projectPoint } from '../pick.js';
import { clipDiff, decodePng } from './probe.mjs';

const stage = process.env.HALO_SPACE_STAGE || path.join(os.homedir(), '.cache/halo-vis/viz/space-build/default');
const HZ = 60;

function stagedFile(name) {
  const inline = path.join(stage, 'data.js');
  if (fs.existsSync(inline)) {
    const text = fs.readFileSync(inline, 'utf8');
    const payload = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1));
    const item = payload[name];
    return item.enc === 'text' ? Buffer.from(item.data, 'utf8') : Buffer.from(item.data, 'base64');
  }
  return fs.readFileSync(path.join(stage, 'data', name));
}

function floats(buffer) {
  return new Float32Array(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength));
}

function syntheticField(vector, weight) {
  const n = 4;
  const data = new Float64Array(n * n * n * 3);
  for (let i = 0; i < n * n * n; i += 1) data.set(vector, 3 * i);
  const meta = { grid: [n, n, n], origin: [0, 0, 0], extent: [3, 3, 3], speed: 0.25, lifetime_seconds: 1000, weight_threshold: 1e-3, mean_magnitude: 1 };
  return makeField(meta, data, new Float64Array(n * n * n).fill(weight));
}

function seededTracers(field, base, count = 8) {
  const tracers = makeTracers(count, field, base, 5, Float64Array);
  for (let i = 0; i < count; i += 1) {
    tracers.pos.set([0.5 + 0.2 * i, 1.0 + 0.1 * i, 1.5], 3 * i);
    tracers.age[i] = 0;
  }
  return tracers;
}

for (const [label, target] of [['up', 9], ['down', 2]]) {
  test(`stepSpring from rest ${label} never passes the target and settles within 1e-3 after 2 s`, () => {
    const state = { x: target === 9 ? 0 : 11, v: 0 };
    const start = state.x;
    const sign = Math.sign(target - start);
    for (let frame = 0; frame < 2 * HZ; frame += 1) {
      stepSpring(state, target, 1 / HZ);
      assert.ok((target - state.x) * sign >= -1e-12, `passed the target at frame ${frame}`);
    }
    assert.ok(Math.abs(state.x - target) < 1e-3);
  });
}

test('under seeded random retargets the clamped playhead stays inside 0..15 and settles on the last target', () => {
  const random = seededRandom(11);
  const state = { x: 7, v: 0 };
  let target = 7;
  for (let frame = 0; frame < 3000; frame += 1) {
    if (frame % 17 === 0) target = Math.floor(random() * 16);
    advancePlayhead(state, target, 1 / HZ, 15);
    assert.ok(state.x >= 0 && state.x <= 15, `left the range at frame ${frame}: ${state.x}`);
  }
  for (let frame = 0; frame < 3 * HZ; frame += 1) advancePlayhead(state, target, 1 / HZ, 15);
  assert.ok(settled(state, target));
});

test('advect with a constant field moves every tracer by exactly field times speed times dt', () => {
  const vector = [0.2, -0.1, 0.3];
  const field = syntheticField(vector, 1);
  const base = Float64Array.of(1, 1, 1);
  const tracers = seededTracers(field, base);
  const before = Float64Array.from(tracers.pos);
  const dt = 0.1;
  advect(tracers, field, base, dt, 1);
  for (let i = 0; i < tracers.count; i += 1) {
    for (let a = 0; a < 3; a += 1) assert.ok(Math.abs(tracers.pos[3 * i + a] - (before[3 * i + a] + vector[a] * field.meta.speed * dt)) < 1e-12);
  }
});

test('advect with a zero field leaves tracers younger than their lifetime where they were', () => {
  const field = syntheticField([0, 0, 0], 1);
  const base = Float64Array.of(1, 1, 1);
  const tracers = seededTracers(field, base);
  const before = Float64Array.from(tracers.pos);
  for (let k = 0; k < 20; k += 1) advect(tracers, field, base, 0.05, 1);
  assert.deepEqual(Array.from(tracers.pos), Array.from(before));
});

test('advect respawns a tracer in a zero-weight cell at one of the given base points', () => {
  const field = syntheticField([0.2, 0, 0], 0);
  const base = Float64Array.of(1, 1, 1, 2, 2, 2);
  const tracers = seededTracers(field, base, 6);
  advect(tracers, field, base, 0.05, 3);
  for (let i = 0; i < tracers.count; i += 1) {
    const p = [tracers.pos[3 * i], tracers.pos[3 * i + 1], tracers.pos[3 * i + 2]];
    assert.ok(p.every((c) => c === 1) || p.every((c) => c === 2), `tracer ${i} at ${p}`);
    assert.equal(tracers.age[i], 0);
    assert.equal(tracers.generation[i], 2, 'a respawn increments the generation');
  }
});

test('respawnSlot is a pure hash: same arguments same slot, generations differ, every slot is reached evenly', () => {
  assert.equal(respawnSlot(7, 12, 3, 3600), respawnSlot(7, 12, 3, 3600));
  const slots = new Set();
  for (let g = 0; g < 16; g += 1) slots.add(respawnSlot(7, 12, g, 3600));
  assert.ok(slots.size >= 14, `generations of one tracer gave ${slots.size} distinct slots of 16`);
  const n = 3600;
  const calls = 100000;
  const hits = new Uint32Array(n);
  for (let k = 0; k < calls; k += 1) hits[respawnSlot(1, k % 4096, Math.floor(k / 4096), n)] += 1;
  assert.equal(hits.filter((h) => h === 0).length, 0, 'a slot was never hit');
  assert.ok(Math.max(...hits) <= 3 * (calls / n), `a slot took ${Math.max(...hits)} of ${calls}`);
  assert.notEqual(hashU32(1, 2, 3, 4), hashU32(1, 2, 3, 5));
});

test('a seeded start state is reproducible and another seed differs', () => {
  const field = syntheticField([0.1, 0, 0], 1);
  const base = Float64Array.from({ length: 30 }, (_, k) => k);
  const a = makeTracers(50, field, base, 9, Float64Array);
  const b = makeTracers(50, field, base, 9, Float64Array);
  const c = makeTracers(50, field, base, 10, Float64Array);
  for (const key of ['pos', 'age', 'life', 'generation']) assert.deepEqual(Array.from(a[key]), Array.from(b[key]));
  assert.notDeepEqual(Array.from(a.pos), Array.from(c.pos));
});

test('the field.json probes of the staged build re-sample in field.js within 1e-5 of the Python values', () => {
  const meta = JSON.parse(stagedFile('field.json').toString('utf8'));
  const field = makeField(meta, floats(stagedFile('field.f32')), floats(stagedFile('field_weight.f32')));
  assert.equal(meta.probes.length, 5);
  for (const probe of meta.probes) {
    const got = sampleField(field, probe.pos[0], probe.pos[1], probe.pos[2]);
    for (let a = 0; a < 3; a += 1) assert.ok(Math.abs(got[a] - probe.expected[a]) < 1e-5, `${probe.pos}: ${got[a]} vs ${probe.expected[a]}`);
  }
});

/* pick.js: a flat view where x and y in [-1, 1] map to a 200 x 200 canvas (screen x = 100 + 100 x, y = 100 - 100 y). */
const FLAT = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

function sprites(list) {
  return {
    position: new Float32Array(list.flatMap(([x, y]) => [x, y, 0])),
    size: new Float32Array(list.map(([, , size]) => size ?? 4)),
    pickable: new Uint8Array(list.map(([, , , on]) => (on === undefined ? 1 : on))),
  };
}

test('pick takes the nearest pickable point inside its reach and nothing outside it', () => {
  const attrs = sprites([[0, 0], [0.04, 0], [0.5, 0.5, 4, 0]]);
  assert.equal(pick(FLAT, attrs, 200, 200, 103, 100), 1);
  assert.equal(pick(FLAT, attrs, 200, 200, 99, 100), 0);
  assert.equal(pick(FLAT, attrs, 200, 200, 150, 50), -1, 'a point that is not pickable is never taken');
  assert.equal(pick(FLAT, attrs, 200, 200, 130, 100), -1, 'outside the reach');
});

test('the reach grows with the sprite size and never drops below eight pixels', () => {
  const small = sprites([[0, 0, 4]]);
  const large = sprites([[0, 0, 30]]);
  assert.equal(pick(FLAT, small, 200, 200, 109, 100), -1);
  assert.equal(pick(FLAT, small, 200, 200, 107, 100), 0);
  assert.equal(pick(FLAT, large, 200, 200, 118, 100), 0);
});

test('neighbour walks to the nearest point within 45 degrees of the arrow', () => {
  const attrs = sprites([[0, 0], [0.3, 0.02], [0.6, 0], [0.1, 0.4], [-0.3, 0], [0.2, -0.5, 4, 0], [0.0, 0.0]]);
  assert.equal(neighbour(FLAT, attrs, 200, 200, 0, ARROWS.ArrowRight), 1);
  assert.equal(neighbour(FLAT, attrs, 200, 200, 1, ARROWS.ArrowRight), 2);
  assert.equal(neighbour(FLAT, attrs, 200, 200, 0, ARROWS.ArrowLeft), 4);
  assert.equal(neighbour(FLAT, attrs, 200, 200, 0, ARROWS.ArrowUp), 3, 'screen up is a larger y here');
  assert.equal(neighbour(FLAT, attrs, 200, 200, 2, ARROWS.ArrowRight), -1, 'nothing further right');
  assert.equal(neighbour(FLAT, attrs, 200, 200, 0, ARROWS.ArrowDown), -1, 'the only point below is not pickable');
});

test('neighbour skips a point drawn on top of the selected one, and from nothing takes the point nearest the centre', () => {
  const attrs = sprites([[0.5, 0], [0.5, 0], [0.9, 0], [0.45, 0.05]]);
  assert.equal(neighbour(FLAT, attrs, 200, 200, 0, ARROWS.ArrowRight), 2);
  assert.equal(neighbour(FLAT, attrs, 200, 200, -1, ARROWS.ArrowRight), 3);
});

test('projectPoint refuses a point behind the camera', () => {
  const behind = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -1, 0, 0, 0, -1];
  assert.equal(projectPoint(behind, new Float32Array([0, 0, 0]), 0, 200, 200), null);
  assert.deepEqual(projectPoint(FLAT, new Float32Array([0, 0, 0]), 0, 200, 200).x, 100);
});

/* The pixel comparison the drawnAtPick and ring checks rest on. */

function crc32(buf) {
  let c;
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) {
    c = (crc ^ buf[i]) & 0xff;
    for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crc = (crc >>> 8) ^ c;
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function chunk(type, body) {
  const out = Buffer.alloc(12 + body.length);
  out.writeUInt32BE(body.length, 0);
  out.write(type, 4, 'latin1');
  body.copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + body.length)), 8 + body.length);
  return out;
}

function png(width, height, pixel, filter = 0) {
  const stride = width * 3;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = filter;
    for (let x = 0; x < width; x += 1) {
      const rgb = pixel(x, y);
      for (let c = 0; c < 3; c += 1) {
        const left = x > 0 ? pixel(x - 1, y)[c] : 0;
        raw[y * (stride + 1) + 1 + 3 * x + c] = filter === 1 ? (rgb[c] - left) & 255 : rgb[c];
      }
    }
  }
  const head = Buffer.alloc(13);
  head.writeUInt32BE(width, 0);
  head.writeUInt32BE(height, 4);
  head[8] = 8;
  head[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

test('decodePng reads raw and sub-filtered rows back to the pixels written', () => {
  const pixel = (x, y) => [x * 20, y * 30, (x + y) * 7];
  for (const filter of [0, 1]) {
    const img = decodePng(png(4, 3, pixel, filter));
    assert.equal(img.width, 4);
    for (let y = 0; y < 3; y += 1) for (let x = 0; x < 4; x += 1) assert.deepEqual([...img.data.subarray(3 * (4 * y + x), 3 * (4 * y + x) + 3)], pixel(x, y));
  }
});

test('clipDiff is zero for equal clips and the summed colour difference otherwise', () => {
  const flat = png(3, 3, () => [10, 10, 10]);
  assert.equal(clipDiff(flat, flat), 0);
  const dot = png(3, 3, (x, y) => (x === 1 && y === 1 ? [40, 10, 30] : [10, 10, 10]));
  assert.equal(clipDiff(flat, dot), 50);
  assert.throws(() => clipDiff(flat, png(2, 2, () => [0, 0, 0])), /differ in size/);
});
