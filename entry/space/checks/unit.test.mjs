// node --test: the playhead spring, the advection rules, and the field.json probes re-sampled in JS.
// Staged field files come from the stage folder in HALO_SPACE_STAGE (data.js payload or data/ folder).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { advect, makeField, makeTracers, sampleField, seededRandom } from '../field.js';
import { advancePlayhead, settled, stepSpring } from '../playhead.js';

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
  const tracers = makeTracers(count, field, base, seededRandom(5), Float64Array);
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
  advect(tracers, field, base, dt, seededRandom(1));
  for (let i = 0; i < tracers.count; i += 1) {
    for (let a = 0; a < 3; a += 1) assert.ok(Math.abs(tracers.pos[3 * i + a] - (before[3 * i + a] + vector[a] * field.meta.speed * dt)) < 1e-12);
  }
});

test('advect with a zero field leaves tracers younger than their lifetime where they were', () => {
  const field = syntheticField([0, 0, 0], 1);
  const base = Float64Array.of(1, 1, 1);
  const tracers = seededTracers(field, base);
  const before = Float64Array.from(tracers.pos);
  for (let k = 0; k < 20; k += 1) advect(tracers, field, base, 0.05, seededRandom(1));
  assert.deepEqual(Array.from(tracers.pos), Array.from(before));
});

test('advect respawns a tracer in a zero-weight cell at one of the given base points', () => {
  const field = syntheticField([0.2, 0, 0], 0);
  const base = Float64Array.of(1, 1, 1, 2, 2, 2);
  const tracers = seededTracers(field, base, 6);
  advect(tracers, field, base, 0.05, seededRandom(3));
  for (let i = 0; i < tracers.count; i += 1) {
    const p = [tracers.pos[3 * i], tracers.pos[3 * i + 1], tracers.pos[3 * i + 2]];
    assert.ok(p.every((c) => c === 1) || p.every((c) => c === 2), `tracer ${i} at ${p}`);
    assert.equal(tracers.age[i], 0);
  }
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
