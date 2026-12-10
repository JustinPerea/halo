// node --test: the playhead spring, the advection rules, and the field.json probes re-sampled in JS.
// Staged field files come from the stage folder in HALO_SPACE_STAGE (data.js payload or data/ folder).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import zlib from 'node:zlib';
import { advect, hashU32, makeField, makeTracers, respawnSlot, sampleField, seededRandom, traceBack } from '../field.js';
import { advancePlayhead, settled, stepSpring } from '../playhead.js';
import {
  OPENING_SECONDS, SETTLE, TRAVEL, createOpening, endPose, openingKeys, openingPose, openingStepAt, stepSpring2,
} from '../opening.js';
import { newIntent, newLevels, offsetsOf, readingIntent, stepLevels } from '../reading.js';
import { peakRegion, stepMovement, waveLight } from '../wave.js';
import { ARROWS, neighbour, pick, projectPoint } from '../pick.js';
import { isSoftwareRenderer, newFrameWatch } from '../lowpower.js';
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

/* A linear rotation-and-stretch field: trilinear sampling reproduces it exactly, so only the integrator is under test. */
function smoothField() {
  const n = 8;
  const data = new Float64Array(n * n * n * 3);
  const centre = 2;
  for (let z = 0; z < n; z += 1) {
    for (let y = 0; y < n; y += 1) {
      for (let x = 0; x < n; x += 1) {
        const at = ((z * n + y) * n + x) * 3;
        const px = (x * 4) / (n - 1);
        const py = (y * 4) / (n - 1);
        const pz = (z * 4) / (n - 1);
        data.set([-0.3 * (py - centre), 0.3 * (px - centre), 0.06 * (pz - centre)], at);
      }
    }
  }
  const meta = { grid: [n, n, n], origin: [0, 0, 0], extent: [4, 4, 4], speed: 1, lifetime_seconds: 8, weight_threshold: 1e-3, mean_magnitude: 1 };
  return makeField(meta, data, new Float64Array(n * n * n).fill(1));
}

test('traceBack undoes forward Euler steps through a smooth field and returns steps + 1 points, the start first', () => {
  const field = smoothField();
  const steps = 400;
  const seconds = 1;
  const start = [2.5, 2.2, 1.9];
  const p = [...start];
  const v = [0, 0, 0];
  for (let k = 0; k < steps; k += 1) {
    sampleField(field, p[0], p[1], p[2], v);
    for (let a = 0; a < 3; a += 1) p[a] += v[a] * field.meta.speed * (seconds / steps);
  }
  const back = traceBack(field, p[0], p[1], p[2], seconds, steps);
  assert.equal(back.length, 3 * (steps + 1));
  assert.deepEqual(back.slice(0, 3), p);
  for (let a = 0; a < 3; a += 1) assert.ok(Math.abs(back[3 * steps + a] - start[a]) < 1e-3, `axis ${a}: ${back[3 * steps + a]} against ${start[a]}`);
});

test('traceBack in a constant field is a straight line against the field, one eighth of the way per vertex', () => {
  const field = syntheticField([0.2, -0.1, 0.3], 1);
  const out = traceBack(field, 1.5, 1.5, 1.5, 2, 8);
  for (let k = 0; k <= 8; k += 1) {
    [0.2, -0.1, 0.3].forEach((c, a) => assert.ok(Math.abs(out[3 * k + a] - (1.5 - (c * field.meta.speed * 2 * k) / 8)) < 1e-12));
  }
});

test('stepMovement reads the distance between consecutive step means, and waveLight is each over the largest', () => {
  const lines = 2;
  const means = [0, 1, 5, 6, 6.5];
  const positions = new Float32Array(3 * lines * means.length);
  means.forEach((x, s) => {
    for (let j = 0; j < lines; j += 1) positions.set([x + (j ? 1 : -1), 0, 0], 3 * (s * lines + j));
  });
  const moved = stepMovement(positions, 0, lines, means.length);
  assert.deepEqual(moved, [1, 4, 1, 0.5]);
  const light = waveLight(moved);
  assert.deepEqual(light, [0.25, 1, 0.25, 0.125]);
  assert.equal(light.indexOf(Math.max(...light)), moved.indexOf(Math.max(...moved)));
  assert.deepEqual(peakRegion(positions, 0, lines, means.length), [(1 + 5) / 2, 0, 0]);
});

test('on the staged positions waveLight peaks at 1 where the lines moved most, and every value lies in (0, 1]', () => {
  const schema = JSON.parse(stagedFile('schema.json').toString('utf8'));
  const positions = floats(stagedFile('positions.f32'));
  const start = offsetsOf(schema)[3];
  const steps = schema.codes.steps.length;
  const lines = schema.counts.checkpoint / steps;
  const moved = stepMovement(positions, start, lines, steps);
  const first = [0, 0, 0];
  const second = [0, 0, 0];
  for (let j = 0; j < lines; j += 1) for (let k = 0; k < 3; k += 1) {
    first[k] += positions[3 * (start + j) + k] / lines;
    second[k] += positions[3 * (start + lines + j) + k] / lines;
  }
  assert.ok(Math.abs(moved[0] - Math.hypot(second[0] - first[0], second[1] - first[1], second[2] - first[2])) < 1e-9, 'the first pair is the distance between the first two step means');
  const light = waveLight(moved);
  assert.equal(moved.length, steps - 1);
  assert.equal(Math.max(...light), 1);
  assert.equal(light.indexOf(1), moved.indexOf(Math.max(...moved)));
  assert.ok(light.every((v) => v > 0 && v <= 1));
});

test('stepSpring2 with the travel constants overshoots by under 2 percent; with the settle constants it never passes and settles in 2 s at 60 and 30 Hz', () => {
  let worst = 0;
  const travel = { x: 0, v: 0 };
  for (let frame = 0; frame < 600; frame += 1) {
    stepSpring2(travel, 1, 1 / 60, TRAVEL.stiffness, TRAVEL.damping);
    worst = Math.max(worst, travel.x - 1);
  }
  assert.ok(worst < 0.02, `overshoot ${worst}`);
  for (const hz of [60, 30]) {
    const settle = { x: 0, v: 0 };
    for (let frame = 0; frame < 2 * hz; frame += 1) {
      stepSpring2(settle, 1, 1 / hz, SETTLE.stiffness, SETTLE.damping);
      assert.ok(settle.x <= 1, `passed the target at ${hz} Hz frame ${frame}: ${settle.x}`);
    }
    assert.ok(1 - settle.x < 1e-6, `at ${hz} Hz the gap after 2 s is ${1 - settle.x}`);
  }
});

test('stepSpring2 follows one path in simulated time at 120, 60, 30 and 15 Hz, and the settle spring lands within 1.6 s at each', () => {
  const at = (hz, seconds, spring) => {
    const s = { x: 0, v: 0 };
    for (let frame = 0; frame < Math.round(seconds * hz); frame += 1) stepSpring2(s, 1, 1 / hz, spring.stiffness, spring.damping);
    return s.x;
  };
  for (const spring of [SETTLE, TRAVEL]) {
    const reference = at(240, 0.8, spring);
    for (const hz of [120, 60, 30, 15]) assert.ok(Math.abs(at(hz, 0.8, spring) - reference) < 2e-3, `${hz} Hz differs by ${at(hz, 0.8, spring) - reference}`);
  }
  for (const hz of [120, 60, 30, 15]) assert.ok(1 - at(hz, 1.6, SETTLE) < 1e-6, `at ${hz} Hz the gap after 1.6 s is ${1 - at(hz, 1.6, SETTLE)}`);
});

const frame = { centre: [5, 5, 5], distance: 10, direction: [0.3, 0.2, 0.93], hot: [6, 5, 4] };
const reading = { position: [8, 7, 14], target: [5, 5, 5] };

test('openingPose is a pure function of time over the keyframes: first key at 0, linear between, last key held', () => {
  const keys = openingKeys({ ...frame, reading });
  assert.deepEqual(openingPose(0, keys), openingPose(0, keys));
  assert.deepEqual(openingPose(-1, keys).position, keys[0].position);
  const mid = openingPose((keys[0].t + keys[1].t) / 2, keys);
  keys[0].position.forEach((v, a) => assert.ok(Math.abs(mid.position[a] - (v + keys[1].position[a]) / 2) < 1e-12));
  assert.deepEqual(openingPose(1e6, keys), reading);
  assert.equal(keys[keys.length - 1].t, OPENING_SECONDS);
  assert.deepEqual(openingStepAt(0, 15), 0);
  assert.deepEqual(openingStepAt(3.35, 15), 1);
  assert.deepEqual(openingStepAt(100, 15), 15);
});

test('an opening run lands on the reading pose bit for bit, and a press at any time lands it within 2 s', () => {
  const keys = openingKeys({ ...frame, reading });
  const run = createOpening(keys, reading, frame.distance);
  let landed = null;
  let seconds = 0;
  while (run.active && seconds < 30) {
    landed = run.step(1 / 60);
    seconds += 1 / 60;
  }
  assert.ok(!run.active && seconds < 16, `landed after ${seconds}`);
  assert.equal(landed, reading);
  for (const pressAt of [0.5, 1, 2, 4.5, 8, 10]) {
    const early = createOpening(keys, reading, frame.distance);
    let t = 0;
    for (; t < pressAt; t += 1 / 60) early.step(1 / 60);
    early.interrupt();
    let waited = 0;
    let end = null;
    while (early.active && waited < 4) {
      end = early.step(1 / 60);
      waited += 1 / 60;
    }
    assert.ok(waited < 2, `press at ${pressAt} s landed after ${waited}`);
    assert.equal(end, reading);
  }
  assert.equal(endPose({ axes: [...reading.position, ...reading.target].map((x) => ({ x: x + 1e-5, v: 0 })) }, reading), null);
});

const rule = { dwell_ms: 250, release_reach: 1.5 };
const hovering = (over, gap = 0) => ({ kept: false, onCanvas: true, over, gap, reach: 10 });

test('readingIntent: a pointer crossing ten points at 100 ms each never engages; a 300 ms rest does', () => {
  const sweep = newIntent(rule);
  for (let point = 0; point < 10; point += 1) {
    for (let frame = 0; frame < 6; frame += 1) assert.equal(readingIntent(sweep, hovering(point), 1 / 60), false);
  }
  const rest = newIntent(rule);
  let engagedAt = null;
  for (let frame = 0; frame < 18; frame += 1) {
    if (readingIntent(rest, hovering(7), 1 / 60) && engagedAt === null) engagedAt = frame;
  }
  assert.ok(engagedAt !== null && engagedAt >= 14, `engaged at frame ${engagedAt}`);
});

test('readingIntent: a kept point engages at once; once engaged, a pointer outside pick reach but inside release reach keeps it, beyond it lets go', () => {
  const state = newIntent(rule);
  assert.equal(readingIntent(state, { kept: true, onCanvas: false, over: -1, gap: Infinity, reach: 0 }, 1 / 60), true);
  assert.equal(readingIntent(state, { kept: false, onCanvas: true, over: -1, gap: 12, reach: 10 }, 1 / 60), true, 'outside reach 10, inside 15');
  assert.equal(readingIntent(state, { kept: false, onCanvas: true, over: -1, gap: 16, reach: 10 }, 1 / 60), false, 'beyond release reach');
  const away = newIntent(rule);
  for (let frame = 0; frame < 20; frame += 1) readingIntent(away, hovering(3), 1 / 60);
  assert.equal(readingIntent(away, { kept: false, onCanvas: false, over: -1, gap: 0, reach: 10 }, 1 / 60), false, 'off the canvas');
});

test('stepLevels springs to the reading level without passing it, back to exactly 1, and jumps under reduced motion', () => {
  const readingLevels = { trail: 0.25, glow: 0.3 };
  const levels = newLevels(['trail', 'glow']);
  for (let frame = 0; frame < 120; frame += 1) {
    stepLevels(levels, true, readingLevels, 1 / 60, false);
    assert.ok(levels.trail.x >= 0.25 - 1e-9, `passed the reading level: ${levels.trail.x}`);
  }
  assert.equal(levels.trail.x, 0.25);
  assert.equal(levels.glow.x, 0.3);
  for (let frame = 0; frame < 180; frame += 1) stepLevels(levels, false, readingLevels, 1 / 60, false);
  assert.equal(levels.trail.x, 1);
  stepLevels(levels, true, readingLevels, 1 / 60, true);
  assert.equal(levels.glow.x, 0.3);
});

test('on the film clock (1/30 s steps, 435 frames) the pose and wave-light sequences repeat exactly, and the last pose is the reading pose', () => {
  const schema = JSON.parse(stagedFile('schema.json').toString('utf8'));
  const positions = floats(stagedFile('positions.f32'));
  const steps = schema.codes.steps.length;
  const lines = schema.counts.checkpoint / steps;
  const lights = waveLight(stepMovement(positions, offsetsOf(schema)[3], lines, steps));
  const keys = openingKeys({ ...frame, reading });
  const runFilm = () => {
    const run = createOpening(keys, reading, frame.distance);
    const poses = [];
    const waves = [];
    for (let i = 0; i < 435; i += 1) {
      const step = openingStepAt(run.t, steps - 1);
      waves.push(lights[Math.min(step, lights.length - 1)]);
      poses.push(JSON.stringify(run.step(1 / 30)));
    }
    return { poses, waves, active: run.active, last: run.step(1 / 30) };
  };
  const first = runFilm();
  const second = runFilm();
  assert.deepEqual(first.poses, second.poses);
  assert.deepEqual(first.waves, second.waves);
  assert.ok(!first.active, 'the opening has landed before the last frame');
  assert.equal(JSON.stringify(first.last), JSON.stringify(reading));
});

const WATCH = { fps_floor: 10, window_seconds: 3, windows: 2 };
const feed = (watch, hz, seconds, from = 0, visible = true) => {
  let fired = false;
  for (let t = from; t <= from + seconds * 1000; t += 1000 / hz) fired = watch.frame(t, visible) || fired;
  return fired;
};

test('isSoftwareRenderer names the software renderers and not a GPU', () => {
  for (const name of ['ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)), SwiftShader driver)', 'llvmpipe (LLVM 15)', 'softpipe', 'Apple Software Renderer', 'Microsoft Basic Render Driver']) assert.equal(isSoftwareRenderer(name), true, name);
  for (const name of ['ANGLE (Apple, ANGLE Metal Renderer: Apple M2 Max, Unspecified Version)', 'NVIDIA GeForce RTX 4090', '', undefined]) assert.equal(isSoftwareRenderer(name), false, String(name));
});

test('newFrameWatch fires on a sustained slow rate, and not on a fast one, a brief stall or the 30 fps the matrix has read', () => {
  assert.equal(feed(newFrameWatch(WATCH), 5, 8), true);
  assert.equal(feed(newFrameWatch(WATCH), 60, 20), false);
  assert.equal(feed(newFrameWatch(WATCH), 30, 20), false);
  const stalled = newFrameWatch(WATCH);
  assert.equal(feed(stalled, 2, 3.2), false, 'one slow window is not sustained');
  assert.equal(feed(stalled, 60, 10, 3200), false);
  assert.equal(feed(stalled, 2, 3.2, 14000), false, 'a fast window in between clears the count');
});

test('newFrameWatch does not fire on a smooth page that a blocking script stalls, and still fires on a very slow one', () => {
  const stalled = newFrameWatch(WATCH);
  let fired = false;
  let t = 0;
  for (let k = 0; k < 4; k += 1) {
    fired = feed(stalled, 60, 0.15, t) || fired;
    t += 150 + 2900;
  }
  fired = feed(stalled, 60, 3, t) || fired;
  assert.equal(fired, false, 'stalls of 2.9 s between smooth frames are not a slow frame rate');
  const crawling = newFrameWatch(WATCH);
  assert.equal(feed(crawling, 0.1, 30), true, 'one frame every 10 s is slow');
});

test('newFrameWatch ignores hidden frames and restarts its window when the page is visible again', () => {
  const watch = newFrameWatch(WATCH);
  assert.equal(feed(watch, 1, 30, 0, false), false);
  assert.equal(feed(watch, 4, 3.2, 40000), false);
  watch.reset();
  assert.equal(watch.frame(100000, true), false, 'the first frame after a reset only starts a window');
  assert.equal(feed(watch, 5, 5, 100100), false, 'a restarted window needs its own two slow windows');
  assert.equal(feed(watch, 5, 4, 105200), true);
});
