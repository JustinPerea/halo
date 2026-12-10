// node --test: the spark simulation's rules, the pair reading's picking and wording, the low-power watch, the PNG reader, and on
// the staged build, sim.js's pair inputs against the browser checks' own computation from the export.
// The staged build comes from HALO_SPACE_STAGE (data.js payload or data/ folder); the export from HALO_SPACE_EXPORT.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import zlib from 'node:zlib';
import { buildBox, clockStep, decayAt, initialState, lossAt, paceAt, seededRandom, stepConstants, stepState, swirlModes } from '../sim.js';
import { describePair, nearestSpark, neighbourPair, sampleNumbers, sparkLight } from '../reading.js';
import { isSoftwareRenderer, newFrameWatch } from '../lowpower.js';
import { clipDiff, decodePng, expectedPairs, expectedReading, loadExport, stagedJson } from './probe.mjs';

const stage = process.env.HALO_SPACE_STAGE || path.join(os.homedir(), '.cache/halo-vis/viz/space-build/default');
const exportDir = process.env.HALO_SPACE_EXPORT || path.join(os.homedir(), '.cache/halo-vis/viz/export');
const encoding = JSON.parse(fs.readFileSync(new URL('../encoding.json', import.meta.url), 'utf8'));

/* The page's data object, built from the export files and the staged numbers.json, the way loader.js shapes it. */
function pageData() {
  const ex = loadExport(exportDir, encoding);
  const positions = ex.positions;
  return {
    ex,
    data: {
      schema: ex.schema, positions, encoding, numbers: stagedJson(stage, 'numbers.json'), ids: ex.ids, texts: { eval: ex.evalLines },
      attrs: { item: ex.item, feeling: ex.feeling, strength: ex.strength, judge: ex.judge },
    },
  };
}
const staged = fs.existsSync(path.join(stage, 'data.js')) || fs.existsSync(path.join(stage, 'data'));

test('clockStep holds step 0, then runs linearly to the last step, and repeats', () => {
  const clock = { hold: 1.5, run: 10.5 };
  assert.equal(clockStep(clock, 0, 116), 0);
  assert.equal(clockStep(clock, 1.49, 116), 0);
  assert.equal(clockStep(clock, 1.5 + 5.25, 116), 58);
  assert.ok(Math.abs(clockStep(clock, 11.999999, 116) - 116) < 1e-3);
  assert.equal(clockStep(clock, 12 + 1.5 + 5.25, 116), 58);
});

test('paceAt and lossAt hold their ends and interpolate between logged steps', () => {
  const table = { steps: [0, 8, 16], pace: [0, 0.5, 1] };
  assert.equal(paceAt(table, -1), 0);
  assert.equal(paceAt(table, 4), 0.25);
  assert.equal(paceAt(table, 12), 0.75);
  assert.equal(paceAt(table, 99), 1);
  const loss = { rows: [{ step: 1, loss: 3 }, { step: 3, loss: 1 }] };
  assert.equal(lossAt(loss, 0), 3);
  assert.equal(lossAt(loss, 2), 2);
  assert.equal(lossAt(loss, 5), 1);
});

test('decayAt gives the shortest fade and tail at the highest loss and the longest at the lowest', () => {
  const box = { rules: { decay: { fade: [0.15, 0.8], tail: [0.008, 0.025] } }, loss: { highest: 3, lowest: 1 } };
  assert.deepEqual(decayAt(box, 3), { fade: 0.15, tail: 0.008 });
  assert.deepEqual(decayAt(box, 1), { fade: 0.8, tail: 0.025 });
  const mid = decayAt(box, 2);
  assert.ok(Math.abs(mid.fade - 0.475) < 1e-12 && Math.abs(mid.tail - 0.0165) < 1e-12);
  assert.deepEqual(decayAt(box, 9), { fade: 0.15, tail: 0.008 }, 'a loss above the highest clamps');
});

test('swirlModes are seeded: the same seed gives the same modes, another seed others, and each mode is divergence-free', () => {
  const a = swirlModes(7, 6);
  assert.deepEqual(a, swirlModes(7, 6));
  assert.notDeepEqual(a, swirlModes(8, 6));
  for (const m of a) assert.ok(Math.abs(m.kx * m.ax + m.ky * m.ay) < 1e-9, 'a travelling wave is divergence-free when its amplitude is across its wavevector');
});

test('sparkLight fades in over fadeIn and out over fade before the life ends', () => {
  assert.equal(sparkLight(0, 3, 0.1, 0.5), 0);
  assert.equal(sparkLight(0.05, 3, 0.1, 0.5), 0.5);
  assert.equal(sparkLight(1, 3, 0.1, 0.5), 1);
  assert.equal(sparkLight(2.75, 3, 0.1, 0.5), 0.5);
  assert.equal(sparkLight(3, 3, 0.1, 0.5), 0);
});

test('nearestSpark takes the nearest lit spark inside the reach and skips dim ones and ones out of reach', () => {
  const state = { count: 4, perPair: 2, motion: new Float32Array([0, 0, 0, 0, 5, 0, 0, 0, 20, 0, 0, 0, 3, 0, 0, 0]), life: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0.001, 0, 0, 0]) };
  const toScreen = (x, y) => ({ x, y });
  const lifeOf = () => 3;
  assert.equal(nearestSpark(state, lifeOf, 0.1, 0.5, toScreen, 4, 0), 1);
  assert.equal(nearestSpark(state, lifeOf, 0.1, 0.5, toScreen, 2.2, 0), 0, 'spark 3 is nearer but just born, so too dim to pick');
  assert.equal(nearestSpark(state, lifeOf, 0.1, 0.5, toScreen, 40, 0), -1);
});

test('neighbourPair walks to the nearest pair within 60 degrees of the arrow, and from nothing takes the pair nearest the centre', () => {
  const ends = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 9 }, { x: -5, y: 0 }, { x: 50, y: 0 }];
  assert.equal(neighbourPair(ends, -1, [1, 0], { x: 9, y: 1 }), 1);
  assert.equal(neighbourPair(ends, 0, [1, 0], null), 1);
  assert.equal(neighbourPair(ends, 0, [-1, 0], null), 3);
  assert.equal(neighbourPair(ends, 1, [0, 1], null), 2);
  assert.equal(neighbourPair(ends, 2, [0, 1], null), -1, 'nothing below');
});

test('stepState keeps every spark inside the walls and restarts each one at its base line once its life is spent', () => {
  const box = {
    n: 1, base: [1, 1], tuned: [3, 2], span: [Math.hypot(2, 1)], ampBase: [10], ampTuned: [10], launch: [40], spin: [0.5], life: [0.5],
    flow: { curl: new Float64Array(4), nx: 2, ny: 2, hx: 4, hy: 2 },
  };
  const constants = { dt: 1 / 60, k: 6, c: 0.5, width: 4, height: 2, restitution: 0.85, twist: 3, logP95: Math.log1p(1) };
  const state = initialState(box, { per_pair: 8, jitter_angle: 0.25, jitter_speed: 0.15 }, 3, 8);
  const modes = swirlModes(3, 6);
  let restarts = 0;
  for (let k = 0; k < 600; k += 1) {
    const ages = Array.from({ length: state.count }, (_, s) => state.life[4 * s]);
    stepState(box, constants, modes, state, k / 60, 1);
    for (let s = 0; s < state.count; s += 1) {
      assert.ok(state.motion[4 * s] >= 0 && state.motion[4 * s] <= 4 && state.motion[4 * s + 1] >= 0 && state.motion[4 * s + 1] <= 2, `spark ${s} left the frame`);
      if (state.life[4 * s] < ages[s]) restarts += 1;
    }
  }
  assert.ok(restarts >= 8 * 15, `each spark restarts every 0.5 s; saw ${restarts}`);
});

test('on the staged build, sim.js reads the same pair inputs and ranges as the browser checks compute from the export', { skip: !staged }, () => {
  const { ex, data } = pageData();
  const box = buildBox(data, encoding);
  const want = expectedPairs(ex);
  const near = (a, b) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));
  for (let p = 0; p < box.n; p += 1) {
    const e = want.pairs[p];
    for (const key of ['launch', 'ampBase', 'ampTuned', 'spin', 'life', 'span', 'feeling']) assert.ok(near(box[key][p], e[key]), `pair ${p} ${key}: ${box[key][p]} vs ${e[key]}`);
    for (let a = 0; a < 2; a += 1) assert.ok(near(box.base[2 * p + a], e.base[a]) && near(box.tuned[2 * p + a], e.tuned[a]), `pair ${p} ends`);
  }
  for (let a = 0; a < 2; a += 1) assert.ok(near(box.ranges.spread[a], want.spread[a]) && near(box.ranges.distance[a], want.distance[a]));
});

test('on the staged build, the pair reading says what the browser checks expect, sample numbers included', { skip: !staged }, () => {
  const { ex, data } = pageData();
  const offsets = [ex.starts.train ?? 0, ex.starts.base, ex.starts.tuned, ex.starts.checkpoint];
  const samples = sampleNumbers(data, ex.starts.base, ex.n);
  const rand = seededRandom(11);
  for (let k = 0; k < 40; k += 1) {
    const p = Math.floor(rand() * ex.n);
    const r = describePair(data, offsets, samples, p);
    const text = [r.source, r.detail, r.base.text, r.base.judge, r.tuned.text, r.tuned.judge, r.change, r.tag].filter(Boolean).join('\n');
    assert.equal(text, expectedReading(ex, data.numbers, p), `pair ${p}`);
  }
});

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
