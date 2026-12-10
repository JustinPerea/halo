// Browser checks for a staged Space folder: each takes a loaded page (or a browser for a fresh context) and prints one
// OK or FAIL line. run.mjs runs them over the engine matrix. Expected values come from the export's own files and
// encoding.json, computed here, never from the page's modules.
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import zlib from 'node:zlib';
import path from 'node:path';
import { PROMPT } from '../reading.js';

const home = os.homedir();
const cacheRoot = process.env.PLAYWRIGHT_BROWSERS_PATH || path.join(home, 'Library/Caches/ms-playwright');
let shotDir = path.join(home, '.cache/halo-vis/viz/shots');
export function setShotDir(dir) { shotDir = dir; }
export const shotsIn = () => shotDir;
const WRITEUP_LINK = '#about a[href="./writeup.html"]';
const WRITEUP_TAB_LIMIT = 80; // focus stops before the panel's last link; the page has far fewer
const BLOOM_MODULE = 'vendor/three/BloomNode.js';
const PICK_REACH = 12; // CSS px; the page's pick reach
const CLEAR_PX = 3; // a sampled spark has no lit spark of another pair this close, so the pointer's rounding cannot pick another pair
const LIT = 0.5; // sampled sparks are at least this share of their full light
const SAMPLED_SPARKS = 6;
const KEY_PRESSES = ['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp', 'ArrowRight'];
const ARROW = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const ARROW_CONE = Math.cos(Math.PI / 3);
const PAIR_TOLERANCE = 1e-6; // relative, for the pair inputs the page holds against this file's own computation
const MARK_PX = 1; // the mark's end points against the projected pair ends
// GPU step against sim.js, f32 against f64. Velocity is over the spark's speed: a GPU's sin and cos may be off by 2^-11 (the
// Vulkan bound, which a software renderer meets and no more), and the step turns the velocity by both.
const STEP_LIMITS = { position: 1e-4, velocityRel: 2e-3, age: 1e-5, angle: 1e-4, agree: 0.999 };
const DRAWN_CLIP = 15; // CSS px square around an isolated spark
const DRAWN_CENTRE_PX = 1; // the isolated spark's light must centre within this of its projected position
const DRAWN_MIN_DIFF = 24; // summed colour difference a lone spark must leave against an empty frame
const IN_FRAME_SLACK = 1e-4; // frame units
const MOTION_STEP = 1e-3; // frame units a spark must move over a second to count as moved
const MOTION_SHARE = 0.9; // share of sparks that must have moved

export function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      server.close(() => resolve(port));
    });
    server.on('error', reject);
  });
}

export async function waitForServer(port) {
  for (let i = 0; i < 50; i += 1) {
    const ok = await new Promise((resolve) => {
      const socket = net.connect(port, '127.0.0.1', () => { socket.destroy(); resolve(true); });
      socket.on('error', () => resolve(false));
    });
    if (ok) return;
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error('the local server did not start');
}

export function launchOptions(spec) {
  const options = {};
  if (spec.args) options.args = spec.args;
  if (spec.channel) options.channel = spec.channel;
  if (spec.revisionPath) options.executablePath = path.join(cacheRoot, spec.revisionPath);
  return options;
}

export function allowedPath(urlPath, inline) {
  if (urlPath === '/' || urlPath === '/index.html' || urlPath === '/style.css') return true;
  if (/^\/[A-Za-z0-9_-]+\.js$/.test(urlPath)) return true;
  if (urlPath.startsWith('/vendor/three/')) return true;
  return !inline && urlPath.startsWith('/data/');
}

/* A seeded uniform generator in [0, 1), written out here so the checks share no code with the page. */
export function seededRandom(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const readU8 = (dir, name) => new Uint8Array(fs.readFileSync(path.join(dir, name)));
const readU16 = (dir, name) => { const b = fs.readFileSync(path.join(dir, name)); return new Uint16Array(b.buffer, b.byteOffset, b.length / 2); };
const readF32 = (dir, name) => { const b = fs.readFileSync(path.join(dir, name)); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const readJson = (dir, name) => JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8'));

export function stagedJson(stage, name) {
  const inline = path.join(stage, 'data.js');
  if (fs.existsSync(inline)) {
    const text = fs.readFileSync(inline, 'utf8');
    const payload = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1));
    return JSON.parse(payload[name].data);
  }
  return JSON.parse(fs.readFileSync(path.join(stage, 'data', name), 'utf8'));
}

/* The export and encoding as plain arrays, and the pairs: base line p and tuned line p of the (item, sample)-ordered sets. */
export function loadExport(exportDir, encoding) {
  const schema = readJson(exportDir, 'schema.json');
  const starts = {};
  let at = 0;
  for (const set of schema.codes.set) { starts[set] = at; at += schema.counts[set]; }
  return {
    schema, encoding, starts, n: schema.counts.base,
    positions: readF32(exportDir, 'positions.f32'),
    item: readU16(exportDir, 'attr_item.u16'),
    feeling: readU8(exportDir, 'attr_feeling.u8'),
    strength: readU8(exportDir, 'attr_strength.u8'),
    judge: readU8(exportDir, 'attr_judge.u8'),
    ids: readJson(exportDir, 'ids.json'),
    evalLines: readJson(exportDir, 'text_eval.json').lines,
  };
}

const quantile = (values, q) => {
  const s = Float64Array.from(values).sort();
  const i = (s.length - 1) * q;
  const lo = Math.floor(i);
  return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (i - lo);
};
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const mix = (a, b, t) => a + (b - a) * t;

/* Every pair's frame ends and measured inputs, from the export files and encoding.json's rules. */
export function expectedPairs(ex) {
  const { schema, encoding, positions, starts, n } = ex;
  const rule = (key) => encoding.mappings.find((m) => m.key === key).rule;
  const { axes, pad, width, height } = encoding.frame;
  const lo = [Infinity, Infinity];
  const hi = [-Infinity, -Infinity];
  for (let i = 0; i < schema.N; i += 1) for (let k = 0; k < 2; k += 1) {
    lo[k] = Math.min(lo[k], positions[3 * i + axes[k]]);
    hi[k] = Math.max(hi[k], positions[3 * i + axes[k]]);
  }
  const size = [width, height];
  const frameAt = (i) => [0, 1].map((k) => ((positions[3 * i + axes[k]] - (lo[k] - pad * (hi[k] - lo[k]))) / ((hi[k] + pad * (hi[k] - lo[k])) - (lo[k] - pad * (hi[k] - lo[k])))) * size[k]);
  const spreadOf = (first) => {
    const members = new Map();
    for (let p = 0; p < n; p += 1) {
      const key = ex.item[first + p];
      if (!members.has(key)) members.set(key, []);
      members.get(key).push(first + p);
    }
    const out = new Map();
    for (const [key, list] of members) {
      const c = [0, 1, 2].map((a) => list.reduce((s, i) => s + positions[3 * i + a], 0) / list.length);
      out.set(key, list.reduce((s, i) => s + Math.hypot(...[0, 1, 2].map((a) => positions[3 * i + a] - c[a])), 0) / list.length);
    }
    return out;
  };
  const sb = spreadOf(starts.base);
  const st = spreadOf(starts.tuned);
  const spread = [quantile([...sb.values(), ...st.values()], 0.05), quantile([...sb.values(), ...st.values()], 0.95)];
  const dist = [];
  for (let p = 0; p < n; p += 1) {
    const b = starts.base + p;
    const t = starts.tuned + p;
    dist.push(Math.hypot(...[0, 1, 2].map((a) => positions[3 * t + a] - positions[3 * b + a])));
  }
  const distance = [quantile(dist, 0.05), quantile(dist, 0.95)];
  const { judge_byte_none: none, judge_byte_max: top, judge_max: max } = encoding.scale;
  const turb = rule('turbulence').to;
  const amp = (s) => mix(turb[0], turb[1], clamp01(Math.log(s / spread[0]) / Math.log(spread[1] / spread[0])));
  const pairs = [];
  for (let p = 0; p < n; p += 1) {
    const b = starts.base + p;
    const t = starts.tuned + p;
    const change = ex.judge[b] === none || ex.judge[t] === none ? 0 : ((ex.judge[t] - ex.judge[b]) * max) / top;
    const base = frameAt(b);
    const tuned = frameAt(t);
    pairs.push({
      base, tuned, feeling: ex.feeling[b],
      launch: mix(rule('velocity').to[0], rule('velocity').to[1], clamp01((dist[p] - distance[0]) / (distance[1] - distance[0]))),
      ampBase: amp(sb.get(ex.item[b])), ampTuned: amp(st.get(ex.item[t])),
      spin: (rule('spin').turns_per_second_at_4 * change) / rule('spin').input[1],
      life: rule('life').seconds[ex.strength[b]],
      span: Math.hypot(tuned[0] - base[0], tuned[1] - base[1]),
    });
  }
  return { pairs, spread, distance };
}

/* The pair reading's text as the panel must show it, built from the export. */
export function expectedReading(ex, numbers, p) {
  const { encoding, schema, starts, n } = ex;
  const b = starts.base + p;
  const t = starts.tuned + p;
  let sample = 0;
  let of = 0;
  for (let q = 0; q < n; q += 1) {
    if (ex.item[starts.base + q] !== ex.item[b]) continue;
    if (q < p) sample += 1;
    of += 1;
  }
  const { judge_byte_none: none, judge_byte_max: top, judge_max: max } = encoding.scale;
  const value = (i) => (ex.judge[i] === none ? null : (ex.judge[i] / top) * max);
  const said = (v) => (v === null ? 'No judge value.' : `Judge value ${v.toFixed(2)} of ${max}.`);
  const vb = value(b);
  const vt = value(t);
  const change = vb === null || vt === null ? 'No judge change: a line has no judge value.' : `Judge change ${vt - vb >= 0 ? '+' : '−'}${Math.abs(vt - vb).toFixed(2)}, tuned minus base.`;
  const parts = [
    `Item ${ex.ids.items[ex.item[b]]}, sample ${sample + 1} of ${of}, seed ${numbers.lines_seed.display}`,
    `Feeling ${schema.codes.feeling[ex.feeling[b]]}. Asked strength ${schema.codes.strength[ex.strength[b]]}.`,
    ex.evalLines[b - starts.base], said(vb), ex.evalLines[t - starts.base], said(vt), change,
  ];
  if (vb !== null || vt !== null) parts.push(numbers.judge.tag);
  return parts.filter(Boolean).join('\n');
}

/* The page's own error string, or null once it is up. */
export async function waitReady(page) {
  await page.waitForFunction(() => (window.__space && window.__space.ready) || window.__spaceError, null, { timeout: 90000 });
  return page.evaluate(() => window.__spaceError || null);
}

/* The renderer the page reports against the one the engine and mode must give. */
export async function readBackend(page, mode, spec) {
  const got = await page.evaluate(() => window.__space.backend);
  const want = mode === 'webgl' ? 'webgl2' : spec.expectedAutoBackend;
  return { got, want, ok: got === want };
}

async function frames(page, count) {
  const start = await page.evaluate(() => window.__space.frames());
  await page.waitForFunction((n) => window.__space.frames() >= n, start + count, { timeout: 120000 });
}

/* Frames the page rendered over `seconds`, after a warm-up, from its own counter. */
export async function measureFrames(page, seconds = 3, warm = 1500) {
  await page.waitForTimeout(warm);
  const a = await page.evaluate(() => ({ frames: window.__space.frames(), t: performance.now() }));
  await page.waitForTimeout(seconds * 1000);
  const b = await page.evaluate(() => ({ frames: window.__space.frames(), t: performance.now() }));
  return Math.round(((b.frames - a.frames) * 1000) / (b.t - a.t) * 10) / 10;
}

const stateHash = (page) => page.evaluate(async () => {
  const s = await window.__space.readState();
  let h = 2166136261;
  const u = new Uint32Array(Float32Array.from(s.motion).buffer);
  for (let i = 0; i < u.length; i += 1) h = Math.imul(h ^ u[i], 16777619) >>> 0;
  return h;
});

const positions = (page) => page.evaluate(async () => (await window.__space.readState()).motion);

/* The share of sparks whose position moved over a second of running: a step that writes nothing leaves it near zero. */
export async function checkMotion(page, name, mode) {
  const before = await positions(page);
  await page.waitForTimeout(1000);
  const after = await positions(page);
  const count = before.length / 4;
  let moved = 0;
  for (let s = 0; s < count; s += 1) {
    if (Math.hypot(after[4 * s] - before[4 * s], after[4 * s + 1] - before[4 * s + 1]) > MOTION_STEP) moved += 1;
  }
  const share = moved / count;
  const pass = share >= MOTION_SHARE;
  console.log(`${pass ? 'MOTION_OK' : 'MOTION_FAIL'} ${name} ${mode} moved=${moved}/${count} share=${share.toFixed(4)}`);
  return { pass, moved, count, share };
}

/* Screenshots of a page go through shoot(), which counts them: WebKit logs one style-src refusal for the stylesheet Playwright
   injects into the page for each screenshot, and the console check allows no more of those than screenshots taken. */
const shotCounts = new WeakMap();
export async function shoot(page, options = {}, selector = null) {
  shotCounts.set(page, (shotCounts.get(page) || 0) + 1);
  return selector ? page.locator(selector).screenshot(options) : page.screenshot(options);
}
export const shotsTaken = (page) => shotCounts.get(page) || 0;
const HARNESS_STYLE = /^Refused to apply a stylesheet because its hash, its nonce, or 'unsafe-inline' does not appear in the style-src directive/;

/* The page's console errors, and warnings that report an invalid call (a GL or GPU call that did not run as written).
   Other warnings, such as a driver's note that a read-back stalled, are kept apart and do not fail; so are style-src refusals,
   which the console check holds to the screenshot count. */
export function watchConsole(page) {
  const notes = { errors: [], other: [], harnessStyle: [] };
  page.on('console', (msg) => {
    if (msg.type() !== 'error' && msg.type() !== 'warning') return;
    const text = `${msg.type()}: ${msg.text()}`.slice(0, 300);
    if (msg.type() === 'error' && HARNESS_STYLE.test(msg.text())) notes.harnessStyle.push(text);
    else (msg.type() === 'error' || /invalid/i.test(msg.text()) ? notes.errors : notes.other).push(text);
  });
  return notes;
}

export async function checkPause(page, name, mode) {
  await page.click('#pause');
  await frames(page, 2);
  const before = await stateHash(page);
  await page.waitForTimeout(1000);
  const after = await stateHash(page);
  const paused = await page.evaluate(() => window.__space.isPaused());
  const label = await page.evaluate(() => document.getElementById('pause').textContent);
  await page.click('#pause');
  const ok = paused && before === after && label === 'Resume';
  console.log(`${ok ? 'PAUSE_OK' : 'PAUSE_FAIL'} ${name} ${mode}${ok ? '' : ` paused=${paused} unchanged=${before === after} label=${label}`}`);
  return ok;
}

/* The registered channels are encoding.json's list, less the tails in the plain view. */
export async function checkChannels(page, encoding, name, mode) {
  const live = await page.evaluate(() => ({ list: window.__space.channels().map((c) => c.attribute), lite: window.__space.lite() }));
  const want = encoding.channels.map((c) => c.attribute).filter((a) => !(live.lite && a === 'tailVertex'));
  const ok = JSON.stringify(live.list) === JSON.stringify(want);
  console.log(`${ok ? 'CHANNELS_OK' : 'CHANNELS_FAIL'} ${name} ${mode} ${live.list.join(',')}`);
  return ok;
}

/* The inputs the page holds for seeded pairs, and the ranges it states, against this file's computation from the export. */
export async function checkPairValues(page, ex, expected, name, mode) {
  const rand = seededRandom(20261210);
  const picks = Array.from({ length: 24 }, () => Math.floor(rand() * ex.n));
  const got = await page.evaluate((list) => ({ pairs: window.__space.pairs(list), ranges: window.__space.ranges() }), picks);
  const off = [];
  const near = (a, b) => Math.abs(a - b) <= PAIR_TOLERANCE * Math.max(1, Math.abs(b));
  got.pairs.forEach((g, k) => {
    const e = expected.pairs[picks[k]];
    for (const key of ['launch', 'ampBase', 'ampTuned', 'spin', 'life', 'span', 'feeling']) if (!near(g[key], e[key])) off.push(`${picks[k]}.${key}=${g[key]} want ${e[key]}`);
    for (const end of ['base', 'tuned']) for (let a = 0; a < 2; a += 1) if (!near(g[end][a], e[end][a])) off.push(`${picks[k]}.${end}[${a}]=${g[end][a]} want ${e[end][a]}`);
  });
  for (const key of ['spread', 'distance']) for (let a = 0; a < 2; a += 1) if (!near(got.ranges[key][a], expected[key][a])) off.push(`range ${key}[${a}]=${got.ranges[key][a]} want ${expected[key][a]}`);
  const ok = off.length === 0;
  console.log(`${ok ? 'PAIRS_OK' : 'PAIRS_FAIL'} ${name} ${mode} pairs=${picks.length}${ok ? '' : ` ${off.slice(0, 4).join(' ')}`}`);
  return { pass: ok, off: off.slice(0, 10) };
}

/* One GPU step against sim.js's step from the same read-back state. */
export async function checkStepExact(page, name, mode) {
  await page.evaluate(() => window.__space.hold(true));
  const r = await page.evaluate(() => window.__space.stepCheck());
  await page.evaluate(() => window.__space.hold(false));
  const ok = r.position <= STEP_LIMITS.position && r.velocityRel <= STEP_LIMITS.velocityRel && r.age <= STEP_LIMITS.age && r.angle <= STEP_LIMITS.angle && r.restartAgree >= STEP_LIMITS.agree * r.sparks;
  console.log(`${ok ? 'STEP_OK' : 'STEP_FAIL'} ${name} ${mode} ${JSON.stringify(r)}`);
  return { pass: ok, ...r };
}

/* Every spark inside the frame's walls. */
export async function checkInFrame(page, encoding, name, mode) {
  const r = await page.evaluate(async ({ W, H, slack }) => {
    const s = await window.__space.readState();
    let out = 0;
    for (let i = 0; i < s.count; i += 1) {
      const x = s.motion[4 * i];
      const y = s.motion[4 * i + 1];
      if (!(x >= -slack && x <= W + slack && y >= -slack && y <= H + slack)) out += 1;
    }
    return { count: s.count, out };
  }, { W: encoding.frame.width, H: encoding.frame.height, slack: IN_FRAME_SLACK });
  const ok = r.count > 0 && r.out === 0;
  console.log(`${ok ? 'IN_FRAME_OK' : 'IN_FRAME_FAIL'} ${name} ${mode} sparks=${r.count} outside=${r.out}`);
  return { pass: ok, ...r };
}

/* The fade and tail the sparks draw with are the decay rule applied to the logged loss at the clock's step. */
export async function checkDecay(page, stage, encoding, name, mode) {
  const numbers = stagedJson(stage, 'numbers.json');
  const steps = numbers.loss.steps.value;
  const values = numbers.loss.values.value;
  const highest = Math.max(...values);
  const lowest = Math.min(...values);
  const rule = encoding.mappings.find((m) => m.key === 'decay').rule;
  const lossAt = (step) => {
    if (step <= steps[0]) return values[0];
    for (let k = 0; k + 1 < steps.length; k += 1) if (step <= steps[k + 1]) return mix(values[k], values[k + 1], (step - steps[k]) / (steps[k + 1] - steps[k]));
    return values[values.length - 1];
  };
  const off = [];
  for (let k = 0; k < 4; k += 1) {
    await page.evaluate(() => window.__space.hold(true));
    await frames(page, 2);
    const r = await page.evaluate(() => ({ clock: window.__space.clock(), drawn: window.__space.decay() }));
    await page.evaluate(() => window.__space.hold(false));
    const u = clamp01((highest - lossAt(r.clock.step)) / (highest - lowest));
    const want = { fade: mix(rule.fade[0], rule.fade[1], u), tail: mix(rule.tail[0], rule.tail[1], u) };
    for (const key of ['fade', 'tail']) if (Math.abs(r.drawn[key] - want[key]) > 1e-5 * want[key]) off.push(`step ${r.clock.step.toFixed(2)} ${key}=${r.drawn[key]} want ${want[key]}`);
    await page.waitForTimeout(700);
  }
  const ok = off.length === 0 && highest === numbers.loss.highest.value && lowest === numbers.loss.lowest.value;
  console.log(`${ok ? 'DECAY_OK' : 'DECAY_FAIL'} ${name} ${mode}${ok ? '' : ` ${off.join(' ')}`}`);
  return { pass: ok, off };
}

/* The legend: one row per mapping in encoding.json's order, and right after Spin the judge's status tag and note from numbers.json. */
export async function checkLegend(page, stage, encoding, name, mode) {
  const numbers = stagedJson(stage, 'numbers.json');
  const rows = await page.evaluate(() => [...document.querySelectorAll('#mapping tbody tr')].map((tr) => ({ cls: tr.className, cells: [...tr.cells].map((c) => c.textContent.trim()), tag: tr.querySelector('.tag')?.textContent ?? null })));
  const labels = encoding.mappings.map((m) => m.label);
  const spin = labels.indexOf('Spin');
  const want = [...labels.slice(0, spin + 1), null, ...labels.slice(spin + 1)];
  const off = [];
  if (rows.length !== want.length) off.push(`rows=${rows.length} want ${want.length}`);
  want.forEach((label, k) => {
    const row = rows[k];
    if (!row) return;
    if (label === null) {
      if (row.cls !== 'judge' || row.tag !== numbers.judge.tag || row.cells[2] !== numbers.judge.note) off.push(`judge row ${JSON.stringify(row)}`);
    } else if (row.cells[0] !== label) off.push(`row ${k} ${row.cells[0]} want ${label}`);
  });
  const decoration = await page.evaluate(() => document.getElementById('decoration').textContent);
  if (!decoration.startsWith(encoding.legend.decoration)) off.push('decoration line');
  const ok = off.length === 0 && numbers.judge.tag.length > 0;
  console.log(`${ok ? 'LEGEND_OK' : 'LEGEND_FAIL'} ${name} ${mode} rows=${rows.length}${ok ? '' : ` ${off.join(' | ')}`}`);
  return { pass: ok, off };
}

const DIGITS = /\d+(?:\.\d+)?/g;
function leaves(node, out) {
  if (node === null || node === undefined) return out;
  if (typeof node === 'object') Object.values(node).forEach((v) => leaves(v, out));
  else out.push(String(node));
  return out;
}

/* Every digit run in the rendered about panel and the judge note must be one that numbers.json, schema.json or encoding.json's sparks block holds. */
export async function checkCopy(page, stage, exportDir, encoding, name, mode) {
  const allowed = new Set();
  const pool = leaves(stagedJson(stage, 'numbers.json'), []).concat(leaves(readJson(exportDir, 'schema.json'), []), leaves(encoding.sparks, []));
  for (const s of pool) for (const t of s.match(DIGITS) || []) allowed.add(t);
  const shown = await page.evaluate(() => {
    const parts = [];
    for (const id of ['judge-note', 'about']) {
      const walker = document.createTreeWalker(document.getElementById(id), NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) parts.push(walker.currentNode.textContent);
    }
    return parts.join(' ');
  });
  const tokens = shown.match(DIGITS) || [];
  const stray = tokens.filter((t) => !allowed.has(t));
  const ok = tokens.length > 0 && stray.length === 0;
  console.log(`${ok ? 'DATA_COPY_OK' : 'DATA_COPY_FAIL'} ${name} ${mode} tokens=${tokens.length}${ok ? '' : ` not in numbers.json, schema.json or the sparks block: ${[...new Set(stray)].join(' ')}`}`);
  return ok;
}

/* Lit sparks, seeded, each well inside the canvas and clear of every lit spark of another pair. Client px. */
async function sampleSparks(page, count, seed) {
  return page.evaluate(async ({ count, seed, lit, clear, reach }) => {
    const s = await window.__space.readState();
    const { fade } = window.__space.decay();
    const fadeIn = window.__space.fadeIn;
    const pairs = window.__space.pairs(Array.from({ length: s.count / s.perPair }, (_, p) => p));
    const rect = document.getElementById('frame').getBoundingClientRect();
    const light = (i) => Math.min(1, s.life[4 * i] / fadeIn) * Math.min(1, Math.max(0, (pairs[Math.floor(i / s.perPair)].life - s.life[4 * i]) / fade));
    const at = [];
    const shown = [];
    for (let i = 0; i < s.count; i += 1) {
      at.push(window.__space.toScreen(s.motion[4 * i], s.motion[4 * i + 1]));
      if (light(i) >= 0.2) shown.push(i);
    }
    let a = seed >>> 0;
    const rand = () => { a = (Math.imul(a, 1664525) + 1013904223) >>> 0; return a / 4294967296; };
    const out = [];
    for (let tries = 0; out.length < count && tries < 4000; tries += 1) {
      const i = shown[Math.floor(rand() * shown.length)];
      const p = at[i];
      if (light(i) < lit || p.x < rect.left + reach || p.x > rect.right - reach || p.y < rect.top + reach || p.y > rect.bottom - 60) continue;
      const pair = Math.floor(i / s.perPair);
      const crowded = shown.some((j) => Math.floor(j / s.perPair) !== pair && Math.hypot(at[j].x - p.x, at[j].y - p.y) < clear);
      if (!crowded && !out.some((o) => o.pair === pair)) out.push({ spark: i, pair, at: p });
    }
    return out;
  }, { count, seed, lit: LIT, clear: CLEAR_PX, reach: PICK_REACH });
}

const leaveCanvas = (page) => page.hover('#panel h1');

/* Hovering a lit spark shows its pair: the panel's text is the export's two lines and judge values, and the mark joins the pair's ends. */
export async function checkReadingHover(page, ex, numbers, name, mode) {
  const start = await page.evaluate(() => window.__space.reading().text);
  await page.click('#pause');
  await frames(page, 2);
  const samples = await sampleSparks(page, SAMPLED_SPARKS, 20261210);
  const off = [];
  for (const { pair, at } of samples) {
    await page.mouse.move(at.x, at.y);
    try {
      await page.waitForFunction((p) => window.__space.reading().pair === p, pair, { timeout: 5000 });
    } catch {
      const got = await page.evaluate(() => window.__space.reading().pair);
      off.push(`pair ${pair}: shown ${got}`);
      continue;
    }
    const r = await page.evaluate((p) => ({ reading: window.__space.reading(), ends: window.__space.pairEnds(p) }), pair);
    if (r.reading.text !== expectedReading(ex, numbers, pair)) off.push(`pair ${pair}: text differs`);
    const gap = r.reading.mark ? Math.max(...['base', 'tuned'].flatMap((k) => [Math.abs(r.reading.mark[k].x - r.ends[k].x), Math.abs(r.reading.mark[k].y - r.ends[k].y)])) : Infinity;
    if (!(gap <= MARK_PX)) off.push(`pair ${pair}: mark ${gap} px off`);
  }
  await leaveCanvas(page);
  const cleared = await page.evaluate(() => window.__space.reading());
  await page.click('#pause');
  if (start !== PROMPT) off.push(`before any hover: ${JSON.stringify(start)}`);
  if (cleared.text !== PROMPT) off.push(`after leaving: ${JSON.stringify(cleared.text)}`);
  const ok = samples.length === SAMPLED_SPARKS && off.length === 0 && cleared.pair === -1 && !cleared.markShown;
  console.log(`${ok ? 'READING_HOVER_OK' : 'READING_HOVER_FAIL'} ${name} ${mode} samples=${samples.length}${ok ? '' : ` cleared=${cleared.pair} ${off.join(' | ')}`}`);
  return { pass: ok, samples: samples.length, off };
}

/* A click keeps a spark's pair past the pointer leaving; a click away from every spark clears it. */
export async function checkReadingKeep(page, ex, numbers, name, mode) {
  await page.click('#pause');
  await frames(page, 2);
  const [sample] = await sampleSparks(page, 1, 7);
  const off = [];
  if (!sample) off.push('no clear spark');
  else {
    await page.mouse.click(sample.at.x, sample.at.y);
    await page.waitForFunction((p) => window.__space.reading().kept === p, sample.pair, { timeout: 5000 }).catch(() => off.push('not kept'));
    await leaveCanvas(page);
    const kept = await page.evaluate(() => window.__space.reading());
    if (kept.pair !== sample.pair || kept.text !== expectedReading(ex, numbers, sample.pair)) off.push(`after leaving: pair ${kept.pair}`);
    if (!kept.live.includes(ex.evalLines[sample.pair])) off.push('live region');
    const edge = await page.evaluate(() => window.__space.frameEdges());
    await page.mouse.click(edge.x - 4 * 4, edge.y - 4 * 4);
    await page.waitForFunction(() => window.__space.reading().kept === -1, null, { timeout: 5000 }).catch(() => off.push('not cleared'));
  }
  await page.click('#pause');
  const ok = off.length === 0;
  console.log(`${ok ? 'READING_KEEP_OK' : 'READING_KEEP_FAIL'} ${name} ${mode}${ok ? '' : ` ${off.join(' | ')}`}`);
  return { pass: ok, off };
}

/* The pair an arrow reaches: within 60 degrees of the arrow, nearest after weighting by the angle off it; from nothing, the pair nearest the centre. */
function arrowTarget(ends, from, direction, centre) {
  let best = -1;
  let score = Infinity;
  ends.forEach((e, q) => {
    if (q === from) return;
    const o = from < 0 ? centre : ends[from];
    const dx = e.x - o.x;
    const dy = e.y - o.y;
    const gap = Math.hypot(dx, dy);
    if (from < 0) { if (gap < score) { best = q; score = gap; } return; }
    if (gap === 0) return;
    const cos = (dx * direction[0] + dy * direction[1]) / gap;
    if (cos < ARROW_CONE) return;
    const sc = gap * (1 + 2 * (1 - cos));
    if (sc < score) { best = q; score = sc; }
  });
  return best;
}

/* Arrow keys on the focused frame move between pairs by their tuned ends, and Escape restores the prompt. */
export async function checkReadingKeys(page, ex, expected, numbers, name, mode) {
  const box = await page.evaluate(() => ({ edges: window.__space.frameEdges(), rect: document.getElementById('frame').getBoundingClientRect().toJSON() }));
  const { width: W, height: H } = ex.encoding.frame;
  const sx = (box.edges.right.x - box.edges.x) / W;
  const sy = (box.edges.right.y - box.edges.y) / H;
  const ends = expected.pairs.map((p) => ({ x: box.edges.x - box.rect.left + p.tuned[0] * sx, y: box.edges.y - box.rect.top + (H - p.tuned[1]) * sy }));
  const centre = { x: box.rect.width / 2, y: box.rect.height / 2 };
  await leaveCanvas(page);
  await page.focus('#frame');
  const off = [];
  let from = -1;
  for (const key of KEY_PRESSES) {
    const want = arrowTarget(ends, from, ARROW[key], centre);
    await page.keyboard.press(key);
    const r = await page.evaluate(() => window.__space.reading());
    if (r.pair !== want || r.kept !== want) off.push(`${key} from ${from}: ${r.pair} want ${want}`);
    else if (r.text !== expectedReading(ex, numbers, want)) off.push(`${key}: text differs`);
    from = r.pair;
  }
  await page.keyboard.press('Escape');
  const cleared = await page.evaluate(() => ({ r: window.__space.reading(), meta: document.getElementById('meta').textContent }));
  const ok = off.length === 0 && cleared.r.pair === -1 && cleared.r.text === cleared.meta && cleared.meta.length > 0;
  console.log(`${ok ? 'READING_KEYS_OK' : 'READING_KEYS_FAIL'} ${name} ${mode} presses=${KEY_PRESSES.length}${ok ? '' : ` ${off.join(' | ')} cleared=${cleared.r.pair}`}`);
  return { pass: ok, off };
}

/* A non-interlaced 8-bit RGB or RGBA PNG (what a page screenshot is) as {width, height, channels, data}. */
export function decodePng(buf) {
  let at = 8;
  let header = null;
  const parts = [];
  while (at < buf.length) {
    const length = buf.readUInt32BE(at);
    const type = buf.toString('latin1', at + 4, at + 8);
    const body = buf.subarray(at + 8, at + 8 + length);
    if (type === 'IHDR') header = { width: body.readUInt32BE(0), height: body.readUInt32BE(4), depth: body[8], color: body[9], interlace: body[12] };
    if (type === 'IDAT') parts.push(body);
    at += 12 + length;
  }
  if (!header || header.depth !== 8 || header.interlace !== 0 || ![2, 6].includes(header.color)) throw new Error('unsupported PNG');
  const channels = header.color === 6 ? 4 : 3;
  const stride = header.width * channels;
  const raw = zlib.inflateSync(Buffer.concat(parts));
  const data = Buffer.alloc(stride * header.height);
  for (let y = 0; y < header.height; y += 1) {
    const filter = raw[y * (stride + 1)];
    for (let x = 0; x < stride; x += 1) {
      const cur = raw[y * (stride + 1) + 1 + x];
      const left = x >= channels ? data[y * stride + x - channels] : 0;
      const up = y > 0 ? data[(y - 1) * stride + x] : 0;
      const upLeft = x >= channels && y > 0 ? data[(y - 1) * stride + x - channels] : 0;
      let v = cur;
      if (filter === 1) v += left;
      else if (filter === 2) v += up;
      else if (filter === 3) v += (left + up) >> 1;
      else if (filter === 4) {
        const p = left + up - upLeft;
        const pa = Math.abs(p - left);
        const pb = Math.abs(p - up);
        const pc = Math.abs(p - upLeft);
        v += pa <= pb && pa <= pc ? left : pb <= pc ? up : upLeft;
      }
      data[y * stride + x] = v & 255;
    }
  }
  return { width: header.width, height: header.height, channels, data };
}

/* Sum over a clip's pixels of the absolute colour difference (red, green, blue) between two same-sized PNGs. */
export function clipDiff(a, b) {
  const x = decodePng(a);
  const y = decodePng(b);
  if (x.width !== y.width || x.height !== y.height) throw new Error('clips differ in size');
  let sum = 0;
  for (let i = 0; i < x.width * x.height; i += 1) {
    for (let c = 0; c < 3; c += 1) sum += Math.abs(x.data[i * x.channels + c] - y.data[i * y.channels + c]);
  }
  return sum;
}

/* The colour-difference-weighted centre of two same-sized PNGs, in clip px (pixel centres at +0.5), and the summed difference. */
export function diffCentroid(a, b) {
  const x = decodePng(a);
  const y = decodePng(b);
  let sum = 0;
  let cx = 0;
  let cy = 0;
  for (let j = 0; j < x.height; j += 1) {
    for (let i = 0; i < x.width; i += 1) {
      let d = 0;
      for (let c = 0; c < 3; c += 1) d += Math.abs(x.data[(j * x.width + i) * x.channels + c] - y.data[(j * y.width + i) * y.channels + c]);
      sum += d;
      cx += d * (i + 0.5);
      cy += d * (j + 0.5);
    }
  }
  return sum ? { sum, x: cx / sum, y: cy / sum } : { sum, x: NaN, y: NaN };
}

/* A spark drawn alone, with the simulation held, lights the pixels around its simulated position: against the frame with no spark drawn,
   the light's centre is within a pixel of the projected position. */
export async function checkDrawnExact(page, name, mode) {
  await page.evaluate(() => { window.__space.hold(true); window.__space.showTails(false); });
  await frames(page, 2);
  const samples = await sampleSparks(page, SAMPLED_SPARKS, 99);
  const count = await page.evaluate(() => window.__space.count());
  const half = (DRAWN_CLIP - 1) / 2;
  const results = [];
  for (const { spark, at } of samples) {
    const clip = { x: Math.round(at.x) - half, y: Math.round(at.y) - half, width: DRAWN_CLIP, height: DRAWN_CLIP };
    await page.evaluate((i) => window.__space.isolate(i), spark);
    await frames(page, 3);
    const lone = await shoot(page, { clip });
    await page.evaluate((i) => window.__space.isolate(i), count);
    await frames(page, 3);
    const none = await shoot(page, { clip });
    const c = diffCentroid(lone, none);
    results.push({ spark, sum: c.sum, dx: c.x - (at.x - clip.x), dy: c.y - (at.y - clip.y) });
  }
  await page.evaluate(() => { window.__space.isolate(-1); window.__space.showTails(true); window.__space.hold(false); });
  const ok = samples.length === SAMPLED_SPARKS && results.every((r) => r.sum >= DRAWN_MIN_DIFF && Math.hypot(r.dx, r.dy) <= DRAWN_CENTRE_PX);
  const worst = results.reduce((m, r) => Math.max(m, Math.hypot(r.dx, r.dy) || Infinity), 0);
  console.log(`${ok ? 'DRAWN_OK' : 'DRAWN_FAIL'} ${name} ${mode} samples=${results.length} worst_px=${worst.toFixed(2)} min_diff=${Math.min(...results.map((r) => r.sum))}`);
  return { pass: ok, results };
}

const srgbToLinear = (v) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
function linearSum(png) {
  const decoded = decodePng(png);
  let sum = 0;
  for (let i = 0; i < decoded.data.length; i += decoded.channels) for (let k = 0; k < 3; k += 1) sum += srgbToLinear(decoded.data[i + k]);
  return sum;
}

/* Bloom loaded from the vendored module, and it adds light: with the simulation held, the canvas holds more linear light at the page's
   strength than at strength 0. */
export async function checkBloom(page, name, mode) {
  const loaded = await page.evaluate(() => window.__space.bloom());
  await page.evaluate(() => window.__space.hold(true));
  const strength = await page.evaluate(() => window.__space.bloomStrength());
  await frames(page, 3);
  const withBloom = linearSum(await shoot(page, {}, '#frame'));
  await page.evaluate(() => window.__space.setBloomStrength(0));
  await frames(page, 3);
  const without = linearSum(await shoot(page, {}, '#frame'));
  await page.evaluate((s) => { window.__space.setBloomStrength(s); window.__space.hold(false); }, strength);
  const ok = loaded.loaded === true && loaded.module === BLOOM_MODULE && strength > 0 && withBloom > without;
  console.log(`${ok ? 'BLOOM_OK' : 'BLOOM_FAIL'} ${name} ${mode} module=${loaded.module} strength=${strength} with=${withBloom.toFixed(1)} without=${without.toFixed(1)}`);
  return { pass: ok, with: withBloom, without, strength, module: loaded.module };
}

/* The panel's writeup link: present once, reached from the top of the page by the engine's link-focus key (Safari
   moves focus to links with Option-Tab), and followed with Enter to a page served with status 200 whose first
   heading is the stage README's title. */
export async function checkWriteup(browser, base, query, stage, launcher, name, mode) {
  const title = (fs.readFileSync(path.join(stage, 'README.md'), 'utf8').match(/^# (.+)$/m) || [])[1] || null;
  const key = launcher === 'webkit' ? 'Alt+Tab' : 'Tab';
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 });
  try {
    const page = await context.newPage();
    await page.goto(`${base}/index.html${query}`);
    await waitReady(page);
    const links = await page.locator(WRITEUP_LINK).count();
    let tabs = 0;
    let reached = false;
    while (links === 1 && !reached && tabs < WRITEUP_TAB_LIMIT) {
      await page.keyboard.press(key);
      tabs += 1;
      reached = await page.evaluate((sel) => document.activeElement !== null && document.activeElement.matches(sel), WRITEUP_LINK);
    }
    let status = null;
    let heading = null;
    if (reached) {
      const [response] = await Promise.all([page.waitForNavigation({ timeout: 30000 }), page.keyboard.press('Enter')]);
      status = response ? response.status() : null;
      heading = await page.evaluate(() => {
        const h = document.querySelector('h1, h2, h3');
        return h ? h.textContent.trim() : null;
      });
    }
    const pass = links === 1 && reached && status === 200 && title !== null && heading === title;
    console.log(`${pass ? 'WRITEUP_OK' : 'WRITEUP_FAIL'} ${name} ${mode} links=${links} key=${key} tabs=${tabs} status=${status} heading=${JSON.stringify(heading)}`);
    return { pass, links, key, tabs, status, heading };
  } finally {
    await context.close();
  }
}

/* Reduced motion: the plain view, held still, no pause control, and the pair reading still works from the keyboard. */
export async function checkReduced(browser, base, query, ex, numbers, encoding, name, mode) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1, reducedMotion: 'reduce' });
  try {
    const page = await context.newPage();
    await page.goto(`${base}/index.html${query}`);
    await waitReady(page);
    const start = await page.evaluate(() => ({ paused: window.__space.isPaused(), lite: window.__space.lite(), count: window.__space.count(), pauseHidden: document.getElementById('pause').hidden }));
    const before = await stateHash(page);
    await page.waitForTimeout(1000);
    const after = await stateHash(page);
    await page.focus('#frame');
    await page.keyboard.press('ArrowRight');
    const r = await page.evaluate(() => window.__space.reading());
    const readOk = r.pair >= 0 && r.text === expectedReading(ex, numbers, r.pair);
    const ok = start.paused && start.lite && start.count === ex.n && start.pauseHidden && before === after && readOk;
    console.log(`${ok ? 'REDUCED_OK' : 'REDUCED_FAIL'} ${name} ${mode} ${JSON.stringify(start)} unchanged=${before === after} reading=${readOk}`);
    return ok;
  } finally {
    await context.close();
  }
}

const lowPowerOf = (page) => page.evaluate(() => {
  const root = document.getElementById('low-power');
  return {
    ...window.__space.lowPower(), lite: window.__space.lite(), count: window.__space.count(), perPair: window.__space.perPair(), tails: window.__space.channels().some((c) => c.attribute === 'tailVertex'),
    bloom: window.__space.bloom().loaded, lineVisible: !root.hidden, line: document.getElementById('low-power-line').textContent, toggle: document.getElementById('decoration-toggle').textContent,
  };
});

/* A hardware cell: the fallback did not fire, every spark, its tail and the glow are on, and the notice is not shown. */
export async function checkNoLowPower(page, encoding, n, name, mode) {
  const s = await lowPowerOf(page);
  const ok = !s.active && !s.lite && s.count === n * encoding.sparks.per_pair && s.tails && s.bloom && !s.lineVisible;
  console.log(`${ok ? 'NOLOWPOWER_OK' : 'NOLOWPOWER_FAIL'} ${name} ${mode} ${JSON.stringify(s)}`);
  return { pass: ok, state: s };
}

/* The software cell: the page starts in the plain view with its line and control, a hovered spark shows its pair, and the control
   turns every spark, the tails and the glow on. */
export async function checkLowPower(page, ex, numbers, encoding) {
  const start = await lowPowerOf(page);
  const fps = await measureFrames(page, 3, 1500);
  const hover = await checkReadingHover(page, ex, numbers, 'chromium-default', 'auto');
  await page.click('#decoration-toggle', { noWaitAfter: true, timeout: 240000 });
  const on = await lowPowerOf(page);
  const copy = encoding.low_power;
  const startOk = start.active && start.reason === 'software' && start.lite && start.count === ex.n && !start.tails && !start.bloom && start.lineVisible && start.line === copy.line_off && start.toggle === copy.turn_on;
  const onOk = !on.lite && on.count === ex.n * encoding.sparks.per_pair && on.tails && on.bloom && on.lineVisible && on.line === copy.line_on && on.toggle === copy.turn_off;
  const pass = startOk && hover.pass && onOk;
  console.log(`${pass ? 'LOWPOWER_CELL_OK' : 'LOWPOWER_CELL_FAIL'} reason=${start.reason} fps=${fps} start=${startOk} hover=${hover.pass} turnedOn=${onOk}`);
  return { pass, reason: start.reason, fps, start: startOk, hover: hover.pass, turnedOn: onOk };
}
