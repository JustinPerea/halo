// Browser probe for a staged Space folder: backend, frame rate, nonblank screenshot, hover text, request list.
//   node probe.mjs --stage DIR --export DIR --engines chromium-webgpu|all|a,b --modes auto,webgl --tag NAME
// Playwright comes from HALO_VIS_PW (default ~/.cache/halo-vis/browsers); the page is served by a child
// http.server on 127.0.0.1 that this script starts and stops by its own pid.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { seededRandom } from '../field.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const home = os.homedir();
const pwRoot = process.env.HALO_VIS_PW || path.join(home, '.cache/halo-vis/browsers');
const cacheRoot = process.env.PLAYWRIGHT_BROWSERS_PATH || path.join(home, 'Library/Caches/ms-playwright');
const shotDir = path.join(home, '.cache/halo-vis/viz/shots');
const HELD = "This training row's text is held until the dataset is public.";
const SHOWN_STEP = 15;

const FLAGS = new Set(['motion', 'reduced', 'pause', 'channels', 'copy', 'hover', 'keys', 'shots']);

function parseArgs(argv) {
  const out = { engines: 'all', modes: 'auto,webgl', tag: 'probe' };
  for (let i = 0; i < argv.length; i += 1) {
    const key = argv[i].replace(/^--/, '');
    if (FLAGS.has(key)) out[key] = true;
    else { out[key] = argv[i + 1]; i += 1; }
  }
  if (!out.stage || !out.export) throw new Error('--stage and --export are required');
  return out;
}

function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      server.close(() => resolve(port));
    });
    server.on('error', reject);
  });
}

async function waitForServer(port) {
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

function seededIndices(schema) {
  const { counts, codes } = schema;
  const starts = {};
  let at = 0;
  for (const set of codes.set) { starts[set] = at; at += counts[set]; }
  const perStep = counts.checkpoint / codes.steps.length;
  return [
    ['train', starts.train + Math.floor(counts.train * 0.37)],
    ['base', starts.base + Math.floor(counts.base * 0.5)],
    ['tuned', starts.tuned + Math.floor(counts.tuned * 0.21)],
    ['checkpoint', starts.checkpoint + SHOWN_STEP * perStep + Math.floor(perStep * 0.45)],
  ].map(([set, index]) => ({ set, index }));
}

function expectedTextReader(dir, schema) {
  const read = (name) => (fs.existsSync(path.join(dir, name)) ? JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8')).lines : null);
  const lines = { train: read('text_train.json'), eval: read('text_eval.json'), checkpoints: read('text_checkpoints.json') };
  const { counts, codes } = schema;
  const starts = {};
  let at = 0;
  for (const set of codes.set) { starts[set] = at; at += counts[set]; }
  return (i) => {
    if (i < counts.train) return lines.train ? lines.train[i] : HELD;
    if (i >= starts.checkpoint) return lines.checkpoints[i - starts.checkpoint];
    return lines.eval[i - starts.base];
  };
}

function readU8(dir, name) {
  return new Uint8Array(fs.readFileSync(path.join(dir, name)));
}

/* One point per feeling and one per set, chosen by seed from the export's own attribute files. */
function channelSeeds(dir, schema) {
  const set = readU8(dir, 'attr_set.u8');
  const feeling = readU8(dir, 'attr_feeling.u8');
  const rand = seededRandom(20261209);
  const pickFrom = (test) => {
    const pool = [];
    for (let i = 0; i < schema.N; i += 1) if (test(i)) pool.push(i);
    return pool[Math.floor(rand() * pool.length)];
  };
  const out = [];
  schema.codes.feeling.forEach((name, f) => out.push({ what: `feeling ${name}`, index: pickFrom((i) => feeling[i] === f) }));
  schema.codes.set.forEach((name, s) => out.push({ what: `set ${name}`, index: pickFrom((i) => set[i] === s) }));
  return out.filter((o) => o.index !== undefined);
}

function expectedValues(dir, schema, encoding, step) {
  const set = readU8(dir, 'attr_set.u8');
  const feeling = readU8(dir, 'attr_feeling.u8');
  const judge = readU8(dir, 'attr_judge.u8');
  const stepOf = readU8(dir, 'attr_step.u8');
  const rule = (a) => encoding.channels.find((c) => c.attribute === a).rule;
  const size = rule('size');
  const presence = rule('presence');
  return (i) => {
    const setName = schema.codes.set[set[i]];
    let px;
    if (size.fixed_px[setName] !== undefined) px = size.fixed_px[setName];
    else if (judge[i] === encoding.scale.judge_byte_none) px = size.px_when_no_value;
    else px = size.px_at_judge_0 + ((size.px_at_judge_4 - size.px_at_judge_0) * judge[i]) / encoding.scale.judge_byte_max;
    let show = presence.other_sets;
    if (setName === 'checkpoint') {
      const d = Math.abs(stepOf[i] - step);
      show = d === 0 ? presence.distance_0 : d === 1 ? presence.distance_1 : presence.farther;
    }
    return {
      hue: Math.min(feeling[i], schema.codes.feeling.length - 1),
      size: px,
      shape: encoding.ids.shape[rule('shape').values[setName]],
      opacity: rule('alpha').values[setName],
      presence: show,
    };
  };
}

async function checkChannels(page, args, schema, encoding, name, mode) {
  const live = await page.evaluate(() => window.__space.channels());
  const want = encoding.channels.map((c) => ({ attribute: c.attribute, channel: c.channel, field: c.field }));
  const key = (c) => `${c.attribute}|${c.channel}|${c.field}`;
  const liveKeys = live.map(key).sort();
  const wantKeys = want.map(key).sort();
  if (JSON.stringify(liveKeys) !== JSON.stringify(wantKeys)) {
    const first = liveKeys.find((k) => !wantKeys.includes(k)) || wantKeys.find((k) => !liveKeys.includes(k)) || 'order or count';
    console.log(`CHANNELS_FAIL ${name} ${mode} attribute list differs at ${first}`);
    return false;
  }
  const step = await page.evaluate(() => window.__space.step);
  const expect = expectedValues(args.export, schema, encoding, step);
  for (const { what, index } of channelSeeds(args.export, schema)) {
    const got = await page.evaluate((i) => window.__space.instanceValues(i), index);
    const exp = expect(index);
    for (const k of Object.keys(exp)) {
      if (Math.abs(got[k] - exp[k]) > 1e-5) {
        console.log(`CHANNELS_FAIL ${name} ${mode} ${what} point ${index}: ${k} is ${got[k]}, encoding says ${exp[k]}`);
        return false;
      }
    }
  }
  console.log(`CHANNELS_OK ${name} ${mode}`);
  return true;
}

const SAMPLES = 12;
const CROWDED_PX = 1.5; // a sample must be told apart from every other drawn point by more than the pointer's rounding
const MIN_HOVER_HITS = 8;

function build(args) {
  return fs.existsSync(path.join(args.export, 'text_train.json')) ? 'default' : 'notrain';
}

/* SAMPLES seeded points of one group that the page draws on screen (project() answers inside the canvas). */
async function sampleOnScreen(page, pool, rand) {
  const out = [];
  const order = pool.slice();
  for (let i = order.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  for (const index of order) {
    const at = await page.evaluate((i) => window.__space.project(i), index);
    if (at && at.x > 4 && at.y > 4 && at.x < 900 && at.y < 580 && !(await page.evaluate(([i, px]) => window.__space.crowded(i, px), [index, CROWDED_PX]))) out.push({ index, at });
    if (out.length === SAMPLES) break;
  }
  return out;
}

/* Review shots at the page's own size: first frame, a selected training row, a checkpoint line at step 8, the legend. */
async function takeShots(page, args, schema, name) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  const shot = (state) => path.join(shotDir, `review-${state}-${name}.png`);
  await page.waitForTimeout(1500);
  await page.screenshot({ path: shot('first-frame') });
  const rand = seededRandom(99);
  const train = [];
  for (let i = 0; i < schema.N; i += 1) if (setOf[i] === 0) train.push(i);
  const [t] = await sampleOnScreen(page, train, rand);
  await page.mouse.click(t.at.x, t.at.y);
  await page.waitForTimeout(500);
  await page.screenshot({ path: shot('training-row') });
  await page.keyboard.press('Escape');
  await page.evaluate((i) => window.__space.setStep(i), schema.codes.steps.indexOf(8));
  await page.waitForFunction(() => window.__space.settled(), null, { timeout: 30000 });
  await page.waitForTimeout(300);
  const ck = [];
  for (let i = 0; i < schema.N; i += 1) if (setOf[i] === 3 && stepOf[i] === schema.codes.steps.indexOf(8)) ck.push(i);
  const [c] = await sampleOnScreen(page, ck, rand);
  await page.mouse.click(c.at.x, c.at.y);
  await page.waitForTimeout(500);
  await page.screenshot({ path: shot('checkpoint-step-8') });
  await page.keyboard.press('Escape');
  await page.evaluate(() => document.getElementById('legend').scrollIntoView());
  await page.waitForTimeout(300);
  await page.screenshot({ path: shot('legend') });
  await page.evaluate(() => document.getElementById('about').scrollIntoView());
  await page.waitForTimeout(300);
  await page.screenshot({ path: shot('about') });
  console.log(`SHOTS_OK ${name}`);
}

async function resetStep(page) {
  await page.evaluate((i) => window.__space.setStep(i), SHOWN_STEP);
  await page.waitForFunction(() => window.__space.settled(), null, { timeout: 30000 });
  await page.waitForTimeout(200);
}

async function hoverAt(page, at) {
  await page.mouse.move(at.x - 3, at.y - 3);
  await page.mouse.move(at.x, at.y, { steps: 3 });
  await page.waitForTimeout(60);
  return page.evaluate(() => ({ selected: window.__space.selected, shown: document.getElementById('reading-text').textContent }));
}

/* Hover seeded samples of five groups; the panel must show the export's text for whatever got selected. */
async function checkHover(page, args, schema, expectedText, name, mode) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  const steps = schema.codes.steps;
  const label = build(args);
  const rand = seededRandom(20261210);
  const groups = [
    { label: 'train', set: 0, step: null }, { label: 'base', set: 1, step: null }, { label: 'tuned', set: 2, step: null },
    { label: 'checkpoint8', set: 3, step: steps.indexOf(8) }, { label: 'checkpoint116', set: 3, step: steps.indexOf(116) },
  ];
  let ok = true;
  for (const g of groups) {
    if (g.step !== null) {
      await page.evaluate((i) => window.__space.setStep(i), g.step);
      await page.waitForFunction(() => window.__space.settled(), null, { timeout: 30000 });
      await page.waitForTimeout(200);
    }
    const pool = [];
    for (let i = 0; i < schema.N; i += 1) if (setOf[i] === g.set && (g.step === null || stepOf[i] === g.step)) pool.push(i);
    const samples = await sampleOnScreen(page, pool, rand);
    let hits = 0;
    let wrongText = 0;
    for (const { index, at } of samples) {
      const got = await hoverAt(page, at);
      if (got.selected >= 0 && got.shown !== expectedText(got.selected)) wrongText += 1;
      if (got.selected >= 0 && setOf[got.selected] === g.set && got.shown === expectedText(got.selected)) hits += 1;
    }
    if (samples.length < SAMPLES || hits < MIN_HOVER_HITS || wrongText) ok = false;
    console.log(`HOVER ${name} ${mode} ${label} ${g.label} hits=${hits}/${samples.length}${wrongText ? ` WRONG_TEXT=${wrongText}` : ''}`);
    await page.mouse.move(2, 2);
  }
  await resetStep(page);
  if (label === 'notrain') {
    const index = pickTrain(schema);
    const at = await page.evaluate((i) => window.__space.project(i), index);
    if (at) {
      const got = await hoverAt(page, at);
      const reading = await page.evaluate(() => window.__space.readingText());
      const noRowText = got.selected < 0 || got.shown === HELD;
      console.log(`${noRowText && reading.includes('held until the dataset is public') ? 'HELD_OK' : 'HELD_FAIL'} ${name} ${mode} ${label}`);
      if (!noRowText) ok = false;
    }
  }
  return ok;
}

function pickTrain(schema) {
  return Math.floor(schema.counts.train * 0.37);
}

/* Click one sample per set: the click keeps the point, its reading survives the pointer leaving, and the status region holds its sentence. */
async function checkTap(page, args, schema, name, mode) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  await page.evaluate(() => window.__space.setStep(15));
  await page.waitForFunction(() => window.__space.settled(), null, { timeout: 30000 });
  await page.waitForTimeout(200);
  const rand = seededRandom(7);
  let ok = true;
  for (let set = 0; set < 4; set += 1) {
    const pool = [];
    for (let i = 0; i < schema.N; i += 1) if (setOf[i] === set && (set !== 3 || stepOf[i] === 15)) pool.push(i);
    const [sample] = await sampleOnScreen(page, pool, rand);
    if (!sample) { ok = false; continue; }
    await page.mouse.move(sample.at.x, sample.at.y);
    await page.mouse.click(sample.at.x, sample.at.y);
    await page.waitForTimeout(60);
    const kept = await page.evaluate(() => ({ selected: window.__space.selected, kept: window.__space.kept, reading: window.__space.readingText(), live: window.__space.live() }));
    await page.mouse.move(2, 2);
    await page.mouse.move(620, 330, { steps: 4 });
    await page.waitForTimeout(80);
    const after = await page.evaluate(() => ({ selected: window.__space.selected, reading: window.__space.readingText() }));
    const same = kept.selected >= 0 && kept.kept && after.selected === kept.selected && after.reading === kept.reading;
    const live = kept.live === (await page.evaluate((i) => window.__space.sentenceOf(i), kept.selected));
    if (!same || !live) { ok = false; console.log(`TAP_FAIL ${name} ${mode} set ${set}: kept=${kept.kept} stays=${same} live=${live}`); }
    await page.keyboard.press('Escape');
  }
  console.log(`${ok ? 'TAP_OK' : 'TAP_FAIL'} ${name} ${mode}`);
  await resetStep(page);
  return ok;
}

/* Keyboard path: Tab reaches the field, an arrow selects, a second arrow moves on screen the right way, Enter keeps, the live region has the sentence, Escape clears, ] steps. */
async function checkKeys(page, args, schema, name, mode) {
  await page.mouse.move(2, 2);
  await page.evaluate(() => window.__space.setStep(3));
  await page.waitForFunction(() => window.__space.settled(), null, { timeout: 30000 });
  await page.keyboard.press('Tab');
  const focused = await page.evaluate(() => document.activeElement && document.activeElement.id);
  await page.keyboard.press('ArrowRight');
  const first = await page.evaluate(() => window.__space.selected);
  const firstAt = first >= 0 ? await page.evaluate((i) => window.__space.project(i), first) : null;
  await page.keyboard.press('ArrowRight');
  const second = await page.evaluate(() => window.__space.selected);
  const secondAt = second >= 0 ? await page.evaluate((i) => window.__space.project(i), second) : null;
  const movedRight = firstAt && secondAt && secondAt.x > firstAt.x && second !== first;
  await page.keyboard.press('Enter');
  const kept = await page.evaluate(() => window.__space.kept);
  const live = await page.evaluate(() => window.__space.live());
  const want = await page.evaluate((i) => window.__space.sentenceOf(i), second);
  const sentenceOk = live === want && /[Ff]eeling/.test(live) && /[Aa]sked strength/.test(live) && /[Jj]udge/.test(live);
  const reading = await page.evaluate(() => window.__space.readingText());
  const clause = schema.judge.status.replace(/^\[/, '').replace(/\]$/, '');
  const hasValue = reading.includes('Judge value');
  const shown = reading.includes('Feeling') && reading.includes('Asked strength') && (hasValue ? reading.includes(clause) : /no judge value/.test(reading));
  await page.screenshot({ path: path.join(shotDir, `reading-${build(args)}-${name}.png`) });
  await page.keyboard.press('Escape');
  const cleared = await page.evaluate(() => window.__space.selected === -1);
  await page.keyboard.press(']');
  await page.waitForFunction(() => window.__space.settled(), null, { timeout: 30000 });
  const target = await page.evaluate(() => window.__space.playhead());
  await resetStep(page);
  const ok = focused === 'field' && first >= 0 && movedRight && kept && sentenceOk && shown && cleared && Math.abs(target - 4) < 0.01;
  console.log(`${ok ? 'KEYS_OK' : 'KEYS_FAIL'} ${name} focused=${focused} first=${first} second=${second} movedRight=${!!movedRight} kept=${kept} live=${sentenceOk} panel=${shown} cleared=${cleared} playhead=${target}`);
  return ok;
}

const DIGITS = /\d+(?:\.\d+)?/g;

function leaves(node, out) {
  if (node === null || node === undefined) return out;
  if (typeof node === 'object') Object.values(node).forEach((v) => leaves(v, out));
  else out.push(String(node));
  return out;
}

function stagedJson(stage, name) {
  const inline = path.join(stage, 'data.js');
  if (fs.existsSync(inline)) {
    const text = fs.readFileSync(inline, 'utf8');
    const payload = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1));
    return JSON.parse(payload[name].data);
  }
  return JSON.parse(fs.readFileSync(path.join(stage, 'data', name), 'utf8'));
}

/* Every digit run in the rendered about panel must be one that numbers.json (displays, values, clause) or schema.json holds. */
async function checkCopy(page, args, name, mode) {
  const allowed = new Set();
  const numbers = stagedJson(args.stage, 'numbers.json');
  const schema = JSON.parse(fs.readFileSync(path.join(args.export, 'schema.json'), 'utf8'));
  const pool = leaves(numbers, []).concat(leaves(schema, []));
  for (const s of pool) for (const t of s.match(DIGITS) || []) allowed.add(t);
  const shown = await page.evaluate(() => {
    const walker = document.createTreeWalker(document.getElementById('about'), NodeFilter.SHOW_TEXT);
    const parts = [];
    while (walker.nextNode()) parts.push(walker.currentNode.textContent);
    return parts.join(' ');
  });
  const tokens = shown.match(DIGITS) || [];
  const stray = tokens.filter((t) => !allowed.has(t));
  if (tokens.length === 0 || stray.length) {
    console.log(`DATA_COPY_FAIL ${name} ${mode} tokens=${tokens.length} not in numbers.json or schema.json: ${[...new Set(stray)].join(' ')}`);
    return false;
  }
  console.log(`DATA_COPY_OK ${name} ${mode} tokens=${tokens.length}`);
  return true;
}

function launchOptions(spec) {
  const options = {};
  if (spec.args) options.args = spec.args;
  if (spec.channel) options.channel = spec.channel;
  if (spec.revisionPath) options.executablePath = path.join(cacheRoot, spec.revisionPath);
  return options;
}

function allowedPath(urlPath, inline) {
  if (urlPath === '/' || urlPath === '/index.html' || urlPath === '/style.css') return true;
  if (/^\/[A-Za-z0-9_-]+\.js$/.test(urlPath)) return true;
  if (urlPath.startsWith('/vendor/three/')) return true;
  return !inline && urlPath.startsWith('/data/');
}

async function measureFps(page) {
  return page.evaluate(() => new Promise((resolve) => {
    let frames = 0;
    const start = performance.now();
    const tick = (now) => {
      frames += 1;
      if (now - start >= 2000) resolve(Math.round((frames * 1000) / (now - start)));
      else requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }));
}

async function checkReduced(browser, base, query, name, mode) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1, reducedMotion: 'reduce' });
  try {
    const page = await context.newPage();
    await page.goto(`${base}/index.html${query}`);
    await page.waitForFunction(() => (window.__space && window.__space.ready) || window.__spaceError, null, { timeout: 90000 });
    const startPaused = await page.evaluate(() => window.__space.paused());
    const before = await page.evaluate(() => window.__space.tracerChecksum());
    await page.waitForTimeout(1000);
    const after = await page.evaluate(() => window.__space.tracerChecksum());
    await page.evaluate(() => window.__space.setStep(8));
    const head = await page.evaluate(() => window.__space.playhead());
    const ok = startPaused && before === after && head === 8;
    console.log(`${ok ? 'REDUCED_OK' : 'REDUCED_FAIL'} ${name} ${mode} startPaused=${startPaused} unchanged=${before === after} playhead=${head}`);
    return ok;
  } finally {
    await context.close();
  }
}

async function runOne({ pw, name, spec, mode, base, args, schema, seeds, expectedText, inline }) {
  const launcher = pw[spec.launcher];
  const browser = await launcher.launch(launchOptions(spec));
  const version = browser.version();
  const result = { name, mode, version, ok: false };
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 });
    const page = await context.newPage();
    const stray = [];
    page.on('request', (req) => {
      const url = new URL(req.url());
      if (url.protocol === 'data:') return;
      if (url.origin !== base || !allowedPath(url.pathname, inline)) stray.push(req.url());
    });
    page.on('pageerror', (e) => console.log(`PAGEERROR ${name} ${mode} ${e.message}`));
    const query = `?check=1${mode === 'webgl' ? '&renderer=webgl' : ''}`;
    await page.goto(`${base}/index.html${query}`);
    await page.waitForFunction(() => (window.__space && window.__space.ready) || window.__spaceError, null, { timeout: 90000 });
    const failed = await page.evaluate(() => window.__spaceError || null);
    if (failed) throw new Error(`page error: ${failed}`);
    result.backend = await page.evaluate(() => window.__space.backend);
    result.count = await page.evaluate(() => window.__space.count);
    const want = mode === 'webgl' ? 'webgl2' : spec.expectedAutoBackend;
    if (result.backend !== want) {
      console.log(`BACKEND_MISMATCH ${name} ${mode} got=${result.backend} want=${want}`);
      result.mismatch = true;
      return result;
    }
    if (args.motion) {
      const before = await page.evaluate(() => window.__space.tracerChecksum());
      await page.waitForTimeout(1000);
      const after = await page.evaluate(() => window.__space.tracerChecksum());
      console.log(`MOTION ${name} ${mode} moved=${before !== after}`);
      if (before === after) result.noMotion = true;
    }
    if (args.pause) {
      await page.click('#pause');
      const before = await page.evaluate(() => window.__space.tracerChecksum());
      await page.waitForTimeout(1000);
      const after = await page.evaluate(() => window.__space.tracerChecksum());
      const paused = await page.evaluate(() => window.__space.paused());
      if (paused && before === after) console.log(`PAUSE_OK ${name} ${mode}`);
      else { console.log(`PAUSE_FAIL ${name} ${mode} paused=${paused} unchanged=${before === after}`); result.noPause = true; }
      await page.click('#pause');
    }
    if (args.channels) {
      const encoding = JSON.parse(fs.readFileSync(path.join(here, '..', 'encoding.json'), 'utf8'));
      if (!(await checkChannels(page, args, schema, encoding, name, mode))) result.noChannels = true;
    }
    if (args.copy && !(await checkCopy(page, args, name, mode))) result.noCopy = true;
    if (args.shots) await takeShots(page, args, schema, name);
    if (args.keys && !(await checkKeys(page, args, schema, name, mode))) result.noKeys = true;
    if (args.hover && !(await checkHover(page, args, schema, expectedText, name, mode))) result.noHover = true;
    if (args.hover && !(await checkTap(page, args, schema, name, mode))) result.noTap = true;
    result.fps = await measureFps(page);
    const shot = path.join(shotDir, `${args.tag}-${name}-${mode}.png`);
    const png = await page.screenshot({ path: shot });
    result.shotBytes = png.length;
    let hits = 0;
    for (const { set, index } of seeds) {
      const at = await page.evaluate((i) => window.__space.project(i), index);
      if (!at) { console.log(`HOVER_MISS ${name} ${mode} ${set} ${index}: not on screen`); continue; }
      await page.mouse.move(at.x - 1, at.y - 1);
      await page.mouse.move(at.x, at.y, { steps: 3 });
      await page.waitForTimeout(80);
      const selected = await page.evaluate(() => window.__space.selected);
      const shown = await page.evaluate(() => document.getElementById('reading-text').textContent);
      if (selected >= 0 && shown === expectedText(selected)) hits += 1;
      else console.log(`HOVER_MISS ${name} ${mode} ${set} ${index}: selected ${selected}`);
      if (selected !== index) console.log(`HOVER_NEAR ${name} ${mode} ${set} wanted ${index} picked ${selected}`);
    }
    result.hits = hits;
    if (args.tag === 'motion') {
      for (const [index, step] of [[0, 0], [1, 8]]) {
        await page.evaluate((i) => window.__space.setStep(i), index);
        await page.waitForFunction(() => window.__space.settled(), null, { timeout: 30000 });
        await page.waitForTimeout(300);
        await page.screenshot({ path: path.join(shotDir, `motion-${name}-step${step}.png`) });
      }
    }
    if (args.reduced && !(await checkReduced(browser, base, query, name, mode))) result.noReduced = true;
    result.stray = stray;
    result.ok = !result.noCopy && !result.noKeys && !result.noHover && !result.noTap && !result.noMotion && !result.noChannels && !result.noPause && !result.noReduced && hits === seeds.length && png.length > 15000 && stray.length === 0 && result.count === schema.N;
  } finally {
    await browser.close();
  }
  return result;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const engines = JSON.parse(fs.readFileSync(path.join(here, 'engines.json'), 'utf8'));
  const names = args.engines === 'all' ? engines.all : args.engines.split(',');
  const modes = args.modes.split(',');
  const schema = JSON.parse(fs.readFileSync(path.join(args.export, 'schema.json'), 'utf8'));
  const seeds = seededIndices(schema);
  const expectedText = expectedTextReader(args.export, schema);
  const inline = fs.existsSync(path.join(args.stage, 'data.js'));
  fs.mkdirSync(shotDir, { recursive: true });
  const pw = await import(pathToFileURL(path.join(pwRoot, 'node_modules/playwright/index.mjs')).href);
  const port = await freePort();
  const server = spawn('python3', ['-m', 'http.server', String(port), '--bind', '127.0.0.1', '--directory', args.stage], { stdio: 'ignore' });
  let allOk = true;
  try {
    await waitForServer(port);
    const base = `http://127.0.0.1:${port}`;
    outer: for (const name of names) {
      for (const mode of modes) {
        let r;
        try {
          r = await runOne({ pw: pw.default || pw, name, spec: engines[name], mode, base, args, schema, seeds, expectedText, inline });
        } catch (e) {
          console.log(`PROBE_ERROR ${name} ${mode} ${String(e.message).split('\n')[0]}`);
          allOk = false;
          continue;
        }
        if (r.mismatch) { allOk = false; break outer; }
        console.log(`PROBE ${name} ${mode} version=${r.version} backend=${r.backend} points=${r.count} fps=${r.fps} hits=${r.hits}/${seeds.length} shot=${r.shotBytes}B`);
        if (inline && r.stray.length === 0) console.log(`NOFETCH_OK ${name} ${mode}`);
        if (r.stray.length) console.log(`STRAY_REQUESTS ${name} ${mode} ${r.stray.join(' ')}`);
        if (!r.ok) allOk = false;
      }
    }
  } finally {
    server.kill();
  }
  if (allOk) console.log('PROBE_OK');
  process.exit(allOk ? 0 : 1);
}

main().catch((e) => { console.log(`PROBE_FATAL ${e.message}`); process.exit(2); });
