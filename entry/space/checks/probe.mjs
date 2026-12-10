// Browser probe for a staged Space folder: backend, frame rate, nonblank screenshot, hover text, request list.
//   node probe.mjs --stage DIR --export DIR --engines chromium-webgpu|all|a,b --modes auto,webgl --tag NAME
// Playwright comes from HALO_VIS_PW (default ~/.cache/halo-vis/browsers); the page is served by a child
// http.server on 127.0.0.1 that this script starts and stops by its own pid.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import zlib from 'node:zlib';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { seededRandom } from '../field.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const home = os.homedir();
const pwRoot = process.env.HALO_VIS_PW || path.join(home, '.cache/halo-vis/browsers');
const cacheRoot = process.env.PLAYWRIGHT_BROWSERS_PATH || path.join(home, 'Library/Caches/ms-playwright');
let shotDir = path.join(home, '.cache/halo-vis/viz/shots');
export function setShotDir(dir) { shotDir = dir; }
export const HELD = "This training row's text is held until the dataset is public.";
export const SHOWN_STEP = 15;
const WRITEUP_LINK = '#about a[href="./writeup.html"]';
const WRITEUP_TAB_LIMIT = 80; // focus stops before the panel's last link; the page has far fewer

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

export function seededIndices(schema) {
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

export function expectedTextReader(dir, schema) {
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

export function readU8(dir, name) {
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

export async function checkChannels(page, args, schema, encoding, name, mode) {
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

export const SAMPLES = 12;
const CROWDED_PX = 1.5; // a sample must be told apart from every other drawn point by more than the pointer's rounding
const MIN_HOVER_HITS = 8;

export function build(args) {
  return fs.existsSync(path.join(args.export, 'text_train.json')) ? 'default' : 'notrain';
}

/* SAMPLES seeded points of one group that the page draws on screen (project() answers inside the canvas). */
export async function sampleOnScreen(page, pool, rand, filtered = true) {
  const out = [];
  const order = pool.slice();
  for (let i = order.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  for (const index of order) {
    const at = await page.evaluate((i) => window.__space.project(i), index);
    if (at && at.x > 4 && at.y > 4 && at.x < 900 && at.y < 580 && (!filtered || !(await page.evaluate(([i, px]) => window.__space.crowded(i, px), [index, CROWDED_PX])))) out.push({ index, at });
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

export async function resetStep(page) {
  await page.evaluate((i) => window.__space.setStep(i), SHOWN_STEP);
  await page.waitForFunction(() => window.__space.settled(), null, { timeout: 30000 });
  await page.waitForTimeout(200);
}

export async function hoverAt(page, at) {
  await page.mouse.move(at.x - 3, at.y - 3);
  await page.mouse.move(at.x, at.y, { steps: 3 });
  await page.waitForTimeout(60);
  return page.evaluate(() => ({ selected: window.__space.selected, shown: document.getElementById('reading-text').textContent }));
}

/* Hover seeded samples of five groups; the panel must show the export's text for whatever got selected. */
export async function checkHover(page, args, schema, expectedText, name, mode, stats = {}) {
  stats.filtered = { hits: 0, samples: 0 };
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
    stats.filtered.hits += hits;
    stats.filtered.samples += samples.length;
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
export async function checkTap(page, args, schema, name, mode) {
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
export async function checkKeys(page, args, schema, name, mode) {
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
  const noteText = await page.evaluate(() => document.getElementById('judge-note').textContent);
  const shown = reading.includes('Feeling') && reading.includes('Asked strength') && (hasValue ? reading.includes('judge not validated') && !reading.includes(clause) : /no judge value/.test(reading)) && noteText.includes(clause);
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

/* Every digit run in the rendered about panel and the judge note must be one that numbers.json (displays, values, clause) or schema.json holds. */
export async function checkCopy(page, args, name, mode) {
  const allowed = new Set();
  const numbers = stagedJson(args.stage, 'numbers.json');
  const schema = JSON.parse(fs.readFileSync(path.join(args.export, 'schema.json'), 'utf8'));
  const pool = leaves(numbers, []).concat(leaves(schema, []));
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
  if (tokens.length === 0 || stray.length) {
    console.log(`DATA_COPY_FAIL ${name} ${mode} tokens=${tokens.length} not in numbers.json or schema.json: ${[...new Set(stray)].join(' ')}`);
    return false;
  }
  console.log(`DATA_COPY_OK ${name} ${mode} tokens=${tokens.length}`);
  return true;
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

/* The page's own error string, or null once the field is up. */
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

export async function checkMotion(page, name, mode) {
  const before = await page.evaluate(() => window.__space.tracerChecksum());
  await page.waitForTimeout(1000);
  const after = await page.evaluate(() => window.__space.tracerChecksum());
  console.log(`MOTION ${name} ${mode} moved=${before !== after}`);
  return before !== after;
}

export async function checkPause(page, name, mode) {
  await page.click('#pause');
  const before = await page.evaluate(() => window.__space.tracerChecksum());
  await page.waitForTimeout(1000);
  const after = await page.evaluate(() => window.__space.tracerChecksum());
  const paused = await page.evaluate(() => window.__space.paused());
  await page.click('#pause');
  const ok = paused && before === after;
  console.log(`${ok ? 'PAUSE_OK' : 'PAUSE_FAIL'} ${name} ${mode}${ok ? '' : ` paused=${paused} unchanged=${before === after}`}`);
  return ok;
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

export async function checkReduced(browser, base, query, name, mode) {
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

export const DRAWN_CLIP = 9; // CSS px square around a picked point
export const DRAWN_CENTRE_PX = 1; // the sprite's pixels must centre within this of the projected point // CSS px square around a picked point
export const DRAWN_MIN_DIFF = 24; // summed colour difference a lone sprite must leave against an empty frame; a still frame measures 0
export const DRAWN_NOISE_MAX = 6; // the same clip twice must differ by no more than this
export const RING_CLIP = 41;
export const RING_MIN_DIFF = 400;
const RING_FADE_MS = 500; // the ring fades over 0.35 s; read it settled, not mid-fade
const PICKS_PER_SET = 5;

function clipAround(at, size) {
  const half = (size - 1) / 2;
  return { x: Math.round(at.x) - half, y: Math.round(at.y) - half, width: size, height: size };
}

async function frames(page, count) {
  const start = await page.evaluate(() => window.__space.frames);
  await page.waitForFunction((n) => window.__space.frames >= n, start + count, { timeout: 10000 });
}

/* Wait until the decoration levels have stopped moving: five readings 100 ms apart, equal. */
export async function settleDim(page, timeout = 8000) {
  await page.evaluate(() => { window.__dimRead = { last: null, stable: 0 }; });
  await page.waitForFunction(() => {
    const read = window.__dimRead;
    const now = JSON.stringify(window.__space.decorationLevel());
    read.stable = now === read.last ? read.stable + 1 : 0;
    read.last = now;
    return read.stable >= 5;
  }, null, { timeout, polling: 100 });
}

function poolOf(schema, setOf, stepOf, set, step) {
  const pool = [];
  for (let i = 0; i < schema.N; i += 1) if (setOf[i] === set && (set !== 3 || stepOf[i] === step)) pool.push(i);
  return pool;
}

/* Unfiltered samples of five groups: the picked index is the drawn point nearest the pointer the engine delivered (0.5 px ties), and its text is the export's. */
export async function checkPickNearest(page, args, schema, expectedText, name, mode, stats = {}) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  const steps = schema.codes.steps;
  const rand = seededRandom(20261211);
  const groups = [
    { label: 'train', set: 0, step: null }, { label: 'base', set: 1, step: null }, { label: 'tuned', set: 2, step: null },
    { label: 'checkpoint8', set: 3, step: steps.indexOf(8) }, { label: 'checkpoint116', set: 3, step: steps.indexOf(116) },
  ];
  stats.unfiltered = { samples: 0, hits: 0, exact: 0, textMatch: 0, nearest: 0, worstGap: 0 };
  for (const g of groups) {
    if (g.step !== null) {
      await page.evaluate((i) => window.__space.setStep(i), g.step);
      await page.waitForFunction(() => window.__space.settled(), null, { timeout: 30000 });
      await page.waitForTimeout(200);
    }
    const samples = await sampleOnScreen(page, poolOf(schema, setOf, stepOf, g.set, g.step), rand, false);
    for (const { index, at } of samples) {
      const got = await hoverAt(page, at);
      const probe = await page.evaluate(() => ({ pointer: window.__space.lastPointer }));
      const near = probe.pointer ? await page.evaluate(([x, y]) => window.__space.nearestTo(x, y), [probe.pointer.x, probe.pointer.y]) : null;
      stats.unfiltered.samples += 1;
      if (got.selected >= 0 && got.shown === expectedText(got.selected)) stats.unfiltered.textMatch += 1;
      if (got.selected >= 0 && setOf[got.selected] === g.set && got.shown === expectedText(got.selected)) stats.unfiltered.hits += 1;
      if (got.selected === index) stats.unfiltered.exact += 1;
      if (near && near.picked !== null && near.picked <= near.nearest + 0.5) stats.unfiltered.nearest += 1;
      if (near && near.picked !== null) stats.unfiltered.worstGap = Math.max(stats.unfiltered.worstGap, near.picked - near.nearest);
    }
    await page.mouse.move(2, 2);
  }
  await resetStep(page);
  const u = stats.unfiltered;
  const ok = u.samples > 0 && u.textMatch === u.samples && u.nearest === u.samples;
  console.log(`${ok ? 'PICK_NEAREST_OK' : 'PICK_NEAREST_FAIL'} ${name} ${mode} samples=${u.samples} hits=${u.hits} exact=${u.exact} textMatch=${u.textMatch} nearest=${u.nearest} worstGap=${u.worstGap.toFixed(3)}px`);
  return ok;
}

/* On a kept selection of each set the ring draws: the clip around the point differs with the ring shown and hidden, in the same kept state
   (keeping a point also dims the decoration, so kept against cleared would differ without any ring). */
export async function checkRing(page, args, schema, name, mode, stats = {}) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  await resetStep(page);
  const rand = seededRandom(31);
  stats.ring = {};
  let ok = true;
  for (const [set, label] of [[0, 'train'], [1, 'base'], [2, 'tuned'], [3, 'checkpoint']]) {
    const [sample] = await sampleOnScreen(page, poolOf(schema, setOf, stepOf, set, SHOWN_STEP), rand, true);
    if (!sample) { ok = false; stats.ring[label] = null; continue; }
    await page.mouse.move(sample.at.x, sample.at.y);
    await page.mouse.click(sample.at.x, sample.at.y);
    await page.waitForTimeout(RING_FADE_MS);
    await settleDim(page);
    const at = await page.evaluate(() => window.__space.project(window.__space.selected));
    const kept = await page.evaluate(() => window.__space.kept);
    const clip = clipAround(at, RING_CLIP);
    const withRing = await page.screenshot({ clip });
    await page.evaluate(() => window.__space.setRingVisible(false));
    const without = await page.screenshot({ clip });
    await page.evaluate(() => window.__space.setRingVisible(true));
    const diff = clipDiff(withRing, without);
    stats.ring[label] = diff;
    if (!kept || diff < RING_MIN_DIFF) ok = false;
    await page.keyboard.press('Escape');
    await page.mouse.move(2, 2);
    await page.waitForTimeout(RING_FADE_MS);
  }
  await settleDim(page);
  console.log(`${ok ? 'RING_OK' : 'RING_FAIL'} ${name} ${mode} ${JSON.stringify(stats.ring)}`);
  return ok;
}

/* With the tracer sprite and the ring hidden, the picked instance drawn alone against an empty frame leaves pixels in the clip at its projection,
   centred on that projection; the same clip twice differs by nothing. Isolating beats hiding one instance: a later, opaque sprite can cover it. */
export async function checkDrawnAtPick(page, args, schema, name, mode, stats = {}) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  await resetStep(page);
  await page.evaluate(() => window.__space.setRingVisible(false));
  const rand = seededRandom(41);
  stats.drawn = { checked: 0, noise: 0, minDiff: Infinity, worstOffset: 0, failed: [] };
  for (const [set, label] of [[0, 'train'], [1, 'base'], [2, 'tuned'], [3, 'checkpoint']]) {
    const samples = await sampleOnScreen(page, poolOf(schema, setOf, stepOf, set, SHOWN_STEP), rand, false);
    let used = 0;
    for (const { at } of samples) {
      if (used === PICKS_PER_SET) break;
      const got = await hoverAt(page, at);
      if (got.selected < 0) continue;
      const picked = got.selected;
      const where = await page.evaluate((i) => window.__space.project(i), picked);
      await page.mouse.move(2, 2);
      const clip = clipAround(where, DRAWN_CLIP);
      await page.evaluate(() => window.__space.isolate(null));
      await frames(page, 3);
      const empty = await page.screenshot({ clip });
      const emptyAgain = await page.screenshot({ clip });
      await page.evaluate((i) => window.__space.isolate(i), picked);
      await frames(page, 3);
      const alone = await page.screenshot({ clip });
      await page.evaluate(() => window.__space.restoreInstances());
      await frames(page, 2);
      const noise = clipDiff(empty, emptyAgain);
      const found = diffCentroid(empty, alone);
      const offset = Number.isNaN(found.x) ? Infinity : Math.hypot(found.x - (where.x - clip.x), found.y - (where.y - clip.y));
      used += 1;
      stats.drawn.checked += 1;
      stats.drawn.noise = Math.max(stats.drawn.noise, noise);
      stats.drawn.minDiff = Math.min(stats.drawn.minDiff, found.sum);
      stats.drawn.worstOffset = Math.max(stats.drawn.worstOffset, offset);
      if (noise > DRAWN_NOISE_MAX || found.sum < DRAWN_MIN_DIFF || offset > DRAWN_CENTRE_PX) stats.drawn.failed.push({ label, index: picked, diff: found.sum, noise, offset });
    }
    if (used < PICKS_PER_SET) stats.drawn.failed.push({ label, short: used });
  }
  await page.evaluate(() => window.__space.setRingVisible(true));
  const ok = stats.drawn.checked === 4 * PICKS_PER_SET && stats.drawn.failed.length === 0;
  console.log(`${ok ? 'DRAWN_OK' : 'DRAWN_FAIL'} ${name} ${mode} checked=${stats.drawn.checked} minDiff=${stats.drawn.minDiff} worstOffset=${stats.drawn.worstOffset.toFixed(2)}px noise=${stats.drawn.noise}${ok ? '' : ` failed=${JSON.stringify(stats.drawn.failed)}`}`);
  return ok;
}

const BLOOM_MODULE = 'vendor/three/BloomNode.js';

const srgbToLinear = (v) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };

function linearSum(png) {
  const decoded = decodePng(png);
  let sum = 0;
  for (let i = 0; i < decoded.data.length; i += decoded.channels) for (let k = 0; k < 3; k += 1) sum += srgbToLinear(decoded.data[i + k]);
  return sum;
}

/* Bloom loaded from the vendored module, and it adds light: with the tracers paused and the data hidden, the canvas holds more linear light
   at the page's strength than at strength 0. */
export async function checkBloom(page, name, mode) {
  const loaded = await page.evaluate(() => window.__space.bloom());
  const ok0 = loaded.loaded === true && loaded.module === BLOOM_MODULE;
  await page.click('#pause');
  await page.evaluate(() => { window.__space.setRingVisible(false); window.__space.setDataVisible(false); });
  const strength = await page.evaluate(() => window.__space.bloomStrength());
  await frames(page, 4);
  const withBloom = linearSum(await page.locator('#field').screenshot());
  await page.evaluate(() => window.__space.setBloomStrength(0));
  await frames(page, 4);
  const without = linearSum(await page.locator('#field').screenshot());
  await page.evaluate((s) => { window.__space.setBloomStrength(s); window.__space.setDataVisible(true); window.__space.setRingVisible(true); }, strength);
  await page.click('#pause');
  const ok = ok0 && strength > 0 && withBloom > without;
  console.log(`${ok ? 'BLOOM_OK' : 'BLOOM_FAIL'} ${name} ${mode} module=${loaded.module} strength=${strength} with=${withBloom.toFixed(1)} without=${without.toFixed(1)}`);
  return { pass: ok, with: withBloom, without, strength, module: loaded.module };
}

const ADVECT_MAX_DELTA = 1e-5; // of the field's largest extent
const ADVECT_MIN_AGREE = 0.999;
const DRAWN_SAMPLES = 20;
const CLIP_PX_TOLERANCE = 1e-3;
const COLOUR_TOLERANCE = 3; // per 8-bit channel
const COLOUR_CENTRE_PX = 0.5;
const COLOUR_CLIP = 21;
const STROKE_AT = 0.7; // of the ring's radius, the middle of its fully covered band (0.6 to 0.8)
const STROKE_BAND = 0.09;
const RING_BIG_PX = 8;

/* One GPU step of the drawn tracers against one field.js step from the same state. */
export async function checkAdvectExact(page, name, mode) {
  const r = await page.evaluate(() => window.__space.advectCheck());
  const limit = ADVECT_MAX_DELTA * r.extent;
  const agree = r.respawnAgree / r.tracers;
  const ok = r.maxDelta <= limit && agree >= ADVECT_MIN_AGREE && r.sameSlot === r.respawnBoth;
  console.log(`${ok ? 'ADVECT_OK' : 'ADVECT_FAIL'} ${name} ${mode} tracers=${r.tracers} maxDelta=${r.maxDelta.toExponential(2)} limit=${limit.toExponential(2)} agree=${agree.toFixed(5)} respawnBoth=${r.respawnBoth} sameSlot=${r.sameSlot}`);
  return { pass: ok, ...r, limit, agree };
}

function f32Bits(value) {
  const view = new DataView(new ArrayBuffer(4));
  view.setFloat32(0, value);
  return view.getUint32(0);
}

/* Node's own projection of a world point through the page's matrices (column-major), in canvas CSS px. */
function projectWith(projection, view, p, width, height) {
  const mul = (m, v) => [0, 1, 2, 3].map((r) => m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3]);
  const clip = mul(projection, mul(view, [p[0], p[1], p[2], 1]));
  return { x: ((clip[0] / clip[3] + 1) / 2) * width, y: ((1 - clip[1] / clip[3]) / 2) * height, clip };
}

/* 20 seeded points of each set, the checkpoint lines at the settled step: the drawn position buffer equals positions.f32 bit for bit, and the
   shader's own read-back projected position lies within 1e-3 px of node's projection of positions.f32. */
export async function checkDrawnExact(page, args, schema, name, mode) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  const positions = new Float32Array(fs.readFileSync(path.join(args.export, 'positions.f32')).buffer.slice(0));
  await resetStep(page);
  const rand = seededRandom(51);
  const indices = [];
  for (const set of [0, 1, 2, 3]) {
    const pool = poolOf(schema, setOf, stepOf, set, SHOWN_STEP);
    for (let k = 0; k < DRAWN_SAMPLES; k += 1) indices.push(pool[Math.floor(rand() * pool.length)]);
  }
  const drawn = await page.evaluate((list) => window.__space.drawnPositions(list), indices);
  const clips = await page.evaluate((list) => window.__space.drawnClip(list), indices);
  const m = await page.evaluate(() => window.__space.cameraMatrices());
  const [width, height] = await page.evaluate(() => { const r = document.getElementById('field').getBoundingClientRect(); return [r.width, r.height]; });
  let bitMismatch = 0;
  let worstPx = 0;
  indices.forEach((index, k) => {
    for (let a = 0; a < 3; a += 1) if (f32Bits(drawn[3 * k + a]) !== f32Bits(positions[3 * index + a])) bitMismatch += 1;
    const want = projectWith(m.projection, m.view, [positions[3 * index], positions[3 * index + 1], positions[3 * index + 2]], width, height);
    const got = clips.slice(4 * k, 4 * k + 4);
    const gx = ((got[0] / got[3] + 1) / 2) * width;
    const gy = ((1 - got[1] / got[3]) / 2) * height;
    worstPx = Math.max(worstPx, Math.hypot(gx - want.x, gy - want.y));
  });
  const ok = bitMismatch === 0 && worstPx <= CLIP_PX_TOLERANCE;
  console.log(`${ok ? 'DRAWN_EXACT_OK' : 'DRAWN_EXACT_FAIL'} ${name} ${mode} points=${indices.length} bitMismatch=${bitMismatch} worstProjectionGap=${worstPx.toExponential(2)}px`);
  return { pass: ok, points: indices.length, bitMismatch, worstPx };
}

const toLinear = (v) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
const toSrgb8 = (l) => Math.round(255 * (l <= 0.0031308 ? l * 12.92 : 1.055 * l ** (1 / 2.4) - 0.055));

function pixelAt(png, x, y) {
  const img = decodePng(png);
  const at = (y * img.width + x) * img.channels;
  return [img.data[at], img.data[at + 1], img.data[at + 2]];
}

/* Keep one tuned point by a click, so the reading dim is on and stays on wherever the pointer goes. */
async function keepPoint(page, args, schema, rand) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  const [sample] = await sampleOnScreen(page, poolOf(schema, setOf, stepOf, 2, SHOWN_STEP), rand, true);
  await page.mouse.move(sample.at.x, sample.at.y);
  await page.mouse.click(sample.at.x, sample.at.y);
  await page.mouse.move(2, 2);
  await settleDim(page);
}

async function releasePoint(page) {
  await page.keyboard.press('Escape');
  await page.mouse.move(2, 2);
  await settleDim(page);
}

/* A lone point drawn against the data-hidden frame: centred within 0.5 px of its projected position, and the pixel at its centre (for a ring, on
   its stroke) equal within 3 per channel to its palette colour blended at its set's opacity over the pixel the hidden frame holds there. */
export async function checkDataColour(page, args, schema, encoding, palette, name, mode, label, stats = {}) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  const feeling = readU8(args.export, 'attr_feeling.u8');
  const expect = expectedValues(args.export, schema, encoding, SHOWN_STEP);
  const rand = seededRandom(61);
  await resetStep(page);
  if (label === 'dim') await keepPoint(page, args, schema, seededRandom(62));
  await settleDim(page);
  await page.evaluate(() => window.__space.setRingVisible(false));
  stats.colour = stats.colour || {};
  const failed = [];
  for (const [set, setName] of [[0, 'train'], [1, 'base'], [2, 'tuned'], [3, 'checkpoint']]) {
    const found = await sampleOnScreen(page, poolOf(schema, setOf, stepOf, set, SHOWN_STEP), rand, false);
    if (set === 1) found.sort((a, b) => expect(b.index).size - expect(a.index).size);
    let done = false;
    for (const { index, at } of found) {
      const values = expect(index);
      const clip = clipAround(at, COLOUR_CLIP);
      const where = { x: at.x - clip.x, y: at.y - clip.y };
      await page.mouse.move(2, 2);
      await page.evaluate(() => window.__space.setDataVisible(false));
      await page.evaluate((i) => window.__space.isolate(i), index);
      await frames(page, 3);
      const hidden = await page.screenshot({ clip });
      await page.evaluate(() => window.__space.setDataVisible(true));
      await frames(page, 3);
      const alone = await page.screenshot({ clip });
      await page.evaluate(() => window.__space.restoreInstances());
      const found2 = diffCentroid(hidden, alone);
      if (Number.isNaN(found2.x)) continue;
      const radius = values.size / 2;
      let px = Math.floor(where.x);
      let py = Math.floor(where.y);
      if (values.shape === 1) {
        let best = Infinity;
        for (let dy = -Math.ceil(radius); dy <= Math.ceil(radius); dy += 1) {
          for (let dx = -Math.ceil(radius); dx <= Math.ceil(radius); dx += 1) {
            const cx = Math.floor(where.x) + dx;
            const cy = Math.floor(where.y) + dy;
            const gap = Math.abs(Math.hypot(cx + 0.5 - where.x, cy + 0.5 - where.y) / radius - STROKE_AT);
            if (gap < best) { best = gap; px = cx; py = cy; }
          }
        }
        if (best > STROKE_BAND || values.size < RING_BIG_PX) continue;
      }
      const hue = palette.feelings[values.hue].hex;
      const colour = [1, 3, 5].map((s) => toLinear(parseInt(hue.slice(s, s + 2), 16)));
      const behind = pixelAt(hidden, px, py).map(toLinear);
      const want = colour.map((c, k) => toSrgb8(values.opacity * c + (1 - values.opacity) * behind[k]));
      const got = pixelAt(alone, px, py);
      const off = Math.hypot(found2.x - where.x, found2.y - where.y);
      const worst = Math.max(...got.map((g, k) => Math.abs(g - want[k])));
      stats.colour[`${label}/${setName}`] = { index, off: Math.round(off * 1000) / 1000, worst, got, want };
      if (off > COLOUR_CENTRE_PX || worst > COLOUR_TOLERANCE) failed.push(`${setName}#${index}`);
      done = true;
      break;
    }
    if (!done) failed.push(`${setName}: no usable point`);
  }
  await page.evaluate(() => window.__space.setRingVisible(true));
  if (label === 'dim') await releasePoint(page);
  const ok = failed.length === 0;
  console.log(`${ok ? 'COLOUR_OK' : 'COLOUR_FAIL'} ${name} ${mode} ${label} ${ok ? '' : failed.join(',')} ${JSON.stringify(stats.colour)}`);
  return ok;
}

/* Frames the page rendered over `seconds`, after a warm-up, from its own counter. */
export async function measureFrames(page, seconds = 3, warm = 1500) {
  await page.waitForTimeout(warm);
  const a = await page.evaluate(() => ({ frames: window.__space.frames, t: performance.now() }));
  await page.waitForTimeout(seconds * 1000);
  const b = await page.evaluate(() => ({ frames: window.__space.frames, t: performance.now() }));
  return Math.round(((b.frames - a.frames) * 1000) / (b.t - a.t) * 10) / 10;
}

const lowPowerOf = (page) => page.evaluate(() => window.__space.lowPower());

/* A hardware cell: the fallback did not fire, the decoration is on and its work is running, and the notice is not shown. */
export async function checkNoLowPower(page, name, mode) {
  const s = await lowPowerOf(page);
  const ok = !s.active && s.decoration && s.work.tracerSteps > 0 && s.work.trailDraws > 0 && !s.lineVisible;
  console.log(`${ok ? 'NOLOWPOWER_OK' : 'NOLOWPOWER_FAIL'} ${name} ${mode} ${JSON.stringify(s)}`);
  return { pass: ok, state: s };
}

/*
 * The software cell: the page starts in the plain view with its line and control, no decoration work runs while it is off,
 * a hovered point shows its text there, and the control turns the decoration on.
 */
export async function checkLowPower(page, args, schema, expectedText) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const start = await lowPowerOf(page);
  const control = await page.evaluate(() => {
    const button = document.getElementById('decoration-toggle');
    return { visible: Boolean(button) && !button.closest('[hidden]') && button.textContent.length > 0, pressed: button.getAttribute('aria-pressed') };
  });
  const fps = await measureFrames(page, 3, 1500);
  const after = await lowPowerOf(page);
  const idle = start.work.tracerSteps === 0 && start.work.trailDraws === 0 && after.work.tracerSteps === 0 && after.work.trailDraws === 0;
  let picked = null;
  const samples = await sampleOnScreen(page, poolOf(schema, setOf, null, 1, null), seededRandom(20261211));
  for (const { index, at } of samples) {
    const got = await hoverAt(page, at);
    if (got.selected === index && got.shown === expectedText(index)) {
      picked = { index, text: got.shown.slice(0, 40) };
      break;
    }
  }
  await page.click('#decoration-toggle', { noWaitAfter: true, timeout: 120000 });
  const on = await lowPowerOf(page);
  const turnedOn = on.decoration === true && (await page.evaluate(() => document.getElementById('decoration-toggle').getAttribute('aria-pressed'))) === 'true';
  const pass = start.active && !start.decoration && start.lineVisible && start.line.length > 0 && control.visible && control.pressed === 'false' && idle && picked !== null && turnedOn;
  console.log(`${pass ? 'LOWPOWER_CELL_OK' : 'LOWPOWER_CELL_FAIL'} reason=${start.reason} fps=${fps} idle=${idle} picked=${picked && picked.index} turnedOn=${turnedOn}`);
  return { pass, reason: start.reason, fps, idle, pick: picked !== null, picked, line: start.lineVisible, control: control.visible, turnedOn };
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
    const failed = await waitReady(page);
    if (failed) throw new Error(`page error: ${failed}`);
    result.backend = await page.evaluate(() => window.__space.backend);
    result.count = await page.evaluate(() => window.__space.count);
    const backend = await readBackend(page, mode, spec);
    if (!backend.ok) {
      console.log(`BACKEND_MISMATCH ${name} ${mode} got=${backend.got} want=${backend.want}`);
      result.mismatch = true;
      return result;
    }
    if (args.motion && !(await checkMotion(page, name, mode))) result.noMotion = true;
    if (args.channels) {
      const encoding = JSON.parse(fs.readFileSync(path.join(here, '..', 'encoding.json'), 'utf8'));
      if (!(await checkChannels(page, args, schema, encoding, name, mode))) result.noChannels = true;
    }
    if (args.copy && !(await checkCopy(page, args, name, mode))) result.noCopy = true;
    if (args.shots) await takeShots(page, args, schema, name);
    if (args.keys && !(await checkKeys(page, args, schema, name, mode))) result.noKeys = true;
    if (args.pause && !(await checkPause(page, name, mode))) result.noPause = true;
    if (args.hover && !(await checkHover(page, args, schema, expectedText, name, mode))) result.noHover = true;
    if (args.hover && !(await checkTap(page, args, schema, name, mode))) result.noTap = true;
    result.fps = await measureFrames(page, 2, 500);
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

if (process.argv[1] === fileURLToPath(import.meta.url)) main().catch((e) => { console.log(`PROBE_FATAL ${e.message}`); process.exit(2); });

const TRAIL_MAX_DELTA = 1e-4; // of the field's largest extent
const TRAIL_MIN_TRACERS = 32;

/* Trail vertices read back from the GPU against field.js traceBack from the same read-back tracer state, tracers held still. */
export async function checkTrailExact(page, name, mode) {
  await page.click('#pause');
  await frames(page, 3);
  const r = await page.evaluate(() => window.__space.trailCheck());
  await page.click('#pause');
  const limit = TRAIL_MAX_DELTA * r.extent;
  const ok = r.tracers >= TRAIL_MIN_TRACERS && r.maxDelta <= limit;
  console.log(`${ok ? 'TRAIL_OK' : 'TRAIL_FAIL'} ${name} ${mode} tracers=${r.tracers} maxDelta=${r.maxDelta.toExponential(2)} limit=${limit.toExponential(2)}`);
  return { pass: ok, ...r, limit };
}

const sameBits = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

/* The opening: it runs from a different pose, ends at a key press on the reading pose bit for bit, and under reduced motion never starts. */
export async function checkOpening(browser, base, query, name, mode) {
  const open = async (reduced) => {
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1, ...(reduced ? { reducedMotion: 'reduce' } : {}) });
    const page = await context.newPage();
    await page.goto(`${base}/index.html${query}&opening=1`);
    await waitReady(page);
    return { context, page };
  };
  const result = {};
  const run = await open(false);
  try {
    const { page } = run;
    const reading = (await page.evaluate(() => window.__space.readingPose())).view;
    await page.waitForTimeout(1000);
    result.activeAt1s = await page.evaluate(() => window.__space.openingActive());
    const view1 = (await page.evaluate(() => window.__space.cameraMatrices())).view;
    result.differsAt1s = !sameBits(view1, reading);
    result.lightAt1s = await page.evaluate(() => window.__space.openingLight());
    await page.waitForTimeout(1000);
    await page.keyboard.press('a');
    const pressed = Date.now();
    await page.waitForFunction(() => !window.__space.openingActive(), null, { timeout: 2000 });
    result.endedWithin = (Date.now() - pressed) / 1000;
    const end = (await page.evaluate(() => window.__space.cameraMatrices())).view;
    result.landsOnReadingPose = sameBits(end, reading);
    await page.waitForFunction(() => window.__space.openingLight() > 0.98, null, { timeout: 5000 });
    result.lightRises = true;
  } catch (e) {
    result.error = String(e.message).split('\n')[0];
  } finally {
    await run.context.close();
  }
  const still = await open(true);
  try {
    const { page } = still;
    result.reducedActive = await page.evaluate(() => window.__space.openingActive());
    result.reducedLight = await page.evaluate(() => window.__space.openingLight());
    const reading = (await page.evaluate(() => window.__space.readingPose())).view;
    result.reducedAtReadingPose = sameBits((await page.evaluate(() => window.__space.cameraMatrices())).view, reading);
  } finally {
    await still.context.close();
  }
  const ok = result.activeAt1s === true && result.differsAt1s === true && result.landsOnReadingPose === true && result.lightAt1s < 0.6 && result.lightRises === true && result.reducedActive === false && result.reducedLight === 1 && result.reducedAtReadingPose === true && !result.error;
  console.log(`${ok ? 'OPENING_OK' : 'OPENING_FAIL'} ${name} ${mode} ${JSON.stringify(result)}`);
  return { pass: ok, ...result };
}

const LEVEL_TOLERANCE = 1e-3;
const DIM_SECONDS = 1.5;
const DIM_SUM_SLACK = 0.1;
const SWEEP_POINTS = 12;
const SWEEP_MS = 90;
const FAR_PX = 30;
const PICK_REACH_MIN = 8;
const RELEASE_REACH = 1.5;

const levelsAt = (page) => page.evaluate(() => window.__space.decorationLevel());
const levelsNear = (levels, want) => Object.entries(want).every(([key, value]) => Math.abs(levels[key] - value) <= LEVEL_TOLERANCE);

async function summedLight(page) {
  await page.evaluate(() => { window.__space.setRingVisible(false); window.__space.setDataVisible(false); });
  await frames(page, 4);
  const sum = linearSum(await page.locator('#field').screenshot());
  await page.evaluate(() => { window.__space.setDataVisible(true); window.__space.setRingVisible(true); });
  return sum;
}

/* A canvas spot with no pickable point within FAR_PX, so a pointer there reads nothing. */
async function emptySpot(page) {
  for (const [x, y] of [[3, 3], [3, 440], [700, 3], [700, 440], [350, 3], [350, 440]]) {
    const { nearest } = await page.evaluate(([px, py]) => window.__space.nearestTo(px, py), [x, y]);
    if (nearest > FAR_PX) return { x, y };
  }
  return null;
}

/* A spot just beyond one point's pick reach and inside its release reach, with no other point within reach of it. */
async function betweenReaches(page, at, size) {
  const reach = Math.max(PICK_REACH_MIN, size / 2 + 4);
  for (const factor of [1.25, 1.15, 1.35]) {
    for (let k = 0; k < 16; k += 1) {
      const x = at.x + factor * reach * Math.cos((k * Math.PI) / 8);
      const y = at.y + factor * reach * Math.sin((k * Math.PI) / 8);
      const { nearest } = await page.evaluate(([px, py]) => window.__space.nearestTo(px, py), [x, y]);
      if (nearest > reach + 0.5) return { x, y };
    }
  }
  return null;
}

/* The reading dim, tracers held still. A sweep across points never moves the levels; a rest or a kept point takes every level to its reading level and
   back after the point is let go, without the reading text changing; the light left in the kept dim is at most the largest reading level plus 0.1 of the light at rest. */
export async function checkDim(page, args, schema, encoding, name, mode) {
  const setOf = readU8(args.export, 'attr_set.u8');
  const stepOf = readU8(args.export, 'attr_step.u8');
  const want = Object.fromEntries(encoding.decoration.filter((d) => d.reading_level !== undefined).map((d) => [d.key, d.reading_level]));
  const rand = seededRandom(81);
  const r = { failed: [] };
  await resetStep(page);
  await page.mouse.move(2, 2);
  await settleDim(page);
  const restSum = await summedLight(page);
  const far = await emptySpot(page);
  const row = (await sampleOnScreen(page, poolOf(schema, setOf, stepOf, 1, SHOWN_STEP).concat(poolOf(schema, setOf, stepOf, 2, SHOWN_STEP)), rand, true)).slice(0, SWEEP_POINTS).sort((a, b) => a.at.x - b.at.x);
  if (!far || row.length < SWEEP_POINTS) return { pass: false, error: 'no sweep row or empty spot on screen' };

  r.sweepWorst = 0;
  for (const { at } of row) {
    await page.mouse.move(at.x, at.y);
    await page.waitForTimeout(SWEEP_MS / 2);
    const mid = await levelsAt(page);
    await page.waitForTimeout(SWEEP_MS / 2);
    const end = await levelsAt(page);
    for (const level of [mid, end]) for (const k of Object.keys(want)) r.sweepWorst = Math.max(r.sweepWorst, Math.abs(level[k] - 1));
  }
  if (r.sweepWorst > LEVEL_TOLERANCE) r.failed.push('sweep moved the levels');
  await page.mouse.move(far.x, far.y);
  await settleDim(page);

  let tuned = null;
  let between = null;
  for (const sample of await sampleOnScreen(page, poolOf(schema, setOf, stepOf, 2, SHOWN_STEP), rand, true)) {
    const size = (await page.evaluate((i) => window.__space.instanceValues(i), sample.index)).size;
    between = await betweenReaches(page, sample.at, size);
    if (between) { tuned = sample; break; }
  }
  if (!tuned) return { pass: false, error: 'no tuned point with a clear ring of space around it' };
  await page.mouse.move(tuned.at.x - 3, tuned.at.y - 3);
  await page.mouse.move(tuned.at.x, tuned.at.y, { steps: 3 });
  try {
    await page.waitForFunction((w) => Object.entries(w).every(([k, v]) => Math.abs(window.__space.decorationLevel()[k] - v) <= 1e-3), want, { timeout: DIM_SECONDS * 1000 });
    r.heldAtReadingLevel = true;
  } catch { r.heldAtReadingLevel = false; r.failed.push('a rest did not dim within 1.5 s'); }
  await page.mouse.move(between.x, between.y);
  await page.waitForTimeout(600);
  r.stayedInside = levelsNear(await levelsAt(page), want);
  if (!r.stayedInside) r.failed.push('the dim let go inside release reach');
  const text = await page.evaluate(() => window.__space.readingText());
  await page.mouse.move(far.x, far.y);
  try {
    await page.waitForFunction(() => Object.values(window.__space.decorationLevel()).every((v) => Math.abs(v - 1) <= 1e-3), null, { timeout: DIM_SECONDS * 1000 });
    r.releasedBeyond = true;
  } catch { r.releasedBeyond = false; r.failed.push('the dim did not release beyond release reach within 1.5 s'); }
  r.textUnchanged = (await page.evaluate(() => window.__space.readingText())) === text;
  if (!r.textUnchanged) r.failed.push('the reading text changed on release');

  await page.mouse.move(tuned.at.x, tuned.at.y);
  await page.mouse.click(tuned.at.x, tuned.at.y);
  await page.mouse.move(far.x, far.y);
  try {
    await page.waitForFunction((w) => Object.entries(w).every(([k, v]) => Math.abs(window.__space.decorationLevel()[k] - v) <= 1e-3), want, { timeout: DIM_SECONDS * 1000 });
    await page.waitForTimeout(1000);
    r.keptDimmed = levelsNear(await levelsAt(page), want);
  } catch { r.keptDimmed = false; }
  if (!r.keptDimmed) r.failed.push('a kept point did not hold the dim with the pointer away');
  r.restSum = restSum;
  r.dimSum = await summedLight(page);
  r.ratio = r.dimSum / restSum;
  r.limit = Math.max(...Object.values(want)) + DIM_SUM_SLACK;
  if (r.ratio > r.limit) r.failed.push('the light in the reading dim is above the stated level');
  await page.keyboard.press('Escape');
  try {
    await page.waitForFunction(() => Object.values(window.__space.decorationLevel()).every((v) => Math.abs(v - 1) <= 1e-3), null, { timeout: DIM_SECONDS * 1000 });
    r.escapeReleased = true;
  } catch { r.escapeReleased = false; r.failed.push('Escape did not release the dim within 1.5 s'); }
  await page.mouse.move(2, 2);
  await settleDim(page);
  const ok = r.failed.length === 0;
  console.log(`${ok ? 'DIM_OK' : 'DIM_FAIL'} ${name} ${mode} ${JSON.stringify(r)}`);
  return { pass: ok, ...r };
}
