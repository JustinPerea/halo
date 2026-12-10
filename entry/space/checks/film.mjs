// The film and stills, captured from the page itself.
//   node film.mjs --stage DIR --out DIR --seed N [--export DIR]
// Film mode (?film=1&seed=N) runs one loop of the clock at a fixed 1/30 s a frame; every frame is a screenshot of the page in
// chromium-webgpu at 1280x720. Frames 0, 150 and 300 are captured again in a fresh browser context and must match. ffmpeg encodes
// two-pass H.264 under 4 MB. The frame still is film frame STILL_FRAME; the reading still is the page with its panel and one kept pair
// whose two lines match no forbidden name.
import { spawn, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { decodePng, freePort, launchOptions, seededRandom, waitForServer } from './probe.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const home = os.homedir();
const pwRoot = process.env.HALO_VIS_PW || path.join(home, '.cache/halo-vis/browsers');
const FORBIDDEN = path.join(home, '.cache/halo-vis/forbidden-names.txt');
const FPS = 30;
const RECAPTURE = [0, 150, 300];
const CHANNEL_TOLERANCE = 2;
const SIZE_LIMIT = 4000000;
const BITRATE_SHARE = 0.92;
const BITRATE_STEP = 0.06; // the share the next attempt gives up when the file lands at or over the limit
const BITRATE_FLOOR = 0.6;
const STILL_WIDTH = 1000;
const STILL_FRAME = 300; // late in the run, where the loss is low, so the fades and tails are long
const PAIR_TRIES = 400;

function parseArgs(argv) {
  const out = { export: path.join(home, '.cache/halo-vis/viz/export') };
  for (let i = 0; i < argv.length; i += 2) out[argv[i].replace(/^--/, '')] = argv[i + 1];
  for (const need of ['stage', 'out', 'seed']) if (!out[need]) throw new Error(`--${need} is required`);
  return out;
}

const sha256 = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

/* How many lines of the text match the forbidden-name list; only the count leaves this function. */
function forbiddenCount(text) {
  const run = spawnSync('grep', ['-i', '-c', '-f', FORBIDDEN], { input: text, encoding: 'utf8' });
  return Number(run.stdout.trim() || 0);
}

function run(command, args) {
  const result = spawnSync(command, args, { encoding: 'utf8' });
  if (result.status !== 0) throw new Error(`${command} failed: ${result.stderr.split('\n').slice(-6).join(' ')}`);
  return result;
}

/* Largest per-channel difference between two same-sized PNGs. */
function maxChannelDiff(a, b) {
  const x = decodePng(a);
  const y = decodePng(b);
  if (x.width !== y.width || x.height !== y.height) throw new Error('frames differ in size');
  let worst = 0;
  for (let i = 0; i < x.width * x.height; i += 1) for (let c = 0; c < 3; c += 1) worst = Math.max(worst, Math.abs(x.data[i * x.channels + c] - y.data[i * y.channels + c]));
  return worst;
}

async function openFilm(browser, base, seed) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  const page = await context.newPage();
  page.on('pageerror', (e) => console.log(`PAGEERROR ${e.message}`));
  await page.goto(`${base}/index.html?film=1&seed=${seed}`);
  await page.waitForFunction(() => (window.__film && window.__film.ready) || window.__spaceError, null, { timeout: 90000 });
  const failed = await page.evaluate(() => window.__spaceError || null);
  if (failed) throw new Error(`film page error: ${failed}`);
  return { context, page };
}

async function captureFilm(browser, base, seed, framesDir) {
  const { context, page } = await openFilm(browser, base, seed);
  try {
    const frames = await page.evaluate(() => window.__film.frames);
    const checksums = {};
    for (let i = 0; i < frames; i += 1) {
      await page.evaluate((n) => window.__film.frame(n), i);
      if (RECAPTURE.includes(i)) checksums[i] = await page.evaluate(() => window.__film.checksum());
      await page.screenshot({ path: path.join(framesDir, `frame-${String(i).padStart(4, '0')}.png`) });
    }
    return { frames, checksums, sparks: await page.evaluate(() => window.__film.count()) };
  } finally {
    await context.close();
  }
}

/* A fresh context, each frame reached by a replay from frame 0. */
async function recapture(browser, base, seed, framesDir, first) {
  const { context, page } = await openFilm(browser, base, seed);
  try {
    const record = { frames: RECAPTURE, max_channel_diff: 0, checksum_match: true, checksums: {} };
    for (const i of RECAPTURE) {
      await page.evaluate((n) => window.__film.frame(n), i);
      const shot = await page.screenshot();
      record.checksums[i] = await page.evaluate(() => window.__film.checksum());
      if (record.checksums[i] !== first.checksums[i]) record.checksum_match = false;
      record.max_channel_diff = Math.max(record.max_channel_diff, maxChannelDiff(fs.readFileSync(path.join(framesDir, `frame-${String(i).padStart(4, '0')}.png`)), shot));
    }
    return record;
  } finally {
    await context.close();
  }
}

/* Two-pass H.264 at 0.92 of the size limit; a file that still lands at or over the limit is encoded again at a lower share. */
function encode(framesDir, film, seconds) {
  const attempts = [];
  let share = BITRATE_SHARE;
  for (;;) {
    const bits = Math.floor((share * SIZE_LIMIT * 8) / seconds);
    const common = ['-y', '-v', 'error', '-framerate', String(FPS), '-i', path.join(framesDir, 'frame-%04d.png'), '-c:v', 'libx264', '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-b:v', String(bits), '-an'];
    const passlog = path.join(path.dirname(film), 'pass');
    run('ffmpeg', [...common, '-pass', '1', '-passlogfile', passlog, '-f', 'mp4', '/dev/null']);
    run('ffmpeg', [...common, '-pass', '2', '-passlogfile', passlog, '-movflags', '+faststart', film]);
    for (const name of fs.readdirSync(path.dirname(film))) if (name.startsWith('pass-')) fs.rmSync(path.join(path.dirname(film), name));
    const bytes = fs.statSync(film).size;
    attempts.push({ share, bits, bytes });
    if (bytes < SIZE_LIMIT) return { bits, attempts, args: [...common, '-pass', '2', '-movflags', '+faststart'].map((a) => (a.includes(framesDir) ? 'frame-%04d.png' : a)) };
    share = Math.round((share - BITRATE_STEP) * 100) / 100;
    if (share < BITRATE_FLOOR) throw new Error(`the film stays over ${SIZE_LIMIT} bytes down to a share of ${BITRATE_FLOOR}`);
  }
}

function scaleStill(from, to) {
  run('ffmpeg', ['-y', '-v', 'error', '-i', from, '-vf', `scale=${STILL_WIDTH}:-1:flags=lanczos`, to]);
}

/* The page with its panel, paused: one seeded lit spark is clicked and its pair kept, the first whose two lines match no forbidden name. */
async function readingStill(browser, base, seed, out) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 });
  const page = await context.newPage();
  try {
    await page.goto(`${base}/index.html?check=1&seed=${seed}`);
    await page.waitForFunction(() => (window.__space && window.__space.ready) || window.__spaceError, null, { timeout: 90000 });
    await page.waitForTimeout(8000);
    await page.click('#pause');
    const sparks = await page.evaluate(async () => {
      const s = await window.__space.readState();
      const rect = document.getElementById('frame').getBoundingClientRect();
      return Array.from({ length: s.count }, (_, i) => ({ pair: Math.floor(i / s.perPair), at: window.__space.toScreen(s.motion[4 * i], s.motion[4 * i + 1]), age: s.life[4 * i] }))
        .filter((o) => o.age > 0.3 && o.at.x > rect.left + 40 && o.at.x < rect.right - 40 && o.at.y > rect.top + 40 && o.at.y < rect.bottom - 80);
    });
    const rand = seededRandom(seed);
    for (let tries = 0; tries < PAIR_TRIES; tries += 1) {
      const { pair, at } = sparks[Math.floor(rand() * sparks.length)];
      await page.mouse.click(at.x, at.y);
      const kept = await page.waitForFunction((p) => window.__space.reading().kept >= 0 && window.__space.reading().kept, pair, { timeout: 3000 }).then((h) => h.jsonValue()).catch(() => -1);
      if (kept < 0) continue;
      const text = await page.evaluate(() => window.__space.reading().text);
      if (forbiddenCount(text) !== 0) continue;
      await page.hover('#panel h1');
      await page.waitForTimeout(500);
      const raw = path.join(path.dirname(out), 'reading-full.png');
      await page.screenshot({ path: raw });
      scaleStill(raw, out);
      fs.rmSync(raw);
      return kept;
    }
    throw new Error('no clean pair to keep for the reading still');
  } finally {
    await context.close();
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const seed = Number(args.seed);
  const engines = JSON.parse(fs.readFileSync(path.join(here, 'engines.json'), 'utf8'));
  const manifest = JSON.parse(fs.readFileSync(path.join(args.stage, 'space-build.json'), 'utf8'));
  const framesDir = path.join(args.out, 'frames');
  fs.mkdirSync(framesDir, { recursive: true });
  const pw0 = await import(pathToFileURL(path.join(pwRoot, 'node_modules/playwright/index.mjs')).href);
  const pw = pw0.default || pw0;
  const port = await freePort();
  const server = spawn('python3', ['-m', 'http.server', String(port), '--bind', '127.0.0.1', '--directory', args.stage], { stdio: 'ignore' });
  const spec = engines['chromium-webgpu'];
  let browser;
  try {
    await waitForServer(port);
    const base = `http://127.0.0.1:${port}`;
    browser = await pw[spec.launcher].launch(launchOptions(spec));
    const first = await captureFilm(browser, base, seed, framesDir);
    console.log(`CAPTURED ${first.frames} frames, ${first.sparks} sparks`);
    const recaptured = await recapture(browser, base, seed, framesDir, first);
    console.log(`RECAPTURE max_channel_diff=${recaptured.max_channel_diff} checksum_match=${recaptured.checksum_match}`);
    if (recaptured.max_channel_diff > CHANNEL_TOLERANCE || !recaptured.checksum_match) throw new Error('the film is not deterministic');

    const seconds = first.frames / FPS;
    const film = path.join(args.out, 'film.mp4');
    const encoded = encode(framesDir, film, seconds);
    const frameStill = path.join(args.out, 'still-frame.png');
    const readingPath = path.join(args.out, 'still-reading.png');
    scaleStill(path.join(framesDir, `frame-${String(STILL_FRAME).padStart(4, '0')}.png`), frameStill);
    const readingPair = await readingStill(browser, base, seed, readingPath);
    fs.rmSync(framesDir, { recursive: true });
    const record = {
      stage_head: manifest.git_head,
      seed,
      frames: first.frames,
      duration_seconds: seconds,
      film: { bytes: fs.statSync(film).size, sha256: sha256(film) },
      sparks: first.sparks,
      stills: { frame: { frame: STILL_FRAME, sha256: sha256(frameStill) }, reading: { sha256: sha256(readingPath) } },
      encode: { bits_per_second: encoded.bits, attempts: encoded.attempts, args: encoded.args },
      recapture: recaptured,
      reading_pair: readingPair,
    };
    fs.writeFileSync(path.join(args.out, 'film.json'), `${JSON.stringify(record, null, 1)}\n`);
    console.log(`FILM_CAPTURED bytes=${record.film.bytes} seconds=${seconds} reading_pair=${readingPair}`);
  } finally {
    if (browser) await browser.close();
    server.kill();
  }
}

main().catch((e) => { console.log(`FILM_FATAL ${e.message}`); process.exit(2); });
