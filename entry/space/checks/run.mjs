// The full check matrix for the staged Space builds.
//   node run.mjs --builds default,notrain --engines all[,chromium-default] --modes auto,webgl \
//     --stage-root DIR --export-root DIR --out FILE --shots DIR [--inline-engines chrome,firefox]
// Per cell: ready, backend, channels, pairValues (the pair inputs and ranges against the export), stepExact (one GPU step against
// sim.js), inFrame, decay (fade and tail against the logged loss), legend (rows and the judge tag), copy, motion, pause,
// readingHover, readingKeep, readingKeys (the pair reading by pointer, click and arrow keys), frame rate, noLowPower, reduced motion,
// drawnExact (a lone spark lights its simulated position), bloom, writeup (the panel's link reached by keyboard and followed),
// for inline cells no request outside the page, and console (no console error or invalid-call warning; style-src refusals no
// more than the screenshots taken, one per screenshot in WebKit).
// The chromium-default cell (a software renderer) is not judged on frame rate; it must pass ready, backend, lowPower (the plain
// view at ready with its notice and control, a hovered spark read, the control turning every spark on), stepExact and console.
// Prints CHECKS_OK <cells> only if every judged cell passes with at least 30 frames per second.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  allowedPath, watchConsole, shoot, shotsTaken, checkBloom, checkChannels, checkCopy, checkDecay, checkDrawnExact, checkInFrame, checkLegend, checkLowPower, checkMotion, checkNoLowPower,
  checkPairValues, checkPause, checkReadingHover, checkReadingKeep, checkReadingKeys, checkReduced, checkStepExact, checkWriteup, expectedPairs, freePort,
  launchOptions, loadExport, measureFrames, readBackend, setShotDir, stagedJson, waitForServer, waitReady,
} from './probe.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const home = os.homedir();
const pwRoot = process.env.HALO_VIS_PW || path.join(home, '.cache/halo-vis/browsers');
const MIN_FPS = 30;
const SOFTWARE_SHOT_MS = 240000; // a software renderer takes seconds a frame; its one screenshot waits for several

function parseArgs(argv) {
  const out = { builds: 'default,notrain', engines: 'all', modes: 'auto,webgl', 'inline-engines': '' };
  for (let i = 0; i < argv.length; i += 1) {
    const key = argv[i].replace(/^--/, '');
    out[key] = argv[i + 1];
    i += 1;
  }
  for (const need of ['stage-root', 'export-root', 'out', 'shots']) if (!out[need]) throw new Error(`--${need} is required`);
  return out;
}

const exportFolder = (root, build) => path.join(root, build === 'notrain' ? 'export-notrain' : 'export');

const SOFTWARE_CHECKS = ['ready', 'backend', 'lowPower', 'stepExact', 'console'];

function record(cell, name, pass, detail = {}) {
  const now = Date.now();
  cell.checks[name] = { pass: Boolean(pass), seconds: Math.round((now - (cell.last || cell.began)) / 100) / 10, ...detail };
  cell.last = now;
  return pass;
}

async function runCell({ pw, engineName, spec, mode, build, base, args, ex, expected, stage, exp }) {
  const cell = {
    build, engine: engineName, mode, judged: engineName !== 'chromium-default', expectedAutoBackend: spec.expectedAutoBackend, checks: {}, began: Date.now(),
  };
  const encoding = ex.encoding;
  const numbers = stagedJson(stage, 'numbers.json');
  const browser = await pw[spec.launcher].launch(launchOptions(spec));
  cell.version = browser.version();
  const tag = `${build}-${engineName}-${mode}`;
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 });
    const page = await context.newPage();
    const stray = [];
    page.on('request', (req) => {
      const url = new URL(req.url());
      if (url.protocol === 'data:') return;
      if (url.origin !== base || !allowedPath(url.pathname, true)) stray.push(req.url());
    });
    page.on('pageerror', (e) => console.log(`PAGEERROR ${tag} ${e.message}`));
    const notes = watchConsole(page);
    const recordConsole = () => {
      const { errors, other, harnessStyle } = notes;
      const shots = shotsTaken(page);
      const pass = errors.length === 0 && harnessStyle.length <= shots;
      record(cell, 'console', pass, { errors: errors.length, first: errors.slice(0, 5), harnessStyle: harnessStyle.length, shots, other: other.length, otherFirst: other.slice(0, 3) });
      console.log(`${pass ? 'CONSOLE_OK' : 'CONSOLE_FAIL'} ${tag} errors=${errors.length} harness_style=${harnessStyle.length}/${shots} other=${other.length}${errors.length ? ` ${errors[0]}` : ''}`);
    };
    const query = `?check=1${mode === 'webgl' ? '&renderer=webgl' : ''}`;
    await page.goto(`${base}/index.html${query}`);
    const failed = await waitReady(page);
    record(cell, 'ready', !failed, failed ? { error: failed } : {});
    if (failed) return cell;
    cell.backend = await page.evaluate(() => window.__space.backend);
    const backend = await readBackend(page, mode, spec);
    if (!backend.ok) {
      console.log(`BACKEND_MISMATCH ${tag} got=${backend.got} want=${backend.want}`);
      cell.mismatch = true;
      record(cell, 'backend', false, { got: backend.got, want: backend.want });
      return cell;
    }
    record(cell, 'backend', true, { got: cell.backend });
    if (!cell.judged) {
      cell.load = os.loadavg()[0];
      cell.fps = await measureFrames(page);
      await shoot(page, { path: path.join(args.shots, `${tag}.png`), timeout: SOFTWARE_SHOT_MS });
      console.log(`CELL ${tag} version=${cell.version} backend=${cell.backend} fps=${cell.fps} load=${cell.load.toFixed(2)} (not judged)`);
      const lowPower = await checkLowPower(page, ex, numbers, encoding);
      record(cell, 'lowPower', lowPower.pass, lowPower);
      const softStep = await checkStepExact(page, engineName, mode);
      record(cell, 'stepExact', softStep.pass, softStep);
      recordConsole();
      return cell;
    }
    record(cell, 'channels', await checkChannels(page, encoding, engineName, mode));
    const pairs = await checkPairValues(page, ex, expected, engineName, mode);
    record(cell, 'pairValues', pairs.pass, pairs);
    const step = await checkStepExact(page, engineName, mode);
    record(cell, 'stepExact', step.pass, step);
    const inFrame = await checkInFrame(page, encoding, engineName, mode);
    record(cell, 'inFrame', inFrame.pass, inFrame);
    const decay = await checkDecay(page, stage, encoding, engineName, mode);
    record(cell, 'decay', decay.pass, decay);
    const legend = await checkLegend(page, stage, encoding, engineName, mode);
    record(cell, 'legend', legend.pass, legend);
    record(cell, 'copy', await checkCopy(page, stage, exp, encoding, engineName, mode));
    const motion = await checkMotion(page, engineName, mode);
    record(cell, 'motion', motion.pass, motion);
    record(cell, 'pause', await checkPause(page, engineName, mode));
    const hover = await checkReadingHover(page, ex, numbers, engineName, mode);
    record(cell, 'readingHover', hover.pass, hover);
    const keep = await checkReadingKeep(page, ex, numbers, engineName, mode);
    record(cell, 'readingKeep', keep.pass, keep);
    const keys = await checkReadingKeys(page, ex, expected, numbers, engineName, mode);
    record(cell, 'readingKeys', keys.pass, keys);
    await page.hover('#panel h1');
    cell.load = os.loadavg()[0];
    cell.fps = await measureFrames(page);
    record(cell, 'fps', cell.fps >= MIN_FPS, { fps: cell.fps, load: cell.load });
    await shoot(page, { path: path.join(args.shots, `${tag}.png`) });
    const noLowPower = await checkNoLowPower(page, encoding, ex.n, engineName, mode);
    record(cell, 'noLowPower', noLowPower.pass, { state: noLowPower.state });
    const drawn = await checkDrawnExact(page, engineName, mode);
    record(cell, 'drawnExact', drawn.pass, drawn);
    const bloomResult = await checkBloom(page, engineName, mode);
    record(cell, 'bloom', bloomResult.pass, bloomResult);
    record(cell, 'reduced', await checkReduced(browser, base, query, ex, numbers, encoding, engineName, mode));
    const writeupResult = await checkWriteup(browser, base, query, stage, spec.launcher, engineName, mode);
    record(cell, 'writeup', writeupResult.pass, writeupResult);
    record(cell, 'nofetch', stray.length === 0, { stray });
    recordConsole();
    if (stray.length) console.log(`STRAY_REQUESTS ${tag} ${stray.join(' ')}`);
    await context.close();
    console.log(`CELL ${tag} version=${cell.version} backend=${cell.backend} fps=${cell.fps} load=${cell.load.toFixed(2)}`);
  } finally {
    await browser.close();
  }
  return cell;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const engines = JSON.parse(fs.readFileSync(path.join(here, 'engines.json'), 'utf8'));
  const expand = (list) => list.split(',').filter(Boolean).flatMap((n) => (n === 'all' ? engines.all : [n]));
  const names = expand(args.engines);
  const modes = args.modes.split(',');
  const builds = args.builds.split(',').filter(Boolean);
  const inlineEngines = expand(args['inline-engines']);
  fs.mkdirSync(args.shots, { recursive: true });
  fs.mkdirSync(path.dirname(args.out), { recursive: true });
  setShotDir(args.shots);
  const pw0 = await import(pathToFileURL(path.join(pwRoot, 'node_modules/playwright/index.mjs')).href);
  const pw = pw0.default || pw0;
  const plan = [];
  for (const build of builds) for (const engineName of names) for (const mode of (engineName === 'chromium-default' ? ['auto'] : modes)) plan.push({ build, engineName, mode });
  for (const engineName of inlineEngines) plan.push({ build: 'inline', engineName, mode: 'auto' });
  const results = { created: new Date().toISOString(), minFps: MIN_FPS, host: { load_at_start: os.loadavg(), cpus: os.cpus().length }, cells: [] };
  let allOk = true;
  const byBuild = new Map();
  const exports = new Map();
  const encoding = JSON.parse(fs.readFileSync(path.join(here, '..', 'encoding.json'), 'utf8'));
  try {
    for (const { build, engineName, mode } of plan) {
      const stage = path.join(args['stage-root'], build);
      const exp = exportFolder(args['export-root'], build);
      if (!byBuild.has(build)) {
        const port = await freePort();
        const server = spawn('python3', ['-m', 'http.server', String(port), '--bind', '127.0.0.1', '--directory', stage], { stdio: 'ignore' });
        await waitForServer(port);
        byBuild.set(build, { server, base: `http://127.0.0.1:${port}` });
      }
      if (!exports.has(exp)) {
        const ex = loadExport(exp, encoding);
        exports.set(exp, { ex, expected: expectedPairs(ex) });
      }
      const { ex, expected } = exports.get(exp);
      let cell;
      try {
        cell = await runCell({ pw, engineName, spec: engines[engineName], mode, build, base: byBuild.get(build).base, args, ex, expected, stage, exp });
      } catch (e) {
        console.log(`CELL_ERROR ${build}-${engineName}-${mode} ${String(e.message).split('\n')[0]}`);
        cell = { build, engine: engineName, mode, judged: engineName !== 'chromium-default', checks: { error: { pass: false, message: String(e.message).split('\n')[0] } } };
      }
      results.cells.push(cell);
      fs.writeFileSync(args.out, `${JSON.stringify(results, null, 1)}\n`);
      if (cell.mismatch) { allOk = false; break; }
      const judgedFail = cell.judged && !Object.values(cell.checks).every((c) => c.pass === true);
      const sw = !cell.judged && !SOFTWARE_CHECKS.every((k) => cell.checks[k]?.pass === true);
      if (judgedFail || sw) allOk = false;
    }
  } finally {
    for (const { server } of byBuild.values()) server.kill();
  }
  results.ok = allOk;
  fs.writeFileSync(args.out, `${JSON.stringify(results, null, 1)}\n`);
  if (allOk) console.log(`CHECKS_OK ${results.cells.length}`);
  else console.log('CHECKS_FAIL');
  process.exit(allOk ? 0 : 1);
}

main().catch((e) => { console.log(`CHECKS_FATAL ${e.message}`); process.exit(2); });
