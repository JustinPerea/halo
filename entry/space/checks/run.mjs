// The full check matrix for the staged Space builds.
//   node run.mjs --builds default,notrain --engines all[,chromium-default] --modes auto,webgl \
//     --stage-root DIR --export-root DIR --out FILE --shots DIR [--inline-engines chrome,firefox]
// Per cell: ready, backend, motion, pause, channels, copy, keys, hover (filtered), tap, pickNearest (unfiltered),
// frame rate, noLowPower (the fallback did not fire), reduced motion, ring on every set (decoration off and on), drawnAtPick, bloom, advectExact, drawnExact, dataColour (off, on and dim), trailExact, opening, writeup (the panel's link reached by keyboard and opening the writeup), dim, and for inline cells no request outside the page.
// The chromium-default cell (a software renderer) is not judged; it records lowPower: plain view at ready, the notice and its control, no decoration work, a hovered point read, the control turning decoration on.
// Prints CHECKS_OK <cells> only if every judged cell passes with at least 30 frames per second.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  allowedPath, checkAdvectExact, checkBloom, checkChannels, checkCopy, checkDataColour, checkDim, checkDrawnAtPick, checkDrawnExact, checkHover, checkKeys, checkMotion, checkOpening, checkPause, checkPickNearest,
  checkLowPower, checkNoLowPower, checkReduced, checkRing, checkTap, checkTrailExact, checkWriteup, expectedTextReader, freePort, launchOptions, measureFrames, readBackend, setShotDir,
  waitForServer, waitReady,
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

function record(cell, name, pass, detail = {}) {
  const now = Date.now();
  cell.checks[name] = { pass: Boolean(pass), seconds: Math.round((now - (cell.last || cell.began)) / 100) / 10, ...detail };
  cell.last = now;
  return pass;
}

async function runCell({ pw, engineName, spec, mode, build, base, args, schema, expectedText, stage, exp }) {
  const cell = {
    build, engine: engineName, mode, judged: engineName !== 'chromium-default', expectedAutoBackend: spec.expectedAutoBackend, checks: {}, began: Date.now(),
  };
  const checkArgs = { stage, export: exp };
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
      await page.screenshot({ path: path.join(args.shots, `${tag}.png`), timeout: SOFTWARE_SHOT_MS });
      console.log(`CELL ${tag} version=${cell.version} backend=${cell.backend} fps=${cell.fps} load=${cell.load.toFixed(2)} (not judged)`);
      const lowPower = await checkLowPower(page, checkArgs, schema, expectedText);
      record(cell, 'lowPower', lowPower.pass, lowPower);
      return cell;
    }
    const channels = JSON.parse(fs.readFileSync(path.join(here, '..', 'encoding.json'), 'utf8'));
    const palette = JSON.parse(fs.readFileSync(path.join(here, '..', 'palette.json'), 'utf8'));
    record(cell, 'motion', await checkMotion(page, engineName, mode));
    record(cell, 'channels', await checkChannels(page, checkArgs, schema, channels, engineName, mode));
    record(cell, 'copy', await checkCopy(page, checkArgs, engineName, mode));
    record(cell, 'keys', await checkKeys(page, checkArgs, schema, engineName, mode));
    const stats = {};
    record(cell, 'hover', await checkHover(page, checkArgs, schema, expectedText, engineName, mode, stats));
    record(cell, 'tap', await checkTap(page, checkArgs, schema, engineName, mode));
    record(cell, 'pickNearest', await checkPickNearest(page, checkArgs, schema, expectedText, engineName, mode, stats), { filtered: stats.filtered, unfiltered: stats.unfiltered });
    cell.hover = { filtered: stats.filtered, unfiltered: stats.unfiltered };
    record(cell, 'pause', await checkPause(page, engineName, mode));
    await page.mouse.move(2, 2);
    cell.load = os.loadavg()[0];
    cell.fps = await measureFrames(page);
    record(cell, 'fps', cell.fps >= MIN_FPS, { fps: cell.fps, load: cell.load });
    await page.screenshot({ path: path.join(args.shots, `${tag}.png`) });
    const noLowPower = await checkNoLowPower(page, engineName, mode);
    record(cell, 'noLowPower', noLowPower.pass, { state: noLowPower.state });
    record(cell, 'reduced', await checkReduced(browser, base, query, engineName, mode));
    const openingResult = await checkOpening(browser, base, query, engineName, mode);
    record(cell, 'opening', openingResult.pass, openingResult);
    const writeupResult = await checkWriteup(browser, base, query, stage, spec.launcher, engineName, mode);
    record(cell, 'writeup', writeupResult.pass, writeupResult);
    record(cell, 'nofetch', stray.length === 0, { stray });
    if (stray.length) console.log(`STRAY_REQUESTS ${tag} ${stray.join(' ')}`);
    await context.close();

    const second = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 });
    try {
      const still = await second.newPage();
      await still.goto(`${base}/index.html${query}&decoration=off`);
      await waitReady(still);
      const drawnStats = {};
      const ringOff = await checkRing(still, checkArgs, schema, engineName, mode, drawnStats);
      const ringDiffs = { off: drawnStats.ring };
      record(cell, 'drawnAtPick', await checkDrawnAtPick(still, checkArgs, schema, engineName, mode, drawnStats), { ...drawnStats.drawn });
      const colourStats = {};
      const colourOff = await checkDataColour(still, checkArgs, schema, channels, palette, engineName, mode, 'off', colourStats);
      await still.goto(`${base}/index.html${query}`);
      await waitReady(still);
      const advectResult = await checkAdvectExact(still, engineName, mode);
      record(cell, 'advectExact', advectResult.pass, advectResult);
      const bloomResult = await checkBloom(still, engineName, mode);
      record(cell, 'bloom', bloomResult.pass, bloomResult);
      await still.click('#pause');
      const ringOn = await checkRing(still, checkArgs, schema, engineName, mode, drawnStats);
      ringDiffs.on = drawnStats.ring;
      record(cell, 'ring', ringOff && ringOn, { runs: ['off', 'on'], diffs: ringDiffs });
      const colourOn = await checkDataColour(still, checkArgs, schema, channels, palette, engineName, mode, 'on', colourStats);
      const exactResult = await checkDrawnExact(still, checkArgs, schema, engineName, mode);
      record(cell, 'drawnExact', exactResult.pass, exactResult);
      const trailResult = await checkTrailExact(still, engineName, mode);
      record(cell, 'trailExact', trailResult.pass, trailResult);
      const dimResult = await checkDim(still, checkArgs, schema, channels, engineName, mode);
      record(cell, 'dim', dimResult.pass, dimResult);
      const colourDim = await checkDataColour(still, checkArgs, schema, channels, palette, engineName, mode, 'dim', colourStats);
      record(cell, 'dataColour', colourOff && colourOn && colourDim, { runs: ['off', 'on', 'dim'], samples: colourStats.colour });
    } finally {
      await second.close();
    }
    console.log(`CELL ${tag} version=${cell.version} backend=${cell.backend} fps=${cell.fps} load=${cell.load.toFixed(2)} filtered=${stats.filtered.hits}/${stats.filtered.samples} unfiltered=${stats.unfiltered.hits}/${stats.unfiltered.samples} exact=${stats.unfiltered.exact}`);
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
      const schema = JSON.parse(fs.readFileSync(path.join(exp, 'schema.json'), 'utf8'));
      const expectedText = expectedTextReader(exp, schema);
      let cell;
      try {
        cell = await runCell({ pw, engineName, spec: engines[engineName], mode, build, base: byBuild.get(build).base, args, schema, expectedText, stage, exp });
      } catch (e) {
        console.log(`CELL_ERROR ${build}-${engineName}-${mode} ${String(e.message).split('\n')[0]}`);
        cell = { build, engine: engineName, mode, judged: engineName !== 'chromium-default', checks: { error: { pass: false, message: String(e.message).split('\n')[0] } } };
      }
      results.cells.push(cell);
      fs.writeFileSync(args.out, `${JSON.stringify(results, null, 1)}\n`);
      if (cell.mismatch) { allOk = false; break; }
      const judgedFail = cell.judged && !Object.values(cell.checks).every((c) => c.pass === true);
      const sw = !cell.judged && !(cell.checks.ready?.pass && cell.checks.backend?.pass);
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
