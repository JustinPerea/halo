// Frame time by tracer count and renderer mode, at device pixel ratio 2, and the count the page ships.
//   node frametime.mjs --stage DIR --out FILE
// Sweep: 32,768 and 65,536 tracers on the webgpu-or-default (auto) and webgl modes in the uncapped chromium.
// Rule: ship 65,536 when its uncapped frame rate is at least 120 on both modes, else 32,768.
// Then each judged engine at its display cap, at the chosen count.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { freePort, launchOptions, measureFrames, waitForServer, waitReady } from './probe.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const pwRoot = process.env.HALO_VIS_PW || path.join(os.homedir(), '.cache/halo-vis/browsers');
const COUNTS = [32768, 65536];
const MODES = ['auto', 'webgl'];
const UNCAPPED_FPS = 120;
const PATH_NAME = 'gpu-texture';

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i += 2) out[argv[i].replace(/^--/, '')] = argv[i + 1];
  for (const need of ['stage', 'out']) if (!out[need]) throw new Error(`--${need} is required`);
  return out;
}

async function measure(pw, engineName, spec, base, mode, count) {
  const browser = await pw[spec.launcher].launch(launchOptions(spec));
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 2 });
    const page = await context.newPage();
    page.on('pageerror', (e) => console.log(`PAGEERROR ${engineName} ${mode} ${e.message}`));
    await page.goto(`${base}/index.html?check=1&tracers=${count}${mode === 'webgl' ? '&renderer=webgl' : ''}`);
    const failed = await waitReady(page);
    if (failed) throw new Error(`page error: ${failed}`);
    const backend = await page.evaluate(() => window.__space.backend);
    const fps = await measureFrames(page);
    return { engine: engineName, mode, count, backend, fps, load: Math.round(os.loadavg()[0] * 100) / 100, version: browser.version() };
  } finally {
    await browser.close();
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const engines = JSON.parse(fs.readFileSync(path.join(here, 'engines.json'), 'utf8'));
  const pw0 = await import(pathToFileURL(path.join(pwRoot, 'node_modules/playwright/index.mjs')).href);
  const pw = pw0.default || pw0;
  const port = await freePort();
  const server = spawn('python3', ['-m', 'http.server', String(port), '--bind', '127.0.0.1', '--directory', args.stage], { stdio: 'ignore' });
  try {
    await waitForServer(port);
    const base = `http://127.0.0.1:${port}`;
    const sweep = [];
    for (const count of COUNTS) {
      for (const mode of MODES) {
        const row = await measure(pw, 'chromium-uncapped', engines['chromium-uncapped'], base, mode, count);
        console.log(`SWEEP ${count} ${mode} backend=${row.backend} fps=${row.fps}`);
        sweep.push(row);
      }
    }
    const at = (count, mode) => sweep.find((r) => r.count === count && r.mode === mode).fps;
    const big = MODES.every((mode) => at(65536, mode) >= UNCAPPED_FPS);
    const count = big ? 65536 : 32768;
    const rule = big ? 'uncapped at least 120 fps on both modes' : 'the larger count was under 120 fps on a mode';
    const dpr2 = [];
    for (const name of engines.all) {
      const row = await measure(pw, name, engines[name], base, 'auto', count);
      console.log(`DPR2 ${name} backend=${row.backend} fps=${row.fps}`);
      dpr2.push(row);
    }
    const ruleMet = MODES.every((mode) => at(count, mode) >= UNCAPPED_FPS);
    const result = { path: PATH_NAME, sweep, dpr2, chosen: { count, path: PATH_NAME, rule, rule_met: ruleMet } };
    fs.mkdirSync(path.dirname(args.out), { recursive: true });
    fs.writeFileSync(args.out, `${JSON.stringify(result, null, 1)}\n`);
    console.log(`FRAMETIME_OK count=${count} path=${PATH_NAME} rule_met=${ruleMet}`);
  } finally {
    server.kill();
  }
}

main().catch((e) => { console.log(`FRAMETIME_FATAL ${e.message}`); process.exit(2); });
