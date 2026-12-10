/* The spark frame page: the frame face on, the sparks stepped on the GPU at a fixed rate, the playback row, and the panel. */
import * as THREE from './vendor/three/three.webgpu.js';
import { max, pass, vec4 } from './vendor/three/three.tsl.js';
import { bloom } from './vendor/three/BloomNode.js';
import { loadData } from './loader.js';
import { renderLegend } from './legend.js';
import { modelName, plainClause, renderAbout } from './about.js';
import { isSoftwareRenderer, newFrameWatch } from './lowpower.js';
import { buildBox, clockStep, decayAt, lossAt, paceAt, setOffsets, stepConstants, swirlModes } from './sim.js';
import { buildSparks } from './sparks.js';
import { ARROWS, describePair, nearestSpark, neighbourPair, readingText, sampleNumbers, showReading } from './reading.js';

const params = new URLSearchParams(location.search);
const FILM_FPS = 30;
const MARGIN = 1.1; // the view's size over the frame's, so the walls sit inside the canvas
const EDGE = 0.03; // frame edge width in frame units
const BLOOM_MODULE = 'vendor/three/BloomNode.js';
const BLOOM_LOOK = { strength: 0.35, radius: 0.25, threshold: 0.2 };
const MAX_CATCH_UP = 4; // steps run for one drawn frame at most, so a stalled tab does not race to catch up

const canvas = document.getElementById('frame');
const stepLabel = document.getElementById('step-label');
const pauseButton = document.getElementById('pause');
const backendEl = document.getElementById('backend');
const lowPowerEls = { root: document.getElementById('low-power'), line: document.getElementById('low-power-line'), toggle: document.getElementById('decoration-toggle') };
const live = document.getElementById('live');
const mark = document.getElementById('pair-mark');
const readingEls = {
  meta: document.getElementById('meta'),
  detail: document.getElementById('reading-detail'),
  base: document.getElementById('reading-base'),
  baseText: document.getElementById('reading-base-text'),
  baseJudge: document.getElementById('reading-base-judge'),
  tuned: document.getElementById('reading-tuned'),
  tunedText: document.getElementById('reading-tuned-text'),
  tunedJudge: document.getElementById('reading-tuned-judge'),
  change: document.getElementById('reading-change-value'),
  tag: document.getElementById('reading-clause'),
};

/* Whether the adapter or the GL renderer is a software one: it draws on the processor, so every spark and the glow would stall the page. */
async function drawsInSoftware(renderer) {
  if (renderer.backend.isWebGPUBackend) {
    const info = renderer.backend.device?.adapterInfo ?? (await navigator.gpu.requestAdapter())?.info;
    return Boolean(info) && (info.isFallbackAdapter === true || [info.vendor, info.architecture, info.device, info.description].some(isSoftwareRenderer));
  }
  const gl = renderer.backend.gl;
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  return Boolean(debug) && isSoftwareRenderer(gl.getParameter(debug.UNMASKED_RENDERER_WEBGL));
}

function pageSeed(query, checking) {
  if (query.has('seed')) return Number(query.get('seed')) >>> 0;
  if (query.get('film') === '1') throw new Error('film mode needs ?seed=');
  if (checking) return 1;
  return crypto.getRandomValues(new Uint32Array(1))[0];
}

/* The four walls as thin bars, drawn in their own pass so the glow never lights them. */
function frameMesh(frame, hex) {
  const group = new THREE.Group();
  const material = new THREE.MeshBasicNodeMaterial({ color: new THREE.Color(hex) });
  const W = frame.width;
  const H = frame.height;
  for (const [w, h, x, y] of [[W + 2 * EDGE, EDGE, W / 2, -EDGE / 2], [W + 2 * EDGE, EDGE, W / 2, H + EDGE / 2], [EDGE, H, -EDGE / 2, H / 2], [EDGE, H, W + EDGE / 2, H / 2]]) {
    const bar = new THREE.Mesh(new THREE.PlaneGeometry(w, h), material);
    bar.position.set(x, y, 0);
    group.add(bar);
  }
  return group;
}

async function main() {
  const data = await loadData();
  const { encoding, schema, palette, numbers } = data;
  const checking = params.get('check') === '1';
  const filming = params.get('film') === '1';
  if (filming) document.body.classList.add('film');
  const seed = pageSeed(params, checking);
  const box = buildBox(data, encoding);
  const constants = stepConstants(encoding, box);
  const modes = swirlModes(seed, encoding.sparks.swirl_modes);
  const lastStep = schema.codes.steps[schema.codes.steps.length - 1];
  const loopSeconds = encoding.clock.hold + encoding.clock.run;
  const loopTicks = Math.round(loopSeconds / constants.dt);
  document.getElementById('title').textContent = `${modelName(numbers.models.base.value)}, base against tuned`;
  renderLegend(document.querySelector('#mapping tbody'), document.getElementById('decoration'), box, data);
  const judgeNote = document.getElementById('judge-note');
  judgeNote.append(Object.assign(document.createElement('h2'), { textContent: 'How sure the judge is' }), Object.assign(document.createElement('p'), { textContent: plainClause(numbers.judge_clause) }));
  renderAbout(document.getElementById('about'), numbers, encoding.sparks.per_pair);

  const renderer = new THREE.WebGPURenderer({ canvas, antialias: true, forceWebGL: params.get('renderer') === 'webgl' });
  await renderer.init();
  renderer.setClearColor(new THREE.Color(palette.field), 1);
  const backend = renderer.backend.isWebGPUBackend ? 'webgpu' : 'webgl2';
  if (checking) backendEl.textContent = backend;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const software = !filming && (await drawsInSoftware(renderer));
  const lowPower = { active: software || reduced || (checking && params.get('lite') === '1'), reason: software ? 'software' : reduced ? 'reduced' : null, chosen: false };

  const camera = new THREE.OrthographicCamera(0, 1, 1, 0, -10, 10);
  camera.position.set(0, 0, 5);
  const frameScene = new THREE.Scene();
  frameScene.add(frameMesh(encoding.frame, palette.frame));
  const frameColour = pass(frameScene, camera).getTextureNode('output');
  const colours = palette.feelings.map((f) => new THREE.Color(f.hex));

  const registry = [];
  const view = { sparks: null, pipeline: null, bloomNode: null };
  let t = 0;
  /* The full view (every spark, tails, glow) or the plain one (one spark per pair, nothing else). The clock carries on across a switch. */
  function build() {
    if (view.sparks) view.sparks.dispose();
    if (view.pipeline) view.pipeline.dispose();
    registry.length = 0;
    const lite = lowPower.active;
    const sparks = buildSparks({
      box, encoding, constants, modes, colours, seed, perPair: lite ? 1 : encoding.sparks.per_pair, withTails: !lite, register: (spec) => registry.push(spec),
    });
    const scene = new THREE.Scene();
    if (sparks.tails) scene.add(sparks.tails);
    scene.add(sparks.sprite);
    const colour = pass(scene, camera).getTextureNode('output');
    view.bloomNode = lite ? null : bloom(colour, BLOOM_LOOK.strength, BLOOM_LOOK.radius, BLOOM_LOOK.threshold);
    const lit = lite ? colour.rgb : colour.add(view.bloomNode).rgb;
    const pipeline = new THREE.RenderPipeline(renderer);
    pipeline.outputNode = vec4(max(lit, frameColour.rgb), 1);
    Object.assign(view, { sparks, pipeline });
  }
  build();

  function resize() {
    const rect = canvas.getBoundingClientRect();
    renderer.setPixelRatio(filming ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(rect.width, rect.height, false);
    const { width: W, height: H } = encoding.frame;
    const perUnit = Math.min(rect.width / (W * MARGIN), rect.height / (H * MARGIN));
    const hw = rect.width / perUnit / 2;
    const hh = rect.height / perUnit / 2;
    Object.assign(camera, { left: W / 2 - hw, right: W / 2 + hw, top: H / 2 + hh, bottom: H / 2 - hh });
    camera.updateProjectionMatrix();
  }
  resize();
  window.addEventListener('resize', () => {
    resize();
    placeMark();
  });

  /* Frame units to CSS px inside the canvas, and to client px. */
  function toLocal(x, y) {
    const rect = canvas.getBoundingClientRect();
    return { x: ((x - camera.left) / (camera.right - camera.left)) * rect.width, y: ((camera.top - y) / (camera.top - camera.bottom)) * rect.height };
  }
  function toScreen(x, y) {
    const rect = canvas.getBoundingClientRect();
    const at = toLocal(x, y);
    return { x: rect.left + at.x, y: rect.top + at.y };
  }

  /* The pair reading: a hovered pair shows until the pointer leaves; a tapped or arrowed pair is kept until Escape. */
  const offsets = setOffsets(schema);
  const samples = sampleNumbers(data, offsets[1], box.n);
  /* shown starts as null, not -1 (no pair), so the first show() writes the prompt. */
  const pick = { kept: -1, hovered: -1, shown: null, pointer: null, busy: false, picks: 0 };
  const endsOf = (p) => ({ base: toLocal(box.base[2 * p], box.base[2 * p + 1]), tuned: toLocal(box.tuned[2 * p], box.tuned[2 * p + 1]) });
  function placeMark() {
    mark.hidden = pick.shown < 0;
    if (pick.shown < 0) return;
    const { base, tuned } = endsOf(pick.shown);
    const [line, baseRing, tunedRing] = mark.children;
    for (const [name, value] of [['x1', base.x], ['y1', base.y], ['x2', tuned.x], ['y2', tuned.y]]) line.setAttribute(name, value.toFixed(1));
    for (const [ring, at] of [[baseRing, base], [tunedRing, tuned]]) {
      ring.setAttribute('cx', at.x.toFixed(1));
      ring.setAttribute('cy', at.y.toFixed(1));
    }
  }
  function show(announce) {
    const p = pick.kept >= 0 ? pick.kept : pick.hovered;
    if (p === pick.shown && !announce) return;
    pick.shown = p;
    const r = p < 0 ? null : describePair(data, offsets, samples, p);
    showReading(readingEls, r);
    if (announce) live.textContent = r ? r.sentence : '';
    placeMark();
  }
  /* The pair of the lit spark nearest a canvas point, from one read of the sparks' state; -1 when none is in reach. */
  async function pairAt(x, y) {
    const sparkState = await view.sparks.readState(renderer);
    const s = nearestSpark(sparkState, (p) => box.life[p], encoding.sparks.fade_in, reading().fade, toLocal, x, y);
    pick.picks += 1;
    return s < 0 ? -1 : Math.floor(s / sparkState.perPair);
  }
  /* Hover picks run one at a time on the latest pointer position. */
  async function pumpHover() {
    if (pick.busy || pick.pointer === null) return;
    pick.busy = true;
    const at = pick.pointer;
    pick.pointer = null;
    try {
      const p = await pairAt(at.x, at.y);
      if (pick.hovering) {
        pick.hovered = p;
        show(false);
      }
    } finally {
      pick.busy = false;
    }
    pumpHover();
  }
  const local = (event) => {
    const rect = canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  };
  canvas.addEventListener('pointermove', (event) => {
    if (event.pointerType === 'touch') return;
    pick.hovering = true;
    pick.pointer = local(event);
    pumpHover();
  });
  canvas.addEventListener('pointerleave', () => {
    pick.hovering = false;
    pick.pointer = null;
    pick.hovered = -1;
    show(false);
  });
  canvas.addEventListener('click', async (event) => {
    const at = local(event);
    const p = await pairAt(at.x, at.y);
    pick.kept = p;
    if (p < 0) pick.hovered = -1;
    show(true);
  });
  canvas.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      pick.kept = -1;
      pick.hovered = -1;
      show(true);
      return;
    }
    const direction = ARROWS[event.key];
    if (!direction) return;
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const ends = Array.from({ length: box.n }, (_, p) => endsOf(p).tuned);
    const next = neighbourPair(ends, pick.shown, direction, { x: rect.width / 2, y: rect.height / 2 });
    if (next < 0) return;
    pick.kept = next;
    show(true);
  });
  show(false);

  /* The step the clock shows now, its loss, the decay it sets and the pace of the move. */
  const reading = () => {
    const step = clockStep(encoding.clock, t, lastStep);
    const loss = lossAt(box.loss, step);
    return { step, loss, ...decayAt(box, loss), pace: paceAt(box.pace, step) };
  };
  /* One fixed step at the clock's time; at the end of a loop the sparks go back to their seeded start. */
  function tick() {
    view.sparks.step(renderer, t, paceAt(box.pace, clockStep(encoding.clock, t, lastStep)));
    t += constants.dt;
    if (view.sparks.ticks >= loopTicks) {
      view.sparks.reset();
      t = 0;
    }
  }
  function draw() {
    const now = reading();
    view.sparks.setDecay(now);
    stepLabel.textContent = `step ${Math.round(now.step)}`;
    view.pipeline.render();
  }

  function showLowPower() {
    const copy = encoding.low_power;
    lowPowerEls.root.hidden = !(lowPower.active || lowPower.chosen) || reduced;
    lowPowerEls.line.textContent = lowPower.active ? copy.line_off : copy.line_on;
    lowPowerEls.toggle.textContent = lowPower.active ? copy.turn_on : copy.turn_off;
  }
  lowPowerEls.toggle.addEventListener('click', () => {
    lowPower.active = !lowPower.active;
    lowPower.chosen = true;
    build();
    draw();
    showLowPower();
  });
  showLowPower();

  if (filming) {
    const perFrame = Math.round(1 / FILM_FPS / constants.dt);
    window.__film = {
      frames: Math.round(loopSeconds * FILM_FPS),
      count: () => view.sparks.count,
      async frame(i) {
        const target = i * perFrame;
        if (view.sparks.ticks > target) {
          view.sparks.reset();
          t = 0;
        }
        while (view.sparks.ticks < target) tick();
        draw();
      },
      async checksum() {
        const state = await view.sparks.readState(renderer);
        let h = 2166136261;
        const u = new Uint32Array(state.motion.buffer, state.motion.byteOffset, state.motion.length);
        for (let i = 0; i < u.length; i += 1) h = Math.imul(h ^ u[i], 16777619) >>> 0;
        return h;
      },
      ready: true,
    };
    return;
  }

  const state = { ready: false, backend, paused: reduced };
  if (reduced) {
    /* Reduced motion: the plain view held still at the end of the run. */
    while (view.sparks.ticks < loopTicks - 1) tick();
    draw();
    pauseButton.hidden = true;
  }
  function setPaused(on) {
    state.paused = on;
    pauseButton.setAttribute('aria-pressed', String(on));
    pauseButton.textContent = on ? 'Resume' : 'Pause';
  }
  pauseButton.addEventListener('click', () => setPaused(!state.paused));
  canvas.addEventListener('keydown', (event) => {
    if (event.key !== ' ' || reduced) return;
    event.preventDefault();
    setPaused(!state.paused);
  });

  const watch = newFrameWatch(encoding.low_power);
  const stats = { frames: 0, intervals: [], work: [] };
  let held = false;
  let last = performance.now();
  let carry = 0;
  if (!reduced) {
    renderer.setAnimationLoop(() => {
      const now = performance.now();
      const visible = document.visibilityState === 'visible';
      stats.intervals.push(now - last);
      if (!state.paused && !held) carry = Math.min(carry + (now - last) / 1000, MAX_CATCH_UP * constants.dt);
      last = now;
      const start = performance.now();
      while (carry >= constants.dt) {
        tick();
        carry -= constants.dt;
      }
      draw();
      stats.work.push(performance.now() - start);
      stats.frames += 1;
      if (!lowPower.active && !lowPower.chosen && watch.frame(now, visible)) {
        lowPower.active = true;
        lowPower.reason = 'slow';
        build();
        draw();
        showLowPower();
      }
    });
  }

  if (checking) {
    Object.assign(state, {
      count: () => view.sparks.count,
      perPair: () => view.sparks.perPair,
      lite: () => lowPower.active,
      lowPower: () => ({ ...lowPower }),
      channels: () => registry.map((r) => ({ ...r })),
      bloom: () => ({ loaded: view.bloomNode !== null && view.bloomNode.isNode === true, module: BLOOM_MODULE }),
      bloomStrength: () => (view.bloomNode ? view.bloomNode.strength.value : 0),
      setBloomStrength: (value) => { if (view.bloomNode) view.bloomNode.strength.value = value; },
      decay: () => view.sparks.decay(),
      fadeIn: encoding.sparks.fade_in,
      /* Check-only: hide the tails, so a lone spark's light centres on its position. */
      showTails: (on) => { if (view.sparks.tails) view.sparks.tails.visible = on; },
      frames: () => stats.frames,
      stats: () => ({ intervals: [...stats.intervals], work: [...stats.work] }),
      resetStats: () => { stats.intervals.length = 0; stats.work.length = 0; },
      /* Hold the simulation still for a check; the page keeps drawing. */
      hold: (on) => { held = on; carry = 0; },
      time: () => t,
      clock: reading,
      isPaused: () => state.paused,
      /* The measured inputs of these pairs, as the page holds them. */
      pairs: (list) => list.map((p) => ({
        base: [box.base[2 * p], box.base[2 * p + 1]], tuned: [box.tuned[2 * p], box.tuned[2 * p + 1]], feeling: box.feeling[p], launch: box.launch[p],
        ampBase: box.ampBase[p], ampTuned: box.ampTuned[p], spin: box.spin[p], life: box.life[p], span: box.span[p],
      })),
      ranges: () => ({ ...box.ranges, pace: box.pace }),
      readState: async () => {
        const s = await view.sparks.readState(renderer);
        return { count: s.count, perPair: s.perPair, motion: Array.from(s.motion), life: Array.from(s.life) };
      },
      stepCheck: () => view.sparks.stepCheck(renderer, t, paceAt(box.pace, clockStep(encoding.clock, t, lastStep))),
      isolate: (i) => view.sparks.isolate(i),
      toScreen,
      frameEdges: () => ({ ...toScreen(0, encoding.frame.height), right: toScreen(encoding.frame.width, 0) }),
      /* The pair reading as shown: the pair, whether it is kept, the panel's text, and the mark's end points in client px. */
      reading: () => {
        const rect = canvas.getBoundingClientRect();
        const [line] = mark.children;
        const end = (a, b) => ({ x: rect.left + Number(line.getAttribute(a)), y: rect.top + Number(line.getAttribute(b)) });
        return { pair: pick.shown, kept: pick.kept, text: readingText(readingEls), live: live.textContent, markShown: !mark.hidden, mark: mark.hidden ? null : { base: end('x1', 'y1'), tuned: end('x2', 'y2') }, picks: pick.picks };
      },
      pairEnds: (p) => ({ base: toScreen(box.base[2 * p], box.base[2 * p + 1]), tuned: toScreen(box.tuned[2 * p], box.tuned[2 * p + 1]) }),
    });
    window.__space = state;
  }
  /* One draw before ready, so the sparks' buffers exist on the GPU before anything reads them back. */
  if (!reduced) draw();
  state.ready = true;
  if (!checking) window.__space = { ready: true };
}

main().catch((error) => {
  window.__spaceError = String(error && error.stack ? error.stack : error);
  console.error(error);
});
