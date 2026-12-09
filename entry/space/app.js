import * as THREE from './vendor/three/three.webgpu.js';
import { Fn, abs, float, instanceIndex, int, instancedArray, instancedBufferAttribute, neutralToneMapping, pass, renderOutput, select, smoothstep, storage, uniform, uv, vec3, vec4 } from './vendor/three/three.tsl.js';
import { bloom } from './vendor/three/BloomNode.js';
import { loadData } from './loader.js';
import { renderLegend } from './legend.js';
import { renderAbout, renderJudgeNote } from './about.js';
import { ARROWS, neighbour, pick, projectPoint, reachOf } from './pick.js';
import { describe, newIntent, newLevels, offsetsOf, readingIntent, readingText, setOf, showReading, stepLevels, textOf } from './reading.js';
import { advancePlayhead, jumpPlayhead, settled, stepSpring } from './playhead.js';
import { makeField, seededRandom } from './field.js';
import { buildTracers } from './tracers.js';
import { buildGlows, buildWaveLight } from './glows.js';
import { buildDepth } from './depth.js';
import { peakRegion, stepMovement, waveLight } from './wave.js';
import { createOpening, openingKeys, openingStepAt } from './opening.js';
import { isSoftwareRenderer, newFrameWatch } from './lowpower.js';

const params = new URLSearchParams(location.search);
const FILM_STEP = 1 / 30; // seconds
const FILM_FRAMES = 435;
const FILM_SELECT_FRAME = 360; // the opening's last second: the line is kept as the camera lands
const SHOWN_STEP = 15;
const PLAY_HOLD_SECONDS = 1.2;
const NONE_U8 = 255;
const TRACERS = 65536;
const CLIP_CAPACITY = 256;
const DECORATION_LAYER = 1;
const BLOOM_MODULE = 'vendor/three/BloomNode.js';
const BLOOM_LOOK = { strength: 0.5, radius: 0.5, threshold: 0.25 };
const OPENING_LIGHT_RISE = 0.9; // seconds: the spring that lifts the opening's lowered light back to full once the opening lands or is ended
const CORE_BLOOM = 0.2; // the share of the data pass's light that feeds the bloom input

const canvas = document.getElementById('field');
const ring = document.getElementById('ring');
const reading = {
  meta: document.getElementById('meta'),
  text: document.getElementById('reading-text'),
  detail: document.getElementById('reading-detail'),
  judge: document.getElementById('reading-judge-value'),
  clause: document.getElementById('reading-clause'),
};
const liveEl = document.getElementById('live');
const backendEl = document.getElementById('backend');

const LINES = 300;

function rule(encoding, attribute) {
  return encoding.channels.find((c) => c.attribute === attribute).rule;
}

/* Per-instance arrays. Instances 0..N-1 are the export's points; N..N+299 are the lines the step control moves. */
function buildAttributes(data, offsets) {
  const { schema, encoding, palette } = data;
  const n = schema.N;
  const total = n + LINES;
  const colors = palette.feelings.map((f) => new THREE.Color().setHex(parseInt(f.hex.slice(1), 16)));
  const rules = {
    size: rule(encoding, 'size'),
    shape: rule(encoding, 'shape'),
    alpha: rule(encoding, 'alpha'),
    presence: rule(encoding, 'presence'),
  };
  const attrs = {
    position: new Float32Array(3 * total),
    color: new Float32Array(3 * total),
    size: new Float32Array(total),
    shape: new Float32Array(total),
    alpha: new Float32Array(total),
    presence: new Float32Array(total),
    pickable: new Uint8Array(total),
    colors,
    rules,
    ckStart: offsets[3],
  };
  attrs.position.set(data.positions);
  const sizeOf = (setName, judge) => {
    if (rules.size.fixed_px[setName] !== undefined) return rules.size.fixed_px[setName];
    if (judge === NONE_U8) return rules.size.px_when_no_value;
    return rules.size.px_at_judge_0 + ((rules.size.px_at_judge_4 - rules.size.px_at_judge_0) * judge) / encoding.scale.judge_byte_max;
  };
  attrs.sizeOf = sizeOf;
  attrs.setLine = (slot, dataIndex) => {
    const s = setOf(offsets, dataIndex);
    const setName = schema.codes.set[s];
    const feeling = Math.min(data.attrs.feeling[dataIndex], colors.length - 1);
    const c = colors[feeling];
    attrs.color.set([c.r, c.g, c.b], 3 * slot);
    attrs.size[slot] = sizeOf(setName, data.attrs.judge[dataIndex]);
    attrs.shape[slot] = encoding.ids.shape[rules.shape.values[setName]];
    attrs.alpha[slot] = rules.alpha.values[setName];
  };
  for (let i = 0; i < n; i += 1) {
    attrs.setLine(i, i);
    attrs.pickable[i] = setOf(offsets, i) === 3 ? 0 : 1;
    attrs.presence[i] = rules.presence.other_sets;
  }
  return attrs;
}

/* The step-dependent values: presence of the fixed checkpoint copies, and the moving lines' look. */
function showStep(data, attrs, step) {
  const n = data.schema.N;
  const { presence } = attrs.rules;
  for (let i = attrs.ckStart; i < n; i += 1) {
    const distance = Math.abs(data.attrs.step[i] - step);
    attrs.presence[i] = distance === 0 ? presence.distance_0 : distance === 1 ? presence.distance_1 : presence.farther;
  }
  for (let j = 0; j < LINES; j += 1) {
    attrs.setLine(n + j, attrs.ckStart + step * LINES + j);
    attrs.presence[n + j] = 1;
    attrs.pickable[n + j] = 1;
  }
}

/* Moving lines sit between the measured positions of two steps; h is the playhead in step units. */
function placeLines(data, attrs, h) {
  const lo = Math.floor(h);
  const hi = Math.min(lo + 1, data.schema.codes.steps.length - 1);
  const frac = h - lo;
  const n = data.schema.N;
  for (let j = 0; j < LINES; j += 1) {
    const a = 3 * (attrs.ckStart + lo * LINES + j);
    const b = 3 * (attrs.ckStart + hi * LINES + j);
    for (let k = 0; k < 3; k += 1) attrs.position[3 * (n + j) + k] = data.positions[a + k] + (data.positions[b + k] - data.positions[a + k]) * frac;
  }
}

/* Every instanced attribute the page creates goes through here, so __space.channels() lists them all. */
function instanced(registry, spec, array, itemSize, dynamic) {
  const attribute = new THREE.InstancedBufferAttribute(array, itemSize);
  if (dynamic) attribute.setUsage(THREE.DynamicDrawUsage);
  registry.push({ attribute: spec.attribute, channel: spec.channel, field: spec.field });
  return { node: instancedBufferAttribute(attribute), attribute };
}

/* The one node that turns a point's three stored floats into its drawn position; the check kernel evaluates this same function. */
const dataPosition = (x, y, z) => vec3(x, y, z);

/* Whether the adapter or the GL renderer is a software one: it draws on the processor, so the decoration would stall the page. */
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

function buildPoints(data, attrs, registry) {
  const material = new THREE.PointsNodeMaterial({ transparent: true, depthWrite: false, sizeAttenuation: false });
  const position = instanced(registry, { attribute: 'position', channel: 'position', field: 'positions.f32' }, attrs.position, 3, true);
  const color = instanced(registry, { attribute: 'color', channel: 'hue', field: 'attr_feeling.u8' }, attrs.color, 3, true);
  const size = instanced(registry, { attribute: 'size', channel: 'size', field: 'attr_judge.u8' }, attrs.size, 1, true);
  const shape = instanced(registry, { attribute: 'shape', channel: 'shape', field: 'attr_set.u8' }, attrs.shape, 1, false);
  const alpha = instanced(registry, { attribute: 'alpha', channel: 'opacity', field: 'attr_set.u8' }, attrs.alpha, 1, false);
  const presence = instanced(registry, { attribute: 'presence', channel: 'step presence', field: 'attr_step.u8' }, attrs.presence, 1, true);
  material.positionNode = dataPosition(position.node.x, position.node.y, position.node.z);
  material.sizeNode = size.node;
  const p = uv().sub(0.5).mul(2);
  const d = p.length();
  const disc = float(1).sub(smoothstep(0.8, 1, d));
  const ringShape = disc.mul(smoothstep(0.45, 0.6, d));
  const diamond = float(1).sub(smoothstep(0.8, 1, abs(p.x).add(abs(p.y))));
  material.colorNode = color.node;
  material.opacityNode = alpha.node.mul(presence.node).mul(select(shape.node.equal(1), ringShape, select(shape.node.equal(2), diamond, disc)));
  const sprite = new THREE.Sprite(material);
  sprite.count = attrs.size.length;
  sprite.frustumCulled = false;
  return { sprite, position: position.attribute, size: size.attribute, color: color.attribute, presence: presence.attribute };
}

/* Data points render in their own pass and are composited over the toned decoration, so a point keeps its palette colour.
   The data pass's light also goes into the bloom input, so each core gains a halo; the pipeline converts to output colour once, at the end. */
function buildPost(renderer, scene, camera, fieldHex) {
  const dataLayers = new THREE.Layers();
  dataLayers.set(0);
  const decorationLayers = new THREE.Layers();
  decorationLayers.set(DECORATION_LAYER);
  const dataPass = pass(scene, camera).setLayers(dataLayers);
  const decorationPass = pass(scene, camera).setLayers(decorationLayers);
  const decorationLight = decorationPass.getTextureNode('output');
  const data = dataPass.getTextureNode('output');
  const bloomNode = bloom(vec4(decorationLight.rgb.add(data.rgb.mul(CORE_BLOOM)), 1), BLOOM_LOOK.strength, BLOOM_LOOK.radius, BLOOM_LOOK.threshold);
  const field = new THREE.Color().setHex(fieldHex);
  const toned = neutralToneMapping(vec3(field.r, field.g, field.b).add(decorationLight.rgb).add(bloomNode.rgb), float(1));
  const dataGain = uniform(1);
  const composite = data.rgb.mul(dataGain).add(toned.mul(float(1).sub(data.a.mul(dataGain))));
  const pipeline = new THREE.RenderPipeline(renderer);
  pipeline.outputColorTransform = false;
  pipeline.outputNode = renderOutput(vec4(composite, 1), THREE.NoToneMapping, THREE.SRGBColorSpace);
  /* The plain view: the data pass over the field colour, with no decoration pass and no bloom, so nothing of them runs. */
  const plain = new THREE.RenderPipeline(renderer);
  plain.outputColorTransform = false;
  const plainData = pass(scene, camera).setLayers(dataLayers).getTextureNode('output');
  plain.outputNode = renderOutput(vec4(plainData.rgb.add(vec3(field.r, field.g, field.b).mul(float(1).sub(plainData.a))), 1), THREE.NoToneMapping, THREE.SRGBColorSpace);
  return { pipeline, plain, bloomNode, dataGain };
}

/* Check-only: a kernel that evaluates dataPosition over the stored floats and the camera's projection and view, and reads the clip positions back. */
function buildClipProbe(renderer, positions) {
  const floats = storage(new THREE.StorageInstancedBufferAttribute(positions, 1), 'float', positions.length).setPBO(true).toReadOnly();
  const slots = instancedArray(CLIP_CAPACITY, 'float');
  const clip = instancedArray(CLIP_CAPACITY, 'vec4');
  const projection = uniform(new THREE.Matrix4());
  const view = uniform(new THREE.Matrix4());
  const kernel = Fn(() => {
    const at = int(slots.element(instanceIndex)).mul(3);
    const p = dataPosition(floats.element(at), floats.element(at.add(1)), floats.element(at.add(2)));
    clip.element(instanceIndex).assign(projection.mul(view).mul(vec4(p, 1)));
  })().compute(CLIP_CAPACITY);
  return async (list, camera) => {
    if (list.length > CLIP_CAPACITY) throw new Error(`drawnClip takes at most ${CLIP_CAPACITY} points`);
    slots.value.array.fill(0);
    slots.value.array.set(list);
    slots.value.needsUpdate = true;
    camera.updateMatrixWorld();
    projection.value.copy(camera.projectionMatrix);
    view.value.copy(camera.matrixWorldInverse);
    renderer.compute(kernel);
    const out = new Float32Array(await renderer.getArrayBufferAsync(clip.value));
    return Array.from(out.subarray(0, 4 * list.length));
  };
}

const VIEW_DIRECTION = new THREE.Vector3(0.35, 0.25, 1).normalize();

/* The centre and reach of the points, the camera distance that frames them, and the reading pose: where the camera sits for reading. */
function frameOf(camera, positions) {
  const n = positions.length / 3;
  const center = new THREE.Vector3();
  for (let i = 0; i < n; i += 1) center.add(new THREE.Vector3(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]));
  center.divideScalar(n);
  let radius = 0;
  for (let i = 0; i < n; i += 1) {
    radius = Math.max(radius, Math.hypot(positions[3 * i] - center.x, positions[3 * i + 1] - center.y, positions[3 * i + 2] - center.z));
  }
  const distance = (radius / Math.sin((camera.fov * Math.PI) / 360)) * 0.8;
  const position = center.clone().add(VIEW_DIRECTION.clone().multiplyScalar(distance));
  camera.near = distance / 50;
  camera.far = distance * 4;
  camera.updateProjectionMatrix();
  return {
    centre: center.toArray(), radius, distance, direction: VIEW_DIRECTION.toArray(), reading: { position: position.toArray(), target: center.toArray() },
  };
}

/* The camera's pose from a position and a look-at point, both [x, y, z]. */
function placeCamera(camera, pose) {
  camera.position.set(pose.position[0], pose.position[1], pose.position[2]);
  camera.lookAt(pose.target[0], pose.target[1], pose.target[2]);
  camera.updateMatrixWorld();
}

const viewProjection = new THREE.Matrix4();

/* The camera's view-projection as the 16 column-major numbers pick.js reads. */
function matrixOf(camera) {
  camera.updateMatrixWorld();
  viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  return viewProjection.elements;
}

function wireControls(data, moved) {
  const steps = data.schema.codes.steps;
  const slider = document.getElementById('step');
  const bars = document.getElementById('bars');
  const barsText = document.getElementById('bars-text');
  const label = document.getElementById('step-label');
  slider.max = String(steps.length - 1);
  slider.value = String(steps.length - 1);
  document.getElementById('step-first').textContent = `step ${steps[0]}`;
  document.getElementById('step-last').textContent = `step ${steps[steps.length - 1]}`;
  const top = Math.max(...moved);
  const barEls = moved.map((distance, s) => {
    const bar = document.createElement('div');
    bar.className = 'bar';
    bar.style.height = `${Math.max(2, (distance / top) * 100)}%`;
    bars.appendChild(bar);
    const item = document.createElement('li');
    item.textContent = `step ${steps[s]} to step ${steps[s + 1]}: mean movement ${distance.toFixed(2)}`;
    barsText.appendChild(item);
    return bar;
  });
  return {
    slider,
    play: document.getElementById('play'),
    pause: document.getElementById('pause'),
    show(h, target) {
      const nearest = Math.round(h);
      slider.value = String(target);
      slider.setAttribute('aria-valuetext', `step ${steps[target]}`);
      label.textContent = String(steps[nearest]);
      const pair = Math.min(Math.floor(h), barEls.length - 1);
      barEls.forEach((bar, i) => bar.classList.toggle('current', i === pair));
    },
  };
}

async function main() {
  const data = await loadData();
  const offsets = offsetsOf(data.schema);
  const attrs = buildAttributes(data, offsets);
  const registry = [];
  const probe = {};
  const checking = params.get('check') === '1';
  const filming = params.get('film') === '1';
  if (filming) document.body.classList.add('film');
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: true, forceWebGL: params.get('renderer') === 'webgl' });
  await renderer.init();
  renderer.setClearColor(0x000000, 0);
  const lowStart = !filming && (await drawsInSoftware(renderer));
  const reducedQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  const openingOn = !reducedQuery.matches && !lowStart && (!checking || filming || params.get('opening') === '1');
  const startStep = openingOn ? 0 : SHOWN_STEP;
  const state = { ready: false, backend: null, count: data.schema.N, selected: -1, kept: false, step: startStep, target: startStep };
  let paused = reducedQuery.matches;
  let playing = false;
  let keyed = false;
  let hold = 0;
  const head = { x: startStep, v: 0 };
  const lastStep = data.schema.codes.steps.length - 1;
  const moved = stepMovement(data.positions, offsets[3], LINES, data.schema.codes.steps.length);
  const waveLights = waveLight(moved);
  showStep(data, attrs, state.step);
  placeLines(data, attrs, head.x);
  const controls = wireControls(data, moved);
  renderLegend(document.getElementById('legend'), data.encoding, data.palette, data.schema);
  renderJudgeNote(document.getElementById('judge-note'), data.numbers);
  renderAbout(document.getElementById('about'), data.numbers);

  state.backend = renderer.backend.isWebGPUBackend ? 'webgpu' : 'webgl2';
  if (checking) backendEl.textContent = state.backend;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  const points = buildPoints(data, attrs, registry);
  scene.add(points.sprite);
  const frame = frameOf(camera, data.positions);
  placeCamera(camera, frame.reading);
  const readingView = Array.from(camera.matrixWorldInverse.elements);
  const keys = openingKeys({ centre: frame.centre, distance: frame.distance, direction: frame.direction, hot: peakRegion(data.positions, offsets[3], LINES, data.schema.codes.steps.length), reading: frame.reading });
  let opening = openingOn ? createOpening(keys, frame.reading, frame.distance) : null;
  if (opening) placeCamera(camera, opening.pose());
  const field = makeField(data.field.meta, data.field.data, data.field.weight);
  const baseStart = offsets[1];
  const basePoints = data.positions.subarray(3 * baseStart, 3 * (baseStart + data.schema.counts.base));
  const seed = pageSeed(params, checking);
  const tracerCount = checking && params.has('tracers') ? Number(params.get('tracers')) : TRACERS;
  const encodingRule = (attribute) => data.encoding.channels.find((c) => c.attribute === attribute).rule;
  const decorationRules = Object.fromEntries(data.encoding.decoration.map((d) => [d.key, d]));
  const readingLevels = Object.fromEntries(['trail', 'glow', 'wave', 'bloom'].map((key) => [key, decorationRules[key].reading_level]));
  const levels = newLevels(Object.keys(readingLevels));
  const intro = { x: opening ? 0 : 1, v: 0 };
  const openingLevel = decorationRules.opening.light_level;
  const openingLight = { x: opening ? openingLevel : 1, v: 0 };
  const level = { trail: uniform(1), glow: uniform(1), wave: uniform(1) };
  const depth = buildDepth();
  const tracers = buildTracers({ count: tracerCount, field, basePoints, seed, register: (spec) => registry.push(spec), palette: data.palette, encoding: data.encoding, depth, level: level.trail });
  const noFeeling = data.palette.feelings.findIndex((f) => f.code === 'none');
  const glows = buildGlows({
    positions: data.positions, feeling: data.attrs.feeling, colours: attrs.colors, firstChecked: attrs.ckStart, noFeeling, rule: encodingRule('glowPosition'), register: (spec) => registry.push(spec), depth, level: level.glow,
  });
  const lightAt = new Float32Array(3 * LINES);
  const lightHue = new Float32Array(3 * LINES);
  const lights = buildWaveLight({
    positions: lightAt, colours: lightHue, rule: encodingRule('waveLightPosition'), register: (spec) => registry.push(spec), depth, level: level.wave,
  });
  /* The wave light sits on the moving lines' own positions and hues. */
  const syncLights = () => {
    lightAt.set(attrs.position.subarray(3 * data.schema.N, 3 * (data.schema.N + LINES)));
    lightHue.set(attrs.color.subarray(3 * data.schema.N, 3 * (data.schema.N + LINES)));
    lights.positionsChanged();
    lights.coloursChanged();
  };
  syncLights();
  const centre = new THREE.Vector3(...frame.centre);
  const decoration = [tracers.sprite, tracers.trails, glows.sprite, lights.sprite];
  for (const layer of decoration) {
    layer.layers.set(DECORATION_LAYER);
    scene.add(layer);
  }
  const post = buildPost(renderer, scene, camera, parseInt(data.palette.field.slice(1), 16));
  const decorationOff = checking && params.get('decoration') === 'off';
  let bloomBase = decorationOff ? 0 : BLOOM_LOOK.strength;
  if (decorationOff || lowStart) for (const layer of decoration) layer.visible = false;
  const lowPower = { active: lowStart, reason: lowStart ? 'software' : null, chosen: false };
  const work = { tracerSteps: 0, trailDraws: 0 };
  let decorationOn = !lowStart;
  const lowPowerCopy = data.encoding.low_power;
  const lowPowerEls = { root: document.getElementById('low-power'), line: document.getElementById('low-power-line'), toggle: document.getElementById('decoration-toggle') };
  const waveGain = encodingRule('waveLightPosition').wave_gain;
  const lift = { x: 0, v: 0 };
  const intent = newIntent(data.encoding.reading_intent);
  const pointer = { x: 0, y: 0, on: false };

  const dataIndexOf = (slot) => (slot < data.schema.N ? slot : attrs.ckStart + state.step * LINES + (slot - data.schema.N));
  const slotOf = (dataIndex) => {
    if (setOf(offsets, dataIndex) !== 3) return dataIndex;
    const local = dataIndex - attrs.ckStart;
    return Math.floor(local / LINES) === state.step ? data.schema.N + (local % LINES) : -1;
  };

  function resize() {
    const rect = canvas.getBoundingClientRect();
    renderer.setPixelRatio(window.devicePixelRatio || 1);
    renderer.setSize(rect.width, rect.height, false);
    camera.aspect = rect.width / rect.height;
    camera.updateProjectionMatrix();
  }

  const canvasSize = () => {
    const rect = canvas.getBoundingClientRect();
    return [rect.width, rect.height];
  };

  function placeRing() {
    const slot = state.selected >= 0 ? slotOf(state.selected) : -1;
    const [width, height] = canvasSize();
    const at = slot >= 0 ? projectPoint(matrixOf(camera), attrs.position, slot, width, height) : null;
    if (!at) {
      ring.classList.remove('on');
      return;
    }
    ring.style.transform = `translate(${at.x}px, ${at.y}px)`;
    ring.classList.add('on');
  }

  function clearSelection() {
    state.selected = -1;
    state.kept = false;
    keyed = false;
    showReading(reading, null);
    ring.classList.remove('on');
  }

  /* announce: keyboard and tap selections are read once by the status region; hover is not. */
  function choose(slot, announce) {
    const i = dataIndexOf(slot);
    state.selected = i;
    const r = describe(data, offsets, i);
    showReading(reading, r);
    if (announce) liveEl.textContent = r.sentence;
    placeRing();
  }

  canvas.addEventListener('pointermove', (event) => {
    const rect = canvas.getBoundingClientRect();
    pointer.x = event.clientX - rect.left;
    pointer.y = event.clientY - rect.top;
    pointer.on = true;
    if (state.kept) return;
    const slot = pick(matrixOf(camera), attrs, rect.width, rect.height, pointer.x, pointer.y);
    if (slot >= 0 && dataIndexOf(slot) !== state.selected) {
      keyed = false;
      choose(slot, false);
    }
  });
  canvas.addEventListener('pointerleave', () => {
    pointer.on = false;
  });
  canvas.addEventListener('click', (event) => {
    const rect = canvas.getBoundingClientRect();
    const slot = pick(matrixOf(camera), attrs, rect.width, rect.height, event.clientX - rect.left, event.clientY - rect.top);
    canvas.focus({ preventScroll: true });
    if (slot < 0) {
      clearSelection();
      return;
    }
    choose(slot, true);
    state.kept = true;
  });
  window.addEventListener('resize', () => {
    resize();
    placeRing();
  });
  resize();

  if (checking) {
    window.__space = state;
    state.project = (i) => {
      const slot = slotOf(i);
      if (slot < 0) return null;
      const rect = canvas.getBoundingClientRect();
      const at = projectPoint(matrixOf(camera), attrs.position, slot, rect.width, rect.height);
      return at ? { x: rect.left + at.x, y: rect.top + at.y } : null;
    };
    state.textOf = (i) => textOf(data, offsets, i);
    state.crowded = (i, px) => {
      const slot = slotOf(i);
      const [width, height] = canvasSize();
      const m = matrixOf(camera);
      const at = slot >= 0 ? projectPoint(m, attrs.position, slot, width, height) : null;
      if (!at) return true;
      for (let j = 0; j < attrs.pickable.length; j += 1) {
        if (j === slot || !attrs.pickable[j]) continue;
        const other = projectPoint(m, attrs.position, j, width, height);
        if (other && Math.hypot(other.x - at.x, other.y - at.y) < px) return true;
      }
      return false;
    };
    state.readingText = () => readingText(reading);
    state.live = () => liveEl.textContent;
    state.sentenceOf = (i) => describe(data, offsets, i).sentence;
    state.channels = () => registry.map((r) => ({ ...r }));
    state.instanceValues = (i) => {
      const at = 3 * i;
      const hue = attrs.colors.findIndex((c) => Math.fround(c.r) === attrs.color[at] && Math.fround(c.g) === attrs.color[at + 1] && Math.fround(c.b) === attrs.color[at + 2]);
      return { hue, size: attrs.size[i], shape: attrs.shape[i], opacity: attrs.alpha[i], presence: attrs.presence[i] };
    };
    state.frames = 0;
    state.lastPointer = null;
    canvas.addEventListener('pointermove', (event) => {
      const rect = canvas.getBoundingClientRect();
      state.lastPointer = { x: event.clientX - rect.left, y: event.clientY - rect.top };
    });
    state.setRingVisible = (on) => {
      ring.style.visibility = on ? '' : 'hidden';
    };
    /* Check-only: draw one instance alone (or none), so a sprite's own pixels can be read with nothing over or beside it. */
    state.isolate = (i) => {
      const slot = i === null ? -1 : slotOf(i);
      if (i !== null && slot < 0) return false;
      attrs.presence.fill(0);
      if (slot >= 0) attrs.presence[slot] = 1;
      points.presence.needsUpdate = true;
      return true;
    };
    state.restoreInstances = () => {
      attrs.presence.fill(attrs.rules.presence.other_sets, 0, attrs.ckStart);
      showStep(data, attrs, state.step);
      points.presence.needsUpdate = true;
    };
    /* The pickable point nearest (x, y) in canvas px by a plain scan, and how far the page's pick sits from it. */
    state.nearestTo = (x, y) => {
      const [width, height] = canvasSize();
      const m = matrixOf(camera);
      let best = Infinity;
      for (let j = 0; j < attrs.pickable.length; j += 1) {
        if (!attrs.pickable[j]) continue;
        const at = projectPoint(m, attrs.position, j, width, height);
        if (at) best = Math.min(best, Math.hypot(at.x - x, at.y - y));
      }
      const slot = state.selected >= 0 ? slotOf(state.selected) : -1;
      const own = slot >= 0 ? projectPoint(m, attrs.position, slot, width, height) : null;
      return { nearest: best, picked: own ? Math.hypot(own.x - x, own.y - y) : null };
    };
    state.bloom = () => ({ loaded: post.bloomNode.isNode === true, module: BLOOM_MODULE });
    state.bloomStrength = () => bloomBase;
    state.setBloomStrength = (value) => {
      bloomBase = value;
    };
    state.setDataVisible = (on) => {
      post.dataGain.value = on ? 1 : 0;
    };
    state.tracerChecksum = () => tracers.checksum(renderer);
    state.advectCheck = () => tracers.advectCheck(renderer);
    state.trailVertices = (list) => tracers.trailVertices(renderer, list);
    state.trailCheck = () => tracers.trailCheck(renderer, seededRandom(71));
    state.decorationLevel = () => Object.fromEntries(Object.entries(levels).map(([key, spring]) => [key, spring.x]));
    state.waveLift = () => lift.x;
    state.openingLight = () => openingLight.x;
    state.lowPower = () => ({
      active: lowPower.active, reason: lowPower.reason, decoration: decorationOn, work: { ...work }, lineVisible: !lowPowerEls.root.hidden, line: lowPowerEls.line.textContent,
    });
    state.openingActive = () => Boolean(opening && opening.active);
    state.readingPose = () => ({ view: readingView });
    state.cameraMatrices = () => {
      camera.updateMatrixWorld();
      return { projection: Array.from(camera.projectionMatrix.elements), view: Array.from(camera.matrixWorldInverse.elements) };
    };
    /* The drawn position buffer's floats for these data indices, read back from the GPU's copy of the attribute. */
    state.drawnPositions = async (list) => {
      const floats = new Float32Array(await renderer.getArrayBufferAsync(points.position));
      return list.flatMap((i) => Array.from(floats.subarray(3 * slotOf(i), 3 * slotOf(i) + 3)));
    };
    /* Clip-space positions from a kernel that runs the data material's own position function against the camera's matrices. */
    state.drawnClip = (list) => {
      probe.clip ??= buildClipProbe(renderer, attrs.position);
      return probe.clip(list.map(slotOf), camera);
    };
  }

  function syncButtons() {
    controls.pause.setAttribute('aria-pressed', String(paused));
    controls.pause.textContent = paused ? 'Resume' : 'Pause';
    controls.play.textContent = playing ? 'Stop playing' : 'Play steps';
  }

  function setTarget(i) {
    state.target = Math.max(0, Math.min(lastStep, Math.round(i)));
  }

  /* The plain view stops the work as well as hiding it: no tracer step, no trail draw, no decoration pass and no bloom. */
  function setDecoration(on) {
    decorationOn = on;
    for (const layer of decoration) layer.visible = on && !decorationOff;
    if (on) Object.assign(intro, { x: 0, v: 0 });
    lowPowerEls.root.hidden = !lowPower.active;
    lowPowerEls.line.textContent = on ? lowPowerCopy.line_on : lowPowerCopy.line_off;
    lowPowerEls.toggle.textContent = on ? lowPowerCopy.turn_off : lowPowerCopy.turn_on;
    lowPowerEls.toggle.setAttribute('aria-pressed', String(on));
  }

  function enterLowPower(reason) {
    lowPower.active = true;
    lowPower.reason = reason;
    if (opening && opening.active) {
      opening = null;
      placeCamera(camera, frame.reading);
      setTarget(lastStep);
    }
    setDecoration(false);
  }
  lowPowerEls.toggle.addEventListener('click', () => {
    lowPower.chosen = true;
    setDecoration(!decorationOn);
  });
  if (lowStart) setDecoration(false);

  /* Any press, scroll, key or touch ends the opening: the camera and the playhead settle on the reading view and the last step. A resting pointer does not. */
  function endOpening() {
    if (opening && opening.active) opening.interrupt();
  }
  for (const type of ['pointerdown', 'wheel', 'keydown', 'touchstart']) window.addEventListener(type, endOpening, { passive: true });

  controls.slider.addEventListener('input', () => {
    playing = false;
    setTarget(Number(controls.slider.value));
    syncButtons();
  });
  function togglePause() {
    paused = !paused;
    if (paused) {
      playing = false;
      endOpening();
    }
    syncButtons();
  }
  controls.pause.addEventListener('click', togglePause);
  canvas.addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const dir = ARROWS[event.key];
    if (dir) {
      event.preventDefault();
      const [width, height] = canvasSize();
      const from = state.selected >= 0 ? slotOf(state.selected) : -1;
      const slot = neighbour(matrixOf(camera), attrs, width, height, from, dir);
      if (slot >= 0) {
        choose(slot, true);
        keyed = true;
      }
    } else if (event.key === 'Enter') {
      event.preventDefault();
      if (state.selected >= 0) state.kept = true;
    } else if (event.key === 'Escape') {
      clearSelection();
    } else if (event.key === '[' || event.key === ']') {
      playing = false;
      setTarget(state.target + (event.key === ']' ? 1 : -1));
      syncButtons();
    } else if (event.key === ' ') {
      event.preventDefault();
      togglePause();
    }
  });
  controls.play.addEventListener('click', () => {
    if (playing) {
      playing = false;
    } else {
      paused = false;
      playing = true;
      hold = 0;
      if (state.target === lastStep) {
        setTarget(0);
        if (reducedQuery.matches) jumpPlayhead(head, 0);
      }
    }
    syncButtons();
  });
  syncButtons();

  function setPickable() {
    const on = settled(head, state.target) && Math.round(head.x) === state.step ? 1 : 0;
    for (let j = 0; j < LINES; j += 1) attrs.pickable[data.schema.N + j] = on;
  }

  function changeStep(step) {
    state.step = step;
    showStep(data, attrs, step);
    points.size.needsUpdate = true;
    points.color.needsUpdate = true;
    points.presence.needsUpdate = true;
    syncLights();
    if (state.selected >= 0 && setOf(offsets, state.selected) === 3) clearSelection();
  }

  if (checking) {
    state.playhead = () => head.x;
    state.setStep = (i) => {
      playing = false;
      setTarget(i);
      if (reducedQuery.matches) jumpPlayhead(head, state.target);
      syncButtons();
    };
    state.paused = () => paused;
    state.settled = () => settled(head, state.target);
  }

  /* What the pointer is reading this frame, for readingIntent: the point within pick reach, and how far the pointer is from the point last read. */
  function readingInput() {
    const [width, height] = canvasSize();
    const m = matrixOf(camera);
    const over = pointer.on ? pick(m, attrs, width, height, pointer.x, pointer.y) : -1;
    const slot = state.selected >= 0 ? slotOf(state.selected) : -1;
    const at = slot >= 0 && pointer.on ? projectPoint(m, attrs.position, slot, width, height) : null;
    return {
      kept: state.kept || keyed, onCanvas: pointer.on || state.kept || keyed, over, gap: at ? Math.hypot(at.x - pointer.x, at.y - pointer.y) : Infinity, reach: slot >= 0 ? reachOf(attrs.size[slot]) : 0,
    };
  }

  /* The opening drives the camera, the step and the rise of the trails and glows; it leaves when it lands or is ended. */
  function runOpening(dt) {
    if (opening.interrupted) setTarget(lastStep);
    else setTarget(openingStepAt(opening.t, lastStep));
    placeCamera(camera, opening.step(dt));
    placeRing();
  }

  /* One frame of everything that moves, from a time step alone; the loop and any fixed-step driver call it. */
  function update(dt) {
    const reduced = reducedQuery.matches;
    if (opening && opening.active) runOpening(dt);
    if (!paused) {
      if (decorationOn) {
        tracers.step(renderer, dt);
        work.tracerSteps += 1;
      }
      if (playing && settled(head, state.target)) {
        hold += dt;
        if (hold >= PLAY_HOLD_SECONDS) {
          hold = 0;
          if (state.target < lastStep) setTarget(state.target + 1);
          else playing = false;
          syncButtons();
        }
      }
    }
    if (decorationOn) {
      tracers.drawTrails(renderer);
      work.trailDraws += 1;
    }
    const before = head.x;
    if (reduced) jumpPlayhead(head, state.target);
    else if (!settled(head, state.target)) advancePlayhead(head, state.target, dt, lastStep);
    else jumpPlayhead(head, state.target);
    const nearest = Math.round(head.x);
    if (nearest !== state.step) changeStep(nearest);
    if (head.x !== before) {
      placeLines(data, attrs, head.x);
      points.position.needsUpdate = true;
      syncLights();
    }
    setPickable();
    if (state.selected >= 0 && head.x !== before) placeRing();
    const between = !reduced && !settled(head, state.target);
    const liftTo = between ? waveGain * waveLights[Math.min(Math.floor(head.x), waveLights.length - 1)] : 0;
    if (reduced || (!between && Math.abs(lift.x) < 1e-3)) jumpPlayhead(lift, liftTo);
    else stepSpring(lift, liftTo, dt);
    lights.setLift(lift.x);
    stepLevels(levels, readingIntent(intent, readingInput(), dt), readingLevels, dt, reduced);
    if (reduced) jumpPlayhead(intro, 1);
    else stepSpring(intro, 1, dt);
    const openingHeld = Boolean(opening && opening.active && !opening.interrupted);
    if (reduced) jumpPlayhead(openingLight, 1);
    else stepSpring(openingLight, openingHeld ? openingLevel : 1, dt, OPENING_LIGHT_RISE);
    level.trail.value = levels.trail.x * intro.x * openingLight.x;
    level.glow.value = levels.glow.x * intro.x;
    level.wave.value = levels.wave.x;
    post.bloomNode.strength.value = bloomBase * levels.bloom.x * openingLight.x;
    camera.updateMatrixWorld();
    depth.frame(camera.position.distanceTo(centre), frame.radius);
    if (shown.h !== head.x || shown.target !== state.target) {
      shown = { h: head.x, target: state.target };
      controls.show(head.x, state.target);
    }
  }

  let shown = { h: NaN, target: NaN };
  const presented = () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  /* Film mode: no loop and no clock. frame(i) is the page after i updates of FILM_STEP from the seeded start, so any frame can be reached from a fresh page, and any other frame by a replay from the start. */
  async function buildFilm() {
    renderer.setAnimationLoop(null);
    const tunedFirst = offsets[2];
    const tuned = data.schema.counts[data.schema.codes.set[2]];
    placeCamera(camera, frame.reading);
    const onScreen = (slot) => {
      const [width, height] = canvasSize();
      const at = projectPoint(matrixOf(camera), attrs.position, slot, width, height);
      return Boolean(at) && at.x > 0 && at.y > 0 && at.x < width && at.y < height;
    };
    const rand = seededRandom(seed);
    let skip = Number(params.get('skip') || 0);
    let line = -1;
    for (let tries = 0; line < 0 && tries < 100 * tuned; tries += 1) {
      const candidate = tunedFirst + Math.floor(rand() * tuned);
      if (onScreen(candidate) && skip-- === 0) line = candidate;
    }
    if (line < 0) throw new Error('film: no tuned line on screen to keep');
    placeCamera(camera, opening.pose());

    const reset = () => {
      clearSelection();
      state.step = startStep;
      state.target = startStep;
      paused = false;
      playing = false;
      hold = 0;
      head.x = startStep;
      head.v = 0;
      showStep(data, attrs, state.step);
      placeLines(data, attrs, head.x);
      points.position.needsUpdate = true;
      points.size.needsUpdate = true;
      points.color.needsUpdate = true;
      points.presence.needsUpdate = true;
      syncLights();
      lift.x = 0;
      lift.v = 0;
      for (const spring of Object.values(levels)) Object.assign(spring, { x: 1, v: 0 });
      Object.assign(intro, { x: 0, v: 0 });
      Object.assign(openingLight, { x: openingLevel, v: 0 });
      Object.assign(intent, newIntent(data.encoding.reading_intent));
      pointer.on = false;
      opening = createOpening(keys, frame.reading, frame.distance);
      placeCamera(camera, opening.pose());
      tracers.reset();
      shown = { h: NaN, target: NaN };
    };
    const advance = (k) => {
      if (k === FILM_SELECT_FRAME) {
        choose(line, false);
        state.kept = true;
      }
      update(FILM_STEP);
    };
    let at = -1;
    const film = {
      ready: false,
      frames: FILM_FRAMES,
      selected: line,
      async frame(i) {
        if (at >= 0 && i === at + 1) advance(i);
        else {
          reset();
          for (let k = 1; k <= i; k += 1) advance(k);
        }
        at = i;
        post.pipeline.render();
        await presented();
      },
      lift: () => lift.x,
      checksum: () => tracers.checksum(renderer),
    };
    reset();
    post.pipeline.render();
    await presented();
    post.pipeline.render();
    await presented();
    film.ready = true;
    return film;
  }

  if (filming) {
    window.__film = await buildFilm();
    return;
  }
  let last = performance.now();
  const watch = newFrameWatch(lowPowerCopy);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') watch.reset();
  });
  renderer.setAnimationLoop((now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (state.ready && decorationOn && !lowPower.chosen && watch.frame(now, document.visibilityState === 'visible')) enterLowPower('slow');
    update(dt);
    (decorationOn ? post.pipeline : post.plain).render();
    if (checking) state.frames += 1;
  });
  await presented();
  state.ready = true;

}

main().catch((error) => {
  reading.meta.textContent = `The field did not load: ${error.message}`;
  window.__spaceError = String(error);
});
