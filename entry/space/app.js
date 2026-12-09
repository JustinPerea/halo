import * as THREE from './vendor/three/three.webgpu.js';
import { abs, float, instancedBufferAttribute, neutralToneMapping, pass, renderOutput, select, smoothstep, uniform, uv, vec3, vec4 } from './vendor/three/three.tsl.js';
import { bloom } from './vendor/three/BloomNode.js';
import { loadData } from './loader.js';
import { renderLegend } from './legend.js';
import { renderAbout } from './about.js';
import { ARROWS, neighbour, pick, projectPoint } from './pick.js';
import { describe, offsetsOf, readingText, setOf, showReading, textOf } from './reading.js';
import { advancePlayhead, jumpPlayhead, settled } from './playhead.js';
import { advect, makeField, makeTracers, seededRandom } from './field.js';

const params = new URLSearchParams(location.search);
const SHOWN_STEP = 15;
const PLAY_HOLD_SECONDS = 1.2;
const NONE_U8 = 255;
const TRACERS = 30000;
const TRACER_PX = 2;
const DECORATION_LAYER = 1;
const BLOOM_MODULE = 'vendor/three/BloomNode.js';
const BLOOM_LOOK = { strength: 0.9, radius: 0.5, threshold: 0.05 };

const canvas = document.getElementById('field');
const ring = document.getElementById('ring');
const reading = {
  meta: document.getElementById('meta'),
  text: document.getElementById('reading-text'),
  detail: document.getElementById('reading-detail'),
  judge: document.getElementById('reading-judge'),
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

function buildPoints(data, attrs, registry) {
  const material = new THREE.PointsNodeMaterial({ transparent: true, depthWrite: false, sizeAttenuation: false });
  const position = instanced(registry, { attribute: 'position', channel: 'position', field: 'positions.f32' }, attrs.position, 3, true);
  const color = instanced(registry, { attribute: 'color', channel: 'hue', field: 'attr_feeling.u8' }, attrs.color, 3, true);
  const size = instanced(registry, { attribute: 'size', channel: 'size', field: 'attr_judge.u8' }, attrs.size, 1, true);
  const shape = instanced(registry, { attribute: 'shape', channel: 'shape', field: 'attr_set.u8' }, attrs.shape, 1, false);
  const alpha = instanced(registry, { attribute: 'alpha', channel: 'opacity', field: 'attr_set.u8' }, attrs.alpha, 1, false);
  const presence = instanced(registry, { attribute: 'presence', channel: 'step presence', field: 'attr_step.u8' }, attrs.presence, 1, true);
  material.positionNode = position.node;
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

function buildTracerPoints(tracers, registry, palette, encoding) {
  const position = instanced(registry, { attribute: 'tracerPosition', channel: 'tracer position', field: 'field.f32' }, tracers.pos, 3, true);
  const alpha = instanced(registry, { attribute: 'tracerAlpha', channel: 'tracer opacity', field: 'field.f32' }, tracers.alpha, 1, true);
  const material = new THREE.PointsNodeMaterial({ transparent: true, depthWrite: false, sizeAttenuation: false });
  material.positionNode = position.node;
  material.sizeNode = float(TRACER_PX);
  const d = uv().sub(0.5).mul(2).length();
  const tint = new THREE.Color().setHex(parseInt(palette.tracer.slice(1), 16));
  material.colorNode = vec3(tint.r, tint.g, tint.b);
  material.opacityNode = alpha.node.mul(rule(encoding, 'tracerAlpha').max_alpha).mul(float(1).sub(smoothstep(0.8, 1, d)));
  material.blending = THREE.AdditiveBlending;
  const sprite = new THREE.Sprite(material);
  sprite.count = tracers.count;
  sprite.frustumCulled = false;
  sprite.layers.set(DECORATION_LAYER);
  return { sprite, posAttr: position.attribute, alphaAttr: alpha.attribute };
}

/* Data points render in their own pass and are composited over the toned decoration, so a point keeps its palette colour.
   The pipeline converts to output colour once, at the end. */
function buildPost(renderer, scene, camera, fieldHex) {
  const dataLayers = new THREE.Layers();
  dataLayers.set(0);
  const decorationLayers = new THREE.Layers();
  decorationLayers.set(DECORATION_LAYER);
  const dataPass = pass(scene, camera).setLayers(dataLayers);
  const decorationPass = pass(scene, camera).setLayers(decorationLayers);
  const decorationLight = decorationPass.getTextureNode('output');
  const bloomNode = bloom(decorationLight, BLOOM_LOOK.strength, BLOOM_LOOK.radius, BLOOM_LOOK.threshold);
  const field = new THREE.Color().setHex(fieldHex);
  const toned = neutralToneMapping(vec3(field.r, field.g, field.b).add(decorationLight.rgb).add(bloomNode.rgb), float(1));
  const dataGain = uniform(1);
  const data = dataPass.getTextureNode('output');
  const composite = data.rgb.mul(dataGain).add(toned.mul(float(1).sub(data.a.mul(dataGain))));
  const pipeline = new THREE.RenderPipeline(renderer);
  pipeline.outputColorTransform = false;
  pipeline.outputNode = renderOutput(vec4(composite, 1), THREE.NoToneMapping, THREE.SRGBColorSpace);
  return { pipeline, bloomNode, dataGain };
}

function frameCamera(camera, positions) {
  const n = positions.length / 3;
  const center = new THREE.Vector3();
  for (let i = 0; i < n; i += 1) center.add(new THREE.Vector3(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]));
  center.divideScalar(n);
  let radius = 0;
  for (let i = 0; i < n; i += 1) {
    radius = Math.max(radius, Math.hypot(positions[3 * i] - center.x, positions[3 * i + 1] - center.y, positions[3 * i + 2] - center.z));
  }
  const distance = (radius / Math.sin((camera.fov * Math.PI) / 360)) * 0.8;
  camera.position.copy(center).add(new THREE.Vector3(0.35, 0.25, 1).normalize().multiplyScalar(distance));
  camera.lookAt(center);
  camera.near = distance / 50;
  camera.far = distance * 4;
  camera.updateProjectionMatrix();
}

const viewProjection = new THREE.Matrix4();

/* The camera's view-projection as the 16 column-major numbers pick.js reads. */
function matrixOf(camera) {
  camera.updateMatrixWorld();
  viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  return viewProjection.elements;
}

/* Per-step mean movement of the 300 lines, from the real positions: the distance between consecutive step means. */
function stepMovement(data, offsets) {
  const steps = data.schema.codes.steps.length;
  const start = offsets[3];
  const means = [];
  for (let s = 0; s < steps; s += 1) {
    const m = [0, 0, 0];
    for (let j = 0; j < LINES; j += 1) for (let k = 0; k < 3; k += 1) m[k] += data.positions[3 * (start + s * LINES + j) + k] / LINES;
    means.push(m);
  }
  return means.slice(1).map((m, s) => Math.hypot(m[0] - means[s][0], m[1] - means[s][1], m[2] - means[s][2]));
}

function wireControls(data) {
  const steps = data.schema.codes.steps;
  const slider = document.getElementById('step');
  const bars = document.getElementById('bars');
  const barsText = document.getElementById('bars-text');
  const label = document.getElementById('step-label');
  slider.max = String(steps.length - 1);
  slider.value = String(steps.length - 1);
  document.getElementById('step-first').textContent = `step ${steps[0]}`;
  document.getElementById('step-last').textContent = `step ${steps[steps.length - 1]}`;
  const moved = stepMovement(data, offsetsOf(data.schema));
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
  const checking = params.get('check') === '1';
  const reducedQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  const state = { ready: false, backend: null, count: data.schema.N, selected: -1, kept: false, step: SHOWN_STEP, target: SHOWN_STEP };
  let paused = reducedQuery.matches;
  let playing = false;
  let hold = 0;
  const head = { x: SHOWN_STEP, v: 0 };
  const lastStep = data.schema.codes.steps.length - 1;
  showStep(data, attrs, state.step);
  placeLines(data, attrs, head.x);
  const controls = wireControls(data);
  renderLegend(document.getElementById('legend'), data.encoding, data.palette, data.schema);
  renderAbout(document.getElementById('about'), data.numbers);

  const renderer = new THREE.WebGPURenderer({ canvas, antialias: true, forceWebGL: params.get('renderer') === 'webgl' });
  await renderer.init();
  renderer.setClearColor(0x000000, 0);
  state.backend = renderer.backend.isWebGPUBackend ? 'webgpu' : 'webgl2';
  if (checking) backendEl.textContent = state.backend;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  const points = buildPoints(data, attrs, registry);
  scene.add(points.sprite);
  frameCamera(camera, data.positions);
  const field = makeField(data.field.meta, data.field.data, data.field.weight);
  const baseStart = offsets[1];
  const basePoints = data.positions.subarray(3 * baseStart, 3 * (baseStart + data.schema.counts.base));
  const random = checking ? seededRandom(1) : Math.random;
  const tracers = makeTracers(TRACERS, field, basePoints, random);
  const tracerDraw = buildTracerPoints(tracers, registry, data.palette, data.encoding);
  scene.add(tracerDraw.sprite);
  const post = buildPost(renderer, scene, camera, parseInt(data.palette.field.slice(1), 16));
  const decorationOff = checking && params.get('decoration') === 'off';
  if (decorationOff) {
    tracerDraw.sprite.visible = false;
    post.bloomNode.strength.value = 0;
  }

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
    if (state.kept) return;
    const rect = canvas.getBoundingClientRect();
    const slot = pick(matrixOf(camera), attrs, rect.width, rect.height, event.clientX - rect.left, event.clientY - rect.top);
    if (slot >= 0 && dataIndexOf(slot) !== state.selected) choose(slot, false);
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
    state.isolateInstance = (i) => {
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
    state.bloomStrength = () => post.bloomNode.strength.value;
    state.setBloomStrength = (value) => {
      post.bloomNode.strength.value = value;
    };
    state.setDataVisible = (on) => {
      post.dataGain.value = on ? 1 : 0;
    };
    state.tracerChecksum = () => {
      let sum = 0;
      for (let i = 0; i < tracers.pos.length; i += 1) sum += tracers.pos[i] * ((i % 7) + 1);
      return sum;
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

  controls.slider.addEventListener('input', () => {
    playing = false;
    setTarget(Number(controls.slider.value));
    syncButtons();
  });
  function togglePause() {
    paused = !paused;
    if (paused) playing = false;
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
      if (slot >= 0) choose(slot, true);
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

  let last = performance.now();
  let shown = { h: NaN, target: NaN };
  renderer.setAnimationLoop((now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (!paused) {
      advect(tracers, field, basePoints, dt, random);
      tracerDraw.posAttr.needsUpdate = true;
      tracerDraw.alphaAttr.needsUpdate = true;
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
    const before = head.x;
    if (reducedQuery.matches) jumpPlayhead(head, state.target);
    else if (!settled(head, state.target)) advancePlayhead(head, state.target, dt, lastStep);
    else jumpPlayhead(head, state.target);
    const nearest = Math.round(head.x);
    if (nearest !== state.step) changeStep(nearest);
    if (head.x !== before) {
      placeLines(data, attrs, head.x);
      points.position.needsUpdate = true;
    }
    setPickable();
    if (state.selected >= 0 && head.x !== before) placeRing();
    if (shown.h !== head.x || shown.target !== state.target) {
      shown = { h: head.x, target: state.target };
      controls.show(head.x, state.target);
    }
    post.pipeline.render();
    if (checking) state.frames += 1;
  });
  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  state.ready = true;
}

main().catch((error) => {
  reading.meta.textContent = `The field did not load: ${error.message}`;
  window.__spaceError = String(error);
});
