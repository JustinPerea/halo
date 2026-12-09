import * as THREE from './vendor/three/three.webgpu.js';
import { abs, float, instancedBufferAttribute, select, smoothstep, uv, vec3 } from './vendor/three/three.tsl.js';
import { loadData } from './loader.js';
import { advect, makeField, makeTracers, seededRandom } from './field.js';

const params = new URLSearchParams(location.search);
const FEELING_HEX = [0xf0e442, 0x0072b2, 0xd55e00, 0xe69f00, 0xcc79a7, 0x009e73, 0x56b4e9, 0x8a93a3];
const SET_SHAPE = [0, 1, 0, 3];
const SET_ALPHA = [0.28, 0.9, 0.95, 0.95];
const SHOWN_STEP = 15;
const NONE_U8 = 255;
const TRACERS = 30000;
const TRACER_PX = 2;
const TRACER_MAX_ALPHA = 0.5;

const canvas = document.getElementById('field');
const ring = document.getElementById('ring');
const metaEl = document.getElementById('meta');
const textEl = document.getElementById('reading-text');
const backendEl = document.getElementById('backend');

function offsetsOf(schema) {
  const starts = [];
  let at = 0;
  for (const set of schema.codes.set) {
    starts.push(at);
    at += schema.counts[set];
  }
  return starts;
}

function setOf(offsets, i) {
  let s = 0;
  while (s + 1 < offsets.length && i >= offsets[s + 1]) s += 1;
  return s;
}

function textOf(data, offsets, i) {
  const s = setOf(offsets, i);
  const local = i - offsets[s];
  if (s === 0) return data.texts.train ? data.texts.train[local] : null;
  if (s === 3) return data.texts.checkpoints[local];
  return data.texts.eval[i - offsets[1]];
}

function metaOf(data, offsets, i) {
  const { codes } = data.schema;
  const s = setOf(offsets, i);
  const feeling = data.attrs.feeling[i];
  const strength = data.attrs.strength[i];
  const judge = data.attrs.judge[i];
  const parts = [];
  if (s === 0) {
    parts.push(`training row ${i - offsets[0]}`);
  } else if (s === 3) {
    parts.push(`checkpoint line, step ${codes.steps[data.attrs.step[i]]}`);
  } else {
    parts.push(`${codes.set[s]} model line`);
  }
  if (feeling < codes.feeling.length) parts.push(`feeling ${codes.feeling[feeling]}`);
  if (strength < codes.strength.length) parts.push(`asked strength ${codes.strength[strength]}`);
  if (judge !== NONE_U8) parts.push(`judge ${((judge / 254) * 4).toFixed(1)} of 4`);
  return parts.join(', ');
}

function buildAttributes(data, offsets) {
  const n = data.schema.N;
  const rgba = new Float32Array(n * 4);
  const size = new Float32Array(n);
  const shape = new Float32Array(n);
  const visible = new Uint8Array(n);
  const color = new THREE.Color();
  for (let i = 0; i < n; i += 1) {
    const s = setOf(offsets, i);
    const feeling = Math.min(data.attrs.feeling[i], FEELING_HEX.length - 1);
    color.setHex(FEELING_HEX[feeling]);
    const show = s !== 3 || data.attrs.step[i] === SHOWN_STEP;
    const judge = data.attrs.judge[i];
    rgba.set([color.r, color.g, color.b, show ? SET_ALPHA[s] : 0], i * 4);
    size[i] = show ? (judge === NONE_U8 ? 4 : 4 + (judge / 254) * 5) : 0;
    shape[i] = SET_SHAPE[s];
    visible[i] = show ? 1 : 0;
  }
  return { rgba, size, shape, visible };
}

function buildPoints(data, attrs) {
  const material = new THREE.PointsNodeMaterial({ transparent: true, depthWrite: false, sizeAttenuation: false });
  material.positionNode = instancedBufferAttribute(new THREE.InstancedBufferAttribute(data.positions, 3));
  material.sizeNode = instancedBufferAttribute(new THREE.InstancedBufferAttribute(attrs.size, 1));
  const rgba = instancedBufferAttribute(new THREE.InstancedBufferAttribute(attrs.rgba, 4));
  const shape = instancedBufferAttribute(new THREE.InstancedBufferAttribute(attrs.shape, 1));
  const p = uv().sub(0.5).mul(2);
  const d = p.length();
  const disc = float(1).sub(smoothstep(0.8, 1, d));
  const ringShape = disc.mul(smoothstep(0.45, 0.6, d));
  const diamond = float(1).sub(smoothstep(0.8, 1, abs(p.x).add(abs(p.y))));
  material.colorNode = vec3(rgba.x, rgba.y, rgba.z);
  material.opacityNode = rgba.w.mul(select(shape.equal(1), ringShape, select(shape.equal(3), diamond, disc)));
  const points = new THREE.Sprite(material);
  points.count = data.schema.N;
  points.frustumCulled = false;
  return points;
}

function buildTracerPoints(tracers) {
  const posAttr = new THREE.InstancedBufferAttribute(tracers.pos, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const alphaAttr = new THREE.InstancedBufferAttribute(tracers.alpha, 1);
  alphaAttr.setUsage(THREE.DynamicDrawUsage);
  const material = new THREE.PointsNodeMaterial({ transparent: true, depthWrite: false, sizeAttenuation: false });
  material.positionNode = instancedBufferAttribute(posAttr);
  material.sizeNode = float(TRACER_PX);
  const alpha = instancedBufferAttribute(alphaAttr);
  const d = uv().sub(0.5).mul(2).length();
  material.colorNode = vec3(0.84, 0.86, 0.9);
  material.opacityNode = alpha.mul(TRACER_MAX_ALPHA).mul(float(1).sub(smoothstep(0.8, 1, d)));
  const sprite = new THREE.Sprite(material);
  sprite.count = tracers.count;
  sprite.frustumCulled = false;
  return { sprite, posAttr, alphaAttr };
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

const projection = new THREE.Matrix4();

function project(camera, positions, i, width, height) {
  camera.updateMatrixWorld();
  projection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const m = projection.elements;
  const x = positions[3 * i];
  const y = positions[3 * i + 1];
  const z = positions[3 * i + 2];
  const w = m[3] * x + m[7] * y + m[11] * z + m[15];
  if (w <= 0) return null;
  return {
    x: ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * width,
    y: (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5)) * height,
    w,
  };
}

function pick(camera, attrs, positions, width, height, mx, my) {
  let best = -1;
  let bestScore = Infinity;
  for (let i = 0; i < attrs.visible.length; i += 1) {
    if (!attrs.visible[i]) continue;
    const at = project(camera, positions, i, width, height);
    if (!at) continue;
    const reach = Math.max(8, attrs.size[i] / 2 + 4);
    const d2 = (at.x - mx) ** 2 + (at.y - my) ** 2;
    if (d2 > reach * reach) continue;
    const score = d2 + 1e-3 * at.w;
    if (score < bestScore) {
      bestScore = score;
      best = i;
    }
  }
  return best;
}

async function main() {
  const data = await loadData();
  const offsets = offsetsOf(data.schema);
  const attrs = buildAttributes(data, offsets);
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: true, forceWebGL: params.get('renderer') === 'webgl' });
  await renderer.init();
  renderer.setClearColor(0x0b0d12, 1);
  const backend = renderer.backend.isWebGPUBackend ? 'webgpu' : 'webgl2';
  backendEl.textContent = `Drawn with ${backend === 'webgpu' ? 'WebGPU' : 'WebGL2'}.`;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  scene.add(buildPoints(data, attrs));
  frameCamera(camera, data.positions);
  const field = makeField(data.field.meta, data.field.data, data.field.weight);
  const baseStart = offsets[1];
  const basePoints = data.positions.subarray(3 * baseStart, 3 * (baseStart + data.schema.counts.base));
  const random = params.get('check') === '1' ? seededRandom(1) : Math.random;
  const tracers = makeTracers(TRACERS, field, basePoints, random);
  const tracerDraw = buildTracerPoints(tracers);
  scene.add(tracerDraw.sprite);

  const state = { ready: false, backend, count: data.schema.N, selected: -1, paused: false };

  function resize() {
    const rect = canvas.getBoundingClientRect();
    renderer.setPixelRatio(window.devicePixelRatio || 1);
    renderer.setSize(rect.width, rect.height, false);
    camera.aspect = rect.width / rect.height;
    camera.updateProjectionMatrix();
  }

  function choose(i) {
    state.selected = i;
    const text = textOf(data, offsets, i);
    metaEl.textContent = metaOf(data, offsets, i);
    textEl.textContent = text === null ? 'The training text is held until the dataset is public.' : text;
    const rect = canvas.getBoundingClientRect();
    const at = project(camera, data.positions, i, rect.width, rect.height);
    ring.hidden = false;
    ring.style.transform = `translate(${at.x}px, ${at.y}px)`;
  }

  canvas.addEventListener('pointermove', (event) => {
    const rect = canvas.getBoundingClientRect();
    const i = pick(camera, attrs, data.positions, rect.width, rect.height, event.clientX - rect.left, event.clientY - rect.top);
    if (i >= 0 && i !== state.selected) choose(i);
  });
  window.addEventListener('resize', resize);
  resize();

  if (params.get('check') === '1') {
    window.__space = state;
    state.project = (i) => {
      const rect = canvas.getBoundingClientRect();
      const at = project(camera, data.positions, i, rect.width, rect.height);
      return at && attrs.visible[i] ? { x: rect.left + at.x, y: rect.top + at.y } : null;
    };
    state.textOf = (i) => textOf(data, offsets, i);
    state.tracerChecksum = () => {
      let sum = 0;
      for (let i = 0; i < tracers.pos.length; i += 1) sum += tracers.pos[i] * ((i % 7) + 1);
      return sum;
    };
  }

  let last = performance.now();
  renderer.setAnimationLoop((now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (!state.paused) {
      advect(tracers, field, basePoints, dt, random);
      tracerDraw.posAttr.needsUpdate = true;
      tracerDraw.alphaAttr.needsUpdate = true;
    }
    renderer.render(scene, camera);
  });
  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  state.ready = true;
}

main().catch((error) => {
  metaEl.textContent = `The field did not load: ${error.message}`;
  window.__spaceError = String(error);
});
