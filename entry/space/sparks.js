/* The sparks on the GPU: their state, the step kernel (a TSL mirror of sim.js stepState), and their drawing with tails. */
import * as THREE from './vendor/three/three.webgpu.js';
import {
  Fn, If, abs, clamp, cos, float, instanceIndex, instancedArray, int, ivec2, length, log, max, min, mix, select, sign, sin, smoothstep, storage, textureLoad, uniform, uv, varying, vec2, vec3, vec4, vertexIndex,
} from './vendor/three/three.tsl.js';
import { initialState, stepState } from './sim.js';

const SIZE = 0.1; // spark width in frame units
const SPARK_ALPHA = 0.26;
const TAIL_ALPHA = 0.3;

/* The curl grid as a float texture, row j holding grid row j, read texel by texel. */
function curlTexture(flow) {
  const rgba = new Float32Array(4 * flow.nx * flow.ny);
  for (let i = 0; i < flow.nx * flow.ny; i += 1) rgba[4 * i] = flow.curl[i];
  const texture = new THREE.DataTexture(rgba, flow.nx, flow.ny, THREE.RGBAFormat, THREE.FloatType);
  texture.minFilter = THREE.NearestFilter;
  texture.magFilter = THREE.NearestFilter;
  texture.needsUpdate = true;
  return texture;
}

/* sim.js sampleCurl: bilinear between the four texels around a frame point, zero outside the grid. */
function curlNode(flow, texture) {
  return Fn(([x, y]) => {
    const gx = x.div(flow.hx).toVar();
    const gy = y.div(flow.hy).toVar();
    const result = float(0).toVar();
    If(gx.greaterThanEqual(0).and(gx.lessThanEqual(flow.nx - 1)).and(gy.greaterThanEqual(0)).and(gy.lessThanEqual(flow.ny - 1)), () => {
      const i = min(gx.floor(), float(flow.nx - 2)).toVar();
      const j = min(gy.floor(), float(flow.ny - 2)).toVar();
      const fx = gx.sub(i);
      const fy = gy.sub(j);
      const at = (di, dj) => textureLoad(texture, ivec2(int(i).add(di), int(j).add(dj))).x;
      result.assign(mix(mix(at(0, 0), at(1, 0), fx), mix(at(0, 1), at(1, 1), fx), fy));
    });
    return result;
  });
}

/* Rows a buffer holds: the WebGL2 path reads a buffer through a texture of power-of-two width and copies the whole buffer
   into it after each step, so every buffer is padded to that texture's size. */
function textureRows(m) {
  const width = 2 ** Math.ceil(Math.log2(Math.sqrt(m)));
  return width * Math.ceil(m / width);
}

function padded(values, rows) {
  const out = new Float32Array(4 * rows);
  out.set(values);
  return out;
}

/* Per-spark copies of the pair's inputs, so the kernel reads only its own row. */
function pairRows(box, colours, perPair, rows) {
  const m = box.n * perPair;
  const ends = new Float32Array(4 * rows);
  const shape = new Float32Array(4 * rows);
  const turn = new Float32Array(4 * rows);
  const hue = new Float32Array(4 * rows);
  for (let s = 0; s < m; s += 1) {
    const p = Math.floor(s / perPair);
    ends.set([box.base[2 * p], box.base[2 * p + 1], box.tuned[2 * p], box.tuned[2 * p + 1]], 4 * s);
    shape.set([box.span[p], box.ampBase[p], box.ampTuned[p], box.launch[p]], 4 * s);
    turn.set([box.spin[p], box.life[p], 0, 0], 4 * s);
    const c = colours[Math.min(box.feeling[p], colours.length - 1)];
    hue.set([c.r, c.g, c.b, 1], 4 * s);
  }
  return { ends, shape, turn, hue };
}

/* The sparks' buffers, kernel and drawing. Buffers register through `register`, as every buffer the page creates does. */
export function buildSparks({ box, encoding, constants, modes, colours, seed, perPair, withTails, register }) {
  const start = initialState(box, encoding.sparks, seed, perPair);
  const m = start.count;
  const n = textureRows(m);
  const rows = pairRows(box, colours, perPair, n);
  const motion = instancedArray(padded(start.motion, n), 'vec4');
  const life = instancedArray(padded(start.life, n), 'vec4');
  const ends = instancedArray(rows.ends, 'vec4');
  const shape = instancedArray(rows.shape, 'vec4');
  const turn = instancedArray(rows.turn, 'vec4');
  const hue = instancedArray(rows.hue, 'vec4');
  /* The kernel's inputs, read-only: on WebGL2 each buffer the kernel may write is a transform feedback output, and
     WebGL2 guarantees only four; motion and life are the two it writes. */
  const input = (array) => storage(array.value, 'vec4', n).setPBO(true).toReadOnly();
  const endsIn = input(ends);
  const shapeIn = input(shape);
  const turnIn = input(turn);
  register({ attribute: 'sparkMotion' });
  register({ attribute: 'sparkLife' });
  register({ attribute: 'sparkPair' });
  register({ attribute: 'sparkHue' });
  if (withTails) register({ attribute: 'tailVertex' });

  const texture = curlTexture(box.flow);
  const curlAt = curlNode(box.flow, texture);
  const time = uniform(0);
  const pace = uniform(0);
  const { dt, k, c, width: W, height: H, restitution: e, twist, logP95 } = constants;

  const kernel = Fn(() => {
    const here = motion.element(instanceIndex);
    const age0 = life.element(instanceIndex);
    const pair = endsIn.element(instanceIndex);
    const look = shapeIn.element(instanceIndex);
    const rate = turnIn.element(instanceIndex);
    const x = here.x.toVar();
    const y = here.y.toVar();
    const vx = here.z.toVar();
    const vy = here.w.toVar();
    const span = look.x;
    const progress = select(span.greaterThan(0), clamp(float(1).sub(length(vec2(x.sub(pair.z), y.sub(pair.w))).div(span)), 0, 1), float(1));
    const amp = mix(look.y, look.z, progress);
    const sx = float(0).toVar();
    const sy = float(0).toVar();
    for (const mode of modes) {
      const v = sin(x.mul(mode.kx).add(y.mul(mode.ky)).add(time.mul(mode.rate)).add(mode.phase));
      sx.addAssign(v.mul(mode.ax));
      sy.addAssign(v.mul(mode.ay));
    }
    const nvx = vx.add(x.sub(mix(pair.x, pair.z, pace)).mul(-k).sub(vx.mul(c)).add(amp.mul(sx)).mul(dt)).toVar();
    const nvy = vy.add(y.sub(mix(pair.y, pair.w, pace)).mul(-k).sub(vy.mul(c)).add(amp.mul(sy)).mul(dt)).toVar();
    const curl = curlAt(x, y);
    const theta = sign(curl).mul(twist).mul(clamp(log(abs(curl).add(1)).div(logP95), 0, 1)).mul(dt).toVar();
    vx.assign(nvx.mul(cos(theta)).sub(nvy.mul(sin(theta))));
    vy.assign(nvx.mul(sin(theta)).add(nvy.mul(cos(theta))));
    x.addAssign(vx.mul(dt));
    y.addAssign(vy.mul(dt));
    If(x.lessThan(0), () => {
      x.assign(x.negate());
      vx.assign(vx.mul(-e));
    }).ElseIf(x.greaterThan(W), () => {
      x.assign(float(2 * W).sub(x));
      vx.assign(vx.mul(-e));
    });
    If(y.lessThan(0), () => {
      y.assign(y.negate());
      vy.assign(vy.mul(-e));
    }).ElseIf(y.greaterThan(H), () => {
      y.assign(float(2 * H).sub(y));
      vy.assign(vy.mul(-e));
    });
    const age = age0.x.add(dt).toVar();
    const angle = age0.y.add(rate.x.mul(2 * Math.PI * dt));
    If(age.greaterThanEqual(rate.y), () => {
      age.subAssign(rate.y);
      x.assign(pair.x);
      y.assign(pair.y);
      const speed = select(span.greaterThan(1e-6), look.w.mul(pace).mul(age0.w).div(span), float(0));
      const dx = pair.z.sub(pair.x);
      const dy = pair.w.sub(pair.y);
      vx.assign(dx.mul(cos(age0.z)).sub(dy.mul(sin(age0.z))).mul(speed));
      vy.assign(dx.mul(sin(age0.z)).add(dy.mul(cos(age0.z))).mul(speed));
    });
    life.element(instanceIndex).assign(vec4(age, angle, age0.z, age0.w));
    here.assign(vec4(x, y, vx, vy));
  })().compute(m);

  /* Drawing: a star sprite per spark, faded in at birth and out over the decay's fade time before its life ends. */
  const fadeIn = encoding.sparks.fade_in;
  const fade = uniform(1);
  const tail = uniform(0);
  const only = uniform(-1, 'int');
  const shown = select(only.lessThan(0).or(int(instanceIndex).equal(only)), float(1), float(0));
  const alphaOf = (ageNode, lifeNode) => min(float(1), ageNode.div(fadeIn)).mul(clamp(lifeNode.sub(ageNode).div(fade), 0, 1));
  const material = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending });
  const q = uv().sub(0.5).mul(2);
  const core = float(1).sub(smoothstep(0, 0.45, length(q)));
  const long = float(1).sub(smoothstep(0, 0.16, abs(q.y))).mul(float(1).sub(abs(q.x)));
  const short = float(1).sub(smoothstep(0, 0.16, abs(q.x))).mul(float(1).sub(abs(q.y).mul(1.8))).max(0);
  const drawnMotion = motion.toAttribute();
  const drawnLife = life.toAttribute();
  material.positionNode = vec3(drawnMotion.x, drawnMotion.y, 0);
  material.rotationNode = drawnLife.y;
  material.scaleNode = vec2(SIZE, SIZE);
  material.colorNode = hue.toAttribute().xyz;
  material.opacityNode = max(core, max(long, short)).mul(alphaOf(drawnLife.x, turn.toAttribute().y)).mul(SPARK_ALPHA).mul(shown);
  const sprite = new THREE.Sprite(material);
  sprite.count = m;
  sprite.frustumCulled = false;

  /* One segment per spark, from its position back along its velocity for the tail time; read through pixel buffer textures. */
  let tails = null;
  if (withTails) {
    const motionRead = storage(motion.value, 'vec4', n).setPBO(true).toReadOnly();
    const lifeRead = storage(life.value, 'vec4', n).setPBO(true).toReadOnly();
    const turnRead = input(turn);
    const hueRead = input(hue);
    const head = motionRead.element(instanceIndex);
    const back = float(vertexIndex).mul(tail);
    const tailMaterial = new THREE.LineBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending });
    tailMaterial.positionNode = vec3(head.x.sub(head.z.mul(back)), head.y.sub(head.w.mul(back)), 0);
    tailMaterial.colorNode = varying(hueRead.element(instanceIndex).xyz);
    tailMaterial.opacityNode = varying(alphaOf(lifeRead.element(instanceIndex).x, turnRead.element(instanceIndex).y).mul(TAIL_ALPHA).mul(shown));
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
    geometry.instanceCount = m;
    tails = new THREE.LineSegments(geometry, tailMaterial);
    tails.frustumCulled = false;
  }

  const sparks = {
    count: m, perPair, sprite, tails, ticks: 0,
    /* One step at time t and the given pace. */
    step(renderer, t, paceValue) {
      time.value = t;
      pace.value = paceValue;
      renderer.compute(kernel);
      sparks.ticks += 1;
    },
    /* Back to the seeded start: the CPU copies were never written by the kernel, so uploading them again restores it. */
    reset() {
      motion.value.needsUpdate = true;
      life.value.needsUpdate = true;
      sparks.ticks = 0;
    },
    setDecay(values) {
      fade.value = values.fade;
      tail.value = values.tail;
    },
    decay: () => ({ fade: fade.value, tail: tail.value }),
    /* Check-only: draw one spark (and its tail), or every spark again with -1. */
    isolate(i) {
      only.value = i;
    },
    async readState(renderer) {
      const [a, b] = await Promise.all([renderer.getArrayBufferAsync(motion.value), renderer.getArrayBufferAsync(life.value)]);
      return { count: m, perPair, motion: new Float32Array(a, 0, 4 * m), life: new Float32Array(b, 0, 4 * m) };
    },
    /* One GPU step and one sim.js step from the same read-back state: the largest gap in position, velocity (also over the
       spark's speed, floored at 1), age and angle, and how many sparks both or neither restart. */
    async stepCheck(renderer, t, paceValue) {
      const before = await sparks.readState(renderer);
      const ref = { count: m, perPair, motion: Float32Array.from(before.motion), life: Float32Array.from(before.life) };
      stepState(box, constants, modes, ref, t, paceValue);
      sparks.step(renderer, t, paceValue);
      const after = await sparks.readState(renderer);
      const out = { sparks: m, position: 0, velocity: 0, velocityRel: 0, age: 0, angle: 0, restartAgree: 0, restartBoth: 0 };
      for (let s = 0; s < m; s += 1) {
        const refRestart = ref.life[4 * s] < before.life[4 * s];
        const gpuRestart = after.life[4 * s] < before.life[4 * s];
        if (refRestart === gpuRestart) out.restartAgree += 1;
        if (refRestart && gpuRestart) out.restartBoth += 1;
        if (refRestart !== gpuRestart) continue;
        out.position = Math.max(out.position, Math.abs(after.motion[4 * s] - ref.motion[4 * s]), Math.abs(after.motion[4 * s + 1] - ref.motion[4 * s + 1]));
        const dv = Math.max(Math.abs(after.motion[4 * s + 2] - ref.motion[4 * s + 2]), Math.abs(after.motion[4 * s + 3] - ref.motion[4 * s + 3]));
        out.velocity = Math.max(out.velocity, dv);
        out.velocityRel = Math.max(out.velocityRel, dv / Math.max(1, Math.hypot(ref.motion[4 * s + 2], ref.motion[4 * s + 3])));
        out.age = Math.max(out.age, Math.abs(after.life[4 * s] - ref.life[4 * s]));
        out.angle = Math.max(out.angle, Math.abs(after.life[4 * s + 1] - ref.life[4 * s + 1]));
      }
      return out;
    },
    dispose() {
      material.dispose();
      texture.dispose();
      if (tails) {
        tails.geometry.dispose();
        tails.material.dispose();
      }
    },
  };
  return sparks;
}
