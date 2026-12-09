/* The tracer state on the GPU: the advect kernel, a TSL mirror of field.js's hash and trilinear rule, and their drawing. */
import * as THREE from './vendor/three/three.webgpu.js';
import {
  Fn, If, float, instanceIndex, instancedArray, int, ivec3, length, min, smoothstep, texture3DLoad, uint, uniform, uv, vec3, vec4,
} from './vendor/three/three.tsl.js';
import { HASH, advect, makeTracers } from './field.js';

const FIELD_CHANNELS = 4;

/* One RGBA32F volume: the field vector in xyz and its support weight in w, x fastest, as field.js lays them out. */
function fieldTexture(field) {
  const cells = field.nx * field.ny * field.nz;
  const rgba = new Float32Array(FIELD_CHANNELS * cells);
  for (let i = 0; i < cells; i += 1) {
    rgba[FIELD_CHANNELS * i] = field.data[3 * i];
    rgba[FIELD_CHANNELS * i + 1] = field.data[3 * i + 1];
    rgba[FIELD_CHANNELS * i + 2] = field.data[3 * i + 2];
    rgba[FIELD_CHANNELS * i + 3] = field.weight[i];
  }
  const texture = new THREE.Data3DTexture(rgba, field.nx, field.ny, field.nz);
  texture.format = THREE.RGBAFormat;
  texture.type = THREE.FloatType;
  texture.minFilter = THREE.NearestFilter;
  texture.magFilter = THREE.NearestFilter;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return texture;
}

/* field.js hashU32 in uint arithmetic; each step is held in a variable so the expression does not double. */
const hashNode = (seed, index, generation, stream) => {
  const h = seed.bitXor(uint(stream)).mul(uint(HASH.mixSeed)).bitXor(index.mul(uint(HASH.mixIndex))).bitXor(generation.mul(uint(HASH.mixGeneration))).toVar();
  h.assign(h.bitXor(h.shiftRight(uint(16))));
  h.assign(h.mul(uint(HASH.finalA)));
  h.assign(h.bitXor(h.shiftRight(uint(15))));
  h.assign(h.mul(uint(HASH.finalB)));
  h.assign(h.bitXor(h.shiftRight(uint(16))));
  return h;
};

const unitFractionNode = (hash) => float(hash.shiftRight(uint(8))).div(16777216);

/* field.js locate, sampleField and sampleWeight: the trilinear vector in xyz and the support weight in w, zero outside the grid. */
function sampleNode(field, texture) {
  const { origin, extent } = field.meta;
  const grid = [field.nx, field.ny, field.nz];
  return Fn(([p]) => {
    const g = [p.x, p.y, p.z].map((c, a) => c.sub(origin[a]).div(extent[a]).mul(grid[a] - 1).toVar());
    const inside = g.map((c, a) => c.greaterThanEqual(0).and(c.lessThanEqual(grid[a] - 1))).reduce((all, one) => all.and(one));
    const result = vec4(0, 0, 0, 0).toVar();
    If(inside, () => {
      const base = g.map((c, a) => min(c.floor(), float(grid[a] - 2)).toVar());
      const frac = g.map((c, a) => c.sub(base[a]).toVar());
      const cell = base.map((b) => int(b));
      const sum = vec4(0, 0, 0, 0).toVar();
      for (let dz = 0; dz < 2; dz += 1) {
        for (let dy = 0; dy < 2; dy += 1) {
          for (let dx = 0; dx < 2; dx += 1) {
            const weight = (dz ? frac[2] : float(1).sub(frac[2])).mul(dy ? frac[1] : float(1).sub(frac[1])).mul(dx ? frac[0] : float(1).sub(frac[0]));
            sum.addAssign(texture3DLoad(texture, ivec3(cell[0].add(dx), cell[1].add(dy), cell[2].add(dz))).mul(weight));
          }
        }
      }
      result.assign(sum);
    });
    return result;
  });
}

/* The tracers' GPU buffers and kernel. Buffers register through `register`, as every buffer the page creates does. */
export function buildTracers({ count, field, basePoints, seed, register, palette, encoding }) {
  const start = makeTracers(count, field, basePoints, seed);
  const stateArray = new Float32Array(4 * count);
  const metaArray = new Float32Array(4 * count);
  for (let i = 0; i < count; i += 1) {
    stateArray.set([start.pos[3 * i], start.pos[3 * i + 1], start.pos[3 * i + 2], start.age[i]], 4 * i);
    metaArray.set([start.life[i], start.generation[i], 0, 0], 4 * i);
  }
  const spawnCount = basePoints.length / 3;
  /* Padded to one row per tracer, and read through a pixel buffer texture: the WebGL2 compute path binds every storage buffer as a per-instance attribute, which must cover the dispatch, and only a PBO read takes an arbitrary index. */
  const spawnArray = new Float32Array(4 * Math.max(count, spawnCount));
  for (let i = 0; i < spawnCount; i += 1) spawnArray.set([basePoints[3 * i], basePoints[3 * i + 1], basePoints[3 * i + 2], 0], 4 * i);
  const state = instancedArray(stateArray, 'vec4');
  const meta = instancedArray(metaArray, 'vec4');
  const spawn = instancedArray(spawnArray, 'vec4').setPBO(true).toReadOnly();
  register({ attribute: 'tracerPosition', channel: 'tracer position', field: 'field.f32' });
  register({ attribute: 'tracerAlpha', channel: 'tracer opacity', field: 'field.f32' });
  register({ attribute: 'tracerSpawn', channel: 'tracer spawn point', field: 'positions.f32' });

  const texture = fieldTexture(field);
  const sample = sampleNode(field, texture);
  const { speed, weight_threshold: floorWeight, mean_magnitude: mean, lifetime_seconds: lifetime } = field.meta;
  const dt = uniform(0);
  const seedNode = uniform(seed >>> 0, 'uint');

  const kernel = Fn(() => {
    const row = instanceIndex;
    const here = state.element(row);
    const tag = meta.element(row);
    const position = here.xyz.toVar();
    const age = here.w.toVar();
    const life = tag.x.toVar();
    const generation = tag.y.toVar();
    const vector = sample(position);
    const moved = position.add(vector.xyz.mul(dt.mul(speed))).toVar();
    const aged = age.add(dt).toVar();
    const alpha = min(float(1), length(vector.xyz).div(mean)).toVar();
    const expired = aged.greaterThan(life).or(sample(moved).w.lessThan(floorWeight));
    If(expired, () => {
      const turn = uint(generation);
      const hashed = hashNode(seedNode, row, turn, HASH.streamSlot);
      const slot = hashed.sub(hashed.div(uint(spawnCount)).mul(uint(spawnCount)));
      const fraction = unitFractionNode(hashNode(seedNode, row, turn, HASH.streamLife));
      here.assign(vec4(spawn.element(slot).xyz, 0));
      tag.assign(vec4(fraction.add(0.5).mul(lifetime), float(turn.add(uint(1))), alpha, 0));
    }).Else(() => {
      here.assign(vec4(moved, aged));
      tag.assign(vec4(life, generation, alpha, 0));
    });
  })().compute(count);

  const material = new THREE.PointsNodeMaterial({ transparent: true, depthWrite: false, sizeAttenuation: false });
  material.positionNode = state.toAttribute().xyz;
  material.sizeNode = float(2);
  const d = uv().sub(0.5).mul(2).length();
  const tint = new THREE.Color().setHex(parseInt(palette.tracer.slice(1), 16));
  material.colorNode = vec3(tint.r, tint.g, tint.b);
  material.opacityNode = meta.toAttribute().z.mul(encoding.channels.find((c) => c.attribute === 'tracerAlpha').rule.max_alpha).mul(float(1).sub(smoothstep(0.8, 1, d)));
  material.blending = THREE.AdditiveBlending;
  const sprite = new THREE.Sprite(material);
  sprite.count = count;
  sprite.frustumCulled = false;

  const tracers = {
    sprite, count, frozen: false,
    /* One kernel step; skipped while a check holds the state still. */
    step(renderer, seconds) {
      if (tracers.frozen) return;
      dt.value = seconds;
      renderer.compute(kernel);
    },
    async readState(renderer) {
      const [at, tag] = await Promise.all([renderer.getArrayBufferAsync(state.value), renderer.getArrayBufferAsync(meta.value)]);
      return { state: new Float32Array(at), meta: new Float32Array(tag) };
    },
    async checksum(renderer) {
      const { state: at } = await tracers.readState(renderer);
      let sum = 0;
      for (let i = 0; i < count; i += 1) for (let k = 0; k < 3; k += 1) sum += at[4 * i + k] * (((3 * i + k) % 7) + 1);
      return sum;
    },
    /* One GPU step and one field.js step from the same state, at 1/60 s: how far apart they land, and whether they respawn the same tracers at the same slots. */
    async advectCheck(renderer) {
      const seconds = 1 / 60;
      tracers.frozen = true;
      try {
        const before = await tracers.readState(renderer);
        const ref = {
          count, pos: new Float32Array(3 * count), age: new Float32Array(count), life: new Float32Array(count), alpha: new Float32Array(count), generation: new Uint32Array(count),
        };
        for (let i = 0; i < count; i += 1) {
          ref.pos.set(before.state.subarray(4 * i, 4 * i + 3), 3 * i);
          ref.age[i] = before.state[4 * i + 3];
          ref.life[i] = before.meta[4 * i];
          ref.generation[i] = before.meta[4 * i + 1];
        }
        advect(ref, field, basePoints, seconds, seed);
        dt.value = seconds;
        renderer.compute(kernel);
        const after = await tracers.readState(renderer);
        const out = { tracers: count, maxDelta: 0, extent: Math.max(...field.meta.extent), respawnAgree: 0, respawnBoth: 0, sameSlot: 0 };
        for (let i = 0; i < count; i += 1) {
          const refMoved = ref.generation[i] !== before.meta[4 * i + 1];
          const gpuMoved = after.meta[4 * i + 1] !== before.meta[4 * i + 1];
          if (refMoved === gpuMoved) out.respawnAgree += 1;
          if (refMoved && gpuMoved) {
            out.respawnBoth += 1;
            if ([0, 1, 2].every((k) => after.state[4 * i + k] === ref.pos[3 * i + k])) out.sameSlot += 1;
          } else if (!refMoved && !gpuMoved) {
            for (let k = 0; k < 3; k += 1) out.maxDelta = Math.max(out.maxDelta, Math.abs(after.state[4 * i + k] - ref.pos[3 * i + k]));
          }
        }
        return out;
      } finally {
        tracers.frozen = false;
      }
    },
  };
  return tracers;
}
