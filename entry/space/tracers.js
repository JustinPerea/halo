/* The tracer state on the GPU: the advect kernel, a TSL mirror of field.js's hash and trilinear rule, and their drawing. */
import * as THREE from './vendor/three/three.webgpu.js';
import {
  Fn, If, float, instanceIndex, instancedArray, int, ivec3, length, min, smoothstep, storage, texture3DLoad, uint, uniform, uv, varying, vec3, vec4, vertexIndex,
} from './vendor/three/three.tsl.js';
import { HASH, advect, makeTracers, traceBack } from './field.js';

const FIELD_CHANNELS = 4;
const TRAIL_SEGMENTS = 8;
const TRAIL_VERTICES = TRAIL_SEGMENTS + 1;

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
export function buildTracers({ count, field, basePoints, seed, register, palette, encoding, depth, level }) {
  const start = makeTracers(count, field, basePoints, seed);
  /* One row per trail vertex: the trail kernel dispatches count x 9 and three binds every storage buffer per instance, so each buffer it reads must cover that. */
  const rows = count * TRAIL_VERTICES;
  const stateArray = new Float32Array(4 * rows);
  const metaArray = new Float32Array(4 * rows);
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
  register({ attribute: 'trailVertex', channel: 'trail vertex', field: 'field.f32' });
  const trailRule = encoding.channels.find((c) => c.attribute === 'trailVertex').rule;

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
  material.opacityNode = meta.toAttribute().z.mul(encoding.channels.find((c) => c.attribute === 'tracerAlpha').rule.max_alpha).mul(float(1).sub(smoothstep(0.8, 1, d))).mul(depth.light()).mul(level);
  material.blending = THREE.AdditiveBlending;
  const sprite = new THREE.Sprite(material);
  sprite.count = count;
  sprite.frustumCulled = false;

  /* The trail kernel: vertex k of tracer i is k backward steps of the field's streamline, each over min(age, trail_seconds) / 8,
     the TSL mirror of field.js traceBack. The tracer's state is read through pixel buffer textures, since it is not the invocation's own row. */
  const stateRead = storage(state.value, 'vec4', rows).setPBO(true).toReadOnly();
  const metaRead = storage(meta.value, 'vec4', rows).setPBO(true).toReadOnly();
  const verts = instancedArray(rows, 'vec4');
  const trailKernel = Fn(() => {
    const tracer = instanceIndex.div(uint(TRAIL_VERTICES));
    const k = instanceIndex.sub(tracer.mul(uint(TRAIL_VERTICES)));
    const here = stateRead.element(tracer);
    const tag = metaRead.element(tracer);
    const h = min(here.w, float(trailRule.trail_seconds)).div(TRAIL_SEGMENTS).mul(speed);
    const p = here.xyz.toVar();
    for (let i = 0; i < TRAIL_SEGMENTS; i += 1) {
      If(k.greaterThan(uint(i)), () => {
        p.subAssign(sample(p).xyz.mul(h));
      });
    }
    verts.element(instanceIndex).assign(vec4(p, tag.z.mul(float(1).sub(float(k).div(TRAIL_SEGMENTS)))));
  })().compute(rows);

  /* One line segment per instance, between two neighbouring vertices of the one array the kernel wrote. */
  const vertsRead = storage(verts.value, 'vec4', rows).setPBO(true).toReadOnly();
  const trailMaterial = new THREE.LineBasicNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  const tracerOfSegment = instanceIndex.div(uint(TRAIL_SEGMENTS));
  const trailVertex = vertsRead.element(tracerOfSegment.mul(uint(TRAIL_VERTICES)).add(instanceIndex.sub(tracerOfSegment.mul(uint(TRAIL_SEGMENTS)))).add(vertexIndex));
  trailMaterial.positionNode = trailVertex.xyz;
  trailMaterial.colorNode = vec3(tint.r, tint.g, tint.b);
  trailMaterial.opacityNode = varying(trailVertex.w).mul(trailRule.max_alpha).mul(depth.light()).mul(level);
  const trailGeometry = new THREE.InstancedBufferGeometry();
  trailGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  trailGeometry.instanceCount = count * TRAIL_SEGMENTS;
  const trails = new THREE.LineSegments(trailGeometry, trailMaterial);
  trails.frustumCulled = false;

  const tracers = {
    sprite, trails, count, frozen: false,
    /* One advect step, skipped while a check holds the state still. */
    step(renderer, seconds) {
      if (tracers.frozen) return;
      dt.value = seconds;
      renderer.compute(kernel);
    },
    /* Back to the seeded start: the CPU copies were never written by the kernel, so uploading them again restores it. */
    reset() {
      state.value.needsUpdate = true;
      meta.value.needsUpdate = true;
    },
    /* The trails from the state as it stands; run every frame, paused or not. */
    drawTrails(renderer) {
      renderer.compute(trailKernel);
    },
    async readState(renderer) {
      const [at, tag] = await Promise.all([renderer.getArrayBufferAsync(state.value), renderer.getArrayBufferAsync(meta.value)]);
      return { state: new Float32Array(at, 0, 4 * count), meta: new Float32Array(tag, 0, 4 * count) };
    },
    /* The trail vertices of these tracers as the kernel left them: 9 points of x, y, z, alpha each. */
    async trailVertices(renderer, list) {
      const all = new Float32Array(await renderer.getArrayBufferAsync(verts.value));
      return list.map((i) => Array.from(all.subarray(4 * TRAIL_VERTICES * i, 4 * TRAIL_VERTICES * (i + 1))));
    },
    /* Trail vertices of 64 seeded tracers old enough to have a trail, against field.js traceBack from the same read-back state. */
    async trailCheck(renderer, pickIndex) {
      const { state: at } = await tracers.readState(renderer);
      const wanted = [];
      for (let tries = 0; wanted.length < 64 && tries < 10 * count; tries += 1) {
        const i = Math.floor(pickIndex() * count);
        if (at[4 * i + 3] > 0.3 && !wanted.includes(i)) wanted.push(i);
      }
      const got = await tracers.trailVertices(renderer, wanted);
      const out = { tracers: wanted.length, maxDelta: 0, extent: Math.max(...field.meta.extent) };
      wanted.forEach((i, n) => {
        const ref = traceBack(field, at[4 * i], at[4 * i + 1], at[4 * i + 2], Math.min(at[4 * i + 3], trailRule.trail_seconds), TRAIL_SEGMENTS);
        for (let v = 0; v < TRAIL_VERTICES; v += 1) for (let a = 0; a < 3; a += 1) out.maxDelta = Math.max(out.maxDelta, Math.abs(got[n][4 * v + a] - ref[3 * v + a]));
      });
      return out;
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
