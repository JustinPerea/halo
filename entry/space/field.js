/* Flow field sampling and tracer advection. No three import, so node can load it. */

export function makeField(meta, data, weight) {
  return { meta, data, weight, nx: meta.grid[2], ny: meta.grid[1], nz: meta.grid[0] };
}

function locate(field, x, y, z, out) {
  const { origin, extent } = field.meta;
  const gx = ((x - origin[0]) / extent[0]) * (field.nx - 1);
  const gy = ((y - origin[1]) / extent[1]) * (field.ny - 1);
  const gz = ((z - origin[2]) / extent[2]) * (field.nz - 1);
  if (!(gx >= 0 && gx <= field.nx - 1 && gy >= 0 && gy <= field.ny - 1 && gz >= 0 && gz <= field.nz - 1)) return false;
  out[0] = Math.min(Math.floor(gx), field.nx - 2);
  out[1] = Math.min(Math.floor(gy), field.ny - 2);
  out[2] = Math.min(Math.floor(gz), field.nz - 2);
  out[3] = gx - out[0];
  out[4] = gy - out[1];
  out[5] = gz - out[2];
  return true;
}

const cell = new Float64Array(6);

/* Trilinear field vector at (x, y, z) into out[0..2]; zeros outside the grid. Layout [z][y][x][component]. */
export function sampleField(field, x, y, z, out = [0, 0, 0]) {
  out[0] = 0; out[1] = 0; out[2] = 0;
  if (!locate(field, x, y, z, cell)) return out;
  const [x0, y0, z0, fx, fy, fz] = cell;
  for (let dz = 0; dz < 2; dz += 1) {
    for (let dy = 0; dy < 2; dy += 1) {
      for (let dx = 0; dx < 2; dx += 1) {
        const wt = (dz ? fz : 1 - fz) * (dy ? fy : 1 - fy) * (dx ? fx : 1 - fx);
        const at = (((z0 + dz) * field.ny + (y0 + dy)) * field.nx + (x0 + dx)) * 3;
        out[0] += wt * field.data[at];
        out[1] += wt * field.data[at + 1];
        out[2] += wt * field.data[at + 2];
      }
    }
  }
  return out;
}

/* Trilinear support weight (0..1, normalised to the grid maximum); zero outside the grid. */
export function sampleWeight(field, x, y, z) {
  if (!locate(field, x, y, z, cell)) return 0;
  const [x0, y0, z0, fx, fy, fz] = cell;
  let sum = 0;
  for (let dz = 0; dz < 2; dz += 1) {
    for (let dy = 0; dy < 2; dy += 1) {
      for (let dx = 0; dx < 2; dx += 1) {
        const wt = (dz ? fz : 1 - fz) * (dy ? fy : 1 - fy) * (dx ? fx : 1 - fx);
        sum += wt * field.weight[((z0 + dz) * field.ny + (y0 + dy)) * field.nx + (x0 + dx)];
      }
    }
  }
  return sum;
}

/* The hash's constants, read by the shader mirror in tracers.js. */
export const HASH = {
  streamSlot: 0x51ed270b,
  streamLife: 0x2c1b3c6d,
  streamAge: 0x297a2d39,
  mixSeed: 0x9e3779b1,
  mixIndex: 0x85ebca6b,
  mixGeneration: 0xc2b2ae35,
  finalA: 0x7feb352d,
  finalB: 0x846ca68b,
};

/* A u32 integer hash of (seed, tracer, generation, stream), written so the page's shader can mirror it step for step. */
export function hashU32(seed, i, generation, stream) {
  let h = (Math.imul(seed ^ stream, HASH.mixSeed) ^ Math.imul(i, HASH.mixIndex) ^ Math.imul(generation, HASH.mixGeneration)) >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, HASH.finalA) >>> 0;
  h ^= h >>> 15;
  h = Math.imul(h, HASH.finalB) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

/* The top 24 bits of a hash as a fraction in [0, 1): exact in both f32 and f64. */
export function unitFraction(hash) {
  return (hash >>> 8) / 16777216;
}

/* The base-point slot tracer i respawns at on its `generation`-th respawn. */
export function respawnSlot(seed, i, generation, n) {
  return hashU32(seed, i, generation, HASH.streamSlot) % n;
}

/* Tracer state as flat arrays: pos (3 per tracer), age, life, alpha and the respawn generation; the seed fixes every draw. */
export function makeTracers(count, field, basePoints, seed, PosArray = Float32Array) {
  const tracers = {
    count, pos: new PosArray(3 * count), age: new Float32Array(count), life: new Float32Array(count), alpha: new Float32Array(count), generation: new Uint32Array(count),
  };
  for (let i = 0; i < count; i += 1) {
    respawn(tracers, i, field, basePoints, seed);
    tracers.age[i] = unitFraction(hashU32(seed, i, 0, HASH.streamAge)) * tracers.life[i];
  }
  return tracers;
}

function respawn(tracers, i, field, basePoints, seed) {
  const n = basePoints.length / 3;
  const generation = tracers.generation[i];
  const slot = respawnSlot(seed, i, generation, n);
  tracers.pos[3 * i] = basePoints[3 * slot];
  tracers.pos[3 * i + 1] = basePoints[3 * slot + 1];
  tracers.pos[3 * i + 2] = basePoints[3 * slot + 2];
  tracers.age[i] = 0;
  tracers.life[i] = field.meta.lifetime_seconds * (0.5 + unitFraction(hashU32(seed, i, generation, HASH.streamLife)));
  tracers.generation[i] = generation + 1;
}

const v = [0, 0, 0];

/*
 * Move each tracer by the field at its position times the speed constant times dt, age it, and respawn it at the
 * base point respawnSlot names when its age passes its lifetime or no displacement data supports its cell.
 * Nothing else changes a position. alpha is the local field size over the mean displacement, capped at 1.
 */
export function advect(tracers, field, basePoints, dt, seed) {
  const { speed, weight_threshold: floor, mean_magnitude: mean } = field.meta;
  for (let i = 0; i < tracers.count; i += 1) {
    const x = tracers.pos[3 * i];
    const y = tracers.pos[3 * i + 1];
    const z = tracers.pos[3 * i + 2];
    sampleField(field, x, y, z, v);
    tracers.pos[3 * i] = x + v[0] * speed * dt;
    tracers.pos[3 * i + 1] = y + v[1] * speed * dt;
    tracers.pos[3 * i + 2] = z + v[2] * speed * dt;
    tracers.age[i] += dt;
    tracers.alpha[i] = Math.min(1, Math.hypot(v[0], v[1], v[2]) / mean);
    if (tracers.age[i] > tracers.life[i] || sampleWeight(field, tracers.pos[3 * i], tracers.pos[3 * i + 1], tracers.pos[3 * i + 2]) < floor) {
      respawn(tracers, i, field, basePoints, seed);
    }
  }
}

/*
 * The field's streamline behind (x, y, z): `steps` backward steps of -field x speed x (seconds / steps), as a flat
 * polyline of steps + 1 points, the start first. The trail kernel in tracers.js mirrors this step for step.
 */
export function traceBack(field, x, y, z, seconds, steps, out = new Array(3 * (steps + 1))) {
  const h = field.meta.speed * (seconds / steps);
  let px = x;
  let py = y;
  let pz = z;
  out[0] = px;
  out[1] = py;
  out[2] = pz;
  for (let k = 1; k <= steps; k += 1) {
    sampleField(field, px, py, pz, v);
    px -= v[0] * h;
    py -= v[1] * h;
    pz -= v[2] * h;
    out[3 * k] = px;
    out[3 * k + 1] = py;
    out[3 * k + 2] = pz;
  }
  return out;
}

/* A small seeded generator for checks and the page's start state; the page may pass Math.random instead. */
export function seededRandom(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
