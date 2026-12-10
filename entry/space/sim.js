/* The spark frame's measured inputs, the ranges the legend states, and one simulation step on the CPU: the reference the GPU kernel in sparks.js mirrors. No three import. */

const clamp01 = (v) => Math.min(1, Math.max(0, v));
const lerp = (a, b, t) => a + (b - a) * t;

/* A seeded uniform generator in [0, 1). */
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

function quantile(values, q) {
  const sorted = Float64Array.from(values).sort();
  const at = (sorted.length - 1) * q;
  const lo = Math.floor(at);
  return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (at - lo);
}

export function mappingRule(encoding, key) {
  return encoding.mappings.find((m) => m.key === key).rule;
}

export function setOffsets(schema) {
  const out = [];
  let at = 0;
  for (const name of schema.codes.set) {
    out.push(at);
    at += schema.counts[name];
  }
  return out;
}

/* Mean distance in the 3-D map of each item's samples from their centroid, keyed by item, over one set's lines. */
function spreadByItem(positions, item, first, count) {
  const groups = new Map();
  for (let i = first; i < first + count; i += 1) {
    if (!groups.has(item[i])) groups.set(item[i], []);
    groups.get(item[i]).push(i);
  }
  const out = new Map();
  for (const [key, lines] of groups) {
    const c = [0, 1, 2].map((a) => lines.reduce((s, i) => s + positions[3 * i + a], 0) / lines.length);
    out.set(key, lines.reduce((s, i) => s + Math.hypot(positions[3 * i] - c[0], positions[3 * i + 1] - c[1], positions[3 * i + 2] - c[2]), 0) / lines.length);
  }
  return out;
}

/* The checkpoint lines' mean position at each step in the 3-D map; pace is its distance from step 0's over the last step's. */
function paceTable(positions, schema, first) {
  const steps = schema.codes.steps;
  const per = schema.counts.checkpoint / steps.length;
  const means = steps.map((_, k) => [0, 1, 2].map((a) => {
    let s = 0;
    for (let j = 0; j < per; j += 1) s += positions[3 * (first + k * per + j) + a];
    return s / per;
  }));
  const moves = means.map((m) => Math.hypot(m[0] - means[0][0], m[1] - means[0][1], m[2] - means[0][2]));
  return { steps, moves, pace: moves.map((m) => m / moves[moves.length - 1]) };
}

/* The base-to-tuned flow in the frame's plane: each pair's displacement spread along its segment onto a grid and
   Gaussian-smoothed (the local mean displacement), and its scalar curl by central differences. */
function flowGrid(base, tuned, n, frame, twist) {
  const [nx, ny] = twist.grid;
  const sigma = twist.sigma_cells;
  const hx = frame.width / (nx - 1);
  const hy = frame.height / (ny - 1);
  const w = new Float64Array(nx * ny);
  const vx = new Float64Array(nx * ny);
  const vy = new Float64Array(nx * ny);
  const r = Math.ceil(4 * sigma);
  for (let p = 0; p < n; p += 1) {
    const dx = tuned[2 * p] - base[2 * p];
    const dy = tuned[2 * p + 1] - base[2 * p + 1];
    for (let s = 0; s < twist.samples; s += 1) {
      const t = (s + 0.5) / twist.samples;
      const gx = (base[2 * p] + dx * t) / hx;
      const gy = (base[2 * p + 1] + dy * t) / hy;
      for (let j = Math.max(0, Math.floor(gy) - r); j <= Math.min(ny - 1, Math.ceil(gy) + r); j += 1) {
        for (let i = Math.max(0, Math.floor(gx) - r); i <= Math.min(nx - 1, Math.ceil(gx) + r); i += 1) {
          const k = Math.exp(-0.5 * (((i - gx) ** 2 + (j - gy) ** 2) / sigma ** 2));
          w[j * nx + i] += k;
          vx[j * nx + i] += k * dx;
          vy[j * nx + i] += k * dy;
        }
      }
    }
  }
  let wmax = 0;
  for (const v of w) wmax = Math.max(wmax, v);
  const supported = (i) => w[i] >= twist.support * wmax;
  const fx = new Float64Array(nx * ny);
  const fy = new Float64Array(nx * ny);
  for (let i = 0; i < nx * ny; i += 1) if (supported(i)) { fx[i] = vx[i] / w[i]; fy[i] = vy[i] / w[i]; }
  const curl = new Float64Array(nx * ny);
  const magnitudes = [];
  for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const i0 = Math.max(0, i - 1); const i1 = Math.min(nx - 1, i + 1);
    const j0 = Math.max(0, j - 1); const j1 = Math.min(ny - 1, j + 1);
    const c = (fy[j * nx + i1] - fy[j * nx + i0]) / ((i1 - i0) * hx) - (fx[j1 * nx + i] - fx[j0 * nx + i]) / ((j1 - j0) * hy);
    curl[j * nx + i] = c;
    if (supported(j * nx + i)) magnitudes.push(Math.abs(c));
  }
  return { curl, nx, ny, hx, hy, p95: quantile(magnitudes, 0.95) };
}

/* The bilinear curl at a frame point; zero outside the grid. */
export function sampleCurl(flow, x, y) {
  const gx = x / flow.hx;
  const gy = y / flow.hy;
  if (!(gx >= 0 && gx <= flow.nx - 1 && gy >= 0 && gy <= flow.ny - 1)) return 0;
  const i = Math.min(Math.floor(gx), flow.nx - 2);
  const j = Math.min(Math.floor(gy), flow.ny - 2);
  const fx = gx - i;
  const fy = gy - j;
  const at = (a, b) => flow.curl[b * flow.nx + a];
  return lerp(lerp(at(i, j), at(i + 1, j), fx), lerp(at(i, j + 1), at(i + 1, j + 1), fx), fy);
}

/* Every measured input of the frame, one value per pair, and the measured ranges the legend states. */
export function buildBox(data, encoding) {
  const { schema, positions, attrs, numbers } = data;
  if (schema.counts.base !== schema.counts.tuned) throw new Error('the base and tuned sets differ in size, so they do not pair');
  const [, firstBase, firstTuned, firstCk] = setOffsets(schema);
  const n = schema.counts.base;
  const { frame } = encoding;
  const rules = Object.fromEntries(encoding.mappings.map((m) => [m.key, m.rule]));
  const lo = frame.axes.map(() => Infinity);
  const hi = frame.axes.map(() => -Infinity);
  const mean = [0, 0, 0];
  for (let i = 0; i < schema.N; i += 1) {
    frame.axes.forEach((a, k) => {
      lo[k] = Math.min(lo[k], positions[3 * i + a]);
      hi[k] = Math.max(hi[k], positions[3 * i + a]);
    });
    for (let a = 0; a < 3; a += 1) mean[a] += positions[3 * i + a] / schema.N;
  }
  const spread = [0, 0, 0];
  for (let i = 0; i < schema.N; i += 1) for (let a = 0; a < 3; a += 1) spread[a] += (positions[3 * i + a] - mean[a]) ** 2;
  const kept = frame.axes.reduce((s, a) => s + spread[a], 0) / (spread[0] + spread[1] + spread[2]);
  const from = lo.map((v, k) => v - frame.pad * (hi[k] - lo[k]));
  const to = hi.map((v, k) => v + frame.pad * (hi[k] - lo[k]));
  const size = [frame.width, frame.height];
  const place = (i, k) => ((positions[3 * i + frame.axes[k]] - from[k]) / (to[k] - from[k])) * size[k];
  const base = new Float64Array(2 * n);
  const tuned = new Float64Array(2 * n);
  const feeling = new Uint8Array(n);
  const judgeChange = new Float64Array(n);
  const distance = new Float64Array(n);
  const { judge_byte_none: none, judge_byte_max: byteMax, judge_max: judgeMax } = encoding.scale;
  for (let p = 0; p < n; p += 1) {
    const b = firstBase + p;
    const t = firstTuned + p;
    if (attrs.item[b] !== attrs.item[t]) throw new Error(`pair ${p}: the base and tuned lines answer different items`);
    for (let k = 0; k < 2; k += 1) {
      base[2 * p + k] = place(b, k);
      tuned[2 * p + k] = place(t, k);
    }
    feeling[p] = attrs.feeling[b];
    judgeChange[p] = attrs.judge[b] === none || attrs.judge[t] === none ? 0 : ((attrs.judge[t] - attrs.judge[b]) / byteMax) * judgeMax;
    distance[p] = Math.hypot(positions[3 * t] - positions[3 * b], positions[3 * t + 1] - positions[3 * b + 1], positions[3 * t + 2] - positions[3 * b + 2]);
  }
  const spreadBase = spreadByItem(positions, attrs.item, firstBase, n);
  const spreadTuned = spreadByItem(positions, attrs.item, firstTuned, n);
  const allSpread = [...spreadBase.values(), ...spreadTuned.values()];
  const spreadRange = [quantile(allSpread, 0.05), quantile(allSpread, 0.95)];
  const distRange = [quantile(distance, 0.05), quantile(distance, 0.95)];
  const turbulence = rules.turbulence.to;
  const turbOf = (s) => lerp(turbulence[0], turbulence[1], clamp01((Math.log(s) - Math.log(spreadRange[0])) / (Math.log(spreadRange[1]) - Math.log(spreadRange[0]))));
  const ampBase = new Float64Array(n);
  const ampTuned = new Float64Array(n);
  const launch = new Float64Array(n);
  const spin = new Float64Array(n);
  const life = new Float64Array(n);
  const span = new Float64Array(n);
  for (let p = 0; p < n; p += 1) {
    ampBase[p] = turbOf(spreadBase.get(attrs.item[firstBase + p]));
    ampTuned[p] = turbOf(spreadTuned.get(attrs.item[firstTuned + p]));
    launch[p] = lerp(rules.velocity.to[0], rules.velocity.to[1], clamp01((distance[p] - distRange[0]) / (distRange[1] - distRange[0])));
    spin[p] = (rules.spin.turns_per_second_at_4 * judgeChange[p]) / rules.spin.input[1];
    life[p] = rules.life.seconds[attrs.strength[firstBase + p]];
    span[p] = Math.hypot(tuned[2 * p] - base[2 * p], tuned[2 * p + 1] - base[2 * p + 1]);
  }
  const pace = paceTable(positions, schema, firstCk);
  const flow = flowGrid(base, tuned, n, frame, rules.twist);
  const steps = numbers.loss.steps.value;
  const values = numbers.loss.values.value;
  const loss = { rows: steps.map((step, k) => ({ step, loss: values[k] })), highest: numbers.loss.highest.value, lowest: numbers.loss.lowest.value };
  return {
    n, base, tuned, feeling, judgeChange, distance, span, ampBase, ampTuned, launch, spin, life, pace, flow, loss, rules,
    ranges: { kept, spread: spreadRange, distance: distRange, curl: flow.p95, loss: [loss.highest, loss.lowest], pace1: pace.pace[1], step1: pace.steps[1], map: { from, to } },
  };
}

/* The training step the clock shows at t seconds: held at the first step, then run through to the last, then again. */
export function clockStep(clock, t, lastStep) {
  const loop = clock.hold + clock.run;
  const u = ((t % loop) + loop) % loop;
  return u < clock.hold ? 0 : (lastStep * (u - clock.hold)) / clock.run;
}

export function paceAt(table, step) {
  const { steps, pace } = table;
  if (step <= steps[0]) return pace[0];
  for (let k = 0; k < steps.length - 1; k += 1) {
    if (step <= steps[k + 1]) return lerp(pace[k], pace[k + 1], (step - steps[k]) / (steps[k + 1] - steps[k]));
  }
  return pace[pace.length - 1];
}

/* The logged loss at a step, linear between logged steps; before the first logged step, the first value. */
export function lossAt(loss, step) {
  const rows = loss.rows;
  if (step <= rows[0].step) return rows[0].loss;
  for (let k = 0; k < rows.length - 1; k += 1) {
    if (step <= rows[k + 1].step) return lerp(rows[k].loss, rows[k + 1].loss, (step - rows[k].step) / (rows[k + 1].step - rows[k].step));
  }
  return rows[rows.length - 1].loss;
}

/* Fade time and tail length for a loss: the highest loss decays fastest. */
export function decayAt(box, value) {
  const { fade, tail } = box.rules.decay;
  const u = clamp01((box.loss.highest - value) / (box.loss.highest - box.loss.lowest));
  return { fade: lerp(fade[0], fade[1], u), tail: lerp(tail[0], tail[1], u) };
}

/* The decoration swirl: a seeded, divergence-free sum of travelling waves in the plane, the same modes on the CPU and the GPU. */
export function swirlModes(seed, count) {
  const rand = seededRandom(seed);
  const scale = 1 / Math.sqrt(count / 2);
  return Array.from({ length: count }, () => {
    const a = 2 * Math.PI * rand();
    const freq = 0.3 + 0.5 * rand();
    const kx = freq * Math.cos(a);
    const ky = freq * Math.sin(a);
    const phase = 2 * Math.PI * rand();
    const rate = 0.2 + 0.4 * rand();
    return { kx, ky, phase, rate, ax: (scale * ky) / freq, ay: (-scale * kx) / freq };
  });
}

/* The constants of one step, from encoding.json and the measured curl. */
export function stepConstants(encoding, box) {
  const omega = (2 * Math.PI) / encoding.physics.spring_period;
  return {
    dt: 1 / encoding.physics.steps_per_second,
    k: omega * omega,
    c: 2 * encoding.physics.damping * omega,
    width: encoding.frame.width,
    height: encoding.frame.height,
    restitution: encoding.frame.restitution,
    twist: box.rules.twist.to,
    logP95: Math.log1p(box.flow.p95),
  };
}

/* Each spark's start: at its pair's base line, at rest, at a seeded age in its life, with a seeded launch turn and speed factor.
   motion holds x, y, vx, vy and life holds age, angle, turn, boost, four floats per spark. */
export function initialState(box, sparks, seed, perPair) {
  const m = box.n * perPair;
  const motion = new Float32Array(4 * m);
  const life = new Float32Array(4 * m);
  const rand = seededRandom(seed ^ 0x9e3779b9);
  for (let s = 0; s < m; s += 1) {
    const p = Math.floor(s / perPair);
    motion[4 * s] = box.base[2 * p];
    motion[4 * s + 1] = box.base[2 * p + 1];
    life[4 * s] = rand() * box.life[p];
    life[4 * s + 1] = 2 * Math.PI * rand();
    life[4 * s + 2] = sparks.jitter_angle * (2 * rand() - 1);
    life[4 * s + 3] = 1 + sparks.jitter_speed * (2 * rand() - 1);
  }
  return { count: m, perPair, motion, life };
}

/* One step of every spark in state, in place, at time t and the given pace: the reference the GPU kernel mirrors. */
export function stepState(box, constants, modes, state, t, pace) {
  const { dt, k, c, width: W, height: H, restitution: e, twist, logP95 } = constants;
  const { motion, life, perPair } = state;
  for (let s = 0; s < state.count; s += 1) {
    const p = Math.floor(s / perPair);
    const bx = box.base[2 * p]; const by = box.base[2 * p + 1];
    const ux = box.tuned[2 * p]; const uy = box.tuned[2 * p + 1];
    let x = motion[4 * s]; let y = motion[4 * s + 1];
    let vx = motion[4 * s + 2]; let vy = motion[4 * s + 3];
    const span = box.span[p];
    const progress = span > 0 ? clamp01(1 - Math.hypot(x - ux, y - uy) / span) : 1;
    const amp = lerp(box.ampBase[p], box.ampTuned[p], progress);
    let sx = 0;
    let sy = 0;
    for (const mode of modes) {
      const v = Math.sin(mode.kx * x + mode.ky * y + mode.rate * t + mode.phase);
      sx += v * mode.ax;
      sy += v * mode.ay;
    }
    const nvx = vx + (-k * (x - lerp(bx, ux, pace)) - c * vx + amp * sx) * dt;
    const nvy = vy + (-k * (y - lerp(by, uy, pace)) - c * vy + amp * sy) * dt;
    vx = nvx;
    vy = nvy;
    const curl = sampleCurl(box.flow, x, y);
    const theta = Math.sign(curl) * twist * clamp01(Math.log1p(Math.abs(curl)) / logP95) * dt;
    const cos = Math.cos(theta); const sin = Math.sin(theta);
    const rx = vx * cos - vy * sin;
    vy = vx * sin + vy * cos;
    vx = rx;
    x += vx * dt; y += vy * dt;
    if (x < 0) { x = -x; vx = -e * vx; } else if (x > W) { x = 2 * W - x; vx = -e * vx; }
    if (y < 0) { y = -y; vy = -e * vy; } else if (y > H) { y = 2 * H - y; vy = -e * vy; }
    let age = life[4 * s] + dt;
    life[4 * s + 1] += 2 * Math.PI * box.spin[p] * dt;
    if (age >= box.life[p]) {
      age -= box.life[p];
      x = bx; y = by;
      const speed = span > 1e-6 ? (box.launch[p] * pace * life[4 * s + 3]) / span : 0;
      const tc = Math.cos(life[4 * s + 2]); const ts = Math.sin(life[4 * s + 2]);
      vx = ((ux - bx) * tc - (uy - by) * ts) * speed;
      vy = ((ux - bx) * ts + (uy - by) * tc) * speed;
    }
    life[4 * s] = age;
    motion[4 * s] = x; motion[4 * s + 1] = y;
    motion[4 * s + 2] = vx; motion[4 * s + 3] = vy;
  }
}
