/* The opening camera: keyframes around the framed centre, followed by springs, ending on the reading pose. No three import. */

const RESPONSE_TRAVEL = 1.2; // seconds
const DAMPING_RATIO_TRAVEL = 0.92;
const RESPONSE_SETTLE = 0.5;
const DAMPING_RATIO_SETTLE = 1;

/* Mass 1, k = (2 pi / response)^2 and c = 2 zeta sqrt(k): motion:spring.token-shape.apple-swiftui, response and damping ratio; the settle values are the playhead's, motion:apple.spring-defaults. */
const constants = (response, ratio) => {
  const stiffness = ((2 * Math.PI) / response) ** 2;
  return { stiffness, damping: 2 * ratio * Math.sqrt(stiffness) };
};
export const TRAVEL = constants(RESPONSE_TRAVEL, DAMPING_RATIO_TRAVEL);
export const SETTLE = constants(RESPONSE_SETTLE, DAMPING_RATIO_SETTLE);

export const STEP_PLAY_FROM = 3; // seconds
export const STEP_DWELL = 0.35;
export const TRAVEL_UNTIL = 9;
export const OPENING_SECONDS = 12;
const SNAP_WITHIN = 1e-6;

const SUBSTEP = 1 / 240; // seconds

/* Semi-implicit, taken in substeps of at most SUBSTEP so the path in simulated time does not depend on the frame rate: one coarse step of a critically damped spring decays more slowly than the spring does. */
export function stepSpring2(state, target, dt, stiffness, damping) {
  const n = Math.max(1, Math.ceil(dt / SUBSTEP));
  const h = dt / n;
  for (let i = 0; i < n; i += 1) {
    state.v += (stiffness * (target - state.x) - damping * state.v) * h;
    state.x += state.v * h;
  }
  return state;
}

const lerp3 = (a, b, f) => a.map((value, k) => value + (b[k] - value) * f);

/* The camera's position and look-at point at time t, linear between the keyframes and held at the last one. */
export function openingPose(t, keys) {
  if (t <= keys[0].t) return { position: [...keys[0].position], target: [...keys[0].target] };
  for (let i = 1; i < keys.length; i += 1) {
    if (t <= keys[i].t) {
      const f = (t - keys[i - 1].t) / (keys[i].t - keys[i - 1].t);
      return { position: lerp3(keys[i - 1].position, keys[i].position, f), target: lerp3(keys[i - 1].target, keys[i].target, f) };
    }
  }
  const last = keys[keys.length - 1];
  return { position: [...last.position], target: [...last.target] };
}

const add = (a, b, scale = 1) => a.map((value, k) => value + scale * b[k]);
const aboutY = (v, angle) => [v[0] * Math.cos(angle) + v[2] * Math.sin(angle), v[1], -v[0] * Math.sin(angle) + v[2] * Math.cos(angle)];

/*
 * The keyframe list from the framed view: the far oblique approach, an arc past `hot` (where the checkpoint lines
 * moved most), and the settle onto `reading`, the pose frameCamera gives. `direction` is the unit vector from the centre to the reading camera.
 */
export function openingKeys({ centre, distance, direction, hot, reading }) {
  const far = add(centre, aboutY(direction, 1.1), 2.1 * distance);
  const arcAround = (angle, pull) => add(add(hot, aboutY(direction, angle), pull * distance), [0, 0.12 * distance, 0]);
  const arc = [1.0, 0.35, -0.3, -0.8].map((angle, i) => ({ t: 3 + 2 * i, position: arcAround(angle, 0.6 - 0.05 * i), target: lerp3(centre, hot, i === 0 || i === 3 ? 0.25 : 0.8) }));
  return [
    { t: 0, position: far, target: [...centre] },
    ...arc,
    { t: TRAVEL_UNTIL + 0.5, position: add(centre, aboutY(direction, -0.3), 1.3 * distance), target: [...centre] },
    { t: OPENING_SECONDS, position: [...reading.position], target: [...reading.target] },
  ];
}

/* The step the opening wants shown at time t: the first step until the arc begins, one step per dwell, then the last. */
export function openingStepAt(t, lastStep) {
  if (t < STEP_PLAY_FROM) return 0;
  return Math.min(lastStep, Math.floor((t - STEP_PLAY_FROM) / STEP_DWELL));
}

/* The reading pose once the spring is within a millionth of it (of `scale`, the framed distance), else null: the camera then takes the pose itself, as jumpPlayhead does. */
export function endPose(follow, reading, scale = 1) {
  const gap = Math.max(...follow.axes.map((axis, k) => Math.abs(axis.x - [...reading.position, ...reading.target][k])));
  return gap < SNAP_WITHIN * scale ? reading : null;
}

/* One opening run: step(dt) returns the pose to draw; interrupt() retargets to the reading pose on the settle spring; `active` goes false once it lands. */
export function createOpening(keys, reading, scale = 1) {
  const first = openingPose(0, keys);
  const follow = { axes: [...first.position, ...first.target].map((x) => ({ x, v: 0 })) };
  const run = { t: 0, active: true, interrupted: false, follow };
  const pose = () => ({ position: follow.axes.slice(0, 3).map((a) => a.x), target: follow.axes.slice(3).map((a) => a.x) });
  return {
    get active() { return run.active; },
    get t() { return run.t; },
    get interrupted() { return run.interrupted; },
    interrupt() { run.interrupted = true; },
    pose,
    step(dt) {
      if (!run.active) return reading;
      if (!run.interrupted) run.t += dt;
      const want = run.interrupted ? reading : openingPose(run.t, keys);
      const spring = run.interrupted || run.t >= TRAVEL_UNTIL ? SETTLE : TRAVEL;
      const goal = [...want.position, ...want.target];
      follow.axes.forEach((axis, k) => stepSpring2(axis, goal[k], dt, spring.stiffness, spring.damping));
      if (run.interrupted || run.t >= OPENING_SECONDS) {
        const landed = endPose(follow, reading, scale);
        if (landed) {
          run.active = false;
          return landed;
        }
      }
      return pose();
    },
  };
}
