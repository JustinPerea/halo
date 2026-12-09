/* The step playhead: a critically damped spring, closed form, bounce 0, so it never passes a measured step. No three import. */

export const SPRING_DURATION = 0.5; // seconds, motion:apple.spring-defaults spring(duration: 0.5, bounce: 0)

/* Advance state {x, v} toward target by dt seconds. Critically damped, angular frequency 2 pi / duration. */
export function stepSpring(state, target, dt, duration = SPRING_DURATION) {
  const w = (2 * Math.PI) / duration;
  const x = state.x - target;
  const v = state.v;
  const e = Math.exp(-w * dt);
  state.x = target + (x + (v + w * x) * dt) * e;
  state.v = (v - (v + w * x) * w * dt) * e;
}

/* One frame of the playhead: spring toward the target, then keep it inside 0..max (velocity zeroed at a wall). */
export function advancePlayhead(state, target, dt, max, duration = SPRING_DURATION) {
  stepSpring(state, target, dt, duration);
  if (state.x < 0) { state.x = 0; state.v = 0; }
  if (state.x > max) { state.x = max; state.v = 0; }
  return state;
}

export function jumpPlayhead(state, target) {
  state.x = target;
  state.v = 0;
  return state;
}

/* True once the playhead is on the target to a thousandth of a step and has stopped. */
export function settled(state, target) {
  return Math.abs(state.x - target) < 1e-3 && Math.abs(state.v) < 1e-3;
}
