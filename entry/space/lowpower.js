/* Telling a machine that draws in software, or too slowly to carry the decoration, from one that does not. No three import. */

const SOFTWARE = /swiftshader|llvmpipe|softpipe|software|basic render driver/i;

/* True when a renderer or adapter description names a software renderer. */
export function isSoftwareRenderer(description) {
  return SOFTWARE.test(String(description ?? ''));
}

/*
 * A sustained slow frame rate: `windows` consecutive windows of `windowSeconds` each whose median frame interval is longer
 * than 1 / `floor` seconds. The median keeps a few long stalls (a blocking script, a shader compile) in an otherwise smooth
 * window from counting as slow drawing. Only visible frames count, and a hidden tab restarts the count.
 */
export function newFrameWatch({ fps_floor: floor, window_seconds: windowSeconds, windows }) {
  const limit = 1000 / floor;
  const state = { start: null, last: null, gaps: [], slow: 0 };
  const restart = () => Object.assign(state, { start: null, last: null, gaps: [], slow: 0 });
  return {
    reset: restart,
    /* Feed one drawn frame's timestamp (ms). Returns true once the slow rate has been sustained. */
    frame(now, visible) {
      if (!visible) {
        restart();
        return false;
      }
      if (state.start === null) {
        Object.assign(state, { start: now, last: now, gaps: [] });
        return false;
      }
      state.gaps.push(now - state.last);
      state.last = now;
      if (now - state.start < windowSeconds * 1000) return false;
      const sorted = state.gaps.sort((a, b) => a - b);
      const median = sorted[Math.floor((sorted.length - 1) / 2)];
      state.slow = median > limit ? state.slow + 1 : 0;
      Object.assign(state, { start: now, gaps: [] });
      return state.slow >= windows;
    },
  };
}
