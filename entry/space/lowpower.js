/* Telling a machine that draws in software, or too slowly to carry the decoration, from one that does not. No three import. */

const SOFTWARE = /swiftshader|llvmpipe|softpipe|software|basic render driver/i;

/* True when a renderer or adapter description names a software renderer. */
export function isSoftwareRenderer(description) {
  return SOFTWARE.test(String(description ?? ''));
}

/*
 * A sustained slow frame rate: `windows` consecutive windows of `windowSeconds` each under `floor` frames per second.
 * Only visible, live frames count, and a hidden tab or a gap between frames restarts the window.
 */
export function newFrameWatch({ fps_floor: floor, window_seconds: windowSeconds, windows }) {
  const state = { start: null, frames: 0, slow: 0 };
  const restart = () => Object.assign(state, { start: null, frames: 0, slow: 0 });
  return {
    reset: restart,
    /* Feed one drawn frame's timestamp (ms). Returns true once the slow rate has been sustained. */
    frame(now, visible) {
      if (!visible) {
        restart();
        return false;
      }
      if (state.start === null) {
        Object.assign(state, { start: now, frames: 0 });
        return false;
      }
      state.frames += 1;
      const seconds = (now - state.start) / 1000;
      if (seconds < windowSeconds) return false;
      const slow = state.frames / seconds < floor;
      state.slow = slow ? state.slow + 1 : 0;
      Object.assign(state, { start: now, frames: 0 });
      return state.slow >= windows;
    },
  };
}
