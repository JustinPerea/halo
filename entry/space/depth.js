/* Light falloff with distance from the camera, shared by every decoration material. Data points are not dimmed by it. */
import { float, rangeFogFactor, uniform } from './vendor/three/three.tsl.js';

const NEAR_RADII = 1; // light is full this many radii in front of the framed centre
const FAR_RADII = 3; // and is gone this many radii behind it

export function buildDepth() {
  const near = uniform(0);
  const far = uniform(1);
  return {
    /* One minus the range factor: a multiplier on emitted light, since a fog that mixed toward a colour would add that colour under additive blending. */
    light: () => float(1).sub(rangeFogFactor(near, far)),
    /* `distance` is from the camera to the framed centre, `radius` the points' reach about it. */
    frame(distance, radius) {
      near.value = distance - NEAR_RADII * radius;
      far.value = distance + FAR_RADII * radius;
    },
  };
}
