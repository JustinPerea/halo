/* What the training steps moved, read from the measured positions. No three import, so node can load it. */

/* The distance between the mean positions of the moving lines at consecutive steps; `start` is the first line's index in `positions`. */
export function stepMovement(positions, start, lines, steps) {
  const means = [];
  for (let s = 0; s < steps; s += 1) {
    const m = [0, 0, 0];
    for (let j = 0; j < lines; j += 1) for (let k = 0; k < 3; k += 1) m[k] += positions[3 * (start + s * lines + j) + k] / lines;
    means.push(m);
  }
  return means.slice(1).map((m, s) => Math.hypot(m[0] - means[s][0], m[1] - means[s][1], m[2] - means[s][2]));
}

/* Each step's movement over the largest one: 1 where the lines moved most, in (0, 1] everywhere. */
export function waveLight(moved) {
  const top = Math.max(...moved);
  return moved.map((distance) => distance / top);
}

/* The point midway between the lines' mean positions at the two steps they moved furthest apart. */
export function peakRegion(positions, start, lines, steps) {
  const moved = stepMovement(positions, start, lines, steps);
  const s = moved.indexOf(Math.max(...moved));
  const centre = [0, 0, 0];
  for (const at of [s, s + 1]) {
    for (let j = 0; j < lines; j += 1) for (let k = 0; k < 3; k += 1) centre[k] += positions[3 * (start + at * lines + j) + k] / (2 * lines);
  }
  return centre;
}
