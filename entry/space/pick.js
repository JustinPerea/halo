/* Screen-space picking on the CPU, against the exact arrays the GPU draws. No three import: m is a column-major
   16-number view-projection matrix, attrs holds position (3 per slot), size (px) and pickable (0 or 1). */

const MIN_REACH = 8;
const CONE_COS = Math.SQRT1_2; // a neighbour lies within 45 degrees of the arrow
const SAME_SPOT = 0.5; // px; a point drawn on top of the selected one is not a step

export function projectPoint(m, positions, i, width, height) {
  const x = positions[3 * i];
  const y = positions[3 * i + 1];
  const z = positions[3 * i + 2];
  const w = m[3] * x + m[7] * y + m[11] * z + m[15];
  if (w <= 0) return null;
  return {
    x: ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * width,
    y: (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5)) * height,
    w,
  };
}

export function reachOf(size) {
  return Math.max(MIN_REACH, size / 2 + 4);
}

/* The pickable slot nearest the pointer within its reach, front-most on a tie; -1 when none. */
export function pick(m, attrs, width, height, mx, my) {
  let best = -1;
  let bestScore = Infinity;
  for (let i = 0; i < attrs.pickable.length; i += 1) {
    if (!attrs.pickable[i]) continue;
    const at = projectPoint(m, attrs.position, i, width, height);
    if (!at) continue;
    const reach = reachOf(attrs.size[i]);
    const d2 = (at.x - mx) ** 2 + (at.y - my) ** 2;
    if (d2 > reach * reach) continue;
    const score = d2 + 1e-3 * at.w;
    if (score < bestScore) {
      bestScore = score;
      best = i;
    }
  }
  return best;
}

export const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

/* The nearest pickable slot on screen whose direction from `from` lies within 45 degrees of dir ([dx, dy], screen
   y down). With nothing selected (from < 0) it is the pickable slot nearest the canvas centre. -1 when none. */
export function neighbour(m, attrs, width, height, from, dir) {
  const origin = from >= 0 ? projectPoint(m, attrs.position, from, width, height) : { x: width / 2, y: height / 2 };
  if (!origin) return -1;
  let best = -1;
  let bestD2 = Infinity;
  for (let i = 0; i < attrs.pickable.length; i += 1) {
    if (!attrs.pickable[i] || i === from) continue;
    const at = projectPoint(m, attrs.position, i, width, height);
    if (!at || at.x < 0 || at.x > width || at.y < 0 || at.y > height) continue;
    const dx = at.x - origin.x;
    const dy = at.y - origin.y;
    const d2 = dx * dx + dy * dy;
    if (from >= 0) {
      if (d2 < SAME_SPOT * SAME_SPOT) continue;
      if ((dx * dir[0] + dy * dir[1]) / Math.sqrt(d2) < CONE_COS) continue;
    }
    if (d2 < bestD2) {
      bestD2 = d2;
      best = i;
    }
  }
  return best;
}
