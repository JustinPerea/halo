/* The mapping table beside the frame: one row per mapping in encoding.json, its measured range from the box, and the
   judge's status under Spin from numbers.json. Text goes in with textContent only. */

const fmt = (v, d = 2) => v.toFixed(d);
const count = (v) => v.toLocaleString('en-US');

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function swatches(palette) {
  const root = el('div', undefined, 'swatches');
  for (const f of palette.feelings.filter((x) => x.code !== 'none')) {
    const item = el('span');
    const dot = el('i');
    dot.style.background = f.hex;
    item.append(dot, f.code);
    root.append(item);
  }
  return root;
}

/* The measured range each mapping states, from the box and the rule's targets. */
function rangeOf(key, box, encoding, schema, palette) {
  const r = box.ranges;
  const rule = box.rules[key];
  const { frame, clock, sparks } = encoding;
  const steps = schema.codes.steps;
  switch (key) {
    case 'particle': return `${count(box.n)} pairs; each throws ${sparks.per_pair} sparks, ${count(box.n * sparks.per_pair)} in all (the ${sparks.per_pair} is decoration)`;
    case 'frame': return `${fmt(100 * r.kept, 1)}% of the map's spread, widened ${fmt(100 * frame.pad, 0)}% each side, to ${frame.width} × ${frame.height} units; walls bounce (restitution ${frame.restitution}, a constant)`;
    case 'clock': return `${clock.hold} s at step ${steps[0]}, then ${steps[0]} → ${steps[steps.length - 1]} in ${clock.run} s`;
    case 'motion': return `pace 0 at step ${steps[0]}, ${fmt(r.pace1)} by step ${r.step1}`;
    case 'velocity': return `${fmt(r.distance[0])}–${fmt(r.distance[1])} (p5–p95) → ${rule.to[0]}–${rule.to[1]} ${rule.unit}`;
    case 'colour': return swatches(palette);
    case 'turbulence': return `${fmt(r.spread[0], 3)}–${fmt(r.spread[1])} (p5–p95, log) → ${rule.to[0]}–${rule.to[1]} ${rule.unit}`;
    case 'spin': return `−${Math.abs(rule.input[0])} → +${rule.input[1]} = −${rule.turns_per_second_at_4} → +${rule.turns_per_second_at_4} turns/s; anticlockwise = stronger`;
    case 'twist': return `|curl| 0–${fmt(r.curl)} (p95, log) → 0–${rule.to} ${rule.unit}`;
    case 'life': return schema.codes.strength.slice(1).map((name, k) => `${name} ${rule.seconds[k + 1]} s`).join(', ');
    case 'decay': return `${fmt(r.loss[0])} → ${fmt(r.loss[1])} = fade ${rule.fade[0]} → ${rule.fade[1]} ${rule.unit}, tail ${rule.tail[0]} → ${rule.tail[1]} ${rule.unit}`;
    default: throw new Error(`no range for mapping ${key}`);
  }
}

function row(body, cells, className) {
  const tr = el('tr', undefined, className);
  for (const value of cells) {
    const td = el('td');
    if (value instanceof Node) td.append(value);
    else td.textContent = value;
    tr.append(td);
  }
  body.append(tr);
}

export function renderLegend(body, decorationEl, box, data) {
  const { encoding, schema, palette, numbers } = data;
  for (const mapping of encoding.mappings) {
    row(body, [mapping.label, mapping.driven_by, rangeOf(mapping.key, box, encoding, schema, palette)]);
    if (mapping.key === 'spin') row(body, ['', el('span', numbers.judge.tag, 'tag'), numbers.judge.note], 'judge');
  }
  decorationEl.textContent = `${encoding.legend.decoration} On a screen that draws slowly, or with reduced motion, the page draws one spark per pair, with no tails or glow.`;
}
