/* The side-panel legend, rendered from encoding.json and palette.json. Text goes in with textContent only. */

const SVG = 'http://www.w3.org/2000/svg';

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function swatch(shape, radius, color, alpha) {
  const size = 24;
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('width', String(size));
  svg.setAttribute('height', String(size));
  svg.setAttribute('viewBox', `0 0 ${size} ${size}`);
  svg.setAttribute('aria-hidden', 'true');
  const c = size / 2;
  let mark;
  if (shape === 'diamond') {
    mark = document.createElementNS(SVG, 'polygon');
    mark.setAttribute('points', `${c},${c - radius} ${c + radius},${c} ${c},${c + radius} ${c - radius},${c}`);
    mark.setAttribute('fill', color);
  } else {
    mark = document.createElementNS(SVG, 'circle');
    mark.setAttribute('cx', String(c));
    mark.setAttribute('cy', String(c));
    mark.setAttribute('r', String(shape === 'ring' ? radius - 0.75 : radius));
    mark.setAttribute('fill', shape === 'ring' ? 'none' : color);
    if (shape === 'ring') {
      mark.setAttribute('stroke', color);
      mark.setAttribute('stroke-width', '1.5');
    }
  }
  if (alpha !== undefined) mark.setAttribute('opacity', String(alpha));
  svg.appendChild(mark);
  return svg;
}

function row(icon, label) {
  const item = el('li');
  item.appendChild(icon);
  item.appendChild(el('span', label));
  return item;
}

export function renderLegend(root, encoding, palette, schema) {
  const rules = Object.fromEntries(encoding.channels.map((c) => [c.attribute, c.rule]));
  const { judge_max: max, judge_byte_max: top } = encoding.scale;
  const judgeOf = (byte) => ((byte / top) * max).toFixed(0);

  root.appendChild(el('h2', 'Feeling'));
  const feelings = el('ul', undefined, 'swatches');
  for (const f of palette.feelings) feelings.appendChild(row(swatch('disc', 6, f.hex), f.code === 'none' ? 'no feeling' : f.code));
  root.appendChild(feelings);
  root.appendChild(el('p', encoding.legend.hue, 'note'));

  root.appendChild(el('h2', 'Set'));
  const sets = el('ul', undefined, 'sets');
  const labels = { train: 'training row', base: 'base model line', tuned: 'tuned model line', checkpoint: 'checkpoint line' };
  for (const set of encoding.sets) {
    const radius = set === 'train' ? 3 : 6;
    sets.appendChild(row(swatch(rules.shape.values[set], radius, palette.text, rules.alpha.values[set]), labels[set]));
  }
  root.appendChild(sets);
  root.appendChild(el('p', encoding.legend.shape, 'note'));

  root.appendChild(el('h2', 'Size'));
  const sizes = el('ul', undefined, 'sizes');
  const low = rules.size.px_at_judge_0;
  const high = rules.size.px_at_judge_4;
  sizes.appendChild(row(swatch('disc', low / 2, palette.text), `judge ${judgeOf(0)}`));
  sizes.appendChild(row(swatch('disc', high / 2, palette.text), `judge ${judgeOf(top)}`));
  root.appendChild(sizes);
  root.appendChild(el('p', encoding.legend.size, 'note'));

  root.appendChild(el('h2', 'Drift'));
  root.appendChild(el('p', encoding.legend.drift, 'note'));
  root.appendChild(el('h2', 'Position'));
  root.appendChild(el('p', encoding.legend.position, 'note'));

  root.appendChild(el('h2', 'Decoration'));
  root.appendChild(el('p', encoding.legend.decoration, 'note'));
  const decoration = el('ul', undefined, 'decoration');
  for (const entry of encoding.decoration) decoration.appendChild(el('li', `${entry.label}. ${entry.shows}`));
  root.appendChild(decoration);
}
