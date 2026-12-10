/* The pair reading: the base and tuned lines of one prompt and sample, their judge values, and which pair a pointer or an
   arrow key reaches. No three import. */

export const PROMPT = 'Hover a spark, or focus the frame and use the arrow keys, to read its pair.';
export const PICK_REACH = 12; // CSS px from a spark's centre that still picks it
const PICK_VISIBLE = 0.2; // a spark fainter than this share of its full light is not picked
const ARROW_CONE = Math.cos(Math.PI / 3); // an arrow reaches pairs within 60 degrees of its direction

export const ARROWS = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

/* Each base line's sample number within its item and the item's sample count; the base set is ordered by (item, sample). */
export function sampleNumbers(data, firstBase, n) {
  const sample = new Uint16Array(n);
  const total = new Map();
  for (let p = 0; p < n; p += 1) {
    const item = data.attrs.item[firstBase + p];
    sample[p] = total.get(item) || 0;
    total.set(item, sample[p] + 1);
  }
  return { sample, of: (p) => total.get(data.attrs.item[firstBase + p]) };
}

function judgeValue(data, byte) {
  const { judge_byte_max: top, judge_max: max, judge_byte_none: none } = data.encoding.scale;
  return byte === none ? null : (byte / top) * max;
}

/* The pair's reading: where it comes from, the asked feeling and strength, both lines with their judge values, and the change. */
export function describePair(data, offsets, samples, p) {
  const { codes } = data.schema;
  const b = offsets[1] + p;
  const t = offsets[2] + p;
  const eval0 = offsets[1];
  const max = data.encoding.scale.judge_max;
  const item = data.ids.items[data.attrs.item[b]];
  const source = `Item ${item}, sample ${samples.sample[p] + 1} of ${samples.of(p)}, seed ${data.numbers.lines_seed.display}`;
  const detail = `Feeling ${codes.feeling[data.attrs.feeling[b]]}. Asked strength ${codes.strength[data.attrs.strength[b]]}.`;
  const line = (i, who) => {
    const value = judgeValue(data, data.attrs.judge[i]);
    return { who, text: data.texts.eval[i - eval0], judge: value === null ? 'No judge value.' : `Judge value ${value.toFixed(2)} of ${max}.`, value };
  };
  const base = line(b, 'Base model');
  const tuned = line(t, 'Tuned model');
  const change = base.value === null || tuned.value === null ? 'No judge change: a line has no judge value.' : `Judge change ${tuned.value - base.value >= 0 ? '+' : '−'}${Math.abs(tuned.value - base.value).toFixed(2)}, tuned minus base.`;
  const tag = base.value === null && tuned.value === null ? null : data.numbers.judge.tag;
  const sentence = `${source}. ${detail} Base model line: ${base.text} ${base.judge} Tuned model line: ${tuned.text} ${tuned.judge} ${change}`;
  return { source, detail, base, tuned, change, tag, sentence };
}

/* els: the reading elements. A null reading restores the prompt. */
export function showReading(els, r) {
  els.meta.textContent = r ? r.source : PROMPT;
  els.detail.textContent = r ? r.detail : '';
  for (const key of ['base', 'tuned']) {
    els[key].hidden = !r;
    els[`${key}Text`].textContent = r ? r[key].text : '';
    els[`${key}Judge`].textContent = r ? r[key].judge : '';
  }
  els.change.textContent = r ? r.change : '';
  els.tag.textContent = r && r.tag ? r.tag : '';
}

export function readingText(els) {
  return [els.meta, els.detail, els.baseText, els.baseJudge, els.tunedText, els.tunedJudge, els.change, els.tag].map((e) => e.textContent).filter(Boolean).join('\n');
}

/* A spark's light as a share of its full light: faded in over fadeIn after birth and out over fade before its life ends. */
export function sparkLight(age, life, fadeIn, fade) {
  return Math.min(1, age / fadeIn) * Math.min(1, Math.max(0, (life - age) / fade));
}

/* The spark nearest the pointer within PICK_REACH, among sparks lit enough to see; -1 when none. toScreen maps frame units to CSS px. */
export function nearestSpark(state, lifeOf, fadeIn, fade, toScreen, px, py) {
  let best = -1;
  let bestGap = PICK_REACH;
  for (let s = 0; s < state.count; s += 1) {
    const age = state.life[4 * s];
    if (sparkLight(age, lifeOf(Math.floor(s / state.perPair)), fadeIn, fade) < PICK_VISIBLE) continue;
    const at = toScreen(state.motion[4 * s], state.motion[4 * s + 1]);
    const gap = Math.hypot(at.x - px, at.y - py);
    if (gap <= bestGap) {
      best = s;
      bestGap = gap;
    }
  }
  return best;
}

/* The pair an arrow key reaches from pair `from`, by the screen positions of the pairs' tuned ends: within the arrow's cone,
   nearest after weighting by how far off the arrow it lies. With nothing selected, the pair nearest the centre. */
export function neighbourPair(ends, from, direction, centre) {
  let best = -1;
  let bestScore = Infinity;
  for (let q = 0; q < ends.length; q += 1) {
    if (q === from) continue;
    const dx = ends[q].x - (from < 0 ? centre.x : ends[from].x);
    const dy = ends[q].y - (from < 0 ? centre.y : ends[from].y);
    const gap = Math.hypot(dx, dy);
    if (from < 0) {
      if (gap < bestScore) { best = q; bestScore = gap; }
      continue;
    }
    if (gap === 0) continue;
    const cos = (dx * direction[0] + dy * direction[1]) / gap;
    if (cos < ARROW_CONE) continue;
    const score = gap * (1 + 2 * (1 - cos));
    if (score < bestScore) { best = q; bestScore = score; }
  }
  return best;
}
