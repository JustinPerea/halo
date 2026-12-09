/* What the page says about a point. The export gives the text; the schema gives the codes. Text goes in with
   textContent only. */

const NONE_ITEM = 65535;

/* The run-time clause is bracketed; on the page the brackets are dropped and nothing else changes. */
export function plainClause(clause) {
  return clause.replace(/^\[/, '').replace(/\]$/, '');
}

export function offsetsOf(schema) {
  const starts = [];
  let at = 0;
  for (const set of schema.codes.set) {
    starts.push(at);
    at += schema.counts[set];
  }
  return starts;
}

export function setOf(offsets, i) {
  let s = 0;
  while (s + 1 < offsets.length && i >= offsets[s + 1]) s += 1;
  return s;
}

/* The line's own text; null for a training row when the build holds that text back. */
export function textOf(data, offsets, i) {
  const s = setOf(offsets, i);
  const local = i - offsets[s];
  if (s === 0) return data.texts.train ? data.texts.train[local] : null;
  if (s === 3) return data.texts.checkpoints[local];
  return data.texts.eval[i - offsets[1]];
}

function sourceOf(data, offsets, i) {
  const { codes } = data.schema;
  const s = setOf(offsets, i);
  const seed = data.numbers.lines_seed.display;
  const item = data.attrs.item[i];
  const label = item === NONE_ITEM ? '' : `, item ${data.ids.items[item]}`;
  if (s === 0) return `training row ${i - offsets[0]}`;
  if (s === 3) return `checkpoint step ${codes.steps[data.attrs.step[i]]}${label}`;
  return `${codes.set[s]} seed ${seed}${label}`;
}

export function describe(data, offsets, i) {
  const { codes } = data.schema;
  const { judge_byte_max: top, judge_max: max } = data.encoding.scale;
  const s = setOf(offsets, i);
  const source = sourceOf(data, offsets, i);
  const feeling = codes.feeling[data.attrs.feeling[i]];
  const strength = codes.strength[data.attrs.strength[i]];
  const byte = data.attrs.judge[i];
  const text = textOf(data, offsets, i);
  const held = text === null;
  const judge = byte === codes.none_u8 || byte === undefined
    ? (s === 0 ? 'This training row has no judge value.' : 'This line has no judge value.')
    : `Judge value ${((byte / top) * max).toFixed(2)} of ${max}.`;
  const clause = byte === codes.none_u8 ? null : plainClause(data.schema.judge.status);
  const shownText = held ? "This training row's text is held until the dataset is public." : text;
  const detail = `Feeling ${feeling}. Asked strength ${strength}.`;
  const sentence = `${source}. ${detail} ${judge} ${shownText}`;
  return { source, text: shownText, held, detail, judge, clause, sentence };
}

export const PROMPT = 'Hover a point, or use the arrow keys, to read its line.';

/* els: the five reading elements. A null reading restores the prompt. */
export function showReading(els, reading) {
  els.meta.textContent = reading ? reading.source : PROMPT;
  els.text.textContent = reading ? reading.text : '';
  els.detail.textContent = reading ? reading.detail : '';
  els.judge.textContent = reading ? reading.judge : '';
  els.clause.textContent = reading && reading.clause ? reading.clause : '';
}

export function readingText(els) {
  return [els.meta, els.text, els.detail, els.judge, els.clause].map((e) => e.textContent).filter(Boolean).join('\n');
}
