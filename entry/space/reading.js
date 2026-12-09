/* What the page says about a point. The export gives the text; the schema gives the codes. Text goes in with
   textContent only. */

import { jumpPlayhead, settled, stepSpring } from './playhead.js';

const NONE_ITEM = 65535;

/* The run-time clause is bracketed; on the page the brackets are dropped and nothing else changes. */
export function plainClause(clause) {
  return clause.replace(/^\[/, '').replace(/\]$/, '');
}

/* Beside each judge value; the full paragraph is shown once, under its own heading. */
export const JUDGE_TAG = 'judge not validated';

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
  const clause = byte === codes.none_u8 ? null : JUDGE_TAG;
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

/* A fresh reading-intent state for the rule in encoding.json `reading_intent`. */
export function newIntent({ dwell_ms: dwellMs, release_reach: releaseReach }) {
  return { engaged: false, candidate: -1, restMs: 0, dwellMs, releaseReach };
}

/*
 * Whether the decoration should dim because a line is being read. A kept selection engages at once. A hover engages only
 * after the pointer rests within pick reach of one point for dwellMs. Nothing kept: it lets go only once the pointer is
 * off the canvas or `gap` px from the point read, more than releaseReach times that point's pick reach (`reach`),
 * so a pointer sweeping across points never switches it. input: {kept, onCanvas, over (slot within pick reach or -1), gap, reach}.
 */
export function readingIntent(state, input, dt) {
  if (input.kept) {
    state.engaged = true;
    state.candidate = -1;
    state.restMs = 0;
    return true;
  }
  if (!input.onCanvas) {
    state.engaged = false;
    state.candidate = -1;
    state.restMs = 0;
    return false;
  }
  if (input.over >= 0) {
    if (input.over === state.candidate) state.restMs += dt * 1000;
    else {
      state.candidate = input.over;
      state.restMs = 0;
    }
    if (state.restMs >= state.dwellMs) state.engaged = true;
  } else {
    state.candidate = -1;
    state.restMs = 0;
    if (state.engaged && input.gap > state.releaseReach * input.reach) state.engaged = false;
  }
  return state.engaged;
}

/* One spring per decoration layer, {x, v}, resting at 1. */
export function newLevels(keys) {
  return Object.fromEntries(keys.map((key) => [key, { x: 1, v: 0 }]));
}

/* Spring every level to its reading level while a line is read and back to 1 after, on the playhead's settle spring; `snap` jumps (reduced motion). */
export function stepLevels(levels, engaged, readingLevels, dt, snap) {
  for (const [key, level] of Object.entries(levels)) {
    const target = engaged ? readingLevels[key] : 1;
    if (snap) jumpPlayhead(level, target);
    else if (settled(level, target)) jumpPlayhead(level, target);
    else stepSpring(level, target, dt);
  }
}
