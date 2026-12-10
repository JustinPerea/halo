/* The stated data beside the image. Every figure is a display string from numbers.json; nothing is computed or formatted here. */

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

/* The judge clause without its brackets. */
/* The base model's short name from its hub id: the repo name up to its variant, words spaced. */
export function modelName(id) {
  return id.split('/').pop().split('-Instruct')[0].replaceAll('-', ' ');
}

export function plainClause(clause) {
  return clause.replace(/^\[/, '').replace(/\]$/, '');
}

function text(figure) {
  return figure.display;
}

function definition(list, term, description) {
  list.appendChild(el('dt', term));
  list.appendChild(el('dd', description));
}

function scoreTable(n) {
  const table = el('table', undefined, 'scores');
  const head = el('tr');
  for (const label of ['', 'Base', 'Tuned']) head.appendChild(el('th', label));
  table.appendChild(head);
  const names = { eval: 'Eval items', fresh: 'Fresh items', all: 'Both' };
  for (const ns of ['eval', 'fresh', 'all']) {
    const row = el('tr');
    row.appendChild(el('th', names[ns]));
    row.appendChild(el('td', text(n.scores.base[ns].mean)));
    row.appendChild(el('td', text(n.scores.tuned[ns].mean)));
    table.appendChild(row);
  }
  return table;
}

function seedList(n) {
  const details = el('details');
  details.appendChild(el('summary', 'Scores by seed'));
  const list = el('ul', undefined, 'seeds');
  const names = { eval: 'eval', fresh: 'fresh' };
  const seeds = n.scores.base.eval.seeds;
  seeds.forEach((entry, i) => {
    for (const ns of ['eval', 'fresh']) {
      const base = n.scores.base[ns].seeds[i];
      const tuned = n.scores.tuned[ns].seeds[i];
      list.appendChild(el('li', `Seed ${text(entry.seed)}, ${names[ns]} items: base ${text(base.score)} ${text(base.interval)}, tuned ${text(tuned.score)} ${text(tuned.interval)}`));
    }
  });
  details.appendChild(list);
  return details;
}

function generalLine(row) {
  const change = `${text(row.set)}: ${text(row.base)} before tuning, ${text(row.adapter)} after`;
  if (row.drop.value) return `${text(row.set)} dropped from ${text(row.base)} to ${text(row.adapter)}. Change in each run: ${row.deltas.map(text).join(', ')}.`;
  return `${change}. No run flagged a drop.`;
}

/* The judge paragraph is shown once, here, from numbers.json (the run-time clause, which equals schema.json judge.status). */
export function renderJudgeNote(root, n) {
  root.appendChild(el('h2', 'How sure the judge is'));
  root.appendChild(el('p', plainClause(n.judge_clause)));
}

export function renderAbout(root, n, perPair) {
  root.appendChild(el('h2', 'What is in the frame'));
  root.appendChild(el('p', `${text(n.counts.base)} base model lines and ${text(n.counts.tuned)} tuned model lines pair up by item and sample, and each pair throws ${perPair} sparks. The ${text(n.counts.checkpoint)} checkpoint lines set the pace of the move. The ${text(n.counts.train)} training rows shaped the map and its frame but are not drawn.`, 'note'));
  root.appendChild(el('p', `Model lines answer ${text(n.items.eval)} eval items and ${text(n.items.fresh)} fresh items, from seed ${text(n.lines_seed)}. Checkpoint lines cover ${text(n.items.subset)} of those items at ${text(n.steps.count)} training steps.`, 'note'));

  root.appendChild(el('h2', 'Where it comes from'));
  const sources = el('dl');
  definition(sources, 'Training rows', `${text(n.dataset.repo)}, revision ${text(n.dataset.revision)}, file ${text(n.dataset.path)} with checksum ${text(n.dataset.sha256)}, ${text(n.dataset.rows)} rows`);
  definition(sources, 'Base model', `${text(n.models.base)}, revision ${text(n.models.base_revision)}`);
  definition(sources, 'Tuned model', `adapter ${text(n.models.adapter)}, commit ${text(n.models.adapter_commit)}, checkpoint at step ${text(n.models.adapter_checkpoint)}`);
  root.appendChild(sources);

  root.appendChild(el('h2', 'Order score'));
  root.appendChild(el('p', 'How often the line asked for the stronger feeling is judged the stronger one, a tie counting half. Each figure is the mean over the seeds.', 'note'));
  root.appendChild(scoreTable(n));
  root.appendChild(seedList(n));

  root.appendChild(el('h2', 'Other abilities after tuning'));
  root.appendChild(el('p', 'Means over the runs, each run scoring the base and the tuned model on the same items.', 'note'));
  for (const row of n.general) root.appendChild(el('p', generalLine(row), row.drop.value ? 'drop' : 'steady'));

  root.appendChild(el('h2', 'How positions were computed'));
  const p = n.positions;
  root.appendChild(el('p', `Each line was turned into a vector by ${text(p.embedder)} at revision ${text(p.embedder_revision)}, then placed in three dimensions by one UMAP fit on ${text(p.fit)} points (the training rows and the base and tuned lines): ${text(p.neighbours)} neighbours, minimum distance ${text(p.min_dist)}, ${text(p.metric)} distance, random state ${text(p.random_state)}.`, 'note'));
  root.appendChild(el('p', `The ${text(p.transform)} checkpoint lines were placed into that fit afterwards and did not shape it.`, 'note'));

  const writeup = el('a', 'Read the writeup');
  writeup.href = './writeup.html';
  const line = el('p');
  line.appendChild(writeup);
  root.appendChild(line);
}
