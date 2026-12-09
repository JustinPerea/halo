/* What the page says about a point, and the judge clause as plain text. Text goes in with textContent only. */

/* The run-time clause is bracketed; on the page the brackets are dropped and nothing else changes. */
export function plainClause(clause) {
  return clause.replace(/^\[/, '').replace(/\]$/, '');
}
