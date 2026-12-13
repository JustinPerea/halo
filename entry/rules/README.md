# Rules, as committed before their results

Each file is a copy of the rule as it stands in the private working repository (branch halo/entry),
whose commits are not in this fork. The table under each file lists every commit that touched it,
oldest last, with the commit's date. A rule's first commit is older than the results it reads.

## protocol.json

The judge check's pass marks, set before any line existed. Source: `halo/pilot/protocol.json`.

| Commit | Date | Subject |
| --- | --- | --- |
| `ca761ee` | 2026-12-01T21:02:36-05:00 | Halo pilot: second label set, with the amendment's fallback applied |
| `4b4732c` | 2026-12-01T20:52:39-05:00 | Halo pilot: scripts for run 1, labelling page, amendment 1 to the judge check |
| `209f7d2` | 2026-12-01T19:00:46-05:00 | Halo pilot: pass marks for the judge check, set before any line exists |

## order_protocol.json

The strength-order test, written before any pair existed. Source: `halo/pilot/order_protocol.json`.

| Commit | Date | Subject |
| --- | --- | --- |
| `1bc1e85` | 2026-12-03T12:13:38-05:00 | Halo pilot: the fallback test, written before any pair exists |

## order_protocol_amendments.json

Amendments 1 to 8 of the order protocol, appended in order. Source: `halo/pilot/order_protocol_amendments.json`.

| Commit | Date | Subject |
| --- | --- | --- |
| `ad514c5` | 2026-12-08T20:45:33-05:00 | Amendment 7-correction-2: the redraw also avoids set 4's line texts; label set 5 passes its check and its page is up |
| `81cce54` | 2026-12-08T20:36:35-05:00 | Amendment 8: set 5's pass rule (pooled with set 4), before set 5's page or any answer exists |
| `ae2ca2e` | 2026-12-08T18:08:46-05:00 | Amendment 7-correction-1 (label set 5's line rule, before any line was read); judge candidates: scorer and Modal runner |
| `a2f1f99` | 2026-12-08T18:03:36-05:00 | Order protocol amendment 7: judge candidates and the rule for picking one (on label set 4, written before any candidate reads a line); label set 5's draw and checks |
| `4e9ac3e` | 2026-12-07T16:51:56-05:00 | Amendment 6 restored to its text as appended; the label page's optional fields recorded in an appended, dated correction (6-correction-1); notes on the flag and note, the new checks and the data-3 rebuild (3,971 rows) |
| `835e7e2` | 2026-12-07T13:24:26-05:00 | Label page: optional "Sounds like a different feeling" flag and a short note per pair, saved with the answers under the same key; Enter leaves the note; score_order counts them apart from the comparison; amendment 6 records both |
| `9c40068` | 2026-12-07T11:37:26-05:00 | Amendment 6 appended: plain-speech writer prompt, speech checks and addressee read, "Neither shows it", base pairs redrawn from a reserve |
| `85df030` | 2026-12-07T10:24:50-05:00 | Amendment 5 appended: GLM-5.3 writes label set 2's teacher lines with strength guide 2 (330743a); band tables and known limits; per-word, shown-only, capped pair draw on data-3's repaired held-out bank |
| `fa9d3e0` | 2026-12-06T23:14:31-05:00 | Order protocol amendment 4: label set 2 redrawn on data-2's held-out bank (coverage check) from seeds after 9010258, with the reworded ask; written before any pair is drawn |
| `57c4380` | 2026-12-06T22:15:28-05:00 | Order protocol amendment 3: label set 2 (100 pairs, 60 teacher / 40 base, unfiltered first candidates, own-reading line, per-writer flag), written before any pair is drawn; the proposal note |
| `a48144f` | 2026-12-04T11:24:16-05:00 | Halo: amendment 2, the tie-break amendment 1 left open (fewer reversals, then transformers) |
| `31e7d25` | 2026-12-04T10:24:36-05:00 | Halo: the build lane's brief, and amendment 1 to the order protocol |

## dev-strength-rule.json

The choice between data3-sft-det-1 and data4-sft-det-1 on dev pairs. Source: `halo/notes/training/dev-strength-rule.json`.

| Commit | Date | Subject |
| --- | --- | --- |
| `a6f209f` | 2026-12-07T21:19:07-05:00 | Choice rule between data3-sft-det-1 and data4-sft-det-1 on dev strength order, committed before any judged dev result |

## variants-rule.json

The variants v1 to v3 and the rule that keeps or drops each. Source: `halo/notes/training/variants-rule.json`.

| Commit | Date | Subject |
| --- | --- | --- |
| `e431670` | 2026-12-08T20:37:22-05:00 | Variants rule amendment 1: V3's human rows from Super-NaturalInstructions before ChatGPT (allowlisted human sources, licence checked), replacing oasst1 |
| `a9f8aa1` | 2026-12-08T18:09:32-05:00 | Variants rule: three gentler data4 recipes and the keep rule, before any variant trains |

## v4-phrase-cap-rule.json

Variant v4 (the phrase cap) and the rule that keeps or drops it. Source: `halo/notes/training/v4-phrase-cap-rule.json`.

| Commit | Date | Subject |
| --- | --- | --- |
| `1471030` | 2026-12-08T21:58:56-05:00 | V4 rule (proposed, before any V4 build or training): phrase cap in the build's selection; cause analysis of the repeated feeling formula |

## data4-switch-rule.md

The switch from data3-sft-det-1 to data4-sft-det-1 (four conditions): an excerpt of `halo/implementation-notes.md` at `68ddc98`, 2026-12-07T20:17:40-05:00.
