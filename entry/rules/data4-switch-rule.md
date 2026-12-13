# The switch from data3-sft-det-1 to data4-sft-det-1 (four conditions)

Excerpt of `halo/implementation-notes.md` as committed in `68ddc98` (2026-12-07T20:17:40-05:00): "data-4 built; decision rule for data4-sft-det-1 written before its results".

- Decision rule, written before data4-sft-det-1's results. data4-sft-det-1 replaces det-1 only if all of these hold:
  - its stated_feeling count on the 1,800 dev lines is at most 83. That is more than 13 below det-1's 97; 13 is the spread across data3-sft-1, its repro and det-1 (97, 84, 97), three runs of the same data.
  - White Circle's feeling-name count on its dev lines is at most 136. That is more than 7 below det-1's lower pass of 144; 7 is the pass-to-pass difference (144 against 151).
  - no other line check exceeds the highest of the three data-3 runs by more than their own spread.
  - no general-check run shows a clear drop.
