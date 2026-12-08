# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, baseten, nebius, white-circle
- Team lead: @JustinPerea (solo entry)
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

## Result

- reactivity pair score: the share of pairs whose high-reactivity line the judge reads as the stronger, a tie counting half (share of pairs): 0.511634 for the base model, 0.746466 fine-tuned; mean of 3 eval seeds each; training seed 42. Judge not validated: against the team lead's labels the judge scored 48 of 63 (0.762) on decided pairs, a tie counting half, under the pass mark of 0.8; under 0.8 by writer: teacher lines 38 of 49 (0.776), base model lines 10 of 14 (0.714).
- Conditions: 600 pairs (300 eval, 300 fresh), 3 lines per item; sampling temperature 0.7, top-p 0.8, top-k 20, max tokens 60; judge google/gemma-4-12B-it at revision 43c9d014b231474fa7212dbb48a762566c2b255d; eval seeds 0, 1, 2; judge not validated: against the team lead's labels the judge scored 48 of 63 (0.762) on decided pairs, a tie counting half, under the pass mark of 0.8; under 0.8 by writer: teacher lines 38 of 49 (0.776), base model lines 10 of 14 (0.714).
- Hardware: 1 × H100.
- eval seed 0 (judge not validated): 0.5072 base, 0.7461 fine-tuned.
- eval seed 1 (judge not validated): 0.5194 base, 0.7458 fine-tuned.
- eval seed 2 (judge not validated): 0.5083 base, 0.7475 fine-tuned.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

- Qwen/Qwen3-4B-Instruct-2507 (base model), revision cdbee75f17c0, licence apache-2.0
- google/gemma-4-12B-it (judge of the eval (strength of each line)), revision 43c9d014b231, licence apache-2.0
- reflection/Beam-1.0 (data generator: bank sections (the teacher; settings.json teacher.use)), revision c44fcf32af10, licence apache-2.0
- zai-org/GLM-5.3 (data generator: candidate lines (the writer; settings.json teacher.lines_use)), revision ba32f8c19c87, licence other (GLM-5.3 License)
- reflection/beam (data generator: bank sections, if the teacher switch is set to Nebius (settings.json teacher.use); the same model as reflection/Beam-1.0), revision c44fcf32af10, licence apache-2.0
- deepseek-ai/DeepSeek-V4.1-Flash-1017 (data filter: strength reading of candidate lines), revision 08c8657f0229, licence mit
- google/IFEval (general check), revision 966cd89545d6, licence apache-2.0
- openai/gsm8k (general check), revision 740312add88f, licence mit
- TIGER-Lab/MMLU-Pro (general check), revision b189ec765aa7, licence mit
- gorilla-llm/Berkeley-Function-Calling-Leaderboard (general check), revision 61fc0608cfd8, licence apache-2.0

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JustinPerea, 2026-12-04
