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

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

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
