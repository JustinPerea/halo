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
- Branch of the public fork that holds the final code: feeling-lines

## What changed and why

A dataset and a training recipe, in `entry/`; Halo's own code is unchanged. A game character gets a short note: who they are talking to, what happened to them, and how strongly they feel each feeling, in words that rules set from seeded events and the character's reactivity. The model answers with one line of speech, which should sound stronger when the note's word is stronger and should not name the feeling. `entry/datagen/` builds the data: Baseten models write scene banks and candidate lines, a model on Nebius Token Factory reads each line's strength, and only lines whose reading fits the note are kept. `entry/train/sft_feeling_lines_lora.yaml` trains a LoRA adapter on Qwen3-4B-Instruct-2507 with Halo's `scripts/training/sft.py`, with full determinism set so a rerun gives the same adapter. The base model's lines barely follow the note's strength by the eval's judge; the fine-tuned model's follow it far more often, with the judge not validated (Result).

## Result

- reactivity pair score: the share of pairs whose high-reactivity line the judge reads as the stronger, a tie counting half (share of pairs): 0.511634 for the base model, 0.736566 fine-tuned; mean of 3 eval seeds each; training seed 42. Judge not validated: against the team lead's labels the judge scored 48 of 63 (0.762) on decided pairs, a tie counting half, under the pass mark of 0.8; under 0.8 by writer: teacher lines 38 of 49 (0.776), base model lines 10 of 14 (0.714).
- Conditions: 600 pairs (300 eval, 300 fresh), 3 lines per item; sampling temperature 0.7, top-p 0.8, top-k 20, max tokens 60; judge google/gemma-4-12B-it at revision 43c9d014b231474fa7212dbb48a762566c2b255d; eval seeds 0, 1, 2; judge not validated: against the team lead's labels the judge scored 48 of 63 (0.762) on decided pairs, a tie counting half, under the pass mark of 0.8; under 0.8 by writer: teacher lines 38 of 49 (0.776), base model lines 10 of 14 (0.714).
- Hardware: 1 × H100.
- eval seed 0 (judge not validated): 0.5072 base, 0.7483 fine-tuned.
- eval seed 1 (judge not validated): 0.5194 base, 0.7317 fine-tuned.
- eval seed 2 (judge not validated): 0.5083 base, 0.7297 fine-tuned.

## How to reproduce

```bash
python entry/train/with_dataset.py entry/train/sft_feeling_lines_lora.yaml JustinGoodMachines/feeling-lines-sft::halo_train.jsonl /tmp/sft_feeling_lines.yaml && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py /tmp/sft_feeling_lines.yaml --output_dir=/tmp/feeling-lines-lora
```

1 × H100, about 4 minutes.

Run it in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with `whitehalo==1.3.0`: base_commit is on Halo 1.3.0, so this is the image the rerun uses, and the adapter was trained in it.

The eval, `finetune.eval_command` (the pinned install first):

```bash
python3 -m pip install -r entry/eval/requirements.txt && python3 entry/eval/run_eval.py --bank entry/eval/heldout_bank.json --role tuned --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --lora JustinGoodMachines/qwen3-4b-feeling-lines-lora --seed 0 --out /tmp/feeling-eval/tuned-s0
```

Run the eval in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, Halo 1.3.0's vLLM image, where our runs scored it (upstream names an image only for run.command). That image has `python3` but no `python` and no parquet reader, so the command calls `python3` and first installs the one pinned package in entry/eval/requirements.txt; it needs network for that and for the Hub downloads, and no token.

Leave `VLLM_SERVER_URL` unset: the eval starts its own vLLM server, stops it before the judge loads, and prints each launch line. On our runs it printed these, with the port it picked written as PORT and the adapter written as the Hub repository it was uploaded to (our runs read the same files from the training volume):

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --host 127.0.0.1 --port PORT --seed 0 --max-model-len 4096 --gpu-memory-utilization 0.85 --max-logprobs 20 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --enable-lora --lora-modules tuned=JustinGoodMachines/qwen3-4b-feeling-lines-lora --max-lora-rank 64
vllm serve Qwen/Qwen3-4B-Instruct-2507 --host 127.0.0.1 --port PORT --seed 0 --max-model-len 4096 --gpu-memory-utilization 0.85 --max-logprobs 20 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --enable-lora --lora-modules tuned=JustinGoodMachines/qwen3-4b-feeling-lines-lora --max-lora-rank 64
```

## What it builds on

- Qwen/Qwen3-4B-Instruct-2507 (base model), revision cdbee75f17c0, licence apache-2.0
- google/gemma-4-12B-it (judge of the eval (strength of each line)), revision 43c9d014b231, licence apache-2.0
- reflection/Beam-1.0 (data generator: bank sections (the teacher; settings.json teacher.use)), revision c44fcf32af10, licence apache-2.0
- zai-org/GLM-5.3 (data generator: candidate lines (the writer; settings.json teacher.lines_use)), revision ba32f8c19c87, licence other (GLM-5.3 License)
- reflection/beam (data generator: bank sections, if the teacher switch is set to Nebius (settings.json teacher.use); the same model as reflection/Beam-1.0), revision c44fcf32af10, licence apache-2.0
- deepseek-ai/DeepSeek-V4.1-Flash-1017 (data filter: strength reading of candidate lines), revision 08c8657f0229, licence mit
- google/gemma-4-31B-it (judge candidate J1 and J3 in the judge check of 8 December (amendment 7); not chosen, J0 stayed), revision 842da3794eaa, licence apache-2.0
- google/IFEval (general check), revision 966cd89545d6, licence apache-2.0
- openai/gsm8k (general check), revision 740312add88f, licence mit
- TIGER-Lab/MMLU-Pro (general check), revision b189ec765aa7, licence mit
- gorilla-llm/Berkeley-Function-Calling-Leaderboard (general check), revision 61fc0608cfd8, licence apache-2.0
- allenai/natural-instructions (human-written rows of variant V3 (10% of its training rows); V3 was not chosen, and the submitted adapter did not train on them), revision e0fd31052b21, licence apache-2.0

## Limits

The eval's judge is not validated: against the team lead's labels it scored 48 of 63 (0.762) on decided pairs, under the pass mark of 0.8, and under it for both writers (teacher lines 0.776, base model lines 0.714). The order score is this judge's reading of the lines, checked against one labeller. The base model's score sits near half mostly because the judge reads its two lines as equally strong. The general check fell slightly on IFEval, MMLU-Pro and BFCL in every eval run, inside each run's interval. The fine-tuned model still names the feeling more often than the base model, mostly in apologies, which the data keeps by choice. White Circle's audit verdicts were not fully repeatable. One base model, one training seed, English only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JustinPerea, 2026-12-04
