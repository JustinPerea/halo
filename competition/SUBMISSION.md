# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @JustinPerea
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

A LoRA adapter of Ministral-3-8B-Instruct-2512-BF16, trained with Halo's `scripts/training/sft.py` on the 3,885 rows of `JustinGoodMachines/feeling-lines-sft`; Halo's code is unchanged. The recipe is `entry/train/sft_feeling_lines_lora_ministral3.yaml` and the eval is `entry/eval/run_eval.py`. A character gets a short note holding the listener, the event and how strongly each feeling is felt. The model answers with one line of speech that should sound stronger when the note's word is stronger, without naming the feeling. By the eval's judge, which is not validated, the fine-tuned model's lines follow that strength far more often than the base model's (Result).

## Result

- reactivity pair score: the share of pairs whose high-reactivity line the judge reads as the stronger, a tie counting half (share of pairs): 0.5063 for the base model, 0.778333 fine-tuned; mean of 3 eval seeds each; training seed 42. Judge not validated (see Conditions).
- Conditions: 600 pairs (300 eval, 300 fresh), 3 lines per item; sampling temperature 0.7, top-p 0.8, top-k 20, max tokens 60; judge google/gemma-4-12B-it at revision 43c9d014b231474fa7212dbb48a762566c2b255d; eval seeds 0, 1, 2; judge not validated: against the team lead's labels the judge scored 48 of 63 (0.762) on decided pairs, a tie counting half, under the pass mark of 0.8; under 0.8 by writer: teacher lines 38 of 49 (0.776), base model lines 10 of 14 (0.714).
- Hardware: 1 × H100.
- eval seed 0 (judge not validated): 0.5083 base, 0.7828 fine-tuned.
- eval seed 1 (judge not validated): 0.4967 base, 0.7744 fine-tuned.
- eval seed 2 (judge not validated): 0.5139 base, 0.7778 fine-tuned.

## How to reproduce

```bash
python entry/train/with_dataset.py entry/train/sft_feeling_lines_lora_ministral3.yaml JustinGoodMachines/feeling-lines-sft::halo_train.jsonl /tmp/sft_feeling_lines.yaml && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py /tmp/sft_feeling_lines.yaml --output_dir=/tmp/feeling-lines-lora
```

about 6 minutes.

The eval, `finetune.eval_command`:

```bash
python -m pip install -r entry/eval/requirements.txt && python entry/eval/run_eval.py --bank entry/eval/heldout_bank.json --role tuned --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --revision fb3313d27dd71163eb24636a1845883489b542f2 --route hf --lora JustinGoodMachines/ministral-3-8b-feeling-lines-lora --seed 0 --out /tmp/feeling-eval/tuned-s0
```

Leave `VLLM_SERVER_URL` unset: the eval starts and stops its own vLLM servers. Our runs printed the line below for each server, with the port written as PORT and the adapter as its Hub repository (ours read a copy on a volume):

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --host 127.0.0.1 --port PORT --seed 0 --max-model-len 4096 --gpu-memory-utilization 0.85 --max-logprobs 20 --revision fb3313d27dd71163eb24636a1845883489b542f2 --enable-lora --lora-modules tuned=JustinGoodMachines/ministral-3-8b-feeling-lines-lora --max-lora-rank 64 --config-format hf --load-format hf --tokenizer-mode hf
```

## What it builds on

- mistralai/Ministral-3-8B-Instruct-2512-BF16 (base model), revision fb3313d27dd7, apache-2.0
- google/gemma-4-12B-it (judge of the eval), revision 43c9d014b231, apache-2.0
- reflection/Beam-1.0 (data generator: scene banks), revision c44fcf32af10, apache-2.0
- zai-org/GLM-5.3 (data generator: candidate lines), revision ba32f8c19c87, other (GLM-5.3 License)
- deepseek-ai/DeepSeek-V4.1-Flash-1017 (data filter), revision 08c8657f0229, mit
- google/IFEval (general check), revision 966cd89545d6, apache-2.0
- openai/gsm8k (general check), revision 740312add88f, mit
- TIGER-Lab/MMLU-Pro (general check), revision b189ec765aa7, mit
- gorilla-llm/Berkeley-Function-Calling-Leaderboard (general check), revision 61fc0608cfd8, apache-2.0

## Limits

The eval's judge is not validated: against the team lead's labels it scored 48 of 63 (0.762), under the pass mark of 0.8, and under it for both writers. The order score is this judge's reading of the lines, checked against one labeller. One base model, one training seed, English only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JustinPerea, 2026-12-04
