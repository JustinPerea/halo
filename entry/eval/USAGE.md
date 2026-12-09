# The eval command

One command scores one model on reactivity pairs and runs the general check. It is run once per model and seed.
Paths here are relative to the entry folder (`entry/` in the competition fork), and the commands run from it:

```bash
# once per machine, in Halo's vLLM image: the general check's parquet reader (eval/requirements.txt)
python -m pip install -r eval/requirements.txt
# the base model
python eval/run_eval.py --bank BANK.json --role base \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 0 --out runs/base-s0
# the fine-tuned model: the base model with the LoRA adapter served beside it
python eval/run_eval.py --bank BANK.json --role tuned \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --lora ADAPTER --seed 0 --out runs/tuned-s0
# the change between two runs on the same pairs
python eval/run_eval.py --compare runs/base-s0 runs/tuned-s0
# every order score of several runs with the judge's status beside it, and the general check's deltas
python eval/report_scores.py --runs runs/base-s0 runs/tuned-s0 [--provisional]
```

## Arguments to change between runs

| Argument | What it sets |
| --- | --- |
| `--model ID` | The model under test, a Hub id or a path. With `--lora`, the base model under the adapter. |
| `--revision SHA` | The model's revision (optional). |
| `--route NAME` | A serving route of `eval/serve_routes.json` (`hf` is the measured one). Its vLLM flags go to the generation server and to the general check's server, never the judge; `run.json` records the route and a folder run with another route is refused. |
| `--lora ADAPTER` | A LoRA adapter folder or Hub id. vLLM serves it beside the base model, and the general check scores both. |
| `--role base` or `--role tuned` | Labels the run. `tuned` is refused until `eval_settings.json` is frozen. |
| `--seed N` | The run's sampling seed. Each request's seed is a hash of N, the item and the sample, so runs with different seeds share no request seed. |
| `--out DIR` | The run folder. It holds one run; a second command on it with another model, seed, bank or settings is refused. |

`--bank` is the held-out bank file. It holds the eval's cast, places and events, and it stays the same for every run.

## vLLM

- When `VLLM_SERVER_URL` is set, lines are generated on that server, and the server must already be serving the model under test. With `--lora`, the server must serve the adapter under the name `tuned`, or the name given with `--served-name`.
- When `VLLM_SERVER_URL` is not set, the command starts a server itself, prints the launch command and stops the server when the lines are written. The launch command has this form:

  ```bash
  vllm serve MODEL --host 127.0.0.1 --port PORT --seed SEED --max-model-len 4096 \
      --gpu-memory-utilization 0.85 --max-logprobs 20 [--revision SHA] \
      [--enable-lora --lora-modules tuned=ADAPTER --max-lora-rank 64]
  ```

- The judge, the model and revision named in `eval_settings.json`, runs in the command's own process with transformers (bfloat16, eager attention, batch 16 from `eval_settings.json`), after the generation server has stopped. It is released before the general check starts its server. This is the default because amendment 1 to the pair round's protocol names it. On an H100 its reading of the pair round's 160 lines differed from the validated Mac reading on 0 of 80 order calls, against 1 for a vLLM judge server.
- `--judge-path vllm` runs the judge on a vLLM server instead, at `JUDGE_SERVER_URL` or one started the same way (`--dtype bfloat16`). It is kept for comparison; the eval's scores use the default.
- The command's own servers and the judge hold the GPU one after the other, never together, so one GPU is enough. A server at `VLLM_SERVER_URL` on the same GPU has to leave room for the judge: about 24 GB of weights plus its working memory (measured peak in `timing.json`, `judge_peak_gib`).
- With `VLLM_SERVER_URL` set and the default (transformers) judge, the command reads the GPU's free memory first, before any generation. When it is under the judge's need, `judge_memory` in `eval_settings.json` (the 28.09 GiB peak measured on run eval-order-1 plus a 4 GiB margin), the command stops at once with exit code 2 and prints the free GiB, the needed GiB, and the advice to run it with `VLLM_SERVER_URL` unset. A server at 0.85 of an 80 GB GPU leaves about 12 GB, so on one GPU leave `VLLM_SERVER_URL` unset. Without it there is nothing to check: the command sizes its own servers and stops each before the judge loads.
- Either way the command logs the GPU's free memory as the judge loads and the judge's peak (`timing.json`: `judge_free_gib`, `judge_peak_gib`), and records the launch lines it printed (`launch_lines`, `launch_general`; empty when `VLLM_SERVER_URL` was used).
- The general check runs on vLLM as well (Halo's vLLM image has no `peft`, so the adapter cannot be loaded in the process). It uses `VLLM_SERVER_URL` when it is set: the base side asks that server for `--model` and the adapter side for `tuned` (or `--lora-name`). The check prints the `--max-model-len` its longest request needs. Otherwise it starts a third server, the generation server's command with `--max-model-len` set to that length, and stops it after the check. `--general-backend transformers` runs the check in the process instead; that needs `peft` when `--lora` is given.
- The command refuses to start when the general step is asked for and `pyarrow` is missing, before any server starts.

## Other arguments

- `--steps items,lines,judge,general,score` runs only some steps. Each step skips what the run folder already holds.
- `--workers` sets how many requests are in flight at once, and `--judge-batch-size` the transformers judge's batch. Both default to `eval_settings.json`.
- `--gpu-memory-utilization` is passed to a server the command starts.
- `--general-backend vllm` (the default) or `transformers` picks how the general check runs. `--general-device` and `--general-batch-size` apply to the transformers backend.
- `--prefetch` downloads the model, the adapter (when it is a Hub id), the judge and the general check's sets, then stops. With it, the download time can be measured apart from the eval.

## Output

`score.json` in the run folder holds:

- the score: the share of pairs whose high-reactivity line the judge reads as stronger, with a tie counting half;
- the counts of high, tie and low;
- the eval and fresh seeds separately;
- a 95% bootstrap interval;
- every pair's outcome;
- the general check's report;
- the time each step took.

The last lines of the output print the score with its counts.
