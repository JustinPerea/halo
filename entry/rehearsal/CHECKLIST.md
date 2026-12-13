# Clean-machine rehearsal on NVIDIA Brev

This rehearses the judges' rerun on a plain x86 Linux GPU machine. The judges pull Halo's public image, check out
the public fork and run the manifest's commands exactly as written. Modal wraps the image in its own runtime, so a
pass there does not show that the plain Docker path works; a fresh Brev instance is that plain path.

Files: `rehearse.sh` runs on the instance; `brev_rehearsal.sh` drives it from this machine and deletes the
instance at the end. Paths here are relative to the entry folder (`entry/` in the competition fork).

Brev's credit was not claimed (decided 11 December), so the rehearsal runs on Modal: see "On Modal instead of
Brev" below. The Brev steps stay for anyone rehearsing on a plain machine.

## Before

- [ ] Gates: the coordinator has named Brev for this session (no GPU run otherwise).
- [ ] Brev credit seen in the console, and the offer's hourly price noted. The cheapest H100 offers say "No
      stop/start": they are deleted, not stopped, and lose their disk. A zero balance can delete instances.
- [ ] The branch to rehearse is committed (go.sh bundles it; the public fork is not needed) and its
      `competition/submission.yaml` holds the commands to rehearse. Note the commit.
- [ ] Both Hub repositories are public (go.sh checks this; making them public is the team lead's step).
- [ ] The Brev CLI is installed and signed in (`brev login` opens the browser, so the account owner does it).
- [ ] Choose the images for the GPU: Hopper (H100, H200) `halo:hopper-1.3.0`, Blackwell (B200, B300)
      `halo:blackwell-1.3.0`, passed as `TRAIN_IMAGE`. The eval image is `halo:vllm-0.32.0-1.3.0` unless
      the organisers' answer on the eval image says otherwise.

## Run

1. Create one instance by hand in the Brev console: one H100, an offer with Docker and the NVIDIA runtime, a
   disk of at least 300 GB (two images of about 45 GB each, the model, the judge and checkpoints). Write down
   its name and start time.
2. From this machine, in the private copy's entry folder, with its branch checked out and committed:

   ```bash
   bash rehearsal/go.sh <instance>
   ```

   `go.sh` first checks that the rehearsal can pass, and stops with a NOT READY line for each gap: the Brev CLI
   is installed and signed in, the instance exists, the working tree is clean, the manifest holds `run.command`,
   `finetune.command` and `finetune.eval_command`, and the Hub repositories in `finetune.checkpoint` and
   `finetune.dataset` answer without a token (the judges' rerun has none). `CHECK_ONLY=1` runs only the checks.
   It then bundles the branch with `git bundle` and runs `brev_rehearsal.sh` on the bundle, so nothing is pushed
   to the public fork and no token goes onto the machine. The Hopper image is the default (`TRAIN_IMAGE`);
   `SKIP_TRAIN=1` leaves out training and `EVAL_REPEATS=3` times the eval three times.

   On a post-training track (`track: ft-*`), `rehearse.sh` reads `run.command` as the fine-tuning run (the
   organisers' FAQ): it runs once, on ours, as the training step, not at the base commit. The downloads step is
   the eval command's install and `run_eval.py --prefetch` with the same `--model`, `--revision` and `--lora`,
   unless `PREFETCH_COMMAND` is set. `brev_rehearsal.sh <instance> <fork URL or bundle> <branch>` still works on
   its own.
3. The script deletes the instance when it ends, on success, failure or interruption. If it says
   `DELETE FAILED`, delete the instance in the console at once.

## Read the results

`results/summary.txt` gives each step's seconds, exit code and limit:

| Step | Limit |
| --- | --- |
| `run.command`, twice on the base commit and twice on ours, and the downloads step (on an ft- track, `run.command` is training and only the downloads count here) | 30 minutes in all, for everything apart from training and eval |
| `finetune.command` | none stated (the judges retrain the top five; record the time) |
| `finetune.eval_command`, each run | 2 hours on vLLM |

- [ ] Every step exited 0.
- [ ] No step is over its limit, with room to spare (the judges' node may be slower to download).
- [ ] `results/commands.txt` shows the commands as the manifest holds them; nothing was typed by hand.
- [ ] `results/machine.txt` names the GPU, driver and Docker version.
- [ ] `results/commands.txt` shows `VLLM_SERVER_URL: unset`, and each eval log has its `starting: vllm serve ...`
      lines: the eval started its own servers, as `competition/SUBMISSION.md` (How to reproduce) says.
- [ ] GPU memory, at the end of `results/summary.txt`: `gpu_memory.tsv` (nvidia-smi before and after each eval
      run) and, from the eval's log, `gpu memory as the judge loads: X GiB free` and `judge peak GPU memory: Y GiB`.
      Y is close to the 28.09 GiB measured on run eval-order-1 and under `judge_memory` in
      `eval/eval_settings.json` (peak plus margin); X is well above Y, which shows the generation server had
      stopped before the judge loaded. Send both numbers to the coordinator.
- [ ] Instance deleted: it is gone from `brev ls` and the console.
- [ ] Results and the hours used go to the coordinator; the hours go into `notes/platform-ledger.md`.

## What the organisers' Discord FAQ settles (its "Post-training evaluation" section)

- A vLLM server: both ways are allowed. A server on the same network passed as `VLLM_SERVER_URL` is preferred,
  and the command may start the server itself if it includes the launch command. The eval command uses
  `VLLM_SERVER_URL` when it is set and otherwise starts the server and prints the launch command. `rehearse.sh`
  rehearses the second way, the one the manifest and `SUBMISSION.md` give: it unsets `VLLM_SERVER_URL` and refuses
  a manifest whose eval command sets it.
- The model and the seed: "Through your own interface. Define the arguments, document them, and we run your
  command as written, changing the model and the seed." The arguments are `--model`, `--revision`, `--lora` and
  `--seed`, documented in `eval/USAGE.md`. The same text goes into `competition/SUBMISSION.md` and the
  manifest's eval entry in the private copy.
- Installs: a pinned pip install at the start of the command is allowed (it counts as a patched image), and the
  job may download.

## Still open

- Where the judge model's and the test sets' downloads fall: the FAQ gives the eval 2 hours on vLLM and
  everything except training and evaluating 30 minutes, without placing downloads. The plan takes the strict
  reading: downloads count toward the 30 minutes, so the rehearsal times them as their own step
  (`PREFETCH_COMMAND`).

## For the first GPU session

- GPU room beside a server the judges provide. With `VLLM_SERVER_URL` set, the generation server is theirs and may
  keep the GPU while the eval runs. The in-process judge (the default, transformers) needs room beside it. The eval
  now checks this at its start: under `judge_memory` (28.09 GiB peak plus a 4 GiB margin) free, it stops at once
  and says to run with `VLLM_SERVER_URL` unset. A server at 0.85 of one 80 GB GPU leaves about 12 GB, so the
  manifest's command leaves `VLLM_SERVER_URL` unset and the eval starts its own servers.
- Check that Halo's `scripts/training/sft.py` honours `model_revision` in `entry/train/sft_feeling_lines_lora.yaml`
  (pinned to `cdbee75f17c01a7cc42f958dc650907174af0554`): the training log or the saved adapter config names that
  revision. If it is ignored, the run loads the Hub's main branch; stop and report.

## On Modal instead of Brev

`TARGET=modal bash rehearsal/go.sh modal` runs the same steps on Modal (`modal_rehearsal.py`, steps in
`steps.py`): phase "train" in the training image and phase "eval" in the vLLM image, each on one H100, each from a
fresh `git clone` of the bundle, with no token, no secret and no cache volume, so every download starts cold. Both
phases running to their timeouts (30 and 115 minutes) cost $9.54 at Modal's listed H100 price; the run is refused if
that exceeds `REHEARSAL_MAX_USD` (default 10). Each phase goes into the platform ledger.

What it rehearses less faithfully than a plain docker machine:

- The container runtime. Modal starts the image in its own sandbox, not with Halo's documented `docker run`
  (`--gpus all --ipc=host --shm-size=64g --ulimit memlock=-1 --network host`). Shared memory, IPC and memlock limits
  can differ, which matters most to vLLM and NCCL; a step that passes on Modal could still fail there, or the reverse.
- The vLLM image is changed: Modal's own client is pip-installed into it (and `python` linked), because Modal cannot
  run a function in an image without it. The training image runs unchanged.
- Image pulls are not timed: Modal pulls and caches the images itself. The rules do not count pulls, but a slow pull
  on the judges' node goes unseen.
- The machine: Modal's H100 host, driver and network are not the judges' node; download times are Modal's
  bandwidth to the Hub.
- The two phases run in two containers, so the training output is not on the eval's disk. Our eval reads the adapter
  from the Hub, so the steps are the same; a manifest whose eval read a local checkpoint would not be rehearsed.
- What stays the same: the image tags, the manifest's commands as written (read from the checkout), the fresh
  checkout with no token, `VLLM_SERVER_URL` unset, the step order and limits, the GPU type, and the summary format.
  The checkout is cloned to `/workspace`, where docker's `-v checkout:/workspace` and the judges' `whitehalo
  launch` put it, with the image's own Halo moved aside, so `PYTHONPATH=/workspace` loads the fork's Halo. Until
  13 December the clone went to `/work/fork`, and `run.command` ran the fork's `sft.py` against the image's Halo
  1.3.0, which has no `checkpoint_probe` argument (the first Modal run failed there in 40 s).
