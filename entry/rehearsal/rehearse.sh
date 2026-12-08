# The judges' rerun, rehearsed on a fresh GPU machine (run ON the machine, through bash):
#   bash rehearse.sh REPO_URL BRANCH WORK_DIR
# It clones the fork fresh, pulls Halo's published images and runs the manifest's commands
# (competition/submission.yaml) exactly as written, each in a container the way Halo's own docs start one, and
# times every step against the limits. It installs nothing on the host and passes no token into a container.
#
# Settings, from the environment:
#   TRAIN_IMAGE   image for run.command and finetune.command  (default public.ecr.aws/whitecircle/halo:hopper-1.3.0)
#   EVAL_IMAGE    image for finetune.eval_command              (default public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0)
#   EVAL_REPEATS  times the eval command runs                  (default 1; the judges run it on 2 models x 3 seeds)
#   SKIP_TRAIN    1 to leave out finetune.command              (default 0)
#   RUN_REPEATS   times run.command runs on each commit        (default 2, as the manifest says)
#   PREFETCH_COMMAND  a command run in EVAL_IMAGE before the eval that only downloads what the eval reads (for
#                 ours: the eval command with --prefetch). Its time counts toward the 30 minutes, the strict
#                 reading of the rules, and the eval runs after it with the downloads in place. On a post-training
#                 track it defaults to the eval command's install and run_eval.py with --prefetch and the same
#                 --model, --revision and --lora.
# On a post-training track (track ft-*), run.command is the fine-tuning run (the organisers' Discord FAQ): it runs
# once, on ours, as the training step, and not on the base commit, where the entry's files do not exist. Other
# tracks run it RUN_REPEATS times on each commit, as before.
# REPO_URL may be a git bundle file: brev_rehearsal.sh copies one over, so a private branch can be rehearsed with
# no token on the machine.
# The eval runs as the manifest writes it, with VLLM_SERVER_URL unset (on the host, and never passed into the
# container), so it starts, prints and stops its own vLLM servers. Before each eval run the GPU's memory is read
# with nvidia-smi; afterwards the eval's own log lines on memory (free GiB as the judge loads, the judge's peak)
# and the launch lines it printed are copied out.
# Writes WORK_DIR/results/: machine.txt, commands.txt, one log per step, timings.tsv, gpu_memory.tsv,
# eval_memory.txt and summary.txt.
set -uo pipefail
unset VLLM_SERVER_URL JUDGE_SERVER_URL HALO_VLLM_API_KEY

repo_url="$1"
branch="$2"
work="$(mkdir -p "$3" && cd "$3" && pwd)"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
EVAL_IMAGE="${EVAL_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
EVAL_REPEATS="${EVAL_REPEATS:-1}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
RUN_REPEATS="${RUN_REPEATS:-2}"
PREFETCH_COMMAND="${PREFETCH_COMMAND:-}"
res="$work/results"
scratch="$work/scratch"
mkdir -p "$res" "$scratch/hf/datasets" "$scratch/tmp"
: > "$res/timings.tsv"
printf "step\tseconds\texit\tlimit_seconds\n" >> "$res/timings.tsv"

timed() {  # timed NAME LIMIT_SECONDS command...   (limit 0: none)
    local name="$1" limit="$2"
    shift 2
    local t0 rc
    t0=$(date +%s)
    "$@" > "$res/$name.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\t%s\n" "$name" "$(( $(date +%s) - t0 ))" "$rc" "$limit" >> "$res/timings.tsv"
    echo "$name: exit $rc after $(( $(date +%s) - t0 )) s"
    return "$rc"
}

in_image() {  # in_image IMAGE CHECKOUT command-string   (Halo's documented docker run, no env file, no token)
    docker run --rm --gpus all --network host --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
        --shm-size=64g \
        -e HF_HOME="$scratch/hf" -e HF_DATASETS_CACHE="$scratch/hf/datasets" -e TMPDIR="$scratch/tmp" \
        -e HALO_DATA_ROOT="$scratch" -e PYTHONPATH=/workspace -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
        -e HF_HUB_DISABLE_TELEMETRY=1 \
        -v "$2:/workspace" -v "$scratch:$scratch" -w /workspace "$1" bash -c "$3"
}

{
    date -u +"started %Y-%m-%dT%H:%M:%SZ"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    docker --version
    df -h "$work" | tail -n 1
    nproc
} > "$res/machine.txt" 2>&1

timed clone 0 git clone --branch "$branch" "$repo_url" "$work/fork" || exit 1
timed pull_train_image 0 docker pull "$TRAIN_IMAGE" || exit 1
timed pull_eval_image 0 docker pull "$EVAL_IMAGE" || exit 1

# The manifest's fields, read with the image's own Python (the host may have no YAML library).
docker run --rm -v "$work/fork:/workspace" -w /workspace "$TRAIN_IMAGE" python -c '
import json, yaml
m = yaml.safe_load(open("competition/submission.yaml"))
import re, shlex
ev = (m.get("finetune") or {}).get("eval_command") or ""
prefetch = ""
if str(m.get("track") or "").startswith("ft-") and "run_eval.py" in ev:
    parts = ev.split("&&")
    at = next(i for i, part in enumerate(parts) if "run_eval.py" in part)
    head, call = "&&".join(parts[:at]), parts[at]
    words = shlex.split(call)
    keep = [words[0], words[1], "--prefetch"]
    for flag in ("--model", "--revision", "--lora"):
        if flag in words:
            keep += [flag, words[words.index(flag) + 1]]
    prefetch = (head.strip() + " && " if head.strip() else "") + " ".join(shlex.quote(w) for w in keep)
print(json.dumps({"base_commit": m.get("base_commit"), "run_command": (m.get("run") or {}).get("command"),
                  "train_command": (m.get("finetune") or {}).get("command"), "eval_command": ev,
                  "track": m.get("track") or "", "prefetch_command": prefetch}))
' > "$res/commands.json" 2> "$res/manifest.err" || { echo "the manifest could not be read"; exit 1; }
field() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]] or '')" "$res/commands.json" "$1"; }
base_commit="$(field base_commit)"
run_command="$(field run_command)"
train_command="$(field train_command)"
eval_command="$(field eval_command)"
track="$(field track)"
if [ -z "$PREFETCH_COMMAND" ]; then PREFETCH_COMMAND="$(field prefetch_command)"; fi
{
    echo "track:         $track"
    echo "base_commit:   $base_commit"
    echo "run.command:   $run_command"
    echo "train command: $train_command"
    echo "eval command:  $eval_command"
    echo "downloads:     ${PREFETCH_COMMAND:-none}"
    echo "VLLM_SERVER_URL: unset (the eval starts its own server)"
} | tee "$res/commands.txt"
case "$eval_command" in
    *VLLM_SERVER_URL=*) echo "the manifest's eval command sets VLLM_SERVER_URL; it should leave it unset"; exit 1 ;;
esac

# run.command: at least twice on the base commit and twice on ours, within the 30 minutes everything apart from
# training and eval has (the sum of these runs is what counts).
post_training=0
case "$track" in ft-*) post_training=1 ;; esac
if [ "$post_training" = "1" ]; then
    # run.command is the training run: once, on ours, timed as training (no stated limit). finetune.command
    # runs as well only when it differs from run.command.
    if [ "$SKIP_TRAIN" != "1" ] && [ -n "$run_command" ]; then
        timed train_command 0 in_image "$TRAIN_IMAGE" "$work/fork" "$run_command"
    fi
    if [ "$train_command" = "$run_command" ]; then train_command=""; fi  # already ran as train_command
elif [ -n "$run_command" ]; then
    git clone --quiet "$work/fork" "$work/base" && git -C "$work/base" checkout --quiet "$base_commit"
    for i in $(seq 1 "$RUN_REPEATS"); do
        timed "run_command_base_$i" 1800 in_image "$TRAIN_IMAGE" "$work/base" "$run_command"
        timed "run_command_ours_$i" 1800 in_image "$TRAIN_IMAGE" "$work/fork" "$run_command"
    done
fi

if [ "$SKIP_TRAIN" != "1" ] && [ -n "$train_command" ]; then
    timed train_command 0 in_image "$TRAIN_IMAGE" "$work/fork" "$train_command"
fi

if [ -n "$PREFETCH_COMMAND" ]; then
    timed downloads 1800 in_image "$EVAL_IMAGE" "$work/fork" "$PREFETCH_COMMAND"
fi

printf "when\tmemory_used_mib\tmemory_free_mib\tmemory_total_mib\n" > "$res/gpu_memory.tsv"
gpu_memory() {  # gpu_memory LABEL: the first GPU's memory, as nvidia-smi reads it
    printf "%s\t%s\n" "$1" "$(nvidia-smi --query-gpu=memory.used,memory.free,memory.total \
        --format=csv,noheader,nounits -i 0 | tr -d ' ' | tr ',' '\t')" >> "$res/gpu_memory.tsv"
}

if [ -n "$eval_command" ]; then
    : > "$res/eval_memory.txt"
    for i in $(seq 1 "$EVAL_REPEATS"); do
        gpu_memory "before eval_command_$i"
        timed "eval_command_$i" 7200 in_image "$EVAL_IMAGE" "$work/fork" "$eval_command"
        gpu_memory "after eval_command_$i"
        {
            echo "eval_command_$i:"
            grep -E "starting: vllm serve|gpu memory|judge peak GPU memory|refused" "$res/eval_command_$i.log" \
                || echo "  (no memory or launch lines in the log)"
        } >> "$res/eval_memory.txt"
    done
fi

python3 - "$res/timings.tsv" > "$res/summary.txt" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
other = sum(int(r["seconds"]) for r in rows if r["step"].startswith("run_command") or r["step"] == "downloads")
print(f"{'step':28s} {'seconds':>8s} {'exit':>5s} {'limit':>6s}  verdict")
for r in rows:
    limit = int(r["limit_seconds"])
    over = limit and int(r["seconds"]) > limit
    verdict = "FAILED" if r["exit"] != "0" else ("OVER LIMIT" if over else "ok")
    print(f"{r['step']:28s} {r['seconds']:>8s} {r['exit']:>5s} {limit or '-':>6}  {verdict}")
print(f"run.command and downloads: {other} s of the 1800 s that everything apart from training and eval has "
      f"({'ok' if other <= 1800 else 'OVER LIMIT'}), counting downloads there (the strict reading)")
PY
if [ -s "$res/eval_memory.txt" ]; then
    {
        echo
        echo "GPU memory (MiB, nvidia-smi on GPU 0):"
        column -t -s "$(printf '\t')" "$res/gpu_memory.tsv" 2>/dev/null || cat "$res/gpu_memory.tsv"
        echo
        echo "From the eval's own log (the launch lines, free GiB as the judge loads, the judge's peak):"
        cat "$res/eval_memory.txt"
    } >> "$res/summary.txt"
fi
cat "$res/summary.txt"
date -u +"finished %Y-%m-%dT%H:%M:%SZ" >> "$res/machine.txt"
