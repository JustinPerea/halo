# A 5-step smoke run of the LoRA SFT config, with the two checks for the first GPU session
# (halo/implementation-notes.md, "Left for the first session on the private copy").
# Run inside the Halo 1.3.0 Hopper image on one H100 or H200, through bash:
#   bash smoke.sh DATA.jsonl OUT_DIR [HALO_DIR]
# DATA is the dataset build's halo_train.jsonl. HALO_DIR is the Halo checkout the image holds (/workspace).
# Writes OUT_DIR/smoke.log and OUT_DIR/config.yaml, and exits non-zero when a check or the run fails.
set -uo pipefail

data="$1"
out="$2"
halo="${3:-/workspace}"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$out"
log="$out/smoke.log"
: > "$log"

say() { echo "$*" | tee -a "$log"; }

say "check 1: the modules that pull in the three new imports"
if ! python -c "import halo.model_loading.model_preparation, halo.model_loading.finalization; print('imports ok')" \
    >> "$log" 2>&1; then
    say "STOP: the import check failed (report it in the organisers' Discord; the branch itself is at fault)"
    exit 3
fi
python - >> "$log" 2>&1 <<'PY'
import importlib
for name in ("torch", "transformers", "peft", "trl", "datasets", "pyarrow", "yaml"):
    m = importlib.import_module(name)
    print(name, getattr(m, "__version__", "?"))
PY
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader >> "$log" 2>&1

python "$here/with_dataset.py" "$here/sft_feeling_lines_lora.yaml" "$data" "$out/config.yaml" | tee -a "$log"

say "smoke: 5 steps"
start=$(date +%s)
(cd "$halo" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py \
    "$out/config.yaml" --max_steps=5 --output_dir="$out/checkpoints" --save_strategy=no --report_to=none) \
    >> "$log" 2>&1
rc=$?
say "smoke: exit code $rc after $(( $(date +%s) - start )) s"

say "check 2: the Triton warning about fla's gated delta-rule chunk backward"
if grep -F "miscompiles fla's gated delta-rule chunk backward" "$log" > /dev/null; then
    say "STOP: the warning is in the log; read agent-docs/models/qwen3_5.md again before the full run"
    exit 4
fi
say "check 2: not in the log"
exit "$rc"
