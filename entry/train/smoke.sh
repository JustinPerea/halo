# A 5-step smoke run of the LoRA SFT config for Ministral 3 8B, with the checks for the first paid GPU session.
# Run inside the Halo 1.3.0 Hopper image on one H100 or H200, through bash:
#   bash smoke.sh DATA.jsonl OUT_DIR [HALO_DIR [CONFIG]]
# DATA is the dataset build's halo_train.jsonl. HALO_DIR is the Halo checkout the image holds (/workspace).
# CONFIG defaults to the Ministral config beside this script.
# Writes OUT_DIR/smoke.log and OUT_DIR/config.yaml, saves the adapter at OUT_DIR/checkpoints/checkpoint-5, and exits
# non-zero when a check or the run fails.
set -uo pipefail

data="$1"
out="$2"
halo="${3:-/workspace}"
here="$(cd "$(dirname "$0")" && pwd)"
config="${4:-$here/sft_feeling_lines_lora_ministral3.yaml}"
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

python "$here/with_dataset.py" "$config" "$data" "$out/config.yaml" | tee -a "$log"

say "check D-07: the template adds no default system prompt to our rows"
python - "$out/config.yaml" "$data" >> "$log" 2>&1 <<'PY'
import json
import sys

import yaml
from transformers import AutoTokenizer

cfg = yaml.safe_load(open(sys.argv[1]))
tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], revision=cfg["model_revision"])
n = 0
with open(sys.argv[2], encoding="utf-8") as f:
    for line in f:
        if n == 200:
            break
        messages = json.loads(line)["messages"]
        rendered = tok.apply_chat_template(messages, tokenize=False)
        own = [m["content"] for m in messages if m["role"] == "system"]
        if "The current date is" in rendered or not own or any(s not in rendered for s in own):
            print("STOP: D-07 row", n, "renders with a default system prompt or without its own")
            sys.exit(5)
        n += 1
if n == 0:
    print("STOP: D-07 the dataset has no rows")
    sys.exit(5)
print(f"check D-07: {n} rows rendered, own system turn, no default system prompt")
PY
rc=$?
if [ "$rc" -ne 0 ]; then
    tail -n 3 "$log"
    say "STOP: D-07 (rendered rows carry a default system prompt or lack their own; see the log)"
    exit 5
fi
grep -F "check D-07:" "$log" | tail -n 1

say "smoke: 5 steps"
start=$(date +%s)
(cd "$halo" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py \
    "$out/config.yaml" --max_steps=5 --output_dir="$out/checkpoints" --save_strategy=steps --save_steps=5 \
    --report_to=none) >> "$log" 2>&1
rc=$?
say "smoke: exit code $rc after $(( $(date +%s) - start )) s"

say "attention implementation Halo chose:"
grep -i -m 3 -E "attn_implementation|attention implementation|flash_attention|sdpa" "$log" | tee -a "$log" \
    || say "(no attention line in the log)"

say "check adapter: the keys of checkpoint-5"
python - "$out/checkpoints/checkpoint-5/adapter_model.safetensors" >> "$log" 2>&1 <<'PY'
import json
import os
import struct
import sys

path = sys.argv[1]
if not os.path.exists(path):
    print("STOP: adapter file missing:", path)
    sys.exit(6)
with open(path, "rb") as f:
    (n,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(n))
header.pop("__metadata__", None)
keys = sorted(header)
if not keys:
    print("STOP: adapter holds zero tensors")
    sys.exit(6)
prefix = "base_model.model.model.language_model.layers."
bad = [k for k in keys if not k.startswith(prefix)]
for k in keys[:3]:
    print("adapter key", k, header[k]["dtype"])
print(f"adapter tensors: {len(keys)} (expected 476 for 34 layers)")
if bad:
    print("STOP: adapter keys outside the language model's layers:", bad[:3])
    sys.exit(6)
PY
arc=$?
grep -E "^(adapter |STOP: adapter)" "$log" | tail -n 6
if [ "$arc" -ne 0 ]; then
    say "STOP: adapter (missing, empty, or keys outside the language model's layers; see the log)"
    exit 6
fi
exit "$rc"
