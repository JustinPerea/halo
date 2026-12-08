# The clean-machine rehearsal in one step, from the entry folder of the private copy (the competition fork's
# layout, where competition/ sits beside this folder):
#   bash rehearsal/go.sh INSTANCE
# It refuses to start until the rehearsal can pass: the Brev CLI is signed in, the instance exists, the working
# tree is clean, the manifest holds the three commands, and the Hub repositories it names (finetune.checkpoint and
# finetune.dataset) answer without a token, because the judges' rerun has none. Then it bundles the current branch
# (a git bundle: no token on the machine and nothing pushed anywhere) and runs brev_rehearsal.sh, which deletes the
# instance at the end. The downloads step comes from the eval command (rehearse.sh). Settings passed through:
# TRAIN_IMAGE (default the Hopper image, for an H100), EVAL_IMAGE, EVAL_REPEATS, SKIP_TRAIN, RUN_REPEATS,
# PREFETCH_COMMAND. CHECK_ONLY=1 runs the checks and stops before anything is bundled or rented time is used.
set -uo pipefail

inst="${1:?usage: bash rehearsal/go.sh INSTANCE}"
here="$(cd "$(dirname "$0")" && pwd)"
top="$(cd "$here/../.." && pwd)"
manifest="$top/competition/submission.yaml"
HUB="${HUB_ENDPOINT:-https://huggingface.co}"
fail=0
no() { echo "NOT READY: $*"; fail=1; }

[ -f "$manifest" ] || { echo "NOT READY: no $manifest (run this from the private copy's entry folder)"; exit 1; }
command -v brev > /dev/null || no "the Brev CLI is not installed"
if command -v brev > /dev/null; then
    list="$(brev ls 2>&1)" || no "brev ls failed (sign in with brev login, in a terminal): $list"
    case "$list" in *"$inst"*) ;; *) no "no Brev instance named $inst (create it in the console first; CHECKLIST.md)";; esac
fi
[ -z "$(git -C "$top" status --porcelain)" ] || no "the working tree of $top has uncommitted changes"
branch="$(git -C "$top" rev-parse --abbrev-ref HEAD)"

value() {  # value SECTION KEY: the quoted value of '  KEY: "..."' under the top-level SECTION (no YAML library)
    awk -v sec="$1" -v key="$2" '
        /^[^[:space:]#]/ { inside = ($0 ~ "^" sec ":") }
        inside && $0 ~ "^[[:space:]]+" key ":[[:space:]]*\"" {
            sub("^[[:space:]]+" key ":[[:space:]]*\"", ""); sub("\".*", ""); print; exit
        }' "$manifest"
}
for field in run.command finetune.command finetune.eval_command; do
    [ -n "$(value "${field%%.*}" "${field#*.}")" ] || no "the manifest's $field is empty"
done
checkpoint="$(value finetune checkpoint)"
dataset="$(value finetune dataset)"
public() {  # public KIND ID: the Hub answers 200 for it without a token
    local code
    code="$(curl -s -o /dev/null -w '%{http_code}' "$HUB/api/$1/$2")"
    [ "$code" = "200" ] || no "the Hub $1 repository $2 is not public (HTTP $code without a token)"
}
public models "$checkpoint"
public datasets "$dataset"

if [ "$fail" != "0" ]; then echo "stopped before anything was bundled or run"; exit 1; fi
echo "ready: branch $branch at $(git -C "$top" rev-parse --short HEAD), instance $inst, $checkpoint, $dataset"
if [ "${CHECK_ONLY:-0}" = "1" ]; then exit 0; fi

bundle="$(mktemp -d)/fork.bundle"
git -C "$top" bundle create "$bundle" "$branch" || exit 1
export TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
bash "$here/brev_rehearsal.sh" "$inst" "$bundle" "$branch" ${RESULTS_DIR:+"$RESULTS_DIR"}
rc=$?
rm "$bundle" && rmdir "$(dirname "$bundle")"
echo "next: put the instance hours in notes/platform-ledger.md and send results/summary.txt to the coordinator"
exit "$rc"
