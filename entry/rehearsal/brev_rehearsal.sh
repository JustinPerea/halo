# Drive one rehearsal on an NVIDIA Brev instance from this machine, and delete the instance at the end.
#   bash brev_rehearsal.sh INSTANCE REPO_URL BRANCH [LOCAL_RESULTS_DIR]
# The instance is created by hand in the Brev console first (pick the offer; see CHECKLIST.md). This script
# syncs the SSH config (brev refresh), copies rehearse.sh over, runs it, copies the results back and then
# deletes the instance, also when a step fails or the script is interrupted: the cheapest offers cannot be
# stopped, and an idle instance still costs credit. Environment settings for rehearse.sh (TRAIN_IMAGE,
# EVAL_IMAGE, EVAL_REPEATS, SKIP_TRAIN, RUN_REPEATS, PREFETCH_COMMAND) are passed through when set. REPO_URL may
# be a local git bundle file (rehearsal/go.sh makes one), copied over before the run.
set -uo pipefail

inst="$1"
repo_url="$2"
branch="$3"
local_dir="${4:-./rehearsal-results-$(date +%Y%m%d-%H%M%S)}"
here="$(cd "$(dirname "$0")" && pwd)"
remote_dir="rehearsal"

cleanup() {
    echo "deleting instance $inst"
    brev delete "$inst" || echo "DELETE FAILED: delete $inst in the Brev console now"
}
trap cleanup EXIT

brev refresh || exit 1
ssh -o StrictHostKeyChecking=accept-new "$inst" "mkdir -p $remote_dir" || exit 1
scp "$here/rehearse.sh" "$inst:$remote_dir/rehearse.sh" || exit 1
if [ -f "$repo_url" ]; then
    # A git bundle of the branch: copied over and cloned from there, so no token goes onto the machine.
    scp "$repo_url" "$inst:$remote_dir/fork.bundle" || exit 1
    repo_url="fork.bundle"  # rehearse.sh runs in $remote_dir, so the clone reads it there
fi

pass=""
for v in TRAIN_IMAGE EVAL_IMAGE EVAL_REPEATS SKIP_TRAIN RUN_REPEATS PREFETCH_COMMAND; do
    if [ -n "${!v:-}" ]; then pass="$pass $v=$(printf %q "${!v}")"; fi
done
ssh "$inst" "cd $remote_dir && env$pass bash rehearse.sh $(printf %q "$repo_url") $(printf %q "$branch") work"
rc=$?

mkdir -p "$local_dir"
scp -r "$inst:$remote_dir/work/results" "$local_dir/" || echo "could not copy the results back"
echo "rehearsal exit code $rc; results in $local_dir/results"
exit "$rc"
