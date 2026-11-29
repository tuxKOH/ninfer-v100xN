#!/usr/bin/env bash
set -euo pipefail

if (( $# < 7 || $# > 8 )); then
    echo "usage: run.sh BENCH PYTHON ARTIFACT DRAFT_DIR PROMPT_2K PROMPT_85K RESULTS [all|fixed|thinking]" >&2
    exit 2
fi
bench=$1
python=$2
artifact=$3
draft_dir=$4
prompt_short=$5
prompt_long=$6
results=$7
phase=${8:-all}
case "$phase" in
    all) requests=8 ;;
    fixed|thinking) requests=4 ;;
    *) echo "unknown phase: $phase" >&2; exit 2 ;;
esac
source_dir=$(dirname "$(realpath "$0")")
mkdir -p "$results"
temp=$(mktemp -d)
socket="$temp/draft.sock"
draft_pid=

cleanup() {
    if [[ -n "$draft_pid" ]]; then
        kill "$draft_pid" 2>/dev/null || true
        wait "$draft_pid" 2>/dev/null || true
    fi
    rm -f "$socket"
    rmdir "$temp" 2>/dev/null || true
}
trap cleanup EXIT

measure() {
    local report=$1
    shift
    "$bench" "$artifact" "$@" > "$results/$report.json" 2> "$results/$report.log"
}

"$python" "$source_dir/worker.py" "$artifact" "$draft_dir" "$socket" --requests "$requests" \
    > "$results/worker.log" 2>&1 &
draft_pid=$!
for (( second=0; second<180; ++second )); do
    [[ -S "$socket" ]] && break
    kill -0 "$draft_pid"
    sleep 1
done
test -S "$socket"

export NINFER_DSPINE_SOCKET="$socket"
if [[ "$phase" != thinking ]]; then
    for drafts in 7 15; do
        export NINFER_DSPINE_DRAFTS="$drafts"
        measure "dspine$drafts-2048-eager" "$prompt_short" 2048 256 dspine eager
        measure "dspine$drafts-85000-eager" "$prompt_long" 85000 256 dspine eager
    done
fi
if [[ "$phase" != fixed ]]; then
    for drafts in 7 15; do
        export NINFER_DSPINE_DRAFTS="$drafts"
        for effort in xhigh medium; do
            measure "dspine$drafts-$effort-eager" "$source_dir/frontend-task.txt" 0 4096 \
                dspine eager "$effort"
        done
    done
fi
wait "$draft_pid"
draft_pid=
