#!/usr/bin/env bash
# Run with the main server stopped so both processes have the same VRAM available.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
pid=
stop_server() {
    if [[ -n "$pid" ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" || true
        pid=
    fi
}
trap 'stop_server; rm -rf "$tmp"' EXIT
export STRATA_DS_GPU_EXPERTS=15.0 STRATA_NEMO_TOKEN_TRACE=1 NEMO_ADDR=127.0.0.1:1236
for mode in reference optimized; do
    if [[ "$mode" == reference ]]; then
        export STRATA_NEMO_LEGACY_IO=1
    else
        unset STRATA_NEMO_LEGACY_IO
    fi
    echo "$mode"
    tools/nemo-7800xt.sh >"$tmp/$mode.log" 2>&1 &
    pid=$!
    until grep -q 'loaded Nemo' "$tmp/$mode.log"; do
        kill -0 "$pid" 2>/dev/null || { tail "$tmp/$mode.log"; exit 1; }
        sleep 1
    done
    python3 tools/bench-nemo.py --warm >"$tmp/$mode.out"
    stop_server
    grep 'done:' "$tmp/$mode.log"
    grep '^TOKEN_IDS' "$tmp/$mode.log" >"$tmp/$mode.ids"
    [[ $(wc -l <"$tmp/$mode.ids") -eq 6 ]]
done
cmp "$tmp/reference.ids" "$tmp/optimized.ids"
echo 'All six generated token sequences and stop flags match.'
