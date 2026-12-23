#!/usr/bin/env bash
# Compatibility profile for the original 16 GiB benchmark.
set -eu
export NEMO_DIR="${NEMO_DIR:-$HOME/qwen4-strata/models-mistral-gyro}"
export STRATA_DS_GPU_EXPERTS="${STRATA_DS_GPU_EXPERTS:-12.4}"
exec "$(dirname "$0")/nemo-radeon.sh" "$@"
