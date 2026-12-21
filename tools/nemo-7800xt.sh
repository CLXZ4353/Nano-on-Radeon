#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
dir="${NEMO_DIR:-$HOME/qwen4-strata/models-mistral-gyro}"
# Keep host weights file-backed so the OS can reclaim pages as the host KV grows.
export STRATA_NEMO_RAM="${STRATA_NEMO_RAM:-0}"
export STRATA_PRELOAD=0 STRATA_DS_GPU_EXPERTS="${STRATA_DS_GPU_EXPERTS:-12.4}" STRATA_NEMO_FAST=1
export STRATA_NEMO_NOSPEC=1 STRATA_NEMO_NOMTP=1 STRATA_NEMO_WARM_EXPERTS=1
# Keep the existing FP16 cache precision and overlap host reads with device work.
if [[ "${NEMO_LONG_OPT:-1}" == 1 ]]; then
  export STRATA_NEMO_HOST_HALF=1 STRATA_NEMO_REWARM=1 STRATA_NEMO_ASYNC_ROUTE=1
fi
vision=()
if [[ -f "$dir/mmproj-Nano-95B-A7B-F16.gguf" && "${NEMO_VISION:-1}" != 0 ]]; then
  vision=(--mmproj "$dir/mmproj-Nano-95B-A7B-F16.gguf")
fi
exec target/release/rustingstrata serve --backend vulkan \
  "${vision[@]}" \
  --model "$dir/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf" \
  --addr "${NEMO_ADDR:-127.0.0.1:1235}" --ctx "${NEMO_CTX:-262144}" "$@"
