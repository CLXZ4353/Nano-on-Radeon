#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
dir="${NEMO_DIR:-$HOME/models/mistral-nano}"
# Vulkan has the specialized long-context kernels. HIP is opt-in.
backend="${NEMO_BACKEND:-vulkan}"
case "$backend" in
  vulkan) ;;
  hip)
    export STRATA_NEMO_PROMPT_GPU=0
    if [[ -n "${ROCM_PATH:-}" ]]; then
      export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    ;;
  *) echo "NEMO_BACKEND must be vulkan or hip" >&2; exit 2 ;;
esac
# Keep host weights file-backed so the OS can reclaim pages as the host KV grows.
export STRATA_NEMO_RAM="${STRATA_NEMO_RAM:-0}"
# Let the engine size the weight budget from free VRAM unless the user overrides it.
export STRATA_PRELOAD=0 STRATA_NEMO_FAST=1
# Keep prompt residuals and attention projections on the Radeon. Set 0 for host I/O.
export STRATA_NEMO_PROMPT_GPU="${STRATA_NEMO_PROMPT_GPU:-1}"
export STRATA_NEMO_NOSPEC=1 STRATA_NEMO_NOMTP=1 STRATA_NEMO_WARM_EXPERTS=1
# Keep the existing FP16 cache precision and overlap host reads with device work.
if [[ "${NEMO_LONG_OPT:-1}" == 1 ]]; then
  # Keep the last sparse attention batches full by spreading any shortfall early.
  export STRATA_NEMO_BALANCE="${STRATA_NEMO_BALANCE:-1}"
  export STRATA_NEMO_DEFER_DOWN="${STRATA_NEMO_DEFER_DOWN:-1}"
  # Stream expert matrices directly into coherent device-local memory when available.
  export STRATA_NEMO_BAR="${STRATA_NEMO_BAR:-1}"
  export STRATA_NEMO_HOST_HALF=1 STRATA_NEMO_REWARM=1 STRATA_NEMO_ASYNC_ROUTE=1
fi
# https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
# Preserve explicit CLI overrides and avoid inherited GGUF filtering.
sampling=()
for spec in --temp=1.0 --top-p=1.0 --min-p=0.005 --top-k=0 --repeat-penalty=1.0; do
  flag=${spec%%=*}
  for arg in "$@"; do
    if [[ "$arg" == "$flag" || "$arg" == "$flag="* ]]; then continue 2; fi
  done
  sampling+=("$spec")
done
vision=()
if [[ -f "$dir/mmproj-Nano-95B-A7B-F16.gguf" && "${NEMO_VISION:-1}" != 0 ]]; then
  export STRATA_NEMO_VISION_VK="${STRATA_NEMO_VISION_VK:-1}"
  vision=(--mmproj "$dir/mmproj-Nano-95B-A7B-F16.gguf")
fi
exec target/release/rustingstrata serve --backend "$backend" \
  "${vision[@]}" \
  --model "$dir/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf" \
  --addr "${NEMO_ADDR:-127.0.0.1:1235}" --ctx "${NEMO_CTX:-262144}" "${sampling[@]}" "$@"
