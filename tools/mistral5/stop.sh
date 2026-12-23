#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
export NEMO_DIR="${NEMO_DIR:-$HOME/models/mistral-nano}"
PORT=${PORT:-1234}
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) || exit 2
model="$NEMO_DIR/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf"
for pid in $(pgrep -u "$UID" -x rustingstrata || true); do
  exe=$(readlink "/proc/$pid/exe" || true)
  [[ ${exe%" (deleted)"} == "$ROOT/target/release/rustingstrata" ]] || continue
  mapfile -d '' -t args <"/proc/$pid/cmdline" || continue
  [[ ${args[1]:-} == serve ]] || continue
  selected_model='' selected_addr=''
  for ((i=2; i<${#args[@]}; ++i)); do
    case "${args[i]}" in
      --model) selected_model=${args[i+1]:-} ;;
      --addr) selected_addr=${args[i+1]:-} ;;
    esac
  done
  [[ "$selected_model" == "$model" && "$selected_addr" == "127.0.0.1:$PORT" ]] || continue
  echo "Arresto Mistral Nano 5, PID $pid"
  kill -TERM "$pid"
  for i in {1..60}; do
    if ! kill -0 "$pid" 2>/dev/null; then echo "Mistral Nano 5 fermato"; exit 0; fi
    sleep 1
  done
  echo "Processo ancora attivo" >&2
  exit 1
done
echo "Nessun processo Mistral Nano 5 sulla porta $PORT"
