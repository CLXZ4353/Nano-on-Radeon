#!/usr/bin/env bash
# Mistral Nano 5 Gyro-M-Fast, Vulkan RX 7800 XT.
set -euo pipefail
ROOT="$HOME/rustingstrata-fix"
export NEMO_DIR="${NEMO_DIR:-$HOME/Desktop/mistral5/ddb3861}"
# RX 7800 XT defaults. The launcher enables fast decode and GPU prefill.
export NEMO_BACKEND="${NEMO_BACKEND:-vulkan}"
export NEMO_LONG_OPT="${NEMO_LONG_OPT:-1}"
# Preserve FP16 KV. Split residency requires extra private RAM at load time.
export STRATA_NEMO_TURNS="${STRATA_NEMO_TURNS:-1}"
export STRATA_NEMO_SPLIT="${STRATA_NEMO_SPLIT:-1}"
if [[ "$STRATA_NEMO_SPLIT" == 1 ]]; then
  export STRATA_NEMO_RAM=1 MESA_SHADER_CACHE_DISABLE=true
fi
PORT=${PORT:-1234}
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) || exit 2
for file in NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf mmproj-Nano-95B-A7B-F16.gguf; do
  [[ -r "$NEMO_DIR/$file" ]] || { echo "File mancante: $NEMO_DIR/$file" >&2; exit 1; }
done
export NEMO_ADDR=127.0.0.1:$PORT
url=http://$NEMO_ADDR
log="$HOME/.local/state/mistral5/server-$PORT.log"
mkdir -p "$(dirname "$log")"
exec 9>"$log.lock"
flock -n 9 || { echo "Avvio già in corso sulla porta $PORT"; exit 1; }
ready() {
  curl -fsS -m 3 "$url/health" 2>/dev/null | grep -q '"status":"ok"'
}
if ready; then echo "Mistral Nano 5 già attivo su $url/v1"; exit 0; fi
if [[ -n $(ss -H -ltn "sport = :$PORT") ]]; then
  echo "Porta $PORT occupata. Controlla $log se il modello si sta caricando." >&2
  exit 1
fi
[[ -x "$ROOT/target/release/rustingstrata" && -x "$ROOT/tools/nemo-7800xt.sh" ]] || { echo "Build o launcher mancante in $ROOT" >&2; exit 1; }
unset STRATA_NEMO_TOKEN_TRACE STRATA_NEMO_LEGACY_IO STRATA_DS_PROF STRATA_VK_PROF
setsid nohup "$ROOT/tools/nemo-7800xt.sh" >>"$log" 2>&1 </dev/null 9>&- &
pid=$!
echo "Avvio su $url/v1. Log in $log"
for i in {1..360}; do
  sleep 2
  if ! kill -0 "$pid" 2>/dev/null; then tail -10 "$log" >&2; exit 1; fi
  if ready; then echo "Mistral Nano 5 pronto su $url/v1"; exit 0; fi
done
echo "Caricamento non confermato. Controlla $log" >&2
exit 1
