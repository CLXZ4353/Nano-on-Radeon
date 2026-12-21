#!/usr/bin/env bash
# Mistral Nano 5 Gyro-M-Fast, Vulkan RX 7800 XT.
set -euo pipefail
ROOT="$HOME/rustingstrata-fix"
PORT=${PORT:-1234}
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) || exit 2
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
