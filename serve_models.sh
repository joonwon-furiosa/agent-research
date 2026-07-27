#!/usr/bin/env bash
# Start the three furiosa-llm OpenAI-compatible endpoints in detached screen sessions.
# Safe to re-run: skips any port that already answers /v1/models.
set -euo pipefail
cd "$(dirname "$0")"

if [ -f .env ]; then
  set -a; . ./.env; set +a
fi

LOG_DIR="${SERVE_LOG_DIR:-/tmp/furiosa-serve-logs}"
mkdir -p "$LOG_DIR"

MAIN_MODEL="${MAIN_MODEL:-furiosa-ai/Qwen3-32B-FP8}"
SUB1_MODEL="${SUB1_MODEL:-furiosa-ai/Llama-3.1-8B-Instruct}"
SUB2_MODEL="${SUB2_MODEL:-furiosa-ai/Qwen3-8B-FP8}"
MAIN_PORT="${MAIN_PORT:-8000}"
SUB1_PORT="${SUB1_PORT:-8001}"
SUB2_PORT="${SUB2_PORT:-8002}"
WAIT_SECS="${SERVE_READY_TIMEOUT:-600}"

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "error: required command not found: $1" >&2
    exit 1
  }
}

need_cmd screen
need_cmd furiosa-llm
need_cmd curl

models_ready() {
  local port="$1"
  curl -sf --connect-timeout 2 --max-time 5 "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1
}

start_one() {
  local name="$1" port="$2" cmd="$3"
  if models_ready "$port"; then
    echo "[serve] :${port} already up — skip screen '${name}'"
    return 0
  fi
  if screen -list 2>/dev/null | grep -q "[.]${name}[[:space:]]"; then
    echo "[serve] screen '${name}' exists but :${port} not ready yet — waiting"
    return 0
  fi
  local log="${LOG_DIR}/${port}.log"
  echo "[serve] starting screen '${name}' on :${port}"
  echo "[serve]   $cmd"
  # shellcheck disable=SC2086
  screen -dmS "$name" bash -lc "$cmd 2>&1 | tee '${log}'"
}

start_one "qwen32b" "$MAIN_PORT" \
  "furiosa-llm serve ${MAIN_MODEL} --devices npu:0,npu:1,npu:2,npu:3 --port ${MAIN_PORT}"
start_one "llama8b" "$SUB1_PORT" \
  "furiosa-llm serve ${SUB1_MODEL} --devices npu:4,npu:5 -dp 2 --port ${SUB1_PORT}"
start_one "qwen8b" "$SUB2_PORT" \
  "furiosa-llm serve ${SUB2_MODEL} --devices npu:6,npu:7 -dp 2 --port ${SUB2_PORT}"

echo "[serve] waiting up to ${WAIT_SECS}s for :${MAIN_PORT}/:${SUB1_PORT}/:${SUB2_PORT}"
deadline=$((SECONDS + WAIT_SECS))
while (( SECONDS < deadline )); do
  ok=0
  models_ready "$MAIN_PORT" && ok=$((ok + 1))
  models_ready "$SUB1_PORT" && ok=$((ok + 1))
  models_ready "$SUB2_PORT" && ok=$((ok + 1))
  if (( ok == 3 )); then
    echo "[serve] all three model endpoints ready"
    screen -ls || true
    exit 0
  fi
  sleep 5
done

echo "[serve] timed out waiting for model endpoints" >&2
for p in "$MAIN_PORT" "$SUB1_PORT" "$SUB2_PORT"; do
  if models_ready "$p"; then
    echo "  :${p} OK"
  else
    echo "  :${p} NOT READY — see ${LOG_DIR}/${p}.log"
  fi
done
exit 1
