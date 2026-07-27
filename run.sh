#!/usr/bin/env bash
# Research Swarm — launch script
# Optionally brings up furiosa-llm model serves in screen, then starts the demo UI.
set -euo pipefail
cd "$(dirname "$0")"

# Load .env if present
if [ -f .env ]; then
  set -a; . ./.env; set +a
fi

PORT="${PORT:-8080}"
# auto: start model serves when furiosa-llm is on PATH
# 1/true: always try   0/false: skip
START_MODEL_SERVES="${START_MODEL_SERVES:-auto}"

should_start_serves() {
  case "${START_MODEL_SERVES,,}" in
    0|false|no|off) return 1 ;;
    1|true|yes|on) return 0 ;;
    auto|*) command -v furiosa-llm >/dev/null 2>&1 ;;
  esac
}

if should_start_serves; then
  echo "Research Swarm: ensuring model endpoints via ./serve_models.sh"
  ./serve_models.sh
else
  echo "Research Swarm: skipping model serves (START_MODEL_SERVES=${START_MODEL_SERVES})"
fi

echo "Research Swarm starting on :${PORT} (RESEARCH_MODE=${RESEARCH_MODE:-auto})"
exec uvicorn app:app --host 0.0.0.0 --port "${PORT}"
