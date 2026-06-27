#!/usr/bin/env bash
# Research Swarm — launch script
set -euo pipefail
cd "$(dirname "$0")"

# Load .env if present
if [ -f .env ]; then
  set -a; . ./.env; set +a
fi

PORT="${PORT:-8080}"
echo "Research Swarm starting on :${PORT} (RESEARCH_MODE=${RESEARCH_MODE:-auto})"
exec uvicorn app:app --host 0.0.0.0 --port "${PORT}"
