#!/usr/bin/env bash
set -euo pipefail

# Usage: ./scripts/run_dev.sh
# Starts docker services (redis, qdrant), then uvicorn server and RQ worker in background.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "Starting docker services (redis, qdrant)..."
docker compose up -d redis qdrant

source "$ROOT_DIR/api/venv/bin/activate"
cd "$ROOT_DIR/api"

echo "Starting uvicorn server..."
uvicorn server:app --host 0.0.0.0 --port 8001 --reload &
SERVER_PID=$!

echo "Starting RQ worker..."
python worker.py &
WORKER_PID=$!

cleanup() {
  echo "Stopping processes..."
  kill $SERVER_PID $WORKER_PID 2>/dev/null || true
}

trap cleanup INT TERM

echo "Server PID: $SERVER_PID, Worker PID: $WORKER_PID"
wait $SERVER_PID $WORKER_PID
