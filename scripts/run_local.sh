#!/usr/bin/env bash
# Run the backend and frontend locally (without Docker), for development.
set -euo pipefail

# Load .env if present.
if [ -f .env ]; then set -a; . ./.env; set +a; fi

export PPX_BACKEND_URL="${PPX_BACKEND_URL:-http://localhost:8000}"

echo "Starting FastAPI backend on :${PPX_API_PORT:-8000} ..."
uvicorn app.main:app --host "${PPX_API_HOST:-0.0.0.0}" --port "${PPX_API_PORT:-8000}" &
BACKEND_PID=$!
trap 'kill $BACKEND_PID 2>/dev/null || true' EXIT

# Give the backend a moment to boot.
sleep 3

echo "Starting Streamlit frontend on :8501 ..."
streamlit run frontend/streamlit_app.py --server.port 8501 --server.address 0.0.0.0

wait $BACKEND_PID
