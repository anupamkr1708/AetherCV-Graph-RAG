#!/usr/bin/env sh
set -eu

echo "[entrypoint] Waiting for PostgreSQL..."
python - <<'PY'
import os
import socket
import sys
import time
from urllib.parse import urlparse

raw = os.getenv("DATABASE_URL")
if not raw:
    sys.exit("DATABASE_URL is not set")

url = raw
if url.startswith("postgres://"):
    url = "postgresql://" + url[len("postgres://"):]

parsed = urlparse(url)
host = parsed.hostname
port = parsed.port or 5432

if not host:
    sys.exit("DATABASE_URL does not contain a host")

deadline = time.time() + int(os.getenv("DB_WAIT_TIMEOUT", "90"))
last_error = None

while time.time() < deadline:
    try:
        with socket.create_connection((host, port), timeout=5):
            print(f"[entrypoint] PostgreSQL reachable at {host}:{port}")
            sys.exit(0)
    except OSError as exc:
        last_error = exc
        time.sleep(2)

sys.exit(f"PostgreSQL not reachable at {host}:{port}: {last_error}")
PY

echo "[entrypoint] Waiting for Redis..."
python - <<'PY'
import os
import socket
import sys
import time

host = os.getenv("REDIS_HOST", "redis")
port = int(os.getenv("REDIS_PORT", "6379"))
deadline = time.time() + int(os.getenv("REDIS_WAIT_TIMEOUT", "60"))
last_error = None

while time.time() < deadline:
    try:
        with socket.create_connection((host, port), timeout=5):
            print(f"[entrypoint] Redis reachable at {host}:{port}")
            sys.exit(0)
    except OSError as exc:
        last_error = exc
        time.sleep(2)

sys.exit(f"Redis not reachable at {host}:{port}: {last_error}")
PY

if [ -d "migrations" ] || [ -d "alembic" ]; then
    echo "[entrypoint] Running Alembic migrations..."
    alembic -c deployment/alembic.ini upgrade head
else
    echo "[entrypoint] No Alembic migration directory found; skipping migrations."
fi

echo "[entrypoint] Starting API..."
exec gunicorn main:app \
    --worker-class uvicorn.workers.UvicornWorker \
    --workers "${WEB_CONCURRENCY:-1}" \
    --bind "0.0.0.0:${PORT:-8000}" \
    --timeout 300 \
    --keep-alive 5 \
    --access-logfile - \
    --error-logfile - \
    --log-level "${LOG_LEVEL:-info}"
