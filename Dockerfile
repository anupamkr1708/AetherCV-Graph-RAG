FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    PORT=8000

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        libgomp1 \
        libopenblas0 \
        libpq5 \
        libstdc++6 && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (Docker cache friendly)
COPY deployment/requirements-prod.txt /tmp/requirements-prod.txt

RUN pip install --upgrade pip && \
    pip install \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/requirements-prod.txt

# Copy application
COPY ai ./ai
COPY app ./app
COPY monitoring ./monitoring
COPY scripts ./scripts
COPY graph_data ./graph_data
COPY data ./data
COPY datasets/processed ./datasets/processed
COPY datasets/metadata ./datasets/metadata
COPY deployment ./deployment
COPY main.py .

# Create runtime user
RUN useradd --create-home --shell /usr/sbin/nologin appuser && \
    mkdir -p /app/.cache/huggingface && \
    chmod +x \
        /app/deployment/entrypoint.sh \
        /app/deployment/healthcheck.sh && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=120s \
    --retries=3 \
    CMD /app/deployment/healthcheck.sh

ENTRYPOINT ["/app/deployment/entrypoint.sh"]