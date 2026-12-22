# Dockerfile
#
# The API and the index worker: one Python image with a target for each, so they share every layer.
#
#   docker build --target api -t codebase-rag-api .
#   docker build --target worker -t codebase-rag-worker .
#
# docker-compose.yml builds both. Embeddings run on the CPU here (onnxruntime from fastembed).

FROM python:3.12.16-slim-trixie AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# git clones GitHub repos for indexing
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 rag
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=rag:rag . .
# Named volumes mounted here start with this ownership, so the non-root user can write to them.
RUN mkdir -p /data/repos /data/models && chown -R rag:rag /data

USER rag
ENV RAG_REPO_CACHE=/data/repos \
    FASTEMBED_CACHE_PATH=/data/models \
    RAG_EMBEDDING_DEVICE=cpu

FROM base AS api
EXPOSE 8000
CMD ["python", "-m", "api", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS worker
CMD ["python", "-m", "api.worker"]
