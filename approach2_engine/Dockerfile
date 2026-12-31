# Approach 2 Stateless Outfit-First Engine Server (CPU-only FastAPI)
# Build from repository root:
#   docker build -f approach2_engine/Dockerfile -t approach2-engine .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

COPY approach2_engine/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY approach2_engine /app/approach2_engine
COPY approach2_worker/__init__.py /app/approach2_worker/__init__.py
COPY approach2_worker/poses.py /app/approach2_worker/poses.py
COPY approach2_worker/zindex_compiler.py /app/approach2_worker/zindex_compiler.py
COPY approach2_worker/hair_styles.py /app/approach2_worker/hair_styles.py
COPY approach2_worker/watch_styles.py /app/approach2_worker/watch_styles.py
COPY approach2_worker/r2_client.py /app/approach2_worker/r2_client.py
COPY runpod/bootstrap.sh /app/runpod/bootstrap.sh

EXPOSE 8080

CMD ["sh", "-c", "uvicorn approach2_engine.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
