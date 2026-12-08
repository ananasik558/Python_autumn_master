FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANALYZER_DB_PATH=/data/analysis.db \
    ANALYZER_MODEL_MODE=stub \
    ANALYZER_LOG_PATH=/data/structured_logs.jsonl

WORKDIR /app

COPY requirements-api.txt ./
RUN pip install -r requirements-api.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .

COPY scripts ./scripts
COPY data ./data
COPY docs ./docs

RUN mkdir -p /data /app/artifacts/lab5

EXPOSE 8000

# По умолчанию работает полностью локально: stub/baseline без сети.
# Реальный провайдер подключается только через переменные окружения.
CMD ["uvicorn", "submission_system.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
