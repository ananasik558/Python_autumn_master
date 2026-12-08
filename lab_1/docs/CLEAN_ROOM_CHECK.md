# Проверка воспроизводимости в чистом окружении

Проверка выполнялась по инструкции из README в отдельном Docker-контейнере, без
локального `.venv` и без доступа к внешнему провайдеру. Это воспроизводит шаги
другого пользователя; в контейнере нет доступа к PyPI, поэтому сборка шла из
локального wheelhouse, а runtime — в offline/baseline-режиме.

## 1. Сборка

Обычный путь из README (нужен доступ к PyPI для базового образа и пакетов):

```bash
docker compose build
ANALYZER_MODEL_MODE=stub docker compose up --no-build api
# полный стек с MLflow:
ANALYZER_MODEL_MODE=stub docker compose --profile mlflow up --no-build
```

В среде проверки у контейнеров не было доступа к PyPI, поэтому использован
воспроизводимый офлайн-вариант:

```bash
pip download --only-binary=:all: --platform manylinux2014_x86_64 \
    --python-version 3.13 --implementation cp --abi cp313 \
    -r requirements-api.txt -d wheelhouse

docker build -f Dockerfile.offline -t submission-system:lab5-offline .
```

Результат сборки: образ `submission-system:lab5-offline`, 210 MB.

## 2. Запуск

Образ помечен как `submission-system:lab5`; Compose поднимает API без сборки:

```bash
docker tag submission-system:lab5-offline submission-system:lab5
ANALYZER_API_PORT=18001 \
ANALYZER_API_KEY=compose-key \
ANALYZER_MODEL_MODE=stub \
docker compose up -d --no-build --no-deps api
```

Причина `ANALYZER_API_PORT=18001`: на хосте порт 8000 уже занят другим
процессом. Проверка:

```bash
python scripts/api_smoke_test.py \
    --base-url http://127.0.0.1:18001 \
    --api-key compose-key \
    --submission-id release-compose-smoke \
    --output artifacts/lab5/clean_room_check.json
```

Остановка:

```bash
ANALYZER_API_PORT=18001 docker compose down -v
```

## 3. Фактический результат

```text
GET  /health                          200
POST /submissions                     201
POST /analysis-jobs                   202
GET  /analysis-jobs/{id}/report       200
POST /reports/{report_id}/decisions   201
GET  /analysis-jobs/{id}/feedback     200
```

```json
{
  "health": {"status": "ok", "recovered": {"interrupted": 0, "inconsistent": 0}},
  "job": {"status": "succeeded"},
  "report": {"score": null, "evidence_lines": 1},
  "feedback": {"decisions": 1, "latest_outcome": "policy_violation", "score": null},
  "verdict": "ok"
}
```

Полный JSON сохранён в `artifacts/lab5/clean_room_check.json`. Compose
валидирован командой `docker compose config`; вывод —
`artifacts/lab5/compose_config.txt`.

## 4. Тесты

```bash
pytest -q
```

Результат: **171 passed, 2 warnings**. Проверка воспроизводима: команды не
зависят от локального `.venv`, используют только release-файлы и Docker-образ.
