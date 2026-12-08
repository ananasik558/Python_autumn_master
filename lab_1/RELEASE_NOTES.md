# release-1.0

Учебный прототип системы приёма и анализа лабораторных работ (ЛР1–ЛР5,
траектория AI и MLOps). Это **не production-система**; ограничения см. в
`LIMITATIONS.md`.

## Что входит

- приём и валидация JSONL, манифест;
- similarity-анализ: token baseline, TF-IDF, retrieval, ML-классификатор;
- ограниченный executor с тайм-аутом, отменой, retry и восстановлением;
- SQLite + FastAPI, роли student/teacher/admin;
- fallback, проверка внешнего ответа и prompt injection;
- `TeacherDecision`, CLI преподавателя и HTTP-маршруты ручного разбора;
- Dockerfile, Compose (API + SQLite-том + локальный MLflow);
- release-манифест и сравнение с ЛР2.

## Быстрый запуск

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[api,dev]"
pytest -q
python scripts/lab5_demo.py
uvicorn submission_system.api.app:create_app --factory --reload
```

Docker:

```bash
docker compose build
ANALYZER_MODEL_MODE=stub docker compose up --no-build api
# полный стек с MLflow:
ANALYZER_MODEL_MODE=stub docker compose --profile mlflow up --no-build
```

## Проверки

```text
pytest -q: 171 passed, 2 warnings
release comparison: no_regression
clean-room Docker smoke: ok
```

Артефакты: `artifacts/lab5/`.
