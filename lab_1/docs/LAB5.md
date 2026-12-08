# ЛР5, этап Б: релиз и ручной разбор

Версия отчёта: **5.0.0**. Этап добавляет человеческое решение преподавателя,
отдельное от `AnalysisReport`, демонстрационный сквозной сценарий и
воспроизводимый релиз API + SQLite + MLflow без обязательного интернета.

## 1. Что добавлено

| Компонент | Файл | Назначение |
|---|---|---|
| Решение преподавателя | `src/submission_system/decisions/models.py` | `TeacherDecision`, `TeacherOutcome` |
| Прикладная логика | `src/submission_system/decisions/service.py` | Создание и чтение append-only истории |
| CLI | `src/submission_system/decisions/cli.py` | `decide` и `list` для Core-сценария |
| Хранение | `persistence/sqlite_store.py` | `teacher_decisions`, канонический `report_id` |
| API | `api/app.py`, `api/service.py` | Защищённые маршруты решений и feedback |
| Демонстрация | `scripts/lab5_demo.py` | Студент → анализ → преподаватель → feedback |
| Релиз | `Dockerfile`, `docker-compose.yml` | API, SQLite-том, локальный MLflow |
| Манифест | `scripts/release_manifest.py` | Версии, seed, схема, отпечатки, зависимости |
| Сравнение | `scripts/compare_release.py` | Финальный прогон против ЛР2 и поиск регрессии |
| Тесты | `tests/test_decisions.py` | Модель, история, роли, CLI, feedback |

## 2. TeacherDecision

`TeacherDecision` — отдельная сущность, не поле `AnalysisReport`:

```text
decision_id, report_id, teacher_id, outcome, rationale, created_at
```

`outcome` принимает только:

* `no_issue` — нарушений не найдено;
* `needs_clarification` — нужны пояснения студента;
* `policy_violation` — нарушение политики.

Для `policy_violation` непустая `rationale` обязательна. Анализатор никогда не
выставляет outcome автоматически: это делает преподаватель через CLI или
защищённый HTTP-маршрут.

`teacher_id` для HTTP-ключа — стабильный псевдоним `teacher-<hash>`, а не сам
API-ключ: обратная связь уходит студенту и не должна раскрывать секрет доступа.

## 3. Канонический отчёт

`AnalysisReport` получил `report_id`. `TeacherDecision` ссылается на
`report_id`, а не на `job_id`. При повторной записи результата
`analysis_reports.report_id` не меняется, поэтому решения остаются связанными
с каноническим отчётом.

Правила:

* у job один канонический отчёт;
* повторная запись не создаёт дубль и не меняет `report_id`;
* решения не изменяют `score` и `rubric_feedback` автоматически;
* решения только добавляются; два преподавателя могут оставить две записи по
  одному отчёту.

## 4. CLI преподавателя

Core-сценарий:

```bash
python -m submission_system.decisions.cli decide \
    --db artifacts/lab3/analysis.db \
    --report-id report-... \
    --teacher-id teacher-1 \
    --outcome policy_violation \
    --rationale "Совпадение с чужой работой"

python -m submission_system.decisions.cli list \
    --db artifacts/lab3/analysis.db --report-id report-...
```

Поддерживается и короткий путь:

```bash
python -m submission_system.cli decide --help
python -m submission_system.cli list-decisions --help
```

CLI использует тот же `TeacherDecisionService`, что и API, поэтому правила
outcome/rationale не расходятся.

## 5. HTTP-маршруты

| Метод | Путь | Кто может |
|---|---|---|
| POST | `/reports/{report_id}/decisions` | teacher своего задания, admin |
| GET | `/reports/{report_id}/decisions` | teacher своего задания, admin |
| POST | `/analysis-jobs/{job_id}/decisions` | teacher своего задания, admin |
| GET | `/analysis-jobs/{job_id}/decisions` | teacher/admin; студент — только своя работа |
| GET | `/analysis-jobs/{job_id}/feedback` | студент-владелец, teacher, admin |

Пример решения:

```json
{"outcome": "policy_violation", "rationale": "Совпадение с чужой работой"}
```

`policy_violation` без rationale даёт `422 invalid_decision`. Студент не может
создавать решение (`403`). Teacher другого задания получает `403`. Все
маршруты доступны с префиксом `/api/v1`.

`GET /feedback` возвращает:

* канонический отчёт с `report_id`, `score`, `rubric_feedback`, `evidence`;
* все сохранённые решения по отчёту;
* `latest_decision` и `analyzer_feedback` — разрешённую обратную связь.

Оценка не подставляется из решения: `score` остаётся таким, каким его вернул
анализатор (или `null`).

## 6. Демонстрационный сценарий

```bash
python scripts/lab5_demo.py
```

Сценарий:

1. студент отправляет работу и AI-декларацию;
2. анализатор `template` сохраняет отчёт с evidence (конкретная строка);
3. teacher-1 читает основания и сохраняет `policy_violation`;
4. teacher-2 сохраняет `needs_clarification`;
5. студент получает отчёт и обе записи обратной связи;
6. два решения остаются в истории, `score` и `rubric_feedback` не меняются.

Артефакт: `artifacts/lab5/teacher_decision_demo.json`. В нём зафиксированы
`two_decisions_preserved=true`, `score_not_filled=true`,
`rubric_feedback_not_changed=true`.

## 7. Релиз AI/MLOps

### 7.1. Compose

`Dockerfile` собирает API на Python 3.13. `docker-compose.yml` поднимает:

* `api` — FastAPI на `:8000`, SQLite в named volume `lab5-data`;
* `mlflow` — локальный MLflow на `:5000`, SQLite backend и artifact root в
  named volume `lab5-mlflow`.

Docker-образ собран и проверен smoke-тестом в чистом контейнере:
`artifacts/lab5/clean_room_check.json`, команды — `docs/CLEAN_ROOM_CHECK.md`.

```bash
# первичная сборка (нужен доступ к registry)
docker compose build
# запуск API без сети на уровне приложения
ANALYZER_MODEL_MODE=stub docker compose up --no-build api
# полный стек с локальным MLflow
ANALYZER_MODEL_MODE=stub docker compose --profile mlflow up --no-build
```

MLflow вынесен в профиль `mlflow`, поэтому API можно поднять offline, даже если
образ MLflow ещё не загружен.

`MODEL_PROVIDER_API_KEY` по умолчанию пуст. Пока он пуст и
`ANALYZER_MODEL_MODE=stub`, релиз работает полностью локально: baseline/stub
без внешнего провайдера. Реальный провайдер подключается только конфигурацией,
код и тесты от этого не меняются.

### 7.2. Манифест релиза

```bash
python scripts/release_manifest.py
```

`artifacts/lab5/release_manifest.json` фиксирует:

* версию пакета, Python, git-коммит;
* pinned-зависимости из `requirements-release.txt`;
* seed `0`, схему признаков `FEATURE_NAMES`;
* `model_version`, `prompt_version`, `index_version`;
* отпечатки корпуса, `config_hash`, `template_fingerprint`;
* `release_mode` (`baseline_stub_offline` или `configured_provider`);
* факт наличия ключа провайдера **без самого ключа**;
* хэши `Dockerfile`, `docker-compose.yml`, `requirements-release.txt`,
  артефактов ЛР2 и финального evaluation.

### 7.3. Сравнение с ЛР2

```bash
python scripts/compare_release.py
```

Скрипт заново прогоняет similarity и ML на том же корпусе, сохраняет
`artifacts/lab5/final_evaluation/` и сравнивает evaluation-метрики с
`artifacts/lab2/`:

* threshold baseline: precision, recall, F1, accuracy, review rate, AUC;
* logistic regression: precision, recall, F1;
* допуск `--tolerance` для threshold и `--ml-tolerance` для ML;
* `verdict=regression`, если метрика ниже baseline с учётом допуска;
* `verdict=no_regression` иначе.

Текущий результат: `verdict=no_regression`, `regressions=0`, отпечатки корпуса
и `config_hash` совпадают с ЛР2. Это ожидаемо: финальный релиз не меняет
similarity-протокол, а добавляет решения и эксплуатационный слой. Скрипт готов
показать регрессию при изменении порога, корпуса или модели.

## 8. Проверки

```bash
pytest tests/test_decisions.py -q
pytest -q
python scripts/lab5_demo.py
python scripts/release_manifest.py
python scripts/compare_release.py
```

Полный прогон: **171 passed, 2 warnings**.

## 9. Ограничения

1. SQLite и `asyncio.Lock` рассчитаны на один процесс; для нескольких реплик
   нужен внешний координатор.
2. `teacher_id` — псевдоним ключа, а не полноценный реестр пользователей.
3. Отдельных скрытых заметок преподавателя нет: `rationale` — это и есть
   разрешённая студенту обратная связь.
4. Docker Compose проверен `docker compose config` и smoke-тестом API в
   контейнере; полноценный HA-кластер и резервное копирование не реализованы.
5. MLflow-сервер не обязателен для API: `mlflow_run_id` хранится как ссылка,
   при отсутствии пакета используется JSON-fallback ЛР2.
6. Сравнение с ЛР2 использует тот же корпус и seed; это проверка отсутствия
   регрессии, а не оценка на реальных студентах.
