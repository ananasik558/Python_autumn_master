# Submission System: Приём работ, анализаторы и анализ сходства

Система приёма, валидации и анализа лабораторных работ для онлайн-школы. Реализована в рамках Лабораторных работ №1–5 по траектории **AI и MLOps**. Проект демонстрирует архитектуру, готовую к интеграции ML-моделей и LLM-анализаторов, воспроизводимое сравнение методов поиска сходства кода и ограниченный исполнитель заданий с тайм-аутами и отменой.

## Функциональность

### Этап А: Приём и валидация
-   **Парсинг JSONL:** Потоковая обработка файлов с поддержкой неограниченного объёма данных.
-   **Валидация схемы:** Проверка обязательных полей (`student_id`, `submission_id`, `timestamp`), формата ISO 8601 и структуры JSON.
-   **Обработка конфликтов:** Различение дубликатов (совпадение ID + хеша) и конфликтов (совпадение ID + разное содержимое). Исходные данные не перезаписываются.
-   **Манифестирование:** Автоматическое формирование манифеста с SHA-256 хешами и версией обработки для каждой принятой сдачи.
-   **Отказоустойчивость:** Повреждённые строки логируются как ошибки с указанием номера строки, но не прерывают импорт.

### Этап Б: Контракты и анализаторы
-   **Расширяемая архитектура:** Использование `Protocol` для контракта `Analyzer`. Центральный сервис не содержит ветвления по конкретным классам.
-   **Анализаторы:**
    -   `LengthAnalyzer`: Подсчёт непустых строк кода и текста.
    -   `TemplateAnalyzer`: Поиск точных совпадений с разрешённым шаблоном с расчётом similarity.
    -   `AIDeclarationChecker`: Проверка соответствия AI-декларации объёму работы (для защиты).
-   **Источники данных:** Единый контракт `SubmissionSource` для In-Memory и JSONL-источников. Ресурс файла управляется через контекстный менеджер.
-   **AI/MLOps инфраструктура:**
    -   Интерфейсы `InputPreparer` и `FeedbackFormatter`.
    -   Stub-модель с детерминированным результатом и фиксацией версии схемы признаков.
    -   Конфигурация режимов `ml`/`llm` с расчётом `config_hash`.

## ЛР2: Анализ сходства и оценка качества

Добавлен отдельный слой `submission_system.similarity`, который не меняет
приём и валидацию ЛР1:

-   **Учебный корпус** `data/corpus/`: 40 пар, 60 сдач, 20 семейств вариантов,
    10 пар с разрешённым шаблоном. У каждой пары есть `assignment_id`,
    `family_id`, `derivation_relation` и `template_only`.
-   **Потоковое чтение JSONL** через генераторы: `iter_jsonl`,
    `iter_corpus_pairs`, `iter_candidate_pairs_streaming`.
-   **Token baseline**: `tokenize` отбрасывает комментарии и служебные токены,
    строки шаблона выносятся отдельно; сходство — Jaccard по 3-граммам.
-   **Второй метод**: TF-IDF по токенам кода и cosine. Векторизатор обучается
    только на tuning-сдачах, evaluation только `transform` (без повторного fit).
-   **Признаки пары** для ML: Jaccard, cosine, длины, доля шаблона, расхождение
    методов и др. (`artifacts/lab2/pair_features.jsonl`).
-   **Retrieval для LLM**: сначала TF-IDF находит кандидатов, затем
    детерминированная LLM-заглушка формирует feedback. Один вопрос «плагиат?»
    к LLM не используется.
-   **Воспроизводимый эксперимент**: порог выбирается на tuning, метрики
    считаются на evaluation; семьи вариантов не пересекают границу split.
-   **`review_required`**: решение по порогу, матрица ошибок, precision, recall,
    F1 и доля неопределённых результатов.
-   **Разбор ошибок**: FP/FN с причинами; обязательный случай общего шаблона.
-   **Профилирование**: время и пиковая память на 100/1000/5000 записей,
    3 повтора, median/mean.
-   **ML против порога**: логистическая регрессия на признаках пары,
    bootstrap и grouped-CV для оценки нестабильности.
-   **MLflow**: параметры, метрики и артефакты разбиения пишутся в локальный
    tracking backend (`mlflow.db` + `mlruns/`); при отсутствии пакета
    предусмотрен JSON-fallback.
-   **Версия отчёта**: `report_version`, `config_hash`, `template_fingerprint`,
    `corpus_fingerprint` в `summary.json` и MLflow.
-   **Демонстрация нового шаблона**: `template-demo` показывает изменение
    конфигурации, score и `review_required` без правки корпуса.

### Запуск ЛР2

```bash
# Собрать корпус из детерминированного генератора
python scripts/build_corpus.py

# Сравнить baseline и TF-IDF, сохранить отчёт
python -m submission_system.similarity.cli evaluate --corpus data/corpus

# Разбор ошибок, включая общий шаблон
python -m submission_system.similarity.cli errors --corpus data/corpus

# Демонстрация добавления нового разрешённого шаблона
python -m submission_system.similarity.cli template-demo --corpus data/corpus

# ML-классификатор против threshold baseline + MLflow-run
python -m submission_system.similarity.cli ml --corpus data/corpus --seeds 20

# Посмотреть MLflow-run
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Retrieval кандидатов для выбранной сдачи
python -m submission_system.similarity.cli retrieve \
    --corpus data/corpus --submission sub-F18-a --top-k 5

# Профилирование 100/1000/5000 записей
python scripts/profile_pipeline.py --sizes 100,1000,5000 --repeats 3 --seed 0

# Замер памяти: потоковое чтение vs полный индекс
python scripts/benchmark_memory.py --corpus data/corpus
```

Подробности, результаты и ограничения — в `docs/LAB2.md`.

## ЛР3, этап А: ограниченный исполнитель

Добавлен пакет `submission_system.jobs`, который превращает анализаторы ЛР1–2
в управляемые задачи, не меняя существующий код приёма и сравнения:

-   **`AnalysisJob`** — `job_id`, `submission_id`, `submission_hash`,
    `analyzer_id`, `config_hash`, `status`, `attempt_no`, тайм-аут и
    timestamps.
-   **Контракт статусов:** `queued → running → succeeded | failed |
    timed_out | cancelled`, плюс `rejected` для явного отказа в постановке.
-   **Постановка отделена от выполнения:** `submit` сохраняет сдачу и решает,
    принять ли задачу в очередь; worker-циклы выполняют её независимо.
-   **Ограничения ресурсов:** одновременно работает не больше
    `concurrency_limit` задач, число ожидающих ограничено `queue_limit`.
    Переполнение возвращает `queue_full`, исходная сдача остаётся в
    репозитории.
-   **Тайм-аут и отмена:** тайм-аут переводит задачу в `timed_out`, отмена
    поддерживается до старта и во время выполнения; `CancelledError` не
    превращается в обычную ошибку анализатора.
-   **Остановка без «сирот»:** `shutdown` дожидается уже запущенных вызовов
    пула, поэтому после остановки не остаётся задач, которыми исполнитель
    больше не управляет.
-   **Политика ошибок — collect-errors:** ошибка или тайм-аут одной задачи не
    отменяют остальные; результаты успешных задач сохраняются.
-   **Неблокирующий event loop:** синхронные анализаторы ЛР1 выполняются в
    отдельном пуле потоков или процессов через `SyncAnalyzerAdapter`.
-   **Модельный адаптер:** `GuardedModelAdapter` ограничивает конкурентные
    обращения к модели, фиксирует `batch_size` и различает коды `timeout`,
    `model_unavailable`, `invalid_model_response`.
-   **Управляемые заглушки:** `SlowAdapter` / `FailingAdapter` /
    `HangingAdapter` позволяют воспроизводимо тестировать задержку, ошибку и
    зависание.

### Запуск ЛР3-A

```bash
# Демонстрация очереди, тайм-аута, отмены и кодов ошибок
python scripts/lab3_demo.py

# Сравнение последовательного запуска, потоков и процессов
python scripts/benchmark_executor.py --jobs 20 --workers 3 --queue-limit 20 --iterations 200000 --repeats 3

# Только тесты этапа А
pytest tests/ -q -k "jobs"
```

Результаты: `artifacts/lab3/stage_a_demo.json` и
`artifacts/lab3/executor_benchmark.json`. Подробности — в `docs/LAB3.md`.

## ЛР3, этап Б: SQLite и FastAPI

Добавлен прикладной слой `submission_system.api` и постоянное хранение
`submission_system.persistence`:

-   **SQLite:** `submissions`, `jobs`, `analysis_reports`,
    `idempotency_keys`. Оригинальная сдача неизменяема.
-   **Атомарность:** `succeeded` и отчёт записываются в одной транзакции;
    `succeeded` без отчёта не сохраняется и не выдаётся как успех.
-   **Восстановление:** при старте `queued`/`running` задачи помечаются
    `failed` / `interrupted`, несогласованные `succeeded` —
    `inconsistent_state`; история и `attempt_no` сохраняются.
-   **Идемпотентность:** `idempotency_key` возвращает тот же job при
    совпадении `submission_hash`, `analyzer_id`, `config_hash`; другой payload
    даёт `409`. Новый ключ после failed создаёт новую попытку.
-   **FastAPI:** сдачи, запуск анализа, история, статус, отчёт, отмена и
    список адаптеров; доступ по `X-API-Key`/Bearer, `/health` открыт.
-   **Роли:** student видит только свои работы, teacher — только отчёты своих
    заданий, admin — всё; ключи задаются через `ANALYZER_STUDENT_KEYS` и
    `ANALYZER_TEACHER_KEYS`.
-   **Метаданные:** модель, индекс, промпт, `config_hash` и `mlflow_run_id`
    сохраняются в отчёте; секреты провайдера в ответы не попадают.
-   **Baseline + model:** оба адаптера работают через один контракт;
    `ANALYZER_MODEL_MODE=unavailable` позволяет работать без внешней модели.

### Запуск ЛР3-B

```bash
# Сервис; ключ по умолчанию dev-api-key, БД artifacts/lab3/analysis.db
uvicorn submission_system.api.app:create_app --factory --reload

# Swagger
# http://127.0.0.1:8000/docs

# Демонстрация API: SQLite, идемпотентность, рестарт
python scripts/lab3b_demo.py

# Тесты этапа Б
pytest tests/test_persistence.py tests/test_api.py -q
```

Результат демонстрации — `artifacts/lab3b/api_demo.json`. Подробности — в
`docs/LAB3_B.md` и объединённом `ОТЧЁТ_ЛР3.md`.

## ЛР4: отказы, восстановление и надёжность AI/MLOps-пути

Добавлен слой диагностики и восстановления, не меняющий контракты ЛР1–ЛР3:

-   **Классификация ошибок:** постоянные (`invalid_model_response`,
    `invalid_json_response`, `evidence_reference_invalid`, `input_too_long`,
    `feature_schema_mismatch`, `stale_artifact`) не повторяются; временные
    (`model_unavailable`, `timeout`, `rate_limited`, `provider_error`)
    повторяются с ограничением.
-   **`max_attempts`, backoff и jitter:** `RetryPolicy` с детерминированным
    `random.Random(seed:retry_no)`; задержка ограничена `max_delay`.
-   **Идемпотентность:** повторная запись `succeeded` не создаёт второй отчёт;
    тайм-аут не гарантирует отсутствия результата, поэтому запись upsert.
-   **История попыток:** `job_attempts` хранит статус, код, класс ошибки,
    длительность и `correlation_id` каждой попытки; итоговый отчёт один.
-   **Восстановление:** `queued`/`running` без отчёта → `failed/interrupted`;
    с уже сохранённым отчётом → идемпотентно `succeeded`; `succeeded` без
    отчёта → `failed/inconsistent_state`. История не перезаписывается.
-   **Структурированные журналы:** JSONL с `correlation_id`, `job_id`,
    `attempt_no`, `retry_no`, `status`, `duration_ms`, `error_code`,
    `analyzer_version`; код, текст сдачи, токены и секреты не логируются.
-   **Сводка:** `/diagnostics/stats` — задачи по статусам, число повторов,
    время и результаты восстановления.
-   **Fallback:** `reliable_model` при отказе модели использует baseline,
    сохраняя `fallback_used`, `requested_analyzer_id` и реальный `analyzer_id`;
    без fallback возвращается `review_required=true` и `processing_error`.
    Исходный `model` после исчерпания попыток также помечает job как
    `review_required=true`, чтобы отсутствие отчёта не выглядело успехом.
-   **Проверка LLM:** невалидный JSON, score вне `[0, 1]`, неверная ссылка
    evidence и слишком длинный вход отклоняются машинными кодами.
-   **Prompt injection:** `llm`-адаптер без инструментов и секретов не вызывает
    провайдера при подозрительной инструкции; статус критерия —
    `insufficient_evidence`.
-   **ML-проверки:** несовместимая схема признаков и устаревший артефакт
    отклоняются до предсказания.

### Запуск ЛР4

```bash
# Демонстрация retry, восстановления, fallback и prompt injection
python scripts/lab4_demo.py

# Тесты ЛР4
pytest tests/test_lab4_reliability.py -q

# Полный прогон
pytest -q

# Включить JSONL-журнал сервиса
# ANALYZER_LOG_PATH=artifacts/lab4/structured_logs.jsonl
```

Результат демонстрации — `artifacts/lab4/reliability_demo.json` и
`artifacts/lab4/structured_logs.jsonl`, технический
отчёт — `docs/LAB4.md`, итоговый — `ОТЧЁТ_ЛР4.md`.

## ЛР5: релиз и ручной разбор

Добавлен человеческий разбор, отделённый от автоматического отчёта:

-   **`TeacherDecision`** — `decision_id`, `report_id`, `teacher_id`,
    `outcome`, `rationale`, `created_at`; хранится отдельно от
    `AnalysisReport`.
-   **Исходы:** `no_issue`, `needs_clarification`, `policy_violation`; для
    нарушения обязательна непустая `rationale`; анализатор не выставляет
    outcome автоматически.
-   **Канонический отчёт:** `AnalysisReport.report_id` стабилен при повторной
    записи; решения ссылаются на него, а не на `job_id`.
-   **История:** `teacher_decisions` append-only; два решения разных
    преподавателей по одному отчёту сохраняются.
-   **Оценка не подменяется:** решение не заполняет `score` и не меняет
    `rubric_feedback`.
-   **CLI:** `python -m submission_system.decisions.cli decide|list`
    (и короткий путь через `python -m submission_system.cli`).
-   **API:** `POST/GET /reports/{report_id}/decisions`,
    `POST/GET /analysis-jobs/{job_id}/decisions`,
    `GET /analysis-jobs/{job_id}/feedback`; студент не создаёт решения,
    teacher видит только свои задания, студент получает свой отчёт и
    разрешённую обратную связь.
-   **Релиз:** `Dockerfile`, `docker-compose.yml` (API + SQLite-том + локальный
    MLflow), `requirements-release.txt`, `scripts/release_manifest.py`.
-   **Офлайн-режим:** по умолчанию stub/baseline без сети; реальный провайдер
    подключается только `ANALYZER_MODEL_MODE`/`MODEL_PROVIDER_API_KEY`.
-   **Сравнение с ЛР2:** `scripts/compare_release.py` проверяет precision,
    recall, F1, AUC и ML-метрики, фиксирует возможную регрессию.

### Запуск ЛР5

```bash
# Сквозной сценарий: студент → анализ → преподаватель → feedback
python scripts/lab5_demo.py

# CLI преподавателя
python -m submission_system.decisions.cli decide \
    --db artifacts/lab3/analysis.db \
    --report-id report-... \
    --teacher-id teacher-1 \
    --outcome policy_violation \
    --rationale "Совпадение с чужой работой"

# Релизный манифест и сравнение с ЛР2
python scripts/release_manifest.py
python scripts/compare_release.py

# Docker: API + SQLite-том (offline baseline/stub)
docker compose build
ANALYZER_MODEL_MODE=stub docker compose up --no-build api

# Полный стек с локальным MLflow
ANALYZER_MODEL_MODE=stub docker compose --profile mlflow up --no-build

# Сборка итогового комплекта release-1.0
python scripts/build_release.py

pytest tests/test_decisions.py -q
```

Артефакты: `artifacts/lab5/teacher_decision_demo.json`,
`artifacts/lab5/release_manifest.json`,
`artifacts/lab5/release_comparison.json`,
`artifacts/lab5/clean_room_check.json`. Подробности — `docs/LAB5.md`,
итоговый отчёт — `ОТЧЁТ_ЛР5.md`. Приёмка — `docs/ACCEPTANCE.md`, схема —
`docs/SCHEMA.md`, сценарии отказов — `docs/FAILURE_SCENARIOS.md`, ограничения —
`LIMITATIONS.md`. Готовый комплект: `release-1.0.zip` (распакованная копия
`release-1.0/` создаётся `scripts/build_release.py`).

## Установка и запуск

Требуется Python >= 3.12.

1.  Создайте и активируйте виртуальное окружение:
    ```bash
    python -m venv .venv
    .venv\Scripts\activate  # Windows
    source .venv/bin/activate  # Linux/macOS
    ```

2.  Установите пакет в режиме разработки:
    ```bash
    pip install -e ".[api,dev]"
    ```

    Для ЛР1–ЛР4 без HTTP-сервиса достаточно `pip install -e .`; для API и
    release-сценариев нужен extra `[api]`.

3.  Запустите импорт через CLI:
    ```bash
    python -m submission_system.cli data/test_submissions.jsonl
    ```

4.  Запуск тестов:
    ```bash
    pytest tests/ -v
    ```

## Структура проекта

-   `src/submission_system/models.py` — Доменные модели и отчёты.
-   `src/submission_system/contracts.py` — Протоколы и контекст анализа.
-   `src/submission_system/validator.py` — Логика валидации и хеширования.
-   `src/submission_system/repository.py` — In-memory репозиторий.
-   `src/submission_system/importer.py` — Сервис импорта и генерации манифеста.
-   `src/submission_system/sources.py` — Источники данных (JSONL, In-Memory).
-   `src/submission_system/analyzers.py` — Реализации анализаторов.
-   `src/submission_system/analysis_service.py` — Центральный сервис анализа.
-   `src/submission_system/ml_stub.py` — Stub-модель и интерфейсы подготовки входа.
-   `src/submission_system/config.py` — Конфигурация режимов обработки.
-   `src/submission_system/tokenizer.py` - Токенизация кода для анализа сходства.
-   `src/submission_system/similarity/` - Корпус, baseline, TF-IDF, пары, признаки, retrieval, оценка, разбор ошибок и ML.
-   `src/submission_system/jobs/` - Модели задач, ограниченный исполнитель, адаптеры, модельный адаптер и статусы ЛР3-A.
-   `src/submission_system/persistence/` - SQLite-хранилище сдач, задач, отчётов, попыток и idempotency keys.
-   `src/submission_system/api/` - FastAPI-сервис, Pydantic-схемы, доступ по API-ключу, диагностика.
-   `src/submission_system/jobs/errors.py` - классификация отказов и `RetryPolicy`.
-   `src/submission_system/jobs/observability.py` - структурированные JSONL-журналы.
-   `src/submission_system/reliability/` - fallback, проверка входа/ответа и prompt injection.
-   `src/submission_system/decisions/` - `TeacherDecision`, append-only сервис и CLI.
-   `src/submission_system/similarity/ml_checks.py` - проверки схемы признаков и свежести артефакта.
-   `Dockerfile`, `docker-compose.yml`, `requirements-release.txt` - релиз API, SQLite и MLflow.
-   `scripts/build_corpus.py` - Детерминированная сборка учебного корпуса.
-   `scripts/benchmark_memory.py` - Замер памяти для потокового чтения и индекса.
-   `scripts/profile_pipeline.py` - Профилирование времени и памяти на 100/1000/5000 записей.
-   `scripts/lab3_demo.py` - Демонстрация очереди, тайм-аута, отмены и кодов ошибок.
-   `scripts/lab3b_demo.py` - Демонстрация SQLite, идемпотентности и API.
-   `scripts/benchmark_executor.py` - Сравнение последовательного запуска, потоков и процессов.
-   `scripts/lab4_demo.py` - Демонстрация retry, восстановления, fallback и prompt injection.
-   `scripts/lab5_demo.py` - Студент → анализ → решение преподавателя → feedback.
-   `scripts/release_manifest.py` - Фиксация версий, seed, зависимостей и артефактов релиза.
-   `scripts/compare_release.py` - Сравнение финального прогона с ЛР2 и поиск регрессии.
-   `scripts/api_smoke_test.py` - HTTP smoke-тест запущенного релиза.
-   `scripts/build_release.py` - Сборка `release-1.0/` и zip.
-   `tests/` - Комплексные тесты приёмки, контрактные тесты, тесты ЛР2, ЛР3-A, ЛР3-B, ЛР4 и ЛР5.
-   `data/` - Тестовые наборы данных и корпус ЛР2.
-   `docs/LAB2.md` - технический отчёт ЛР2; `ОТЧЁТ_ЛР2.md` - итоговый отчёт.
-   `docs/LAB3.md` - технический отчёт ЛР3-A.
-   `docs/LAB3_B.md` - технический отчёт ЛР3-B.
-   `ОТЧЁТ_ЛР3.md` - объединённый итоговый отчёт по этапам А и Б.
-   `docs/LAB4.md` - технический отчёт ЛР4; `ОТЧЁТ_ЛР4.md` - итоговый отчёт.
-   `docs/LAB5.md` - технический отчёт ЛР5; `ОТЧЁТ_ЛР5.md` - итоговый отчёт.
-   `docs/SCHEMA.md`, `docs/FAILURE_SCENARIOS.md`, `docs/ACCEPTANCE.md`, `docs/CLEAN_ROOM_CHECK.md`, `docs/DEFENSE.md` - приёмка и защита релиза.
-   `LIMITATIONS.md`, `RELEASE_NOTES.md`, `release-1.0/`, `release-1.0.zip` - итоговый комплект.

## Архитектурные решения

-   **Разделение слоёв:** Доменный слой независим от ввода-вывода, HTTP и stdin.
-   **Неизменяемость:** Входные данные не модифицируются; все преобразования создают новые объекты.
-   **Безопасность ресурсов:** Файловые дескрипторы освобождаются гарантированно через `with open(...)`.
-   **Подготовка к ML:** Сырые данные отделены от метаданных; `ai_declaration` не используется как обучающая метка на этапе валидации.
