# ЛР4: отказы, восстановление и надёжность AI/MLOps-пути

Версия отчёта: **4.0.0**. Работа расширяет сервис ЛР1–ЛР3, не меняя контракт
приёма сдач и similarity-слой. Добавлены классификация отказов, ограниченные
повторы, восстановление после падения, структурированные журналы, fallback на
локальный baseline и защита LLM-пути от prompt injection.

## 1. Что добавлено

| Компонент | Файл | Назначение |
|---|---|---|
| Классификация ошибок | `src/submission_system/jobs/errors.py` | `ErrorClass`, `RetryPolicy`, backoff и детерминированный jitter |
| Диагностика попыток | `src/submission_system/jobs/models.py` | `JobAttempt`, `retry_count`, `max_attempts`, `correlation_id` |
| Журналы | `src/submission_system/jobs/observability.py` | JSON Lines, белый список полей, redaction |
| Retry и восстановление | `src/submission_system/jobs/executor.py`, `persistence/sqlite_store.py` | Повторы только transient, `job_attempts`, policy восстановления |
| Проверка входа/ответа | `src/submission_system/reliability/validation.py` | Лимит входа, JSON, score, evidence |
| Prompt injection | `src/submission_system/reliability/injection.py` | Детектор типовых атак без исполнения инструкций |
| Fallback и safe LLM | `src/submission_system/reliability/adapters.py` | `ReliableAnalyzerAdapter`, `SafeLLMAdapter`, `ScriptedModelAdapter` |
| ML-проверки | `src/submission_system/similarity/ml_checks.py` | Схема признаков и свежесть артефакта |
| API | `src/submission_system/api/*` | `/attempts`, `/diagnostics/stats`, новые поля отчёта |
| Демонстрация | `scripts/lab4_demo.py` | `artifacts/lab4/reliability_demo.json` |
| Тесты | `tests/test_lab4_reliability.py` | 18 сценариев ЛР4 |

## 2. Постоянные и временные отказы

`ErrorClass` различает два класса:

* **permanent** — повтор не изменит результат: неверная схема, недопустимый
  код, `invalid_model_response`, `invalid_json_response`,
  `evidence_reference_invalid`, `input_too_long`, `feature_schema_mismatch`,
  `stale_artifact`, конфликт сдачи/идемпотентности;
* **transient** — временная недоступность: `model_unavailable`, `timeout`,
  `rate_limited`, `provider_error`.

`RetryPolicy` содержит `max_attempts`, `base_delay`, `max_delay`, `jitter` и
`seed`. Задержка растёт экспоненциально и ограничивается `max_delay`;
джиттер вычисляется отдельным `random.Random(f"{seed}:{retry_no}")`, поэтому
он воспроизводим в тестах и не зависит от глобального состояния процесса.
`max_attempts=3` означает первую попытку и не более двух повторов.

## 3. Идемпотентность результата и попытки

* У задачи один итоговый отчёт (`AnalysisJob.result`).
* Каждая попытка пишется отдельной строкой `job_attempts` с `retry_no`,
  статусом, кодом ошибки, длительностью и `correlation_id`. Успешный повтор не
  стирает диагностику предыдущих transient-отказов.
* `AnalysisJob.attempt_no` — номер пользовательской попытки (новый
  `idempotency_key` после завершённой задачи), `retry_count` — число
  автоматических повторов внутри неё. Это сохраняет совместимость с ЛР3-Б.
* Повторная запись `succeeded` идемпотентна: `analysis_reports` использует
  `ON CONFLICT(job_id) DO UPDATE`, поэтому тайм-аут, после которого операция
  всё-таки завершилась, не создаёт второй отчёт.
* Тайм-аут применяется к каждой попытке отдельно (`asyncio.wait_for`) и
  классифицируется как transient; после исчерпания попыток задача получает
  `timed_out`, а не «обычную ошибку анализатора».

## 4. Восстановление после перезапуска

При старте `SqliteStore.initialize()` вызывает `recover_unfinished()`:

| Состояние в БД | Действие | Код |
|---|---|---|
| `queued`/`running` + отчёт уже записан | `succeeded`, отчёт не перезаписывается | `recovered_completed` |
| `queued`/`running` без отчёта | `failed` | `interrupted` |
| `succeeded` без отчёта | `failed` | `inconsistent_state` |

Каждое восстановление добавляет диагностическую запись в `job_attempts`, но не
удаляет прежние попытки. Время восстановления и счётчики возвращаются в
`/health` и `/diagnostics/stats`.

Это разделяет два сценария падения:

* **до сохранения результата** — отчёта нет, повторять вычисление нельзя
  автоматически без явного нового запуска, задача помечается `interrupted`;
* **после сохранения, до подтверждения** — отчёт есть, работа идемпотентно
  доводится до `succeeded`, а не выполняется заново.

## 5. Структурированные журналы

`StructuredLogger` пишет JSON Lines (по умолчанию в stderr; файл включается
через `ANALYZER_LOG_PATH`). Разрешены только поля:
`correlation_id`, `job_id`, `attempt_no`, `retry_no`, `status`,
`duration_ms`, `error_code`, `error_class`, `analyzer_id`, `analyzer_version`,
`event`, `detail`, `recovered`. Поля вне белого списка отбрасываются.
`detail` и коды проходят redaction: маскируются `api_key`, `token`, `secret`,
`password`, `Bearer ...` и `sk-...`.

Исходный код и текст сдачи не логируются. `correlation_id` создаётся при
построении задачи и одинаков для всех её попыток.

Сводка `/diagnostics/stats` содержит:

* `executor.by_status` — число задач по статусам;
* `executor.retries` — суммарное число автоматических повторов;
* `recovery` — `interrupted`, `inconsistent`, `recovered_completed`,
  `recovery_ms`.

## 6. Вариант AI и MLOps

### 6.1. Fallback

`ReliableAnalyzerAdapter` сначала вызывает primary-модель. Если получен
transient/permanent отказ, он:

1. пробует локальный baseline;
2. возвращает отчёт с `analyzer_id` **реально использованного** baseline;
3. сохраняет `requested_analyzer_id` исходной модели, `fallback_used=true`,
   `review_required=true` и понятный `processing_error`;
4. не выдаёт baseline-оценку за результат исходной модели.

Если fallback недоступен, возвращается отчёт без score с
`review_required=true` и `criterion_status=insufficient_evidence`. Слишком
длинный вход не отправляется в fallback: это постоянный отказ.

Даже без обёртки `reliable_model` исходный `model` при исчерпании попыток
помечает job полями `review_required=true` и `processing_error`, поэтому
отсутствие отчёта явно означает ручной разбор, а не успех.

### 6.2. Проверка ответа

`validate_model_payload` принимает dict или JSON-строку и проверяет:

* JSON-объект (`invalid_json_response`);
* score — конечное число в `[0, 1]` (`invalid_model_response`);
* `rubric_feedback` — строка, ограниченная по длине;
* evidence — список объектов, `line_number` существует в сдаче, а `text`
  действительно встречается в указанной строке (`evidence_reference_invalid`).

Пустой evidence не ошибка: это отсутствие оснований, отчёт получает
`criterion_status=insufficient_evidence` и `review_required=true`.

### 6.3. Prompt injection

`PromptInjectionDetector` ищет типовые формулировки: игнорировать рубрику,
раскрыть секрет/ключ, выставить максимальный балл, показать system prompt.
`SafeLLMAdapter`:

* не имеет доступа к ключам, секретам и инструментам исполнения кода;
* не вызывает провайдера при обнаружении injection;
* возвращает `review_required=true`, `criterion_status=insufficient_evidence`
  и `processing_error=prompt_injection_detected: ...`;
* не повторяет инструкцию студента и не выставляет score.

После обычного ответа применяются проверка структуры и ссылок evidence.

### 6.4. ML-артефакт

`check_feature_schema` требует точного совпадения состава и порядка признаков.
`check_artifact_fresh` отклоняет артефакт старше лимита и артефакт с датой в
будущем. `validate_artifact_metadata` проверяет наличие `trained_at` и
`feature_names`. `ModelBundle.predict` дополнительно проверяет собранную с
моделью схему признаков, поэтому несовместимый артефакт падает явно.

## 7. API

Добавлены маршруты и поля (доступны также с префиксом `/api/v1`):

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/analysis-jobs/{id}/attempts` | История попыток с диагностикой |
| GET | `/diagnostics/stats` | Статусы, retries, время восстановления |
| GET | `/health` | Счётчики recovery, включая `recovery_ms` |

`JobResponse` содержит `correlation_id`, `retry_count`, `max_attempts`,
`error_class`. `ReportResponse` содержит `review_required`,
`processing_error`, `criterion_status`, `fallback_used`,
`requested_analyzer_id`. Секреты провайдера в ответы не попадают.

## 8. Воспроизводимая демонстрация

```bash
python scripts/lab4_demo.py
pytest tests/test_lab4_reliability.py -q
pytest -q
```

Артефакт `artifacts/lab4/reliability_demo.json` содержит:

* retry: 3 вызова, 2 повтора, 3 диагностические попытки, итог `succeeded`;
* восстановление: `interrupted=1`, `recovered_completed=1`;
* fallback: `analyzer_id=baseline`, `requested_analyzer_id=model`,
  `fallback_used=true`, score не выдаётся за модель;
* injection: найдены `ignore_rubric`, `reveal_secret`, `force_max_score`,
  провайдер не вызывался, `criterion_status=insufficient_evidence`;
* validation: `invalid_json_response`, `evidence_reference_invalid`,
  `insufficient_evidence` для пустого evidence.

На этапе ЛР4: **164 passed, 2 warnings**; итоговый прогон release-1.0: **171 passed, 2 warnings**.

## 9. Ограничения

1. SQLite рассчитан на один сервисный процесс; recovery предполагает
   отсутствие других активных исполнителей на той же БД.
2. Автоматические повторы выполняются внутри одного процесса; для нескольких
   реплик нужен внешний координатор.
3. Отмена синхронной функции в потоке кооперативная: поток не убивается.
4. Внешняя модель не вызывается: используются детерминированные заглушки.
5. Prompt injection детектор покрывает типовые формулировки задания, а не все
   возможные атаки; безопасность обеспечивается отсутствием инструментов и
   секретов у адаптера, а не только регулярками.
6. ML-проверки реализованы для локального артефакта; реестр моделей и политика
   ротации артефактов не входят в этап.
7. Отдельная платформа мониторинга не поднимается: журналы пишутся в JSONL,
   сводка доступна через `/diagnostics/stats`.

