# Схема данных и переходы job (release-1.0)

## 1. Таблицы SQLite

### submissions

| Поле | Тип | Смысл |
|---|---|---|
| `submission_id` | TEXT PK | ID сдачи |
| `student_id` | TEXT | автор |
| `timestamp` | TEXT | ISO 8601 |
| `code`, `text` | TEXT | содержимое |
| `ai_declaration` | INTEGER NULL | AI-декларация |
| `assignment_id` | TEXT | задание |
| `raw_content_hash` | TEXT | SHA-256 содержимого |
| `created_at` | TEXT | время приёма |

Строка неизменяема: повтор с тем же ID и другим содержимым даёт конфликт.

### jobs

| Поле | Смысл |
|---|---|
| `job_id` | ID задачи |
| `submission_id` | ссылка на сдачу |
| `submission_hash` | хэш входа |
| `analyzer_id`, `config_hash` | версия анализатора/конфигурации |
| `status` | `queued/running/succeeded/failed/timed_out/cancelled/rejected` |
| `attempt_no` | номер пользовательской попытки |
| `retry_count`, `max_attempts` | автоматические повторы |
| `timeout_seconds` | тайм-аут попытки |
| `correlation_id` | сквозной ID журнала |
| `created_at`, `queued_at`, `started_at`, `finished_at`, `updated_at` | timestamps |
| `error_code`, `error_class`, `error_message` | диагностика |
| `review_required`, `processing_error` | нужен ручной разбор |

### analysis_reports

| Поле | Смысл |
|---|---|
| `job_id` | PK, одна каноническая запись на job |
| `report_id` | уникальный ID отчёта для `TeacherDecision` |
| `analyzer_id`, `analyzer_version` | кто и какая версия |
| `score`, `similarity` | оценка/сходство |
| `rubric_feedback` | обратная связь анализатора |
| `evidence_json` | JSON-массив evidence |
| `model_version`, `index_version`, `prompt_version`, `mlflow_run_id` | версии |
| `config_hash` | конфигурация |
| `review_required`, `processing_error`, `criterion_status` | ручной разбор |
| `fallback_used`, `requested_analyzer_id` | fallback |
| `created_at` | время |

`report_id` не меняется при повторной записи; повторный `save` не создаёт
второй отчёт.

### job_attempts

| Поле | Смысл |
|---|---|
| `job_id`, `attempt_no`, `retry_no` | составной ключ |
| `status` | статус попытки |
| `error_code`, `error_class`, `error_message` | причина |
| `analyzer_id`, `analyzer_version`, `correlation_id` | диагностика |
| `started_at`, `finished_at`, `duration_ms` | тайминги |
| `detail` | пометка восстановления |

Попытки только добавляются; успешный повтор не стирает предыдущие ошибки.

### idempotency_keys

`idempotency_key` → `job_id` + `submission_hash` + `analyzer_id` +
`config_hash`. Тот же ключ с другим payload даёт `409`.

### teacher_decisions

| Поле | Смысл |
|---|---|
| `decision_id` | PK |
| `report_id` | ссылка на канонический отчёт |
| `teacher_id` | псевдоним преподавателя |
| `outcome` | `no_issue/needs_clarification/policy_violation` |
| `rationale` | обязательна для `policy_violation`; разрешённая feedback |
| `created_at` | время |

История append-only: два решения по одному отчёту не перезаписывают друг друга.

## 2. Переходы job

```text
queued -> running -> succeeded
                  -> failed
                  -> timed_out
                  -> cancelled
queued -> cancelled
queued -> rejected (queue_full / submission_conflict / ...)
```

Правила:

* `rejected` — отказ в постановке, сдача уже сохранена;
* transient-ошибка внутри `running` не меняет job на терминальную, если
  остались попытки; каждая попытка пишется в `job_attempts`;
* permanent-ошибка сразу терминальна;
* тайм-аут попытки — transient; после исчерпания попыток job `timed_out`;
* `cancel` работает до старта и во время выполнения;
* `TeacherDecision` никогда не меняет `jobs.status` и не создаёт отчёт.

## 3. Восстановление после падения

| Состояние | Действие |
|---|---|
| `queued`/`running` без отчёта | `failed`, `error_code=interrupted`, `review_required=true` |
| `queued`/`running` с отчётом | `succeeded`, `report_id` не перезаписывается |
| `succeeded` без отчёта | `failed`, `error_code=inconsistent_state` |

История `job_attempts` сохраняется; восстановление добавляет отдельную
диагностическую запись.
