# Сценарии отказов и восстановления

## 1. Постоянные отказы

Не повторяются, потому что вход или конфигурация не изменятся сами:

| Сценарий | Код | Поведение |
|---|---|---|
| неверная схема сдачи | `invalid_submission` | `422` при приёме, job не создаётся |
| недопустимый код/вход | `invalid_input` | терминальный `failed` |
| слишком длинный контекст | `input_too_long` | отказ до вызова модели |
| невалидный JSON модели | `invalid_json_response` | терминальный `failed` / fallback |
| score вне `[0, 1]`, NaN | `invalid_model_response` | терминальный `failed` / fallback |
| неверная ссылка evidence | `evidence_reference_invalid` | терминальный `failed` / fallback |
| несовместимая схема признаков | `feature_schema_mismatch` | отказ до предсказания |
| устаревший ML-артефакт | `stale_artifact` | отказ до предсказания |
| конфликт сдачи | `submission_conflict` | `409`, оригинал не перезаписан |
| конфликт idempotency_key | `idempotency_conflict` | `409` |

## 2. Временные отказы

Повторяются не более `max_attempts` раз с backoff и jitter:

| Сценарий | Код | Поведение |
|---|---|---|
| модель недоступна | `model_unavailable` | retry; fallback/manual review |
| тайм-аут | `timeout` | retry; после исчерпания `timed_out` |
| rate limit | `rate_limited` | retry |
| ошибка провайдера | `provider_error` | retry |

После исчерпания:

* `model_unavailable` → job `failed`, `review_required=true`,
  `processing_error`;
* тайм-аут → `timed_out`;
* fallback-адаптер может вернуть baseline с `fallback_used=true`;
* без fallback — отчёт без score и `criterion_status=insufficient_evidence`.

## 3. Две точки crash

1. **После вычисления, до сохранения.**
   Job остаётся `running` без строки `analysis_reports`. После рестарта
   `recover_unfinished()` ставит `failed/interrupted`, `review_required=true`.
   Повторный запуск оформляется новой пользовательской попыткой.

2. **После сохранения отчёта, до подтверждения статуса.**
   В БД есть `analysis_reports`, job ещё `running`. После рестарта job
   идемпотентно переводится в `succeeded`, отчёт не перезаписывается,
   `report_id` сохраняется.

## 4. Идемпотентность

* `analysis_reports.job_id` — PK; повторная запись обновляет ту же строку.
* `report_id` при повторной записи не меняется.
* `job_attempts` пишутся с уникальным `(job_id, attempt_no, retry_no)`.
* Повторный `idempotency_key` возвращает тот же job при совпадении payload.
* Тайм-аут не гарантирует отсутствие результата; повторная запись не создаёт
  второй канонический отчёт.

## 5. Безопасность и недоверенный текст

* Prompt injection обнаруживается до вызова LLM-провайдера.
* LLM-адаптер не имеет инструментов исполнения кода и доступа к секретам.
* Ответ модели проверяется по структуре, score и ссылкам evidence.
* `policy_violation` требует rationale.
* `TeacherDecision` создаёт только teacher/admin; студент получает `403`.
* `teacher_id` — псевдоним ключа, сам ключ не попадает в решения/логи/ответы.
* В JSONL-журналы не пишутся код, текст сдачи, токены и секреты.

## 6. Проверки

```bash
pytest tests/test_jobs_required_checks.py -q
pytest tests/test_lab4_reliability.py -q
pytest tests/test_decisions.py -q
pytest tests/test_acceptance_lab5.py -q
```

Сквозная демонстрация:

```bash
python scripts/lab4_demo.py
python scripts/lab5_demo.py
```
