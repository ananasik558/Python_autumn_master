# Приёмка release-1.0

## 1. Обязательные проверки

| Проверка | Результат | Доказательство |
|---|---|---|
| Crash после вычисления, до сохранения | PASS | `test_recovery_distinguishes_before_save_and_after_save`; `failed/interrupted` |
| Crash после сохранения отчёта, до подтверждения | PASS | тот же тест; идемпотентный `succeeded`, отчёт не перезаписан |
| Исчерпание повторов | PASS | `test_retry_exhaustion_is_finite_and_has_no_canonical_report`: 2 вызова, `failed`, отчёта нет |
| Постоянная ошибка не повторяется | PASS | `test_permanent_error_is_not_retried`: 1 вызов |
| Недоступная зависимость | PASS | `test_api_retry_attempts_and_diagnostics_stats`, `test_api_reliable_model_falls_back_to_baseline` |
| Идемпотентная повторная запись результата | PASS | `test_result_recording_is_idempotent`; `report_id` стабилен |
| Отсутствие секретов в логах | PASS | `test_structured_log_fields_and_redaction`; `teacher_id` — псевдоним ключа |
| Анализатор не создаёт TeacherDecision | PASS | `test_analyzer_never_creates_teacher_decision`: `decisions.count() == 0` |
| Чужой студент не читает отчёт | PASS | `test_stranger_cannot_read_report_or_create_decision`: 403 |
| Чужой teacher не читает отчёт и не решает | PASS | тот же тест: 403 |
| LLM: инструкции внутри сдачи | PASS | `test_llm_rejects_untrusted_instructions_fabricated_citation_and_long_context`; провайдер не вызван |
| LLM: выдуманная цитата/evidence | PASS | `invalid evidence` → `evidence_reference_invalid` |
| LLM: слишком длинный контекст | PASS | `input_too_long` до вызова модели |
| Release по README в чистом окружении | PASS | Docker smoke: `artifacts/lab5/clean_room_check.json` |
| Команды и результат сохранены | PASS | `docs/CLEAN_ROOM_CHECK.md`, `compose_config.txt` |

## 2. Итоговый комплект

`release-1.0/` и `release-1.0.zip` содержат:

* исходники (`src/`);
* тесты (`tests/`);
* инструкции установки/запуска (`README.md`, `RELEASE_NOTES.md`);
* схему данных и переходы job (`docs/SCHEMA.md`);
* отчёты об экспериментах (`docs/LAB2.md`, `docs/LAB5.md`, `ОТЧЁТ_*`);
* сценарии отказов (`docs/FAILURE_SCENARIOS.md`);
* `AI_USAGE.md`;
* ограничения (`LIMITATIONS.md`);
* release-манифест и сравнение с ЛР2 (`artifacts/lab5/`);
* Dockerfile/Compose/requirements.

`MANIFEST.sha256` фиксирует хэши файлов релиза.

## 3. Команды проверки

```bash
pytest -q
python scripts/lab4_demo.py
python scripts/lab5_demo.py
python scripts/release_manifest.py
python scripts/compare_release.py
python scripts/api_smoke_test.py --base-url http://127.0.0.1:18000 --api-key accept-key
python scripts/build_release.py
```

Результат: **171 passed, 2 warnings**; release comparison —
`no_regression`; Docker smoke — `ok`.

## 4. Ограничения, которые нельзя скрывать

Учебный прототип, не production-система. См. `LIMITATIONS.md`:

* синтетический корпус и малый масштаб;
* SQLite и lock — один процесс;
* внешняя модель не вызывается, только stub/baseline;
* prompt injection детектор не полный;
* `teacher_id` — псевдоним ключа, не реестр;
* `rationale` — единственная разрешённая студенту обратная связь;
* нет полноценного HA/мониторинга/резервного копирования.
