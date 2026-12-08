# Защита ЛР5: сценарий на 10–15 минут

## 1. Сквозной сценарий (5–6 мин)

```bash
python scripts/lab5_demo.py
```

Показать в `artifacts/lab5/teacher_decision_demo.json`:

1. студент отправил работу и `ai_declaration`;
2. анализатор `template` вернул отчёт с evidence (строка 1);
3. teacher-1 сохранил `policy_violation` с rationale;
4. teacher-2 сохранил `needs_clarification`;
5. студент получил отчёт и обе записи feedback;
6. `score` и `rubric_feedback` не изменились.

## 2. Crash и восстановление (3 мин)

```bash
python scripts/lab4_demo.py
pytest tests/test_lab4_reliability.py -q
```

Показать два состояния:

* `running` без отчёта → `failed/interrupted`, `review_required=true`;
* `running` с уже записанным отчётом → идемпотентно `succeeded`, без дубля.

Отдельно показать `job_attempts`: transient-ошибки сохраняются, успех не
стирает историю.

## 3. Ручное решение преподавателя (2 мин)

```bash
python -m submission_system.decisions.cli decide --help
python -m submission_system.decisions.cli decide \
    --db artifacts/lab3/analysis.db \
    --report-id report-... \
    --teacher-id teacher-1 \
    --outcome policy_violation \
    --rationale "Совпадение с чужой работой"
```

Показать:

* `policy_violation` без rationale → `422`;
* студент не создаёт решение → `403`;
* чужой teacher не видит отчёт → `403`;
* два решения остаются в истории.

## 4. Измерения и релиз (2 мин)

```bash
python scripts/release_manifest.py
python scripts/compare_release.py
```

Показать:

* `release_manifest.json`: версия, seed, схема признаков, corpus fingerprint,
  config hash, зависимости, отсутствие ключа провайдера;
* `release_comparison.json`: `verdict=no_regression`, метрики precision/recall/F1
  и ML-метрики;
* `docker compose config` и `artifacts/lab5/clean_room_check.json`.

## 5. Архитектура: что объяснить

**Одно архитектурное решение.** `TeacherDecision` отделён от
`AnalysisReport`: анализатор только формирует отчёт, а решение принимает
человек. Решения ссылаются на канонический `report_id`, хранятся append-only и
не меняют `score`. Это разделяет автоматическую оценку и административное
решение, позволяет хранить историю и не даёт модели «голосовать» за нарушение.

**Один механизм Python.** `asyncio` + `asyncio.wait_for` + `asyncio.Condition`:
executor ограничивает конкурентность, применяет тайм-аут к каждой попытке,
отмена работает до старта и во время выполнения, а `CancelledError` не
превращается в обычную ошибку анализатора.

Коротко показать `AnalysisExecutor._execute_job` и
`AnalysisExecutor._worker_loop`.

## 6. Вариативное изменение

Добавить новый разрешённый шаблон или критерий рубрики и показать тест.

Пример для шаблона:

```python
# tests/test_similarity_required_checks.py
# изменить allowed_template / добавить блок и проверить, что similarity и
# review_required меняются, а corpus_fingerprint остаётся прежним.
```

Для решения: добавить критерий в `TemplateAnalyzer`/`Assignment.requirements` и
проверить, что он влияет на `rubric_feedback`, но не на `TeacherDecision.outcome`
автоматически.

## 7. Ограничения, которые надо назвать

* SQLite и lock — один процесс;
* `teacher_id` — псевдоним ключа, не реестр пользователей;
* `rationale` — единственная разрешённая студенту обратная связь;
* Docker Compose проверен `docker compose config` и smoke-тестом API; MLflow
  вынесен в профиль и не обязателен для API;
* сравнение с ЛР2 — на том же синтетическом корпусе, не production-оценка;
* учебный прототип, не production-система.
