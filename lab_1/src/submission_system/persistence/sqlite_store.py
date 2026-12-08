"""SQLite-хранилище этапа Б ЛР3.

Хранятся три сущности: исходная сдача, задача анализа и отчёт. Сдача
неизменяема: повтор с тем же ``submission_id`` и другим содержимым не
перезаписывает оригинал. Отчёт и статус ``succeeded`` пишутся в одной
транзакции, поэтому готовый статус без отчёта не появляется.

При старте сервис вызывает :meth:`SqliteStore.recover_unfinished`: задачи,
оставшиеся в ``queued``/``running`` после падения процесса, переводятся в
``failed`` с кодом ``interrupted``. История и ``attempt_no`` сохраняются.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from ..jobs.models import (
    AnalysisJob,
    JobAttempt,
    JobErrorCode,
    JobStatus,
    utc_now,
)
from ..models import AnalysisReport, Evidence, Submission


class PersistenceError(RuntimeError):
    """Нарушение целостности хранилища."""


class DuplicateIdempotencyKey(PersistenceError):
    """Тот же idempotency_key уже использован."""


@dataclass(frozen=True)
class IdempotencyRecord:
    idempotency_key: str
    job_id: str
    submission_hash: str
    analyzer_id: str
    config_hash: str
    created_at: str

    def matches(
        self,
        *,
        submission_hash: str,
        analyzer_id: str,
        config_hash: str,
    ) -> bool:
        return (
            self.submission_hash == submission_hash
            and self.analyzer_id == analyzer_id
            and self.config_hash == config_hash
        )


SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    submission_id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    code TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    ai_declaration INTEGER,
    assignment_id TEXT NOT NULL DEFAULT '',
    raw_content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    submission_id TEXT NOT NULL,
    submission_hash TEXT NOT NULL,
    analyzer_id TEXT NOT NULL,
    config_hash TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    attempt_no INTEGER NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    timeout_seconds REAL NOT NULL,
    correlation_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    queued_at TEXT,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT,
    error_code TEXT,
    error_class TEXT,
    error_message TEXT,
    review_required INTEGER NOT NULL DEFAULT 0,
    processing_error TEXT,
    FOREIGN KEY (submission_id) REFERENCES submissions(submission_id)
);

CREATE TABLE IF NOT EXISTS job_attempts (
    job_id TEXT NOT NULL,
    attempt_no INTEGER NOT NULL,
    retry_no INTEGER NOT NULL,
    status TEXT NOT NULL,
    error_code TEXT,
    error_class TEXT,
    error_message TEXT,
    analyzer_id TEXT NOT NULL,
    analyzer_version TEXT NOT NULL DEFAULT '',
    correlation_id TEXT NOT NULL DEFAULT '',
    started_at TEXT,
    finished_at TEXT,
    duration_ms REAL,
    detail TEXT,
    PRIMARY KEY (job_id, attempt_no, retry_no),
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS analysis_reports (
    job_id TEXT PRIMARY KEY,
    report_id TEXT NOT NULL DEFAULT '',
    analyzer_id TEXT NOT NULL,
    analyzer_version TEXT NOT NULL,
    score REAL,
    similarity REAL,
    rubric_feedback TEXT NOT NULL DEFAULT '',
    evidence_json TEXT NOT NULL DEFAULT '[]',
    model_version TEXT,
    index_version TEXT,
    prompt_version TEXT,
    mlflow_run_id TEXT,
    config_hash TEXT,
    review_required INTEGER NOT NULL DEFAULT 0,
    processing_error TEXT,
    criterion_status TEXT,
    fallback_used INTEGER NOT NULL DEFAULT 0,
    requested_analyzer_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    idempotency_key TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    submission_hash TEXT NOT NULL,
    analyzer_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id)
);

CREATE TABLE IF NOT EXISTS teacher_decisions (
    decision_id TEXT PRIMARY KEY,
    report_id TEXT NOT NULL,
    teacher_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_submission ON jobs(submission_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_attempt
    ON jobs(submission_hash, analyzer_id, config_hash, attempt_no);
CREATE INDEX IF NOT EXISTS idx_job_attempts_job ON job_attempts(job_id);
CREATE INDEX IF NOT EXISTS idx_idempotency_job ON idempotency_keys(job_id);
CREATE INDEX IF NOT EXISTS idx_teacher_decisions_report
    ON teacher_decisions(report_id, created_at);
CREATE INDEX IF NOT EXISTS idx_teacher_decisions_teacher
    ON teacher_decisions(teacher_id);
"""


class SqliteStore:
    """Файловое SQLite-хранилище с репозиториями сдач и задач."""

    def __init__(self, path: str | Path = "data/analysis.db") -> None:
        self.path = str(path)
        self._memory_connection: Optional[sqlite3.Connection] = None
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.submissions = SqliteSubmissionRepository(self)
        self.jobs = SqliteJobStore(self)
        self.decisions = SqliteDecisionStore(self)
        self._initialized = False

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        if self.path == ":memory:":
            if self._memory_connection is None:
                self._memory_connection = sqlite3.connect(
                    ":memory:",
                    check_same_thread=False,
                )
                self._memory_connection.row_factory = sqlite3.Row
            yield self._memory_connection
            return

        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        try:
            yield connection
        finally:
            connection.close()

    def initialize(self, *, recover: bool = True) -> dict[str, int]:
        with self.connect() as connection:
            with connection:
                connection.executescript(SCHEMA)
                _ensure_columns(
                    connection,
                    "submissions",
                    {"assignment_id": "TEXT NOT NULL DEFAULT ''"},
                )
                _ensure_columns(
                    connection,
                    "jobs",
                    {
                        "retry_count": "INTEGER NOT NULL DEFAULT 0",
                        "max_attempts": "INTEGER NOT NULL DEFAULT 3",
                        "correlation_id": "TEXT NOT NULL DEFAULT ''",
                        "error_class": "TEXT",
                        "review_required": "INTEGER NOT NULL DEFAULT 0",
                        "processing_error": "TEXT",
                    },
                )
                _ensure_columns(
                    connection,
                    "analysis_reports",
                    {
                        "report_id": "TEXT NOT NULL DEFAULT ''",
                        "review_required": "INTEGER NOT NULL DEFAULT 0",
                        "processing_error": "TEXT",
                        "criterion_status": "TEXT",
                        "fallback_used": "INTEGER NOT NULL DEFAULT 0",
                        "requested_analyzer_id": "TEXT",
                    },
                )
                # Старые отчёты получают детерминированный report_id до
                # создания уникального индекса.
                connection.execute(
                    """
                    UPDATE analysis_reports
                       SET report_id = 'report-' || job_id
                     WHERE report_id IS NULL OR report_id = ''
                    """
                )
                connection.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_reports_report_id
                        ON analysis_reports(report_id)
                    """
                )
        self._initialized = True
        return self.recover_unfinished() if recover else {}

    def close(self) -> None:
        if self._memory_connection is not None:
            self._memory_connection.close()
            self._memory_connection = None

    def recover_unfinished(self) -> dict[str, int]:
        """Применяет политику восстановления после перезапуска.

        * ``queued``/``running`` с сохранённым отчётом — операция уже
          завершилась и результат записан, не хватило только подтверждения:
          задача идемпотентно переводится в ``succeeded``, отчёт не
          перезаписывается.
        * ``queued``/``running`` без отчёта — прервано до сохранения:
          ``failed`` / ``interrupted``.
        * ``succeeded`` без отчёта — повреждённое состояние:
          ``failed`` / ``inconsistent_state``.

        История попыток не удаляется: диагностическая запись о восстановлении
        добавляется отдельной строкой ``job_attempts``.
        """

        started = time.perf_counter()
        now = utc_now()
        active_statuses = (JobStatus.QUEUED.value, JobStatus.RUNNING.value)
        with self.connect() as connection:
            with connection:
                completed_rows = connection.execute(
                    """
                    SELECT job_id, attempt_no, analyzer_id, correlation_id
                      FROM jobs
                     WHERE status IN (?, ?)
                       AND EXISTS (
                           SELECT 1 FROM analysis_reports AS r
                            WHERE r.job_id = jobs.job_id
                       )
                    """,
                    active_statuses,
                ).fetchall()
                interrupted_rows = connection.execute(
                    """
                    SELECT job_id, attempt_no, analyzer_id, correlation_id
                      FROM jobs
                     WHERE status IN (?, ?)
                       AND NOT EXISTS (
                           SELECT 1 FROM analysis_reports AS r
                            WHERE r.job_id = jobs.job_id
                       )
                    """,
                    active_statuses,
                ).fetchall()
                inconsistent_rows = connection.execute(
                    """
                    SELECT job_id, attempt_no, analyzer_id, correlation_id
                      FROM jobs
                     WHERE status = ?
                       AND NOT EXISTS (
                           SELECT 1 FROM analysis_reports AS r
                            WHERE r.job_id = jobs.job_id
                       )
                    """,
                    (JobStatus.SUCCEEDED.value,),
                ).fetchall()

                connection.execute(
                    """
                    UPDATE jobs
                       SET status = ?,
                           error_code = NULL,
                           error_class = NULL,
                           error_message = NULL,
                           review_required = 0,
                           processing_error = NULL,
                           finished_at = COALESCE(finished_at, ?),
                           updated_at = ?
                     WHERE status IN (?, ?)
                       AND EXISTS (
                           SELECT 1 FROM analysis_reports AS r
                            WHERE r.job_id = jobs.job_id
                       )
                    """,
                    (
                        JobStatus.SUCCEEDED.value,
                        now,
                        now,
                        *active_statuses,
                    ),
                )
                connection.execute(
                    """
                    UPDATE jobs
                       SET status = ?,
                           error_code = ?,
                           error_class = ?,
                           error_message = ?,
                           review_required = 1,
                           processing_error = ?,
                           finished_at = ?,
                           updated_at = ?
                     WHERE status IN (?, ?)
                       AND NOT EXISTS (
                           SELECT 1 FROM analysis_reports AS r
                            WHERE r.job_id = jobs.job_id
                       )
                    """,
                    (
                        JobStatus.FAILED.value,
                        JobErrorCode.INTERRUPTED.value,
                        "permanent",
                        "Процесс был перезапущен до завершения задачи",
                        "interrupted: требуется повторный запуск или ручной разбор",
                        now,
                        now,
                        *active_statuses,
                    ),
                )
                connection.execute(
                    """
                    UPDATE jobs
                       SET status = ?,
                           error_code = ?,
                           error_class = ?,
                           error_message = ?,
                           review_required = 1,
                           processing_error = ?,
                           finished_at = ?,
                           updated_at = ?
                     WHERE status = ?
                       AND NOT EXISTS (
                           SELECT 1 FROM analysis_reports AS r
                            WHERE r.job_id = jobs.job_id
                       )
                    """,
                    (
                        JobStatus.FAILED.value,
                        JobErrorCode.INCONSISTENT_STATE.value,
                        "permanent",
                        "Статус succeeded без сохранённого отчёта",
                        "inconsistent_state: требуется ручной разбор",
                        now,
                        now,
                        JobStatus.SUCCEEDED.value,
                    ),
                )

                for row in completed_rows:
                    self._record_recovery_attempt(
                        connection,
                        row,
                        status=JobStatus.SUCCEEDED,
                        error_code=None,
                        error_class=None,
                        error_message=None,
                        detail="recovered: report already persisted",
                        now=now,
                    )
                for row in interrupted_rows:
                    self._record_recovery_attempt(
                        connection,
                        row,
                        status=JobStatus.FAILED,
                        error_code=JobErrorCode.INTERRUPTED,
                        error_class="permanent",
                        error_message="Процесс был перезапущен до завершения задачи",
                        detail="recovered: unfinished before result save",
                        now=now,
                    )
                for row in inconsistent_rows:
                    self._record_recovery_attempt(
                        connection,
                        row,
                        status=JobStatus.FAILED,
                        error_code=JobErrorCode.INCONSISTENT_STATE,
                        error_class="permanent",
                        error_message="Статус succeeded без сохранённого отчёта",
                        detail="recovered: inconsistent success without report",
                        now=now,
                    )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "interrupted": len(interrupted_rows),
            "inconsistent": len(inconsistent_rows),
            "recovered_completed": len(completed_rows),
            "recovery_ms": round(elapsed_ms, 3),
        }

    @staticmethod
    def _record_recovery_attempt(
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        status: JobStatus,
        error_code: Optional[JobErrorCode],
        error_class: Optional[str],
        error_message: Optional[str],
        detail: str,
        now: str,
    ) -> None:
        next_retry_no = connection.execute(
            """
            SELECT COALESCE(MAX(retry_no) + 1, 0)
              FROM job_attempts
             WHERE job_id = ? AND attempt_no = ?
            """,
            (row["job_id"], row["attempt_no"]),
        ).fetchone()[0]
        connection.execute(
            """
            INSERT OR IGNORE INTO job_attempts (
                job_id, attempt_no, retry_no, status, error_code, error_class,
                error_message, analyzer_id, analyzer_version, correlation_id,
                started_at, finished_at, duration_ms, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["job_id"],
                row["attempt_no"],
                int(next_retry_no),
                status.value,
                error_code.value if error_code is not None else None,
                error_class,
                error_message,
                row["analyzer_id"],
                "",
                row["correlation_id"] or "",
                None,
                now,
                None,
                detail,
            ),
        )


class SqliteSubmissionRepository:
    """Неизменяемое хранилище исходных сдач."""

    def __init__(self, store: SqliteStore) -> None:
        self.store = store

    def get(self, submission_id: str) -> Optional[Submission]:
        with self.store.connect() as connection:
            row = connection.execute(
                "SELECT * FROM submissions WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
        return _submission_from_row(row) if row is not None else None

    def save(self, submission: Submission) -> bool:
        digest = submission.raw_content_hash or submission_digest(submission)
        with self.store.connect() as connection:
            try:
                with connection:
                    connection.execute(
                        """
                        INSERT INTO submissions (
                            submission_id, student_id, timestamp, code, text,
                            ai_declaration, assignment_id, raw_content_hash,
                            created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            submission.submission_id,
                            submission.student_id,
                            submission.timestamp,
                            submission.code or "",
                            submission.text or "",
                            None
                            if submission.ai_declaration is None
                            else int(submission.ai_declaration),
                            submission.assignment_id or "",
                            digest,
                            utc_now(),
                        ),
                    )
                return True
            except sqlite3.IntegrityError:
                return False

    def list(self, *, limit: int = 100, offset: int = 0) -> list[Submission]:
        with self.store.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM submissions
                 ORDER BY created_at ASC, submission_id ASC
                 LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [_submission_from_row(row) for row in rows]

    def count(self) -> int:
        with self.store.connect() as connection:
            return int(
                connection.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
            )


class SqliteJobStore:
    """Задачи и отчёты; succeeded и report сохраняются атомарно."""

    def __init__(self, store: SqliteStore) -> None:
        self.store = store

    # ------------------------------------------------------------------
    # JobStore-совместимый интерфейс
    # ------------------------------------------------------------------
    def add(self, job: AnalysisJob) -> None:
        if job.status is JobStatus.SUCCEEDED and job.result is None:
            raise PersistenceError("Нельзя сохранить succeeded без отчёта")
        if job.result is not None and job.status is not JobStatus.SUCCEEDED:
            raise PersistenceError("Отчёт допустим только для статуса succeeded")
        with self.store.connect() as connection:
            with connection:
                exists = connection.execute(
                    "SELECT 1 FROM jobs WHERE job_id = ?",
                    (job.job_id,),
                ).fetchone()
                if exists is not None:
                    raise ValueError(f"Задача с job_id={job.job_id} уже существует")
                self._write_job(connection, job)
                if job.result is not None:
                    self._write_report(connection, job)

    def add_with_idempotency(
        self,
        job: AnalysisJob,
        *,
        key: str,
        submission_hash: str,
        analyzer_id: str,
        config_hash: str,
    ) -> IdempotencyRecord:
        """Атомарно создаёт job и idempotency-ключ.

        Если ключ уже занят, транзакция откатывается, и в БД не появляется
        «осиротевшая» задача без ключа.
        """

        if job.status is not JobStatus.QUEUED:
            raise PersistenceError("Новая задача должна быть в статусе queued")
        record = IdempotencyRecord(
            idempotency_key=key,
            job_id=job.job_id,
            submission_hash=submission_hash,
            analyzer_id=analyzer_id,
            config_hash=config_hash,
            created_at=utc_now(),
        )
        with self.store.connect() as connection:
            try:
                with connection:
                    exists = connection.execute(
                        "SELECT 1 FROM jobs WHERE job_id = ?",
                        (job.job_id,),
                    ).fetchone()
                    if exists is not None:
                        raise ValueError(
                            f"Задача с job_id={job.job_id} уже существует"
                        )
                    self._write_job(connection, job)
                    connection.execute(
                        """
                        INSERT INTO idempotency_keys (
                            idempotency_key, job_id, submission_hash,
                            analyzer_id, config_hash, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.idempotency_key,
                            record.job_id,
                            record.submission_hash,
                            record.analyzer_id,
                            record.config_hash,
                            record.created_at,
                        ),
                    )
                return record
            except sqlite3.IntegrityError as exc:
                raise DuplicateIdempotencyKey(key) from exc

    def save(self, job: AnalysisJob) -> None:
        if job.status is JobStatus.SUCCEEDED and job.result is None:
            raise PersistenceError("Нельзя сохранить succeeded без отчёта")
        if job.result is not None and job.status is not JobStatus.SUCCEEDED:
            raise PersistenceError("Отчёт допустим только для статуса succeeded")
        with self.store.connect() as connection:
            with connection:
                self._write_job(connection, job)
                if job.result is not None:
                    self._write_report(connection, job)

    def get(self, job_id: str) -> Optional[AnalysisJob]:
        with self.store.connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            report_row = connection.execute(
                "SELECT * FROM analysis_reports WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        job = _job_from_row(row)
        job.result = _report_from_row(report_row) if report_row is not None else None
        if job.status is JobStatus.SUCCEEDED and job.result is None:
            # Защита чтения: готовый статус без отчёта не выдаётся как успех.
            job.status = JobStatus.FAILED
            job.error_code = JobErrorCode.INCONSISTENT_STATE
            job.error_message = "Статус succeeded без сохранённого отчёта"
            job.finished_at = job.finished_at or utc_now()
        return job

    def require(self, job_id: str) -> AnalysisJob:
        job = self.get(job_id)
        if job is None:
            raise KeyError(f"Задача не найдена: {job_id}")
        return job

    def find_by_report_id(self, report_id: str) -> Optional[AnalysisJob]:
        """Находит job по каноническому report_id (для teacher CLI/API)."""

        with self.store.connect() as connection:
            row = connection.execute(
                "SELECT job_id FROM analysis_reports WHERE report_id = ?",
                (report_id,),
            ).fetchone()
        if row is None:
            return None
        return self.get(str(row["job_id"]))

    def list(
        self,
        status: JobStatus | None = None,
        *,
        submission_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AnalysisJob]:
        query = "SELECT * FROM jobs"
        conditions: list[str] = []
        params: list[Any] = []
        if status is not None:
            conditions.append("status = ?")
            params.append(status.value)
        if submission_id is not None:
            conditions.append("submission_id = ?")
            params.append(submission_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at ASC, job_id ASC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self.store.connect() as connection:
            rows = connection.execute(query, params).fetchall()
            job_ids = [row["job_id"] for row in rows]
            reports = self._reports_for(connection, job_ids)
        jobs: list[AnalysisJob] = []
        for row in rows:
            job = _job_from_row(row)
            job.result = reports.get(job.job_id)
            if job.status is JobStatus.SUCCEEDED and job.result is None:
                job.status = JobStatus.FAILED
                job.error_code = JobErrorCode.INCONSISTENT_STATE
                job.error_message = "Статус succeeded без сохранённого отчёта"
                job.finished_at = job.finished_at or utc_now()
            jobs.append(job)
        return jobs

    def values(self) -> list[AnalysisJob]:
        return self.list(limit=1_000_000)

    def __len__(self) -> int:
        with self.store.connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])

    def __contains__(self, job_id: object) -> bool:
        if not isinstance(job_id, str):
            return False
        with self.store.connect() as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                is not None
            )

    # ------------------------------------------------------------------
    # Идемпотентность и попытки
    # ------------------------------------------------------------------
    def next_attempt_no(
        self,
        submission_hash: str,
        analyzer_id: str,
        config_hash: str,
    ) -> int:
        with self.store.connect() as connection:
            row = connection.execute(
                """
                SELECT COALESCE(MAX(attempt_no), 0) + 1
                  FROM jobs
                 WHERE submission_hash = ?
                   AND analyzer_id = ?
                   AND config_hash = ?
                """,
                (submission_hash, analyzer_id, config_hash),
            ).fetchone()
        return int(row[0])

    def get_idempotency(self, key: str) -> Optional[IdempotencyRecord]:
        with self.store.connect() as connection:
            row = connection.execute(
                "SELECT * FROM idempotency_keys WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return IdempotencyRecord(
            idempotency_key=row["idempotency_key"],
            job_id=row["job_id"],
            submission_hash=row["submission_hash"],
            analyzer_id=row["analyzer_id"],
            config_hash=row["config_hash"],
            created_at=row["created_at"],
        )

    def save_idempotency(
        self,
        *,
        key: str,
        job_id: str,
        submission_hash: str,
        analyzer_id: str,
        config_hash: str,
    ) -> IdempotencyRecord:
        record = IdempotencyRecord(
            idempotency_key=key,
            job_id=job_id,
            submission_hash=submission_hash,
            analyzer_id=analyzer_id,
            config_hash=config_hash,
            created_at=utc_now(),
        )
        with self.store.connect() as connection:
            try:
                with connection:
                    connection.execute(
                        """
                        INSERT INTO idempotency_keys (
                            idempotency_key, job_id, submission_hash,
                            analyzer_id, config_hash, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.idempotency_key,
                            record.job_id,
                            record.submission_hash,
                            record.analyzer_id,
                            record.config_hash,
                            record.created_at,
                        ),
                    )
                return record
            except sqlite3.IntegrityError as exc:
                raise DuplicateIdempotencyKey(key) from exc

    # ------------------------------------------------------------------
    # Диагностика попыток
    # ------------------------------------------------------------------
    def record_attempt(self, attempt: JobAttempt) -> None:
        """Сохраняет попытку идемпотентно, не затирая уже записанную историю."""

        with self.store.connect() as connection:
            with connection:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO job_attempts (
                        job_id, attempt_no, retry_no, status, error_code,
                        error_class, error_message, analyzer_id,
                        analyzer_version, correlation_id, started_at,
                        finished_at, duration_ms, detail
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attempt.job_id,
                        attempt.attempt_no,
                        attempt.retry_no,
                        attempt.status,
                        attempt.error_code.value
                        if attempt.error_code is not None
                        else None,
                        attempt.error_class,
                        attempt.error_message,
                        attempt.analyzer_id,
                        attempt.analyzer_version,
                        attempt.correlation_id,
                        attempt.started_at,
                        attempt.finished_at,
                        attempt.duration_ms,
                        attempt.detail,
                    ),
                )

    def list_attempts(self, job_id: str) -> list[JobAttempt]:
        with self.store.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM job_attempts
                 WHERE job_id = ?
                 ORDER BY attempt_no ASC, retry_no ASC
                """,
                (job_id,),
            ).fetchall()
        return [_attempt_from_row(row) for row in rows]

    # ------------------------------------------------------------------
    # Внутренняя сериализация
    # ------------------------------------------------------------------
    def _write_job(self, connection: sqlite3.Connection, job: AnalysisJob) -> None:
        connection.execute(
            """
            INSERT INTO jobs (
                job_id, submission_id, submission_hash, analyzer_id,
                config_hash, status, attempt_no, retry_count, max_attempts,
                timeout_seconds, correlation_id, created_at, queued_at,
                started_at, finished_at, updated_at, error_code, error_class,
                error_message, review_required, processing_error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                submission_id = excluded.submission_id,
                submission_hash = excluded.submission_hash,
                analyzer_id = excluded.analyzer_id,
                config_hash = excluded.config_hash,
                status = excluded.status,
                attempt_no = excluded.attempt_no,
                retry_count = excluded.retry_count,
                max_attempts = excluded.max_attempts,
                timeout_seconds = excluded.timeout_seconds,
                correlation_id = excluded.correlation_id,
                queued_at = excluded.queued_at,
                started_at = excluded.started_at,
                finished_at = excluded.finished_at,
                updated_at = excluded.updated_at,
                error_code = excluded.error_code,
                error_class = excluded.error_class,
                error_message = excluded.error_message,
                review_required = excluded.review_required,
                processing_error = excluded.processing_error
            """,
            (
                job.job_id,
                job.submission_id,
                job.submission_hash,
                job.analyzer_id,
                job.config_hash,
                job.status.value,
                job.attempt_no,
                job.retry_count,
                job.max_attempts,
                job.timeout_seconds,
                job.correlation_id,
                job.created_at,
                job.queued_at,
                job.started_at,
                job.finished_at,
                job.updated_at,
                job.error_code.value if job.error_code is not None else None,
                job.error_class,
                job.error_message,
                int(job.review_required),
                job.processing_error,
            ),
        )

    def _write_report(
        self,
        connection: sqlite3.Connection,
        job: AnalysisJob,
    ) -> None:
        report = job.result
        if report is None:
            raise PersistenceError("Отчёт отсутствует")
        evidence = json.dumps(
            [asdict(item) for item in report.evidence],
            ensure_ascii=False,
        )
        connection.execute(
            """
            INSERT INTO analysis_reports (
                job_id, report_id, analyzer_id, analyzer_version, score,
                similarity, rubric_feedback, evidence_json, model_version,
                index_version, prompt_version, mlflow_run_id, config_hash,
                review_required, processing_error, criterion_status,
                fallback_used, requested_analyzer_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                -- report_id канонический: повторная запись результата не
                -- должна менять идентификатор, на который ссылаются решения.
                report_id = analysis_reports.report_id,
                analyzer_id = excluded.analyzer_id,
                analyzer_version = excluded.analyzer_version,
                score = excluded.score,
                similarity = excluded.similarity,
                rubric_feedback = excluded.rubric_feedback,
                evidence_json = excluded.evidence_json,
                model_version = excluded.model_version,
                index_version = excluded.index_version,
                prompt_version = excluded.prompt_version,
                mlflow_run_id = excluded.mlflow_run_id,
                config_hash = excluded.config_hash,
                review_required = excluded.review_required,
                processing_error = excluded.processing_error,
                criterion_status = excluded.criterion_status,
                fallback_used = excluded.fallback_used,
                requested_analyzer_id = excluded.requested_analyzer_id
            """,
            (
                job.job_id,
                report.report_id or f"report-{job.job_id}",
                report.analyzer_id,
                report.analyzer_version,
                report.score,
                report.similarity,
                report.rubric_feedback,
                evidence,
                report.model_version,
                report.index_version,
                report.prompt_version,
                report.mlflow_run_id,
                report.config_hash or job.config_hash,
                int(report.review_required),
                report.processing_error,
                report.criterion_status,
                int(report.fallback_used),
                report.requested_analyzer_id,
                utc_now(),
            ),
        )

    def _reports_for(
        self,
        connection: sqlite3.Connection,
        job_ids: list[str],
    ) -> dict[str, AnalysisReport]:
        if not job_ids:
            return {}
        placeholders = ",".join("?" for _ in job_ids)
        rows = connection.execute(
            f"SELECT * FROM analysis_reports WHERE job_id IN ({placeholders})",
            job_ids,
        ).fetchall()
        return {row["job_id"]: _report_from_row(row) for row in rows}


class SqliteDecisionStore:
    """Append-only история решений преподавателей.

    Решения не обновляются и не удаляются: два разных преподавателя могут
    оставить два решения по одному отчёту, и оба останутся доступны.
    """

    def __init__(self, store: SqliteStore) -> None:
        self.store = store

    def add(self, decision: TeacherDecision) -> bool:
        """Добавляет решение; повтор decision_id идемпотентен."""

        with self.store.connect() as connection:
            try:
                with connection:
                    connection.execute(
                        """
                        INSERT INTO teacher_decisions (
                            decision_id, report_id, teacher_id, outcome,
                            rationale, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            decision.decision_id,
                            decision.report_id,
                            decision.teacher_id,
                            decision.outcome.value,
                            decision.rationale,
                            decision.created_at,
                        ),
                    )
                return True
            except sqlite3.IntegrityError:
                return False

    def get(self, decision_id: str) -> Optional[TeacherDecision]:
        with self.store.connect() as connection:
            row = connection.execute(
                "SELECT * FROM teacher_decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
        return _decision_from_row(row) if row is not None else None

    def list_for_report(
        self,
        report_id: str,
        *,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[TeacherDecision]:
        with self.store.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM teacher_decisions
                 WHERE report_id = ?
                 ORDER BY created_at ASC, decision_id ASC
                 LIMIT ? OFFSET ?
                """,
                (report_id, limit, offset),
            ).fetchall()
        return [_decision_from_row(row) for row in rows]

    def list_for_teacher(
        self,
        teacher_id: str,
        *,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[TeacherDecision]:
        with self.store.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM teacher_decisions
                 WHERE teacher_id = ?
                 ORDER BY created_at ASC, decision_id ASC
                 LIMIT ? OFFSET ?
                """,
                (teacher_id, limit, offset),
            ).fetchall()
        return [_decision_from_row(row) for row in rows]

    def count(self) -> int:
        with self.store.connect() as connection:
            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM teacher_decisions"
                ).fetchone()[0]
            )


def _decision_from_row(row: sqlite3.Row) -> "TeacherDecision":
    # Локальный импорт разрывает цикл persistence -> decisions.service ->
    # persistence, не мешая публичному API.
    from ..decisions.models import TeacherDecision

    return TeacherDecision(
        decision_id=row["decision_id"],
        report_id=row["report_id"],
        teacher_id=row["teacher_id"],
        outcome=row["outcome"],
        rationale=row["rationale"] or "",
        created_at=row["created_at"],
    )


# Совместимые имена для внешнего кода/тестов.
SQLiteStore = SqliteStore
SQLiteJobStore = SqliteJobStore
SQLiteDecisionStore = SqliteDecisionStore


def submission_digest(submission: Submission) -> str:
    content = (submission.code or "") + (submission.text or "")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _submission_from_row(row: sqlite3.Row) -> Submission:
    declaration = row["ai_declaration"]
    return Submission(
        student_id=row["student_id"],
        submission_id=row["submission_id"],
        timestamp=row["timestamp"],
        code=row["code"],
        text=row["text"],
        ai_declaration=None if declaration is None else bool(declaration),
        assignment_id=row["assignment_id"] if "assignment_id" in row.keys() else "",
        raw_content_hash=row["raw_content_hash"],
    )


def _job_from_row(row: sqlite3.Row) -> AnalysisJob:
    error_code = row["error_code"]
    job_id = row["job_id"]
    return AnalysisJob(
        job_id=job_id,
        submission_id=row["submission_id"],
        submission_hash=row["submission_hash"],
        analyzer_id=row["analyzer_id"],
        config_hash=row["config_hash"],
        status=JobStatus(row["status"]),
        attempt_no=row["attempt_no"],
        retry_count=_row_get(row, "retry_count", 0) or 0,
        max_attempts=_row_get(row, "max_attempts", 3) or 3,
        timeout_seconds=row["timeout_seconds"],
        correlation_id=_row_get(row, "correlation_id", "") or f"corr-{job_id}",
        created_at=row["created_at"],
        queued_at=row["queued_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        updated_at=row["updated_at"],
        error_code=JobErrorCode(error_code) if error_code else None,
        error_class=_row_get(row, "error_class", None),
        error_message=row["error_message"],
        review_required=bool(_row_get(row, "review_required", 0)),
        processing_error=_row_get(row, "processing_error", None),
    )


def _attempt_from_row(row: sqlite3.Row) -> JobAttempt:
    error_code = row["error_code"]
    return JobAttempt(
        job_id=row["job_id"],
        attempt_no=row["attempt_no"],
        retry_no=row["retry_no"],
        status=row["status"],
        analyzer_id=row["analyzer_id"],
        analyzer_version=row["analyzer_version"] or "",
        correlation_id=row["correlation_id"] or "",
        error_code=JobErrorCode(error_code) if error_code else None,
        error_class=row["error_class"],
        error_message=row["error_message"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        duration_ms=row["duration_ms"],
        detail=row["detail"],
    )


def _report_from_row(row: sqlite3.Row) -> AnalysisReport:
    evidence_payload = json.loads(row["evidence_json"] or "[]")
    return AnalysisReport(
        report_id=_row_get(row, "report_id", "") or f"report-{row['job_id']}",
        analyzer_id=row["analyzer_id"],
        analyzer_version=row["analyzer_version"],
        score=row["score"],
        similarity=row["similarity"],
        rubric_feedback=row["rubric_feedback"] or "",
        evidence=[Evidence(**item) for item in evidence_payload],
        model_version=row["model_version"],
        index_version=row["index_version"],
        prompt_version=row["prompt_version"],
        mlflow_run_id=row["mlflow_run_id"],
        config_hash=row["config_hash"],
        review_required=bool(_row_get(row, "review_required", 0)),
        processing_error=_row_get(row, "processing_error", None),
        criterion_status=_row_get(row, "criterion_status", None),
        fallback_used=bool(_row_get(row, "fallback_used", 0)),
        requested_analyzer_id=_row_get(row, "requested_analyzer_id", None),
    )


def _row_get(row: sqlite3.Row, name: str, default: Any = None) -> Any:
    return row[name] if name in row.keys() else default


def _ensure_columns(
    connection: sqlite3.Connection,
    table: str,
    columns: dict[str, str],
) -> None:
    existing = {
        row["name"]
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }
    for name, declaration in columns.items():
        if name not in existing:
            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN {name} {declaration}"
            )
