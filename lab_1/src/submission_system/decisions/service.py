"""Прикладная логика решений преподавателя (ЛР5).

Сервис не меняет ``AnalysisReport`` и не выставляет score. Он только добавляет
человеческое решение в append-only историю. CLI и HTTP используют один и тот
же сервис, поэтому правила outcome/rationale не дублируются.
"""

from __future__ import annotations

from typing import Optional

from ..jobs.models import AnalysisJob, JobStatus
from ..persistence import SqliteStore
from .models import TeacherDecision, TeacherOutcome


class DecisionError(Exception):
    """Ошибка решения с машинным кодом для API/CLI."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class TeacherDecisionService:
    def __init__(self, store: SqliteStore) -> None:
        self.store = store

    def resolve_job(
        self,
        *,
        job_id: Optional[str] = None,
        report_id: Optional[str] = None,
    ) -> AnalysisJob:
        if not job_id and not report_id:
            raise DecisionError(
                "report_id_required",
                "Нужен job_id или report_id",
            )
        if report_id:
            job = self.store.jobs.find_by_report_id(report_id)
            if job is None:
                raise DecisionError("report_not_found", f"Отчёт не найден: {report_id}")
            return job
        job = self.store.jobs.get(str(job_id))
        if job is None:
            raise DecisionError("job_not_found", f"Задача не найдена: {job_id}")
        return job

    def create_decision(
        self,
        *,
        teacher_id: str,
        outcome: TeacherOutcome | str,
        rationale: str = "",
        job_id: Optional[str] = None,
        report_id: Optional[str] = None,
    ) -> TeacherDecision:
        job = self.resolve_job(job_id=job_id, report_id=report_id)
        if job.status is not JobStatus.SUCCEEDED or job.result is None:
            raise DecisionError(
                "report_not_ready",
                f"Отчёт недоступен: статус задачи {job.status.value}",
            )
        actual_report_id = job.result.report_id or f"report-{job.job_id}"
        if report_id and report_id != actual_report_id:
            raise DecisionError(
                "report_mismatch",
                "report_id не совпадает с каноническим отчётом задачи",
            )
        try:
            decision = TeacherDecision(
                report_id=actual_report_id,
                teacher_id=teacher_id,
                outcome=outcome,
                rationale=rationale,
            )
        except ValueError as exc:
            raise DecisionError("invalid_decision", str(exc)) from exc
        if not self.store.decisions.add(decision):
            raise DecisionError(
                "decision_conflict",
                f"Решение уже существует: {decision.decision_id}",
            )
        return decision

    def list_for_job(self, job_id: str) -> list[TeacherDecision]:
        job = self.store.jobs.get(job_id)
        if job is None:
            raise DecisionError("job_not_found", f"Задача не найдена: {job_id}")
        if job.result is None:
            return []
        return self.store.decisions.list_for_report(job.result.report_id)

    def list_for_report(self, report_id: str) -> list[TeacherDecision]:
        return self.store.decisions.list_for_report(report_id)
