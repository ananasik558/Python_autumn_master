"""Модель решения преподавателя (ЛР5, этап Б).

``TeacherDecision`` — отдельная от ``AnalysisReport`` сущность. Анализатор
никогда не выставляет outcome автоматически: решение принимает человек.
Для ``policy_violation`` обязательна непустая rationale.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class TeacherOutcome(str, Enum):
    NO_ISSUE = "no_issue"
    NEEDS_CLARIFICATION = "needs_clarification"
    POLICY_VIOLATION = "policy_violation"

    def __str__(self) -> str:
        return self.value


REQUIRED_RATIONALE_OUTCOMES = frozenset({TeacherOutcome.POLICY_VIOLATION})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_decision_fields(
    outcome: TeacherOutcome | str,
    rationale: str,
) -> tuple[TeacherOutcome, str]:
    """Проверяет outcome и обязательность rationale для нарушения."""

    try:
        parsed = outcome if isinstance(outcome, TeacherOutcome) else TeacherOutcome(str(outcome))
    except ValueError as exc:
        allowed = ", ".join(item.value for item in TeacherOutcome)
        raise ValueError(f"outcome должен быть одним из: {allowed}") from exc
    text = (rationale or "").strip()
    if parsed in REQUIRED_RATIONALE_OUTCOMES and not text:
        raise ValueError("Для policy_violation нужна непустая rationale")
    return parsed, text


@dataclass
class TeacherDecision:
    """Человеческое решение по каноническому отчёту.

    ``decision_id`` уникален, ``report_id`` ссылается на ``AnalysisReport``.
    Решения только добавляются: два решения разных преподавателей остаются
    в истории, а не перезаписывают друг друга.
    """

    report_id: str
    teacher_id: str
    outcome: TeacherOutcome | str
    rationale: str = ""
    decision_id: str = field(default_factory=lambda: f"decision-{uuid.uuid4().hex}")
    created_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not str(self.report_id).strip():
            raise ValueError("report_id обязателен")
        if not str(self.teacher_id).strip():
            raise ValueError("teacher_id обязателен")
        self.outcome, self.rationale = validate_decision_fields(
            self.outcome,
            self.rationale,
        )
        if not str(self.decision_id).strip():
            raise ValueError("decision_id обязателен")

    @property
    def is_policy_violation(self) -> bool:
        return self.outcome is TeacherOutcome.POLICY_VIOLATION

    @property
    def student_feedback(self) -> str:
        """Разрешённая обратная связь студенту.

        Это ровно rationale преподавателя: отдельных скрытых заметок в
        модели нет, поэтому студент не получает внутренних полей решения.
        """

        return self.rationale

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "report_id": self.report_id,
            "teacher_id": self.teacher_id,
            "outcome": self.outcome.value,
            "rationale": self.rationale,
            "created_at": self.created_at,
        }
