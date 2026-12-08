"""Решения преподавателя ЛР5: модель, сервис и CLI."""

from .models import (
    TeacherDecision,
    TeacherOutcome,
    validate_decision_fields,
)
from .service import DecisionError, TeacherDecisionService

__all__ = [
    "DecisionError",
    "TeacherDecision",
    "TeacherDecisionService",
    "TeacherOutcome",
    "validate_decision_fields",
]
