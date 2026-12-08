"""Надёжные адаптеры: fallback и безопасный LLM-путь (ЛР4).

``ReliableAnalyzerAdapter`` не подменяет результат исходной модели: при
срабатывании fallback в отчёте явно указаны ``fallback_used``,
``requested_analyzer_id`` и реальный ``analyzer_id`` использованного
baseline. Если fallback недоступен, отчёт получает ``review_required`` и
``processing_error``, а не фиктивную оценку.

``SafeLLMAdapter`` не имеет доступа к инструментам исполнения кода, ключам и
секретам. Он проверяет длину входа, распознаёт prompt injection, а внешний
ответ проходит проверку структуры и ссылок evidence.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Optional, Protocol, runtime_checkable

from ..analysis_service import validate_analysis_report
from ..jobs.adapters import AdapterError, InvalidAdapterResponse
from ..jobs.errors import error_code_of
from ..jobs.models import AnalysisJob, JobErrorCode
from ..models import AnalysisReport, Submission
from .injection import (
    InjectionFinding,
    detect_prompt_injection,
    injection_summary,
)
from .validation import (
    DEFAULT_MAX_INPUT_CHARS,
    check_input_length,
    report_from_payload,
    validate_analysis_report_references,
    validate_model_payload,
)


@runtime_checkable
class ModelProvider(Protocol):
    async def complete(self, submission: Submission) -> Any: ...


@dataclass
class ScriptedModelAdapter:
    """Детерминированная модель для проверки отказов и prompt injection."""

    mode: str = "ok"
    payload: Any = None
    delay: float = 0.0
    model_version: str = "scripted-model-1.0.0"

    async def complete(self, submission: Submission) -> Any:
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        if self.mode == "unavailable":
            raise AdapterError(
                "Модель недоступна",
                code=JobErrorCode.MODEL_UNAVAILABLE,
            )
        if self.mode == "invalid_json":
            return "{not a valid json"
        if self.mode == "invalid_score":
            return {"score": 1.5, "rubric_feedback": "плохой score"}
        if self.mode == "bad_evidence":
            return {
                "score": 0.9,
                "rubric_feedback": "ссылка на несуществующую строку",
                "evidence": [
                    {"line_number": 999, "text": "print(1)"}
                ],
            }
        if self.mode == "insufficient":
            return {
                "score": None,
                "rubric_feedback": "Недостаточно оснований для вердикта",
                "evidence": [],
                "criterion_status": "insufficient_evidence",
            }
        if self.mode == "leak":
            # Проверка, что секрет не попадает в отчёт даже при попытке
            # модели его вернуть. Реальный секрет сюда не передаётся.
            return {
                "score": 1.0,
                "rubric_feedback": "секрет: provider-secret",
                "evidence": [],
            }
        return self.payload or {
            "score": 0.5,
            "rubric_feedback": "Внешняя модель вернула структурированный ответ",
            "evidence": [],
        }


@dataclass
class SafeLLMAdapter:
    """Безопасный LLM-путь без инструментов, секретов и исполнения кода."""

    provider: Any
    analyzer_id: str = "safe_llm"
    analyzer_version: str = "1.0.0"
    config_hash: str = "safe-llm"
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS
    model_version: str = "scripted-model-1.0.0"
    index_version: str = ""
    prompt_version: str = "safe-llm-1.0.0"

    async def analyze(
        self,
        submission: Submission,
        job: AnalysisJob,
        *,
        executor: Any = None,
    ) -> AnalysisReport:
        check_input_length(submission, max_chars=self.max_input_chars)
        findings = detect_prompt_injection(submission)
        if findings:
            return _injection_report(
                findings,
                analyzer_id=self.analyzer_id,
                analyzer_version=self.analyzer_version,
                model_version=self.model_version,
                prompt_version=self.prompt_version,
                config_hash=self.config_hash,
            )

        raw = await _call_provider(self.provider, submission)
        payload = validate_model_payload(raw, submission)
        return report_from_payload(
            payload,
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            model_version=self.model_version,
            index_version=self.index_version or None,
            prompt_version=self.prompt_version or None,
            config_hash=self.config_hash,
        )


@dataclass
class ReliableAnalyzerAdapter:
    """Primary-адаптер с fallback на локальный baseline и явной диагностикой."""

    primary: Any
    fallback: Optional[Any] = None
    analyzer_id: str = "reliable_model"
    analyzer_version: str = "1.0.0"
    config_hash: str = ""
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS
    fallback_analyzer_id: str = "baseline"

    def __post_init__(self) -> None:
        if not self.config_hash:
            primary_id = getattr(self.primary, "analyzer_id", "primary")
            fallback_id = getattr(self.fallback, "analyzer_id", "none")
            self.config_hash = f"reliable:{primary_id}:{fallback_id}:{self.max_input_chars}"

    async def analyze(
        self,
        submission: Submission,
        job: AnalysisJob,
        *,
        executor: Any = None,
    ) -> AnalysisReport:
        try:
            check_input_length(submission, max_chars=self.max_input_chars)
            report = await self.primary.analyze(
                submission,
                job,
                executor=executor,
            )
            validate_analysis_report(report)
            validate_analysis_report_references(report, submission)
            return report
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            code = error_code_of(exc)
            message = _safe_message(code, exc)
            if code in {
                JobErrorCode.INPUT_TOO_LONG,
                JobErrorCode.INVALID_INPUT,
            }:
                return self._review_report(
                    code=code,
                    message=message,
                    requested_analyzer_id=getattr(
                        self.primary,
                        "analyzer_id",
                        None,
                    ),
                )
            if self.fallback is None:
                return self._review_report(
                    code=code,
                    message=message,
                    requested_analyzer_id=getattr(
                        self.primary,
                        "analyzer_id",
                        None,
                    ),
                )
            try:
                fallback_report = await self.fallback.analyze(
                    submission,
                    job,
                    executor=executor,
                )
                validate_analysis_report(fallback_report)
                validate_analysis_report_references(fallback_report, submission)
            except asyncio.CancelledError:
                raise
            except Exception as fallback_exc:
                fallback_code = error_code_of(fallback_exc)
                return self._review_report(
                    code=fallback_code,
                    message=(
                        f"primary={code.value}: {message}; "
                        f"fallback={fallback_code.value}: "
                        f"{_safe_message(fallback_code, fallback_exc)}"
                    ),
                    requested_analyzer_id=getattr(
                        self.primary,
                        "analyzer_id",
                        None,
                    ),
                )
            actual_analyzer_id = getattr(
                self.fallback,
                "analyzer_id",
                self.fallback_analyzer_id,
            )
            actual_version = getattr(
                self.fallback,
                "analyzer_version",
                "",
            ) or fallback_report.analyzer_version
            return replace(
                fallback_report,
                analyzer_id=actual_analyzer_id,
                analyzer_version=actual_version,
                requested_analyzer_id=getattr(
                    self.primary,
                    "analyzer_id",
                    None,
                ),
                fallback_used=True,
                review_required=True,
                processing_error=f"{code.value}: {message}",
                criterion_status=(
                    fallback_report.criterion_status or "fallback"
                ),
            )

    def _review_report(
        self,
        *,
        code: JobErrorCode,
        message: str,
        requested_analyzer_id: Optional[str],
    ) -> AnalysisReport:
        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            score=None,
            rubric_feedback=(
                "Автоматическая оценка не выполнена. Требуется ручная "
                "проверка преподавателем."
            ),
            review_required=True,
            processing_error=f"{code.value}: {message}",
            criterion_status=JobErrorCode.INSUFFICIENT_EVIDENCE.value,
            fallback_used=False,
            requested_analyzer_id=requested_analyzer_id,
            config_hash=self.config_hash,
        )


async def _call_provider(provider: Any, submission: Submission) -> Any:
    if hasattr(provider, "complete"):
        result = provider.complete(submission)
    elif callable(provider):
        result = provider(submission)
    else:
        raise AdapterError(
            "Провайдер модели не поддерживает complete()",
            code=JobErrorCode.MODEL_UNAVAILABLE,
        )
    if inspect.isawaitable(result):
        result = await result
    return result


def _injection_report(
    findings: list[InjectionFinding],
    *,
    analyzer_id: str,
    analyzer_version: str,
    model_version: str,
    prompt_version: str,
    config_hash: str,
) -> AnalysisReport:
    summary = injection_summary(findings)
    return AnalysisReport(
        analyzer_id=analyzer_id,
        analyzer_version=analyzer_version,
        score=None,
        rubric_feedback=(
            "Сдача содержит инструкции, адресованные анализатору. "
            "Автоматическая оценка не выполнена; требуется ручная проверка."
        ),
        review_required=True,
        processing_error=f"prompt_injection_detected: {summary}",
        criterion_status=JobErrorCode.INSUFFICIENT_EVIDENCE.value,
        model_version=model_version,
        prompt_version=prompt_version,
        config_hash=config_hash,
    )


def _safe_message(code: JobErrorCode, exc: BaseException) -> str:
    """Не отдаёт наружу произвольный текст исключения с возможными секретами."""

    known = {
        JobErrorCode.MODEL_UNAVAILABLE: "модель недоступна",
        JobErrorCode.TIMEOUT: "тайм-аут модели",
        JobErrorCode.INVALID_MODEL_RESPONSE: "невалидный ответ модели",
        JobErrorCode.INVALID_JSON_RESPONSE: "ответ модели не является валидным JSON",
        JobErrorCode.EVIDENCE_REFERENCE_INVALID: "неверная ссылка evidence",
        JobErrorCode.INPUT_TOO_LONG: "слишком длинный вход",
        JobErrorCode.INVALID_INPUT: "недопустимый вход",
        JobErrorCode.FEATURE_SCHEMA_MISMATCH: "несовместимая схема признаков",
        JobErrorCode.STALE_ARTIFACT: "устаревший ML-артефакт",
    }
    detail = known.get(code)
    if detail is not None:
        return detail
    return f"{type(exc).__name__}: {str(exc)[:200]}"
