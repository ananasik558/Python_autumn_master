"""Проверка входа и внешнего ответа модели (ЛР4).

Здесь нет доступа к сети, исполнению кода или секретам: функции принимают
только сдачу и уже полученный payload. Невалидный JSON, неверный диапазон
score и ссылки evidence на несуществующие строки отклоняются машинными
кодами, а не превращаются в «нулевой результат».
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any, Mapping, Optional, Sequence

from ..jobs.adapters import AdapterError, InvalidAdapterResponse
from ..jobs.models import JobErrorCode
from ..models import AnalysisReport, Evidence, Submission

DEFAULT_MAX_INPUT_CHARS = 100_000
MAX_FEEDBACK_CHARS = 4_000


def input_length(submission: Submission) -> int:
    return len(submission.code or "") + len(submission.text or "")


def check_input_length(
    submission: Submission,
    *,
    max_chars: int = DEFAULT_MAX_INPUT_CHARS,
) -> None:
    """Слишком длинный вход — постоянный отказ, повтор не поможет."""

    length = input_length(submission)
    if length > max_chars:
        raise AdapterError(
            f"Вход слишком длинный: {length} символов при лимите {max_chars}",
            code=JobErrorCode.INPUT_TOO_LONG,
        )


def evidence_lines(submission: Submission) -> list[str]:
    source = submission.code if (submission.code or "").strip() else submission.text
    return (source or "").splitlines()


def validate_evidence_references(
    evidence: Sequence[Evidence],
    submission: Submission,
) -> None:
    """Проверяет, что evidence ссылается на реальную строку сдачи.

    Пустой список evidence допустим: это означает «оснований нет», а не
    неверную ссылку. Оценку такого отчёта caller помечает как
    ``insufficient_evidence``.
    """

    lines = evidence_lines(submission)
    for item in evidence:
        if not isinstance(item.line_number, int) or isinstance(item.line_number, bool):
            raise InvalidAdapterResponse(
                "evidence.line_number должен быть целым числом",
                code=JobErrorCode.EVIDENCE_REFERENCE_INVALID,
            )
        if item.line_number < 1 or item.line_number > len(lines):
            raise InvalidAdapterResponse(
                f"evidence ссылается на строку {item.line_number}, "
                f"а в сдаче {len(lines)} строк",
                code=JobErrorCode.EVIDENCE_REFERENCE_INVALID,
            )
        fragment = (item.text or "").strip()
        if not fragment:
            raise InvalidAdapterResponse(
                "evidence.text не может быть пустым",
                code=JobErrorCode.EVIDENCE_REFERENCE_INVALID,
            )
        if fragment not in lines[item.line_number - 1]:
            raise InvalidAdapterResponse(
                f"evidence.text не найден в строке {item.line_number}",
                code=JobErrorCode.EVIDENCE_REFERENCE_INVALID,
            )


def validate_analysis_report_references(
    report: AnalysisReport,
    submission: Submission,
) -> None:
    validate_evidence_references(report.evidence, submission)


def parse_model_payload(raw: Any) -> dict[str, Any]:
    """Принимает dict или JSON-строку; иначе — понятный invalid_json."""

    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, (str, bytes, bytearray)):
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise InvalidAdapterResponse(
                "Ответ модели не является валидным JSON",
                code=JobErrorCode.INVALID_JSON_RESPONSE,
            ) from exc
        if not isinstance(payload, dict):
            raise InvalidAdapterResponse(
                "JSON-ответ модели должен быть объектом",
                code=JobErrorCode.INVALID_JSON_RESPONSE,
            )
        return payload
    raise InvalidAdapterResponse(
        f"Ответ модели имеет неверный тип: {type(raw).__name__}",
        code=JobErrorCode.INVALID_JSON_RESPONSE,
    )


def validate_model_payload(
    raw: Any,
    submission: Submission,
    *,
    max_feedback_chars: int = MAX_FEEDBACK_CHARS,
) -> dict[str, Any]:
    """Проверяет структуру внешнего ответа и ссылки evidence."""

    payload = parse_model_payload(raw)
    score = payload.get("score")
    if score is not None:
        try:
            number = float(score)
        except (TypeError, ValueError) as exc:
            raise InvalidAdapterResponse(
                f"score не является числом: {score!r}",
                code=JobErrorCode.INVALID_MODEL_RESPONSE,
            ) from exc
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise InvalidAdapterResponse(
                f"score вне диапазона [0, 1]: {score!r}",
                code=JobErrorCode.INVALID_MODEL_RESPONSE,
            )
        payload["score"] = number

    feedback = payload.get("rubric_feedback", payload.get("feedback", ""))
    if feedback is None:
        feedback = ""
    if not isinstance(feedback, str):
        raise InvalidAdapterResponse(
            "rubric_feedback должен быть строкой",
            code=JobErrorCode.INVALID_MODEL_RESPONSE,
        )
    payload["rubric_feedback"] = feedback[:max_feedback_chars]

    raw_evidence = payload.get("evidence", [])
    if raw_evidence is None:
        raw_evidence = []
    if not isinstance(raw_evidence, list):
        raise InvalidAdapterResponse(
            "evidence должен быть списком",
            code=JobErrorCode.INVALID_MODEL_RESPONSE,
        )
    evidence: list[Evidence] = []
    for item in raw_evidence:
        if not isinstance(item, Mapping):
            raise InvalidAdapterResponse(
                "элемент evidence должен быть объектом",
                code=JobErrorCode.INVALID_MODEL_RESPONSE,
            )
        try:
            line_number = int(item.get("line_number"))
        except (TypeError, ValueError) as exc:
            raise InvalidAdapterResponse(
                "evidence.line_number отсутствует или не число",
                code=JobErrorCode.EVIDENCE_REFERENCE_INVALID,
            ) from exc
        evidence.append(
            Evidence(
                line_number=line_number,
                text=str(item.get("text", "")),
                type=str(item.get("type", "match")),
            )
        )
    validate_evidence_references(evidence, submission)
    payload["evidence_objects"] = evidence
    return payload


def report_from_payload(
    payload: Mapping[str, Any],
    *,
    analyzer_id: str,
    analyzer_version: str,
    **metadata: Any,
) -> AnalysisReport:
    """Строит отчёт; отсутствие оснований даёт ``insufficient_evidence``."""

    evidence = list(payload.get("evidence_objects", []))
    score = payload.get("score")
    requested_status = payload.get("criterion_status")
    if requested_status:
        criterion_status = str(requested_status)
    elif score is None or not evidence:
        criterion_status = JobErrorCode.INSUFFICIENT_EVIDENCE.value
    else:
        criterion_status = "ok"
    review_required = bool(payload.get("review_required", False)) or (
        criterion_status == JobErrorCode.INSUFFICIENT_EVIDENCE.value
    )
    return AnalysisReport(
        analyzer_id=analyzer_id,
        analyzer_version=analyzer_version,
        score=score,
        rubric_feedback=str(payload.get("rubric_feedback", "")),
        evidence=evidence,
        review_required=review_required,
        processing_error=payload.get("processing_error"),
        criterion_status=criterion_status,
        fallback_used=bool(payload.get("fallback_used", False)),
        requested_analyzer_id=payload.get("requested_analyzer_id"),
        **metadata,
    )


def mark_review_required(
    report: AnalysisReport,
    *,
    processing_error: str,
    criterion_status: str = "insufficient_evidence",
    requested_analyzer_id: Optional[str] = None,
) -> AnalysisReport:
    return replace(
        report,
        review_required=True,
        processing_error=processing_error,
        criterion_status=criterion_status,
        requested_analyzer_id=requested_analyzer_id
        or report.requested_analyzer_id,
    )
