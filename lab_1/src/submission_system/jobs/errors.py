"""Классификация отказов и политика ограниченных повторов (ЛР4).

Главный принцип: повторять можно только временные отказы. Неверная схема,
недопустимый код, невалидный JSON модели или неверная ссылка evidence не
исправятся сами собой, поэтому они сразу терминальные. Недоступность модели
и тайм-аут считаются временными и повторяются с экспоненциальной задержкой и
джиттером.

Политика использует собственный ``random.Random`` с фиксированным seed, поэтому
тесты воспроизводимы, а jitter не зависит от глобального состояния процесса.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .adapters import AdapterError
from .models import JobErrorCode


class ErrorClass(str, Enum):
    """Класс отказа: постоянный или временный."""

    PERMANENT = "permanent"
    TRANSIENT = "transient"

    def __str__(self) -> str:
        return self.value


TRANSIENT_ERROR_CODES: frozenset[JobErrorCode] = frozenset(
    {
        JobErrorCode.MODEL_UNAVAILABLE,
        JobErrorCode.TIMEOUT,
        JobErrorCode.RATE_LIMITED,
        JobErrorCode.PROVIDER_ERROR,
    }
)

PERMANENT_ERROR_CODES: frozenset[JobErrorCode] = frozenset(
    {
        JobErrorCode.QUEUE_FULL,
        JobErrorCode.SUBMISSION_NOT_FOUND,
        JobErrorCode.SUBMISSION_CONFLICT,
        JobErrorCode.ANALYZER_NOT_FOUND,
        JobErrorCode.ANALYZER_ERROR,
        JobErrorCode.INVALID_MODEL_RESPONSE,
        JobErrorCode.CONFIG_MISMATCH,
        JobErrorCode.IDEMPOTENCY_CONFLICT,
        JobErrorCode.INVALID_INPUT,
        JobErrorCode.INPUT_TOO_LONG,
        JobErrorCode.INVALID_JSON_RESPONSE,
        JobErrorCode.EVIDENCE_REFERENCE_INVALID,
        JobErrorCode.FEATURE_SCHEMA_MISMATCH,
        JobErrorCode.STALE_ARTIFACT,
        JobErrorCode.INSUFFICIENT_EVIDENCE,
        JobErrorCode.PROMPT_INJECTION,
    }
)


def classify_error_code(code: JobErrorCode | str) -> ErrorClass:
    if not isinstance(code, JobErrorCode):
        try:
            code = JobErrorCode(str(code))
        except ValueError:
            return ErrorClass.PERMANENT
    return (
        ErrorClass.TRANSIENT
        if code in TRANSIENT_ERROR_CODES
        else ErrorClass.PERMANENT
    )


def error_code_of(exc: BaseException) -> JobErrorCode:
    """Возвращает машинный код ошибки, не подменяя неизвестное значение."""

    if isinstance(exc, AdapterError):
        return exc.code
    if isinstance(exc, asyncio.TimeoutError):
        return JobErrorCode.TIMEOUT
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return JobErrorCode.PROVIDER_ERROR
    return JobErrorCode.ANALYZER_ERROR


def classify_exception(exc: BaseException) -> ErrorClass:
    return classify_error_code(error_code_of(exc))


def is_transient(exc: BaseException) -> bool:
    return classify_exception(exc) is ErrorClass.TRANSIENT


@dataclass(frozen=True)
class RetryPolicy:
    """Ограниченные повторы с экспоненциальным backoff и джиттером.

    ``max_attempts`` — общее число выполнений, включая первое. Значение 3
    означает «первая попытка + не более двух повторов».
    """

    max_attempts: int = 3
    base_delay: float = 0.05
    max_delay: float = 1.0
    jitter: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts должен быть >= 1")
        if self.base_delay < 0:
            raise ValueError("base_delay не может быть отрицательным")
        if self.max_delay < 0:
            raise ValueError("max_delay не может быть отрицательным")
        if not 0.0 <= self.jitter <= 1.0:
            raise ValueError("jitter должен быть в диапазоне [0, 1]")

    def should_retry(self, exc: BaseException, *, retry_no: int) -> bool:
        """``retry_no`` — номер уже выполненного повтора (0 для первой попытки)."""

        return is_transient(exc) and retry_no + 1 < self.max_attempts

    def delay(self, retry_no: int) -> float:
        """Задержка перед повтором с номером ``retry_no`` (начиная с 1).

        Джиттер детерминирован для пары ``(seed, retry_no)``. Это позволяет
        проверять границы backoff в тестах без monkeypatch глобального random.
        """

        if retry_no < 1:
            raise ValueError("retry_no должен быть >= 1")
        exponential = self.base_delay * (2 ** (retry_no - 1))
        capped = min(exponential, self.max_delay)
        if self.jitter == 0.0 or capped == 0.0:
            return capped
        rng = random.Random(f"{self.seed}:{retry_no}")
        spread = capped * self.jitter
        return max(0.0, capped + rng.uniform(-spread, spread))

    def sleep_time(self, retry_no: int) -> float:
        return self.delay(retry_no)


def retry_decision(
    exc: BaseException,
    *,
    policy: RetryPolicy,
    retry_no: int,
) -> tuple[bool, Optional[float]]:
    """Возвращает ``(нужен_ли_повтор, задержка)`` для текущего отказа."""

    if not policy.should_retry(exc, retry_no=retry_no):
        return False, None
    return True, policy.delay(retry_no + 1)
