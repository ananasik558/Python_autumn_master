"""Структурированные журналы задач (ЛР4).

Журнал пишется в JSON Lines и содержит только диагностические поля из
белого списка. Исходный код, текст сдачи, токены и секреты не логируются:
даже если вызывающий код случайно передаст такое поле, оно будет отброшено.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

from .models import AnalysisJob

ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "correlation_id",
        "job_id",
        "attempt_no",
        "retry_no",
        "status",
        "duration_ms",
        "error_code",
        "error_class",
        "analyzer_id",
        "analyzer_version",
        "event",
        "detail",
        "recovered",
        "review_required",
    }
)

_SECRET_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*\S+"),
    re.compile(r"(?i)bearer\s+\S+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
)


def redact(value: str, *, limit: int = 500) -> str:
    """Убирает похожие на секреты фрагменты и ограничивает длину."""

    text = str(value)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    if len(text) > limit:
        text = text[:limit] + "…"
    return text


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class StructuredLogger:
    """Пишет JSON-строки в sink/файл; поля вне белого списка отбрасываются."""

    sink: Optional[Callable[[str], None]] = None
    path: Optional[str | Path] = None
    _stream: Optional[TextIO] = None
    _lock: threading.Lock = threading.Lock()

    def __post_init__(self) -> None:
        if self.path is not None and self.sink is None:
            target = Path(self.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            self._stream = target.open("a", encoding="utf-8")
            self._lock = threading.Lock()
        elif self.sink is None:
            self.sink = lambda line: print(line, file=sys.stderr, flush=True)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def log(self, event: str, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "ts": utc_timestamp(),
            "event": str(event),
        }
        for key, value in fields.items():
            if key not in ALLOWED_FIELDS or key == "event":
                continue
            if value is None:
                continue
            if key in {"detail", "error_code", "error_class"}:
                record[key] = redact(str(value))
            elif key == "duration_ms":
                record[key] = round(float(value), 3)
            else:
                record[key] = value
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self._lock:
            if self._stream is not None:
                self._stream.write(line + "\n")
                self._stream.flush()
            elif self.sink is not None:
                self.sink(line)
        return record

    def job_event(
        self,
        event: str,
        job: AnalysisJob,
        *,
        attempt_no: Optional[int] = None,
        retry_no: Optional[int] = None,
        status: Optional[str] = None,
        duration_ms: Optional[float] = None,
        error_code: Optional[str] = None,
        error_class: Optional[str] = None,
        analyzer_version: str = "",
        detail: Optional[str] = None,
        review_required: Optional[bool] = None,
        **extra: Any,
    ) -> dict[str, Any]:
        # ``extra`` намеренно не попадает в запись: даже случайно переданный
        # исходный код или секрет будет отброшен белым списком.
        del extra
        return self.log(
            event,
            correlation_id=job.correlation_id,
            job_id=job.job_id,
            attempt_no=job.attempt_no if attempt_no is None else attempt_no,
            retry_no=job.retry_count if retry_no is None else retry_no,
            status=status if status is not None else job.status.value,
            duration_ms=duration_ms,
            error_code=error_code,
            error_class=error_class,
            analyzer_id=job.analyzer_id,
            analyzer_version=analyzer_version,
            detail=detail,
            review_required=review_required,
        )


class NullLogger:
    """Заглушка для тестов и окружений без журналирования."""

    def log(self, event: str, **fields: Any) -> dict[str, Any]:
        return {}

    def job_event(self, event: str, job: AnalysisJob, **fields: Any) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        return None
