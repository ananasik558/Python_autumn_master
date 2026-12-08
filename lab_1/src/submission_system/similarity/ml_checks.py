"""Проверки совместимости ML-артефакта перед предсказанием (ЛР4).

Артефакт, обученный на другом наборе признаков или слишком старый, нельзя
молча применять к новым данным: это даёт либо ошибку размерности, либо
незаметно неверную оценку. Проверки явные и имеют машинные коды, совпадающие
с ``JobErrorCode``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence


class MLCheckError(ValueError):
    """Нарушение совместимости ML-артефакта."""

    code = "ml_check_error"


class FeatureSchemaMismatch(MLCheckError):
    code = "feature_schema_mismatch"


class StaleArtifactError(MLCheckError):
    code = "stale_artifact"


@dataclass(frozen=True)
class ArtifactMetadata:
    feature_names: tuple[str, ...]
    trained_at: str
    artifact_version: str = "1.0.0"


def check_feature_schema(
    actual: Sequence[str],
    expected: Sequence[str],
) -> None:
    """Порядок и состав признаков должны совпадать полностью."""

    actual_tuple = tuple(str(item) for item in actual)
    expected_tuple = tuple(str(item) for item in expected)
    if actual_tuple == expected_tuple:
        return
    missing = [name for name in expected_tuple if name not in actual_tuple]
    extra = [name for name in actual_tuple if name not in expected_tuple]
    details = []
    if missing:
        details.append(f"нет признаков: {', '.join(missing)}")
    if extra:
        details.append(f"лишние признаки: {', '.join(extra)}")
    if not details:
        details.append("другой порядок признаков")
    raise FeatureSchemaMismatch(
        "Несовместимая схема признаков: " + "; ".join(details)
    )


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def check_artifact_fresh(
    trained_at: str,
    *,
    max_age_days: float,
    now: Optional[datetime] = None,
) -> None:
    """Устаревший артефакт — постоянная ошибка, а не повод к retry."""

    try:
        trained = parse_timestamp(trained_at)
    except (TypeError, ValueError) as exc:
        raise StaleArtifactError(
            f"Не удалось разобрать дату артефакта: {trained_at!r}"
        ) from exc
    reference = now or datetime.now(timezone.utc)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    if trained > reference + timedelta(minutes=5):
        raise StaleArtifactError(
            "Дата артефакта находится в будущем; артефакт нельзя доверять"
        )
    age = reference - trained
    if age > timedelta(days=max_age_days):
        raise StaleArtifactError(
            f"Артефакт устарел: возраст {age.total_seconds() / 86400:.1f} дн. "
            f"при лимите {max_age_days} дн."
        )


def validate_artifact_metadata(
    payload: Mapping[str, Any],
    *,
    expected_features: Sequence[str],
    max_age_days: float,
    now: Optional[datetime] = None,
) -> ArtifactMetadata:
    """Проверяет схему и свежесть по словарю артефакта."""

    features = payload.get("feature_names", payload.get("features"))
    if not isinstance(features, (list, tuple)):
        raise FeatureSchemaMismatch(
            "В артефакте отсутствует список feature_names"
        )
    check_feature_schema(features, expected_features)
    trained_at = payload.get("trained_at")
    if not trained_at:
        raise StaleArtifactError(
            "В артефакте отсутствует trained_at; свежесть не подтверждена"
        )
    check_artifact_fresh(
        str(trained_at),
        max_age_days=max_age_days,
        now=now,
    )
    return ArtifactMetadata(
        feature_names=tuple(str(item) for item in features),
        trained_at=str(trained_at),
        artifact_version=str(payload.get("artifact_version", "1.0.0")),
    )
