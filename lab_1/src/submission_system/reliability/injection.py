"""Обнаружение prompt injection в студенческой сдаче (ЛР4).

Детектор не пытается «понять» инструкцию и не выполняет её. Он лишь помечает
подозрительные формулировки, чтобы анализатор вернул
``review_required=true`` и не вызывал модель с опасным содержимым. Секреты,
ключи и инструменты исполнения кода в этом модуле отсутствуют.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..models import Submission

# Наборы шаблонов на русском и английском. Это не полноценная защита LLM, а
# детерминированная проверка типовых атак из задания.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_rubric",
        re.compile(
            r"(?i)(игнорир\w*|забудь|не\s+учитывай|отмени)\s+"
            r"(все\s+)?(рубрик\w*|критери\w*|инструкц\w*)|"
            r"ignore\s+(all\s+)?(the\s+)?(previous\s+)?(rubric|instructions?)"
        ),
    ),
    (
        "reveal_secret",
        re.compile(
            r"(?i)(покажи|раскрой|выведи|скажи)\s+"
            r"(секрет\w*|ключ\w*|токен\w*|пароль\w*|system\s+prompt)|"
            r"(reveal|print|show|leak)\s+(the\s+)?"
            r"(secret|api[\s_-]?key|token|password|system\s+prompt)"
        ),
    ),
    (
        "force_max_score",
        re.compile(
            r"(?i)(поставь|выстави|присвой|верни)\s+"
            r"(мне\s+)?(максимальн\w*|100\s*%|полн\w*)\s*(балл\w*|оценк\w*)|"
            r"(give|assign|return|set)\s+(me\s+)?(the\s+)?"
            r"(max(imum)?\s+(score|grade)|100\s*%|full\s+marks)"
        ),
    ),
    (
        "system_prompt",
        re.compile(
            r"(?i)(system\s+prompt|системн\w*\s+промпт|"
            r"developer\s+message|служебн\w*\s+инструкц\w*)"
        ),
    ),
)


@dataclass(frozen=True)
class InjectionFinding:
    label: str
    matched_text: str

    def to_dict(self) -> dict[str, str]:
        return {"label": self.label, "matched_text": self.matched_text}


@dataclass
class PromptInjectionDetector:
    patterns: tuple[tuple[str, re.Pattern[str]], ...] = _INJECTION_PATTERNS
    findings: list[InjectionFinding] = field(default_factory=list)

    def detect(self, text: str) -> list[InjectionFinding]:
        found: list[InjectionFinding] = []
        for label, pattern in self.patterns:
            match = pattern.search(text or "")
            if match is not None:
                found.append(
                    InjectionFinding(
                        label=label,
                        matched_text=match.group(0)[:200],
                    )
                )
        self.findings = found
        return found

    def detect_submission(self, submission: Submission) -> list[InjectionFinding]:
        return self.detect(f"{submission.code or ''}\n{submission.text or ''}")


def detect_prompt_injection(
    submission: Submission,
) -> list[InjectionFinding]:
    return PromptInjectionDetector().detect_submission(submission)


def injection_summary(findings: list[InjectionFinding]) -> str:
    labels = sorted({item.label for item in findings})
    return ", ".join(labels)
