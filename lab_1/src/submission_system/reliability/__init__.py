"""Надёжность AI/MLOps-варианта ЛР4: fallback, injection и проверки."""

from .adapters import (
    ReliableAnalyzerAdapter,
    SafeLLMAdapter,
    ScriptedModelAdapter,
)
from .injection import (
    InjectionFinding,
    PromptInjectionDetector,
    detect_prompt_injection,
)
from .validation import (
    check_input_length,
    input_length,
    parse_model_payload,
    report_from_payload,
    validate_analysis_report_references,
    validate_evidence_references,
    validate_model_payload,
)

__all__ = [
    "InjectionFinding",
    "PromptInjectionDetector",
    "ReliableAnalyzerAdapter",
    "SafeLLMAdapter",
    "ScriptedModelAdapter",
    "check_input_length",
    "detect_prompt_injection",
    "input_length",
    "parse_model_payload",
    "report_from_payload",
    "validate_analysis_report_references",
    "validate_evidence_references",
    "validate_model_payload",
]
