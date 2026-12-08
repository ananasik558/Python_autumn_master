import uuid
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime

@dataclass
class SubmissionError:
    code: str
    field: Optional[str]
    message: str
    line_number: Optional[int] = None

@dataclass
class SubmissionResult:
    status: str  # 'accepted', 'duplicate', 'conflict'
    submission_id: Optional[str] = None
    error: Optional[SubmissionError] = None

@dataclass
class Submission:
    student_id: str
    submission_id: str
    timestamp: str
    code: Optional[str] = None
    text: Optional[str] = None
    ai_declaration: Optional[bool] = None
    raw_content_hash: Optional[str] = None 
    assignment_id: str = ""

@dataclass
class ManifestEntry:
    submission_id: str
    content_hash: str
    processing_version: str
    timestamp_processed: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class Evidence:
    line_number: int
    text: str
    type: str = "match"

@dataclass
class AnalysisReport:
    analyzer_id: str
    analyzer_version: str
    score: Optional[float] = None
    rubric_feedback: str = ""
    similarity: Optional[float] = None
    evidence: List[Evidence] = field(default_factory=list)
    # Метаданные версии нужны для воспроизводимости и аудита ЛР3-Б.
    model_version: Optional[str] = None
    index_version: Optional[str] = None
    prompt_version: Optional[str] = None
    mlflow_run_id: Optional[str] = None
    config_hash: Optional[str] = None
    # ЛР4: отчёт может быть валидным результатом с обязательной ручной
    # проверкой (модель недоступна, сработал fallback, недостаточно evidence).
    # processing_error объясняет причину, не подменяя результат модели.
    review_required: bool = False
    processing_error: Optional[str] = None
    criterion_status: Optional[str] = None
    fallback_used: bool = False
    requested_analyzer_id: Optional[str] = None
    # Идентификатор канонического отчёта. TeacherDecision ссылается на него,
    # а не на job_id, поэтому решение преподавателя отделено от задачи.
    report_id: str = field(default_factory=lambda: f"report-{uuid.uuid4().hex}")

@dataclass
class Assignment:
    assignment_id: str
    allowed_template: str = ""
    requirements: Dict[str, Any] = field(default_factory=dict)