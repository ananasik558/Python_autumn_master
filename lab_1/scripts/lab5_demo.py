"""Демонстрация ЛР5: ручной разбор и решения преподавателя.

Сценарий:
1. студент отправляет работу и AI-декларацию;
2. система выполняет анализ и сохраняет отчёт с evidence;
3. преподаватель читает отчёт и сохраняет решение;
4. студент получает отчёт и разрешённую обратную связь;
5. два решения разных преподавателей остаются в истории.

Запуск:
    python scripts/lab5_demo.py

Результат: ``artifacts/lab5/teacher_decision_demo.json``.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from submission_system.api import Settings, create_app

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "lab5" / "teacher_decision_demo.json"

STUDENT = {"X-API-Key": "student-demo-key"}
TEACHER_1 = {"X-API-Key": "teacher-1-key"}
TEACHER_2 = {"X-API-Key": "teacher-2-key"}


def _wait(client: TestClient, job_id: str, headers: dict) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/analysis-jobs/{job_id}", headers=headers)
        response.raise_for_status()
        job = response.json()
        if job["status"] in {
            "succeeded",
            "failed",
            "timed_out",
            "cancelled",
            "rejected",
        }:
            return job
        time.sleep(0.01)
    raise TimeoutError(job_id)


def main() -> int:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lab5-demo-") as temp_dir:
        settings = Settings(
            db_path=str(Path(temp_dir) / "analysis.db"),
            api_key="admin-demo-key",
            student_keys={"student-demo-key": "student-1"},
            teacher_keys={
                "teacher-1-key": ("hw_1",),
                "teacher-2-key": ("hw_1",),
            },
            executor_concurrency=1,
            queue_limit=4,
            model_mode="stub",
        )
        app = create_app(settings)
        with TestClient(app) as client:
            submission_payload = {
                "student_id": "student-1",
                "submission_id": "sub-demo-1",
                "assignment_id": "hw_1",
                "timestamp": "2026-10-20T12:00:00+03:00",
                "code": "print(1)\n# собственная реализация\n",
                "text": "AI-декларация: код написан самостоятельно",
                "ai_declaration": True,
            }
            submission = client.post(
                "/submissions",
                json=submission_payload,
                headers=STUDENT,
            )
            submission.raise_for_status()

            started = client.post(
                "/analysis-jobs",
                json={
                    "submission_id": "sub-demo-1",
                    "analyzer_id": "template",
                    "idempotency_key": "lab5-demo-key",
                },
                headers=STUDENT,
            )
            started.raise_for_status()
            job = _wait(client, started.json()["job_id"], STUDENT)
            job_id = job["job_id"]

            report_response = client.get(
                f"/analysis-jobs/{job_id}/report",
                headers=TEACHER_1,
            )
            report_response.raise_for_status()
            report = report_response.json()
            report_id = report["report_id"]
            original_score = report["score"]
            original_feedback = report["rubric_feedback"]

            first_decision = client.post(
                f"/reports/{report_id}/decisions",
                json={
                    "outcome": "policy_violation",
                    "rationale": (
                        "Найдено совпадение с чужой работой; требуется "
                        "разбор с преподавателем."
                    ),
                },
                headers=TEACHER_1,
            )
            first_decision.raise_for_status()

            second_decision = client.post(
                f"/analysis-jobs/{job_id}/decisions",
                json={
                    "outcome": "needs_clarification",
                    "rationale": "Студенту нужно пояснить происхождение кода.",
                },
                headers=TEACHER_2,
            )
            second_decision.raise_for_status()

            history = client.get(
                f"/analysis-jobs/{job_id}/decisions",
                headers=TEACHER_1,
            ).json()
            feedback = client.get(
                f"/analysis-jobs/{job_id}/feedback",
                headers=STUDENT,
            )
            feedback.raise_for_status()
            feedback_payload = feedback.json()

            report_after = client.get(
                f"/analysis-jobs/{job_id}/report",
                headers=TEACHER_1,
            ).json()

            payload = {
                "job": {
                    "job_id": job_id,
                    "status": job["status"],
                    "analyzer_id": job["analyzer_id"],
                },
                "submission": {
                    "submission_id": submission_payload["submission_id"],
                    "ai_declaration": submission_payload["ai_declaration"],
                },
                "report": {
                    "report_id": report_id,
                    "score": original_score,
                    "rubric_feedback": original_feedback,
                    "evidence": report["evidence"],
                },
                "teacher_decisions": history,
                "student_feedback": {
                    "report_id": feedback_payload["report"]["report_id"],
                    "score": feedback_payload["report"]["score"],
                    "analyzer_feedback": feedback_payload["analyzer_feedback"],
                    "latest_decision": feedback_payload["latest_decision"],
                },
                "invariants": {
                    "two_decisions_preserved": len(history) == 2,
                    "score_not_filled": report_after["score"] == original_score,
                    "rubric_feedback_not_changed": (
                        report_after["rubric_feedback"] == original_feedback
                    ),
                    "policy_violation_has_rationale": bool(
                        history[0]["rationale"]
                    ),
                },
                "caveat": (
                    "Outcome выставляет преподаватель. Анализатор не присваивает "
                    "no_issue/needs_clarification/policy_violation автоматически."
                ),
            }

    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
