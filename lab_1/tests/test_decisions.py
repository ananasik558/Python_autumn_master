"""Тесты решений преподавателя ЛР5."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from submission_system.api import Settings, create_app
from submission_system.decisions import (
    TeacherDecision,
    TeacherDecisionService,
    TeacherOutcome,
)
from submission_system.decisions.cli import main as decisions_cli
from submission_system.jobs import build_analysis_job
from submission_system.models import AnalysisReport, Submission
from submission_system.persistence import SqliteStore


def _submission(submission_id: str = "sub-1") -> Submission:
    return Submission(
        student_id="student-1",
        submission_id=submission_id,
        timestamp="2026-10-20T12:00:00+03:00",
        code="print(1)\n",
        text="",
        assignment_id="hw_1",
    )


def _store_with_report(tmp_path: Path, *, score: float | None = 0.42):
    store = SqliteStore(tmp_path / "decisions.db")
    store.initialize()
    submission = _submission()
    store.submissions.save(submission)
    job = build_analysis_job(submission, "baseline", config_hash="cfg")
    store.jobs.add(job)
    job.mark_running()
    store.jobs.save(job)
    report = AnalysisReport(
        analyzer_id="baseline",
        analyzer_version="1.0.0",
        score=score,
        rubric_feedback="анализатор не выносит вердикт",
    )
    job.mark_succeeded(report)
    store.jobs.save(job)
    return store, job, report


def test_teacher_decision_is_separate_and_policy_violation_requires_rationale(
    tmp_path: Path,
):
    store, job, report = _store_with_report(tmp_path)
    service = TeacherDecisionService(store)

    with pytest.raises(ValueError):
        TeacherDecision(
            report_id=report.report_id,
            teacher_id="teacher-1",
            outcome=TeacherOutcome.POLICY_VIOLATION,
            rationale="   ",
        )

    first = service.create_decision(
        teacher_id="teacher-1",
        outcome="policy_violation",
        rationale="Совпадение с чужой работой",
        job_id=job.job_id,
    )
    second = service.create_decision(
        teacher_id="teacher-2",
        outcome="needs_clarification",
        rationale="Нужно объяснить источник",
        report_id=report.report_id,
    )
    history = service.list_for_job(job.job_id)
    assert [item.decision_id for item in history] == [
        first.decision_id,
        second.decision_id,
    ]
    assert history[0].report_id == report.report_id
    assert history[0].teacher_id == "teacher-1"
    assert history[1].outcome is TeacherOutcome.NEEDS_CLARIFICATION
    assert store.jobs.require(job.job_id).result.score == report.score
    assert store.jobs.require(job.job_id).result.rubric_feedback == report.rubric_feedback

    # Повторная запись отчёта не меняет канонический report_id и не теряет
    # решения, которые на него ссылаются.
    loaded = store.jobs.require(job.job_id)
    loaded.result = AnalysisReport(
        analyzer_id="baseline",
        analyzer_version="1.0.1",
        score=0.9,
        rubric_feedback="повторная запись",
        report_id="report-другой",
    )
    store.jobs.save(loaded)
    canonical = store.jobs.require(job.job_id).result
    assert canonical.report_id == report.report_id
    assert len(store.decisions.list_for_report(report.report_id)) == 2
    store.close()


def test_teacher_decision_cli_writes_history(tmp_path: Path, capsys):
    store, job, report = _store_with_report(tmp_path, score=None)
    db_path = store.path
    store.close()

    exit_code = decisions_cli(
        [
            "decide",
            "--db",
            db_path,
            "--job-id",
            job.job_id,
            "--teacher-id",
            "teacher-cli",
            "--outcome",
            "no_issue",
            "--rationale",
            "Нарушений не найдено",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "no_issue" in output
    assert "teacher-cli" in output

    reopened = SqliteStore(db_path)
    reopened.initialize(recover=False)
    history = reopened.decisions.list_for_report(report.report_id)
    assert len(history) == 1
    assert history[0].teacher_id == "teacher-cli"
    reopened.close()


def _api_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "db_path": str(tmp_path / "api-decisions.db"),
        "api_key": "admin-key",
        "student_keys": {
            "student-a-key": "student-a",
            "student-b-key": "student-b",
        },
        "teacher_keys": {
            "teacher-hw1-key": ("hw_1",),
            "teacher-hw2-key": ("hw_2",),
        },
        "executor_concurrency": 1,
        "queue_limit": 4,
        "model_mode": "stub",
    }
    values.update(overrides)
    return Settings(**values)


def _wait_job(client: TestClient, job_id: str, headers: dict) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/analysis-jobs/{job_id}", headers=headers)
        assert response.status_code == 200, response.text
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
    raise AssertionError("Задача не завершилась")


def test_api_teacher_decision_history_feedback_and_access(tmp_path: Path):
    app = create_app(_api_settings(tmp_path))
    student = {"X-API-Key": "student-a-key"}
    other_student = {"X-API-Key": "student-b-key"}
    teacher = {"X-API-Key": "teacher-hw1-key"}
    other_teacher = {"X-API-Key": "teacher-hw2-key"}

    with TestClient(app) as client:
        payload = {
            "student_id": "student-a",
            "submission_id": "sub-dec",
            "assignment_id": "hw_1",
            "timestamp": "2026-10-20T12:00:00+03:00",
            "code": "print(1)\n",
            "text": "AI-декларация: код написан самостоятельно",
            "ai_declaration": True,
        }
        assert client.post(
            "/submissions", json=payload, headers=student
        ).status_code == 201
        started = client.post(
            "/analysis-jobs",
            json={
                "submission_id": "sub-dec",
                "analyzer_id": "baseline",
                "idempotency_key": "decision-key",
            },
            headers=student,
        )
        assert started.status_code == 202, started.text
        job_id = started.json()["job_id"]
        final = _wait_job(client, job_id, student)
        report = client.get(
            f"/analysis-jobs/{job_id}/report", headers=teacher
        )
        assert report.status_code == 200
        report_payload = report.json()
        report_id = report_payload["report_id"]
        original_score = report_payload["score"]

        # Студент не выносит решение.
        forbidden = client.post(
            f"/analysis-jobs/{job_id}/decisions",
            json={"outcome": "no_issue", "rationale": "ok"},
            headers=student,
        )
        assert forbidden.status_code == 403

        # policy_violation без rationale отклоняется.
        invalid = client.post(
            f"/analysis-jobs/{job_id}/decisions",
            json={"outcome": "policy_violation", "rationale": "  "},
            headers=teacher,
        )
        assert invalid.status_code == 422

        # Чужой teacher не решает по этому заданию.
        foreign = client.post(
            f"/analysis-jobs/{job_id}/decisions",
            json={"outcome": "no_issue", "rationale": "ok"},
            headers=other_teacher,
        )
        assert foreign.status_code == 403

        first = client.post(
            f"/reports/{report_id}/decisions",
            json={
                "outcome": "policy_violation",
                "rationale": "Совпадение с чужой работой",
            },
            headers=teacher,
        )
        assert first.status_code == 201, first.text
        second = client.post(
            f"/analysis-jobs/{job_id}/decisions",
            json={
                "outcome": "needs_clarification",
                "rationale": "Нужно объяснить источник",
            },
            headers=teacher,
        )
        assert second.status_code == 201, second.text

        history = client.get(
            f"/analysis-jobs/{job_id}/decisions", headers=teacher
        ).json()
        assert len(history) == 2
        assert {item["outcome"] for item in history} == {
            "policy_violation",
            "needs_clarification",
        }
        assert all(item["report_id"] == report_id for item in history)

        feedback = client.get(
            f"/analysis-jobs/{job_id}/feedback", headers=student
        )
        assert feedback.status_code == 200
        feedback_payload = feedback.json()
        assert feedback_payload["report"]["report_id"] == report_id
        assert feedback_payload["report"]["score"] == original_score
        assert len(feedback_payload["decisions"]) == 2
        assert "teacher-hw1-key" not in feedback.text
        assert "teacher-hw2-key" not in feedback.text
        assert feedback_payload["decisions"][0]["teacher_id"].startswith("teacher-")
        assert feedback_payload["latest_decision"]["outcome"] == "needs_clarification"
        assert "объяснить источник" in feedback_payload["analyzer_feedback"] or (
            feedback_payload["latest_decision"]["rationale"]
            == "Нужно объяснить источник"
        )

        # Другой студент не получает отчёт и обратную связь.
        assert client.get(
            f"/analysis-jobs/{job_id}/feedback", headers=other_student
        ).status_code == 403

        # Решение не заполняет score автоматически.
        report_after = client.get(
            f"/analysis-jobs/{job_id}/report", headers=teacher
        ).json()
        assert report_after["score"] == original_score
        assert report_after["rubric_feedback"] == report_payload["rubric_feedback"]
