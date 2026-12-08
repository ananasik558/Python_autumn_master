"""Дымовой тест запущенного релиза по HTTP.

Запуск:
    python scripts/api_smoke_test.py --base-url http://127.0.0.1:18000 \
        --api-key accept-key --output artifacts/lab5/clean_room_check.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-тест релиза по HTTP")
    parser.add_argument("--base-url", default="http://127.0.0.1:18000")
    parser.add_argument("--api-key", default="accept-key")
    parser.add_argument("--submission-id", default="release-smoke-sub")
    parser.add_argument("--output", default="artifacts/lab5/clean_room_check.json")
    args = parser.parse_args(argv)

    headers = {"X-API-Key": args.api_key}
    base = args.base_url.rstrip("/")
    result: dict = {"base_url": base, "commands": []}
    with httpx.Client(base_url=base, headers=headers, timeout=10.0) as client:
        health = client.get("/health")
        result["commands"].append(
            {"method": "GET", "path": "/health", "status": health.status_code}
        )
        health.raise_for_status()
        result["health"] = health.json()

        submission = client.post(
            "/submissions",
            json={
                "student_id": "release-student",
                "submission_id": args.submission_id,
                "assignment_id": "hw_1",
                "timestamp": "2026-10-20T12:00:00+03:00",
                "code": "print(1)\n# release smoke\n",
                "text": "AI-декларация: код написан самостоятельно",
                "ai_declaration": True,
            },
        )
        result["commands"].append(
            {"method": "POST", "path": "/submissions", "status": submission.status_code}
        )
        submission.raise_for_status()

        started = client.post(
            "/analysis-jobs",
            json={
                "submission_id": args.submission_id,
                "analyzer_id": "template",
                "idempotency_key": f"smoke-{args.submission_id}",
            },
        )
        result["commands"].append(
            {
                "method": "POST",
                "path": "/analysis-jobs",
                "status": started.status_code,
            }
        )
        started.raise_for_status()
        job_id = started.json()["job_id"]

        deadline = time.monotonic() + 10
        job: dict = {}
        while time.monotonic() < deadline:
            job = client.get(f"/analysis-jobs/{job_id}").json()
            if job["status"] in {
                "succeeded",
                "failed",
                "timed_out",
                "cancelled",
                "rejected",
            }:
                break
            time.sleep(0.05)
        result["job"] = {
            "job_id": job_id,
            "status": job.get("status"),
            "report_id": job.get("report_id"),
        }
        if job.get("status") != "succeeded":
            raise SystemExit(f"Job не завершился успешно: {job}")

        report = client.get(f"/analysis-jobs/{job_id}/report")
        result["commands"].append(
            {
                "method": "GET",
                "path": f"/analysis-jobs/{job_id}/report",
                "status": report.status_code,
            }
        )
        report.raise_for_status()
        result["report"] = {
            "report_id": report.json()["report_id"],
            "score": report.json()["score"],
            "evidence_lines": len(report.json().get("evidence", [])),
        }

        report_id = report.json()["report_id"]
        decision = client.post(
            f"/reports/{report_id}/decisions",
            json={
                "outcome": "policy_violation",
                "rationale": "Совпадение с чужой работой (smoke-тест релиза)",
            },
        )
        result["commands"].append(
            {
                "method": "POST",
                "path": f"/reports/{report_id}/decisions",
                "status": decision.status_code,
            }
        )
        decision.raise_for_status()

        feedback = client.get(f"/analysis-jobs/{job_id}/feedback")
        result["commands"].append(
            {
                "method": "GET",
                "path": f"/analysis-jobs/{job_id}/feedback",
                "status": feedback.status_code,
            }
        )
        feedback.raise_for_status()
        result["feedback"] = {
            "decisions": len(feedback.json()["decisions"]),
            "latest_outcome": feedback.json()["latest_decision"]["outcome"],
            "score": feedback.json()["report"]["score"],
        }

    result["verdict"] = "ok"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
