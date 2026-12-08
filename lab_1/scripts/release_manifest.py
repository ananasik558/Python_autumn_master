"""Фиксирует состав релиза ЛР5.

Запуск:
    python scripts/release_manifest.py

Пишет ``artifacts/lab5/release_manifest.json``: версии пакета/зависимостей,
seed, схему признаков, отпечатки корпуса и артефактов, режим stub/baseline,
наличие реального провайдера и git-коммит.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from submission_system.similarity.ml import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "lab5" / "release_manifest.json"
REQUIREMENTS = ROOT / "requirements-release.txt"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _file_entry(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "exists": path.exists(),
        "sha256": _sha256(path) if path.exists() else None,
        "bytes": path.stat().st_size if path.exists() else None,
    }


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit() -> str:
    configured = os.getenv("GIT_COMMIT")
    if configured:
        return configured
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _git_dirty() -> bool:
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(completed.stdout.strip())


def _project_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as stream:
        return str(tomllib.load(stream)["project"]["version"])


def _requirements() -> list[str]:
    lines = []
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
    return lines


def main() -> int:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    summary_path = ROOT / "artifacts" / "lab2" / "summary.json"
    ml_results_path = ROOT / "artifacts" / "lab2" / "ml_results.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )
    ml_results = (
        json.loads(ml_results_path.read_text(encoding="utf-8"))
        if ml_results_path.exists()
        else {}
    )

    corpus_files = [
        ROOT / "data" / "corpus" / "assignments.jsonl",
        ROOT / "data" / "corpus" / "submissions.jsonl",
        ROOT / "data" / "corpus" / "pairs.jsonl",
    ]
    model_mode = os.getenv("ANALYZER_MODEL_MODE", "stub")
    provider_key_present = bool(os.getenv("MODEL_PROVIDER_API_KEY"))
    payload = {
        "release": "lab5",
        "package_version": _project_version(),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "dependencies": _requirements(),
        "installed_versions": {
            name: _version(name)
            for name in ("fastapi", "uvicorn", "pydantic", "mlflow", "pytest", "httpx")
        },
        "seed": 0,
        "feature_schema": list(FEATURE_NAMES),
        "model": {
            "mode": model_mode,
            "model_version": "stub-model-1.0.0",
            "prompt_version": "retrieval-feedback-1.0.0",
            "index_version": "tfidf-lr2",
        },
        "release_mode": (
            "baseline_stub_offline"
            if model_mode in {"stub", "unavailable"}
            else "configured_provider"
        ),
        "real_provider_configured": bool(
            provider_key_present and model_mode not in {"stub", "unavailable"}
        ),
        # Ключ провайдера никогда не попадает в манифест.
        "provider_key_present": provider_key_present,
        "evaluation_set": {
            "corpus": [_file_entry(path) for path in corpus_files],
            "corpus_fingerprint": summary.get("report", {}).get(
                "corpus_fingerprint"
            ),
            "report_version": summary.get("report", {}).get("report_version"),
            "config_hash": summary.get("report", {}).get("config_hash"),
            "template_fingerprint": summary.get("report", {}).get(
                "template_fingerprint"
            ),
            "pairs": summary.get("corpus", {}).get("pairs"),
            "tuning_pairs": summary.get("corpus", {}).get("tuning_pairs"),
            "evaluation_pairs": summary.get("corpus", {}).get(
                "evaluation_pairs"
            ),
        },
        "baseline_metrics": {
            "threshold": summary.get("selected_evaluation"),
            "ml": ml_results.get("evaluation"),
        },
        "artifacts": {
            "similarity_summary": _file_entry(summary_path),
            "ml_results": _file_entry(ml_results_path),
            "dockerfile": _file_entry(ROOT / "Dockerfile"),
            "dockerfile_offline": _file_entry(ROOT / "Dockerfile.offline"),
            "compose": _file_entry(ROOT / "docker-compose.yml"),
            "requirements": _file_entry(REQUIREMENTS),
            "requirements_api": _file_entry(ROOT / "requirements-api.txt"),
            "final_evaluation_summary": _file_entry(
                ROOT / "artifacts" / "lab5" / "final_evaluation" / "summary.json"
            ),
            "release_comparison": _file_entry(
                ROOT / "artifacts" / "lab5" / "release_comparison.json"
            ),
            "clean_room_check": _file_entry(
                ROOT / "artifacts" / "lab5" / "clean_room_check.json"
            ),
            "compose_config": _file_entry(
                ROOT / "artifacts" / "lab5" / "compose_config.txt"
            ),
        },
        "runtime": {
            "offline_by_default": True,
            "sqlite_volume": "/data",
            "api_port": 8000,
            "mlflow_port": 5000,
        },
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
