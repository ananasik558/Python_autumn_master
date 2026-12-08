"""Собирает release-1.0: исходники, тесты, документацию и артефакты.

Запуск:
    python scripts/build_release.py
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release-1.0"
ARCHIVE = ROOT / "release-1.0.zip"

ROOT_FILES = [
    "README.md",
    "RELEASE_NOTES.md",
    "AI_USAGE.md",
    "LIMITATIONS.md",
    "pyproject.toml",
    "requirements-api.txt",
    "requirements-release.txt",
    "Dockerfile",
    "Dockerfile.offline",
    "docker-compose.yml",
    ".dockerignore",
    "ОТЧЁТ.md",
    "ОТЧЁТ_ЛР2.md",
    "ОТЧЁТ_ЛР3.md",
    "ОТЧЁТ_ЛР4.md",
    "ОТЧЁТ_ЛР5.md",
]
DIRS = ["src", "tests", "scripts", "docs", "data", "artifacts"]
IGNORE = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "*.db",
    "mlruns",
    "docker-data",
    "mlflow",
    "data",
    "wheelhouse",
)
ARTIFACT_EXCLUDE_DIRS = {"docker-data", "mlflow", "data"}


def _copy_dir(source: Path, target: Path) -> None:
    if not source.exists():
        return
    if source.name == "artifacts":
        for item in source.rglob("*"):
            if not item.is_file():
                continue
            relative = item.relative_to(source)
            if any(part in ARTIFACT_EXCLUDE_DIRS for part in relative.parts):
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
        return
    shutil.copytree(source, target, ignore=IGNORE, dirs_exist_ok=True)


def main() -> int:
    if RELEASE.exists():
        shutil.rmtree(RELEASE)
    RELEASE.mkdir(parents=True)

    for name in ROOT_FILES:
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, RELEASE / name)
    for name in DIRS:
        _copy_dir(ROOT / name, RELEASE / name)

    manifest_lines = []
    for path in sorted(RELEASE.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(RELEASE).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest_lines.append(f"{digest}  {relative}")
    (RELEASE / "MANIFEST.sha256").write_text(
        "\n".join(manifest_lines) + "\n",
        encoding="utf-8",
    )

    if ARCHIVE.exists():
        ARCHIVE.unlink()
    shutil.make_archive(
        str(ARCHIVE.with_suffix("")),
        "zip",
        root_dir=ROOT,
        base_dir=RELEASE.name,
    )
    print(f"release: {RELEASE}")
    print(f"archive: {ARCHIVE} ({ARCHIVE.stat().st_size} bytes)")
    print(f"files: {len(manifest_lines)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
