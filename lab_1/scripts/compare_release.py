"""Сравнивает финальный релиз с результатом ЛР2 и ищет регрессию.

Запуск:
    python scripts/compare_release.py

Скрипт заново прогоняет similarity/ML на том же корпусе, сохраняет
``artifacts/lab5/final_evaluation`` и сравнивает evaluation-метрики с
``artifacts/lab2``. Регрессия фиксируется, если F1/precision/recall падают
ниже baseline с учётом допуска. Это не «подгонка»: evaluation-разбиение и
seed не меняются.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from submission_system.similarity.experiment import run_experiment, save_experiment
from submission_system.similarity.ml import run_ml_experiment, save_ml_results

ROOT = Path(__file__).resolve().parents[1]
BASELINE_SUMMARY = ROOT / "artifacts" / "lab2" / "summary.json"
BASELINE_ML = ROOT / "artifacts" / "lab2" / "ml_results.json"
OUTPUT = ROOT / "artifacts" / "lab5" / "release_comparison.json"
FINAL_DIR = ROOT / "artifacts" / "lab5" / "final_evaluation"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _by_method(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["method_id"]): item for item in summary.get("methods", [])}


def _delta(candidate: Any, baseline: Any) -> float | None:
    if candidate is None or baseline is None:
        return None
    try:
        return float(candidate) - float(baseline)
    except (TypeError, ValueError):
        return None


def _compare_metrics(
    *,
    name: str,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    tolerance: float,
    regressions: list[dict[str, Any]],
    improvements: list[dict[str, Any]],
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for metric in ("precision", "recall", "f1", "accuracy", "review_rate"):
        before = baseline.get(metric)
        after = candidate.get(metric)
        delta = _delta(after, before)
        rows[metric] = {"baseline": before, "candidate": after, "delta": delta}
        if delta is not None and delta < -tolerance:
            regressions.append(
                {
                    "scope": name,
                    "metric": metric,
                    "baseline": before,
                    "candidate": after,
                    "delta": delta,
                }
            )
        elif delta is not None and delta > tolerance:
            improvements.append(
                {
                    "scope": name,
                    "metric": metric,
                    "baseline": before,
                    "candidate": after,
                    "delta": delta,
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Сравнение финального релиза с ЛР2")
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus"))
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--ml-tolerance", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args(argv)

    baseline_summary = _load(BASELINE_SUMMARY)
    baseline_ml = _load(BASELINE_ML)
    if not baseline_summary:
        raise SystemExit(f"Нет baseline ЛР2: {BASELINE_SUMMARY}")

    result = run_experiment(args.corpus)
    paths = save_experiment(result, FINAL_DIR)
    candidate_summary = result.to_summary_dict()

    ml_result = run_ml_experiment(
        result.feature_rows,
        result.method_evaluations,
        seeds=args.seeds,
    )
    ml_paths = save_ml_results(ml_result, FINAL_DIR)

    baseline_methods = _by_method(baseline_summary)
    candidate_methods = _by_method(candidate_summary)
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    method_rows: dict[str, Any] = {}
    for method_id, baseline_method in baseline_methods.items():
        candidate_method = candidate_methods.get(method_id)
        if candidate_method is None:
            regressions.append(
                {
                    "scope": method_id,
                    "metric": "presence",
                    "baseline": True,
                    "candidate": False,
                    "delta": None,
                }
            )
            continue
        method_rows[method_id] = {
            "tuning_threshold": {
                "baseline": baseline_method.get("threshold_selected_on_tuning"),
                "candidate": candidate_method.get(
                    "threshold_selected_on_tuning"
                ),
            },
            "evaluation": _compare_metrics(
                name=method_id,
                baseline=baseline_method.get("evaluation", {}),
                candidate=candidate_method.get("evaluation", {}),
                tolerance=args.tolerance,
                regressions=regressions,
                improvements=improvements,
            ),
            "evaluation_auc": {
                "baseline": baseline_method.get("evaluation_auc"),
                "candidate": candidate_method.get("evaluation_auc"),
                "delta": _delta(
                    candidate_method.get("evaluation_auc"),
                    baseline_method.get("evaluation_auc"),
                ),
            },
        }

    baseline_selected = baseline_summary.get("selected_evaluation", {})
    candidate_selected = candidate_summary.get("selected_evaluation", {})
    selected_rows = _compare_metrics(
        name="selected_by_tuning",
        baseline=baseline_selected,
        candidate=candidate_selected,
        tolerance=args.tolerance,
        regressions=regressions,
        improvements=improvements,
    )
    ml_rows = _compare_metrics(
        name="logistic_regression_pair_features",
        baseline=baseline_ml.get("evaluation", {}),
        candidate=ml_result.get("evaluation", {}),
        tolerance=args.ml_tolerance,
        regressions=regressions,
        improvements=improvements,
    )

    payload = {
        "release": "lab5",
        "baseline_source": str(BASELINE_SUMMARY.relative_to(ROOT)).replace("\\", "/"),
        "candidate_source": str(paths["summary"].relative_to(ROOT)).replace("\\", "/"),
        "tolerances": {
            "threshold": args.tolerance,
            "ml": args.ml_tolerance,
        },
        "seed": 0,
        "corpus": {
            "report_version": candidate_summary.get("report", {}).get(
                "report_version"
            ),
            "baseline_corpus_fingerprint": baseline_summary.get("report", {}).get(
                "corpus_fingerprint"
            ),
            "candidate_corpus_fingerprint": candidate_summary.get("report", {}).get(
                "corpus_fingerprint"
            ),
            "baseline_config_hash": baseline_summary.get("report", {}).get(
                "config_hash"
            ),
            "candidate_config_hash": candidate_summary.get("report", {}).get(
                "config_hash"
            ),
        },
        "methods": method_rows,
        "selected_by_tuning": selected_rows,
        "selected_method": {
            "baseline": baseline_summary.get("selected_by_tuning"),
            "candidate": candidate_summary.get("selected_by_tuning"),
        },
        "ml": ml_rows,
        "ml_source": str(ml_paths["results"].relative_to(ROOT)).replace("\\", "/"),
        "regressions": regressions,
        "improvements": improvements,
        "verdict": "regression" if regressions else "no_regression",
        "possible_regression": bool(regressions),
        "notes": [
            "Сравниваются evaluation-метрики; порог выбирался только на tuning.",
            "Один и тот же корпус и seed используются в baseline и candidate.",
            "Регрессия фиксируется при падении метрики ниже baseline с допуском.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"verdict={payload['verdict']} "
        f"regressions={len(regressions)} improvements={len(improvements)}"
    )
    for item in regressions:
        print(
            f"- REGRESSION {item['scope']}.{item['metric']}: "
            f"{item['baseline']} -> {item['candidate']}"
        )
    if not regressions:
        print("Регрессии относительно ЛР2 не обнаружены.")
    print(f"saved: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
