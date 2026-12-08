"""CLI преподавателя для ЛР5.

Примеры:
    python -m submission_system.decisions.cli decide \
        --db artifacts/lab3/analysis.db \
        --report-id report-... \
        --teacher-id teacher-1 \
        --outcome policy_violation \
        --rationale "Совпадение с чужой работой"

    python -m submission_system.decisions.cli list \
        --db artifacts/lab3/analysis.db --report-id report-...
"""

from __future__ import annotations

import argparse
import json
import sys

from ..persistence import SqliteStore
from .models import TeacherOutcome
from .service import DecisionError, TeacherDecisionService


def _decide(args: argparse.Namespace) -> int:
    store = SqliteStore(args.db)
    store.initialize(recover=False)
    try:
        service = TeacherDecisionService(store)
        decision = service.create_decision(
            teacher_id=args.teacher_id,
            outcome=args.outcome,
            rationale=args.rationale,
            job_id=args.job_id,
            report_id=args.report_id,
        )
        print(json.dumps(decision.to_dict(), ensure_ascii=False, indent=2))
        return 0
    except DecisionError as error:
        print(
            json.dumps(
                {"error": error.code, "message": error.message},
                ensure_ascii=False,
            )
        )
        return 2
    finally:
        store.close()


def _list(args: argparse.Namespace) -> int:
    store = SqliteStore(args.db)
    store.initialize(recover=False)
    try:
        service = TeacherDecisionService(store)
        if args.job_id:
            decisions = service.list_for_job(args.job_id)
        elif args.report_id:
            decisions = service.list_for_report(args.report_id)
        else:
            print(
                json.dumps(
                    {
                        "error": "report_id_required",
                        "message": "Нужен --report-id или --job-id",
                    },
                    ensure_ascii=False,
                )
            )
            return 2
        print(
            json.dumps(
                [item.to_dict() for item in decisions],
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except DecisionError as error:
        print(
            json.dumps(
                {"error": error.code, "message": error.message},
                ensure_ascii=False,
            )
        )
        return 2
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Решения преподавателя: no_issue, needs_clarification, policy_violation"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    decide = subparsers.add_parser("decide", help="сохранить решение преподавателя")
    decide.add_argument("--db", default="artifacts/lab3/analysis.db")
    decide.add_argument("--job-id", default=None)
    decide.add_argument("--report-id", default=None)
    decide.add_argument("--teacher-id", required=True)
    decide.add_argument(
        "--outcome",
        required=True,
        choices=[item.value for item in TeacherOutcome],
    )
    decide.add_argument("--rationale", default="")
    decide.set_defaults(handler=_decide)

    list_cmd = subparsers.add_parser("list", help="показать историю решений")
    list_cmd.add_argument("--db", default="artifacts/lab3/analysis.db")
    list_cmd.add_argument("--job-id", default=None)
    list_cmd.add_argument("--report-id", default=None)
    list_cmd.set_defaults(handler=_list)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
