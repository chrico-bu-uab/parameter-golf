#!/usr/bin/env python3
"""Check plus-one empirical-p resolution with exact rational arithmetic."""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.statistical_design import COMPARISON_RULES, build_resolution_report


def parse_alpha(value: str) -> Fraction:
    try:
        parsed = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("alpha must be a decimal or fraction") from exc
    if not 0 < parsed < 1:
        raise argparse.ArgumentTypeError("alpha must lie strictly between zero and one")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Report whether a plus-one empirical null has enough resolution for "
            "its minimum possible p-value to satisfy every requested alpha under "
            "each explicit rejection rule, p < alpha and p <= alpha."
        )
    )
    parser.add_argument("--null-samples", type=int, required=True)
    parser.add_argument("--alpha", type=parse_alpha, action="append", required=True)
    parser.add_argument(
        "--require-feasible-under",
        choices=COMPARISON_RULES,
        help=(
            "exit 2 unless every alpha is reachable under this explicit rule; "
            "omit for a report-only check of both rules"
        ),
    )
    args = parser.parse_args(argv)
    try:
        report = build_resolution_report(args.null_samples, args.alpha)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    if (
        args.require_feasible_under is not None
        and not report["all_thresholds_feasible"][args.require_feasible_under]
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
