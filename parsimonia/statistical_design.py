"""Exact arithmetic for fail-closed statistical-design checks."""

from __future__ import annotations

from fractions import Fraction
from typing import Iterable


DESIGN_CHECK_SCHEMA_NAME = "parsimonia.plus_one_null_resolution"
DESIGN_CHECK_SCHEMA_VERSION = 1
P_LT_ALPHA = "p_lt_alpha"
P_LE_ALPHA = "p_le_alpha"
COMPARISON_RULES = (P_LT_ALPHA, P_LE_ALPHA)


def _nonnegative_int(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _positive_null_sample_count(value: int) -> int:
    value = _nonnegative_int(value, "null_sample_count")
    if value == 0:
        raise ValueError("null_sample_count must be positive")
    return value


def _alpha(value: Fraction) -> Fraction:
    if not isinstance(value, Fraction):
        raise TypeError("alpha must be fractions.Fraction")
    if not 0 < value < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    return value


def plus_one_p_value(exceedance_count: int, null_sample_count: int) -> Fraction:
    """Return the exact plus-one empirical p-value (count + 1) / (m + 1)."""
    null_sample_count = _positive_null_sample_count(null_sample_count)
    exceedance_count = _nonnegative_int(exceedance_count, "exceedance_count")
    if exceedance_count > null_sample_count:
        raise ValueError("exceedance_count cannot exceed null_sample_count")
    return Fraction(exceedance_count + 1, null_sample_count + 1)


def plus_one_p_floor(null_sample_count: int) -> Fraction:
    """Return the exact lower bound of a plus-one empirical p-value."""
    return plus_one_p_value(0, null_sample_count)


def _comparison_rule(value: str) -> str:
    if value not in COMPARISON_RULES:
        raise ValueError(f"comparison_rule must be one of {COMPARISON_RULES}")
    return value


def floor_reaches_alpha(
    null_sample_count: int,
    alpha: Fraction,
    comparison_rule: str,
) -> bool:
    """Return whether the plus-one floor can satisfy the explicit rejection rule."""
    floor = plus_one_p_floor(null_sample_count)
    alpha = _alpha(alpha)
    comparison_rule = _comparison_rule(comparison_rule)
    if comparison_rule == P_LT_ALPHA:
        return floor < alpha
    return floor <= alpha


def minimum_null_samples_for_alpha(alpha: Fraction, comparison_rule: str) -> int:
    """Return the smallest m whose plus-one floor satisfies the requested rule."""
    alpha = _alpha(alpha)
    comparison_rule = _comparison_rule(comparison_rule)
    quotient, remainder = divmod(alpha.denominator, alpha.numerator)
    if comparison_rule == P_LT_ALPHA:
        return quotient
    return quotient - 1 if remainder == 0 else quotient


def _fraction_record(value: Fraction) -> dict:
    return {
        "fraction": f"{value.numerator}/{value.denominator}",
        "numerator": value.numerator,
        "denominator": value.denominator,
    }


def build_resolution_report(
    null_sample_count: int,
    alphas: Iterable[Fraction],
) -> dict:
    """Build an exact, JSON-safe feasibility report for plus-one null inference."""
    null_sample_count = _positive_null_sample_count(null_sample_count)
    checked_alphas = [_alpha(value) for value in alphas]
    if not checked_alphas:
        raise ValueError("at least one alpha is required")
    floor = plus_one_p_floor(null_sample_count)
    checks = []
    for alpha in checked_alphas:
        rule_checks = {}
        for comparison_rule in COMPARISON_RULES:
            minimum = minimum_null_samples_for_alpha(alpha, comparison_rule)
            rule_checks[comparison_rule] = {
                "floor_satisfies_rule": floor_reaches_alpha(
                    null_sample_count,
                    alpha,
                    comparison_rule,
                ),
                "minimum_null_sample_count": minimum,
                "additional_null_samples_required": max(
                    0,
                    minimum - null_sample_count,
                ),
            }
        checks.append(
            {
                "alpha": _fraction_record(alpha),
                "rules": rule_checks,
            }
        )
    return {
        "schema_name": DESIGN_CHECK_SCHEMA_NAME,
        "schema_version": DESIGN_CHECK_SCHEMA_VERSION,
        "null_sample_count": null_sample_count,
        "plus_one_denominator": null_sample_count + 1,
        "minimum_possible_p": _fraction_record(floor),
        "checks": checks,
        "all_thresholds_feasible": {
            comparison_rule: all(
                check["rules"][comparison_rule]["floor_satisfies_rule"]
                for check in checks
            )
            for comparison_rule in COMPARISON_RULES
        },
    }
