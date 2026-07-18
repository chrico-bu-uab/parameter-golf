from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from fractions import Fraction

from parsimonia.statistical_design import (
    P_LE_ALPHA,
    P_LT_ALPHA,
    build_resolution_report,
    floor_reaches_alpha,
    minimum_null_samples_for_alpha,
    plus_one_p_floor,
    plus_one_p_value,
)
from scripts.check_statistical_design import main, parse_alpha


class ExactNullResolutionTests(unittest.TestCase):
    def test_nine_shift_design_cannot_reach_point_one_or_point_zero_five(self) -> None:
        report = build_resolution_report(8, [Fraction(1, 10), Fraction(1, 20)])
        self.assertEqual(report["minimum_possible_p"]["fraction"], "1/9")
        self.assertEqual(
            report["all_thresholds_feasible"],
            {P_LT_ALPHA: False, P_LE_ALPHA: False},
        )
        self.assertEqual(
            [
                check["rules"][P_LT_ALPHA]["minimum_null_sample_count"]
                for check in report["checks"]
            ],
            [10, 20],
        )
        self.assertEqual(
            [
                check["rules"][P_LE_ALPHA]["minimum_null_sample_count"]
                for check in report["checks"]
            ],
            [9, 19],
        )
        self.assertEqual(
            [
                check["rules"][P_LT_ALPHA]["additional_null_samples_required"]
                for check in report["checks"]
            ],
            [2, 12],
        )
        self.assertEqual(
            [
                check["rules"][P_LE_ALPHA]["additional_null_samples_required"]
                for check in report["checks"]
            ],
            [1, 11],
        )

    def test_exact_plus_one_values_and_strict_boundary(self) -> None:
        self.assertEqual(plus_one_p_value(0, 8), Fraction(1, 9))
        self.assertEqual(plus_one_p_value(8, 8), Fraction(1, 1))
        self.assertEqual(plus_one_p_floor(9), Fraction(1, 10))
        self.assertEqual(
            minimum_null_samples_for_alpha(Fraction(1, 10), P_LT_ALPHA),
            10,
        )
        self.assertEqual(
            minimum_null_samples_for_alpha(Fraction(1, 10), P_LE_ALPHA),
            9,
        )
        self.assertFalse(floor_reaches_alpha(9, Fraction(1, 10), P_LT_ALPHA))
        self.assertTrue(floor_reaches_alpha(9, Fraction(1, 10), P_LE_ALPHA))

    def test_non_unit_numerator_alphas(self) -> None:
        # alpha = 3/20: divmod(20, 3) = (6, 2), so both rules need m >= 6.
        self.assertEqual(
            minimum_null_samples_for_alpha(Fraction(3, 20), P_LT_ALPHA),
            6,
        )
        self.assertEqual(
            minimum_null_samples_for_alpha(Fraction(3, 20), P_LE_ALPHA),
            6,
        )
        self.assertFalse(floor_reaches_alpha(5, Fraction(3, 20), P_LT_ALPHA))
        self.assertFalse(floor_reaches_alpha(5, Fraction(3, 20), P_LE_ALPHA))
        self.assertTrue(floor_reaches_alpha(6, Fraction(3, 20), P_LT_ALPHA))
        self.assertTrue(floor_reaches_alpha(6, Fraction(3, 20), P_LE_ALPHA))
        # alpha = 2/3: divmod(3, 2) = (1, 1); the smallest legal m already works.
        self.assertEqual(
            minimum_null_samples_for_alpha(Fraction(2, 3), P_LT_ALPHA),
            1,
        )
        self.assertEqual(
            minimum_null_samples_for_alpha(Fraction(2, 3), P_LE_ALPHA),
            1,
        )
        self.assertTrue(floor_reaches_alpha(1, Fraction(2, 3), P_LT_ALPHA))
        # Fraction reduction means the remainder-zero branch only ever fires for
        # unit numerators: 2/10 is 1/5, whose inclusive minimum is 4.
        self.assertEqual(
            minimum_null_samples_for_alpha(Fraction(2, 10), P_LE_ALPHA),
            4,
        )
        self.assertTrue(floor_reaches_alpha(4, Fraction(2, 10), P_LE_ALPHA))
        self.assertFalse(floor_reaches_alpha(4, Fraction(2, 10), P_LT_ALPHA))

    def test_every_plus_one_value_respects_its_exact_floor(self) -> None:
        for null_sample_count in range(1, 33):
            floor = plus_one_p_floor(null_sample_count)
            for exceedance_count in range(null_sample_count + 1):
                with self.subTest(
                    null_sample_count=null_sample_count,
                    exceedance_count=exceedance_count,
                ):
                    self.assertGreaterEqual(
                        plus_one_p_value(exceedance_count, null_sample_count),
                        floor,
                    )

    def test_invalid_counts_and_alpha_fail_closed(self) -> None:
        for value in (True, -1, 0):
            with self.subTest(null_sample_count=value):
                with self.assertRaises(ValueError):
                    plus_one_p_floor(value)
        with self.assertRaises(ValueError):
            plus_one_p_value(9, 8)
        with self.assertRaises(TypeError):
            build_resolution_report(8, [0.1])
        with self.assertRaises(ValueError):
            floor_reaches_alpha(8, Fraction(1, 10), "unspecified")

    def test_cli_uses_exact_decimal_parsing_and_can_fail_the_gate(self) -> None:
        self.assertEqual(parse_alpha("0.10"), Fraction(1, 10))
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main(
                [
                    "--null-samples",
                    "8",
                    "--alpha",
                    "0.10",
                    "--alpha",
                    "1/20",
                    "--require-feasible-under",
                    P_LE_ALPHA,
                ]
            )
        report = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 2)
        self.assertEqual(report["minimum_possible_p"]["fraction"], "1/9")


if __name__ == "__main__":
    unittest.main()
