import Mathlib

/-!
# Plus-one empirical null resolution

Status: `verified_pinned_build`. A root-owned environment successfully ran
`sh formal/check.sh` with Lean and mathlib `v4.29.1` on 2026-07-18. The check
rejects placeholder proofs and performs a pinned build.

This file isolates one arithmetic fact used by
`parsimonia/statistical_design.py`: the plus-one empirical p-value
`(c + 1) / (m + 1)` over `m` null samples has exact rational floor
`1 / (m + 1)`, and that floor bounds which explicit rejection rules
(`p < α` versus `p ≤ α`) are attainable at all.

Everything is stated over `ℚ`, matching the Python guard's use of
`fractions.Fraction`.

## What is deliberately not proved

* validity or exchangeability of any null (circular-shift or otherwise);
* statistical power, multiplicity control, or confirmatory design;
* correctness of the Spearman/rank implementation in `parsimonia/prediction.py`;
* independence of the null statistics;
* any correspondence theorem between this file and the Python source;
* any claim of scientific value for the screening analysis.

The theorems are resolution arithmetic only: with eight non-identity
circular shifts the p-value floor is `1/9`, which satisfies neither
`p < α` nor `p ≤ α` at `α = 1/10` or `α = 1/20`, and the minimal null
sample counts are 10 and 20 (strict) versus 9 and 19 (inclusive).
-/

namespace ParsimoniaProofs

/-- The exact plus-one empirical p-value `(c + 1) / (m + 1)` for `c` null
statistics at least as extreme as the observed one among `m` null samples. -/
def plusOneP (c m : ℕ) : ℚ :=
  ((c : ℚ) + 1) / ((m : ℚ) + 1)

/-- The minimum attainable plus-one p-value with `m` null samples. -/
def plusOneFloor (m : ℕ) : ℚ :=
  plusOneP 0 m

theorem plusOneFloor_eq (m : ℕ) :
    plusOneFloor m = 1 / ((m : ℚ) + 1) := by
  rw [plusOneFloor, plusOneP]
  norm_num

theorem plusOneP_pos (c m : ℕ) : 0 < plusOneP c m := by
  rw [plusOneP]
  positivity

/-- The generic plus-one lower bound: no exceedance count can push the
p-value below the floor `1 / (m + 1)`. -/
theorem plusOneFloor_le_plusOneP (c m : ℕ) :
    plusOneFloor m ≤ plusOneP c m := by
  have hc : (0 : ℚ) ≤ (c : ℚ) := by positivity
  rw [plusOneFloor, plusOneP, plusOneP]
  apply div_le_div_of_nonneg_right (by push_cast; linarith)
  positivity

/-- More null samples can only lower the floor. Together with the
`iff` theorems below this makes the stated minimal counts genuine minima. -/
theorem plusOneFloor_antitone {m₁ m₂ : ℕ} (h : m₁ ≤ m₂) :
    plusOneFloor m₂ ≤ plusOneFloor m₁ := by
  have hq : (m₁ : ℚ) ≤ (m₂ : ℚ) := by exact_mod_cast h
  rw [plusOneFloor_eq, plusOneFloor_eq]
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  linarith

/-- Strict rule at `α = 1/10`: feasible exactly when `10 ≤ m`. -/
theorem plusOneFloor_lt_tenth_iff (m : ℕ) :
    plusOneFloor m < 1 / 10 ↔ 10 ≤ m := by
  rw [plusOneFloor_eq, div_lt_div_iff₀ (by positivity) (by norm_num)]
  constructor
  · intro h
    have hq : (10 : ℚ) < (m : ℚ) + 1 := by linarith
    have hn : 10 < m + 1 := by exact_mod_cast hq
    omega
  · intro h
    have hq : (10 : ℚ) ≤ (m : ℚ) := by exact_mod_cast h
    linarith

/-- Inclusive rule at `α = 1/10`: feasible exactly when `9 ≤ m`. -/
theorem plusOneFloor_le_tenth_iff (m : ℕ) :
    plusOneFloor m ≤ 1 / 10 ↔ 9 ≤ m := by
  rw [plusOneFloor_eq, div_le_div_iff₀ (by positivity) (by norm_num)]
  constructor
  · intro h
    have hq : (10 : ℚ) ≤ (m : ℚ) + 1 := by linarith
    have hn : 10 ≤ m + 1 := by exact_mod_cast hq
    omega
  · intro h
    have hq : (9 : ℚ) ≤ (m : ℚ) := by exact_mod_cast h
    linarith

/-- Strict rule at `α = 1/20`: feasible exactly when `20 ≤ m`. -/
theorem plusOneFloor_lt_twentieth_iff (m : ℕ) :
    plusOneFloor m < 1 / 20 ↔ 20 ≤ m := by
  rw [plusOneFloor_eq, div_lt_div_iff₀ (by positivity) (by norm_num)]
  constructor
  · intro h
    have hq : (20 : ℚ) < (m : ℚ) + 1 := by linarith
    have hn : 20 < m + 1 := by exact_mod_cast hq
    omega
  · intro h
    have hq : (20 : ℚ) ≤ (m : ℚ) := by exact_mod_cast h
    linarith

/-- Inclusive rule at `α = 1/20`: feasible exactly when `19 ≤ m`. -/
theorem plusOneFloor_le_twentieth_iff (m : ℕ) :
    plusOneFloor m ≤ 1 / 20 ↔ 19 ≤ m := by
  rw [plusOneFloor_eq, div_le_div_iff₀ (by positivity) (by norm_num)]
  constructor
  · intro h
    have hq : (20 : ℚ) ≤ (m : ℚ) + 1 := by linarith
    have hn : 20 ≤ m + 1 := by exact_mod_cast hq
    omega
  · intro h
    have hq : (19 : ℚ) ≤ (m : ℚ) := by exact_mod_cast h
    linarith

/-- Nine layers give eight non-identity circular shifts, so the plus-one
denominator is nine and the floor is exactly `1/9`. -/
theorem nine_layer_floor : plusOneFloor 8 = 1 / 9 := by
  rw [plusOneFloor_eq]
  norm_num

theorem nine_layer_not_strict_tenth : ¬ plusOneFloor 8 < 1 / 10 := by
  rw [plusOneFloor_lt_tenth_iff]
  omega

theorem nine_layer_not_inclusive_tenth : ¬ plusOneFloor 8 ≤ 1 / 10 := by
  rw [plusOneFloor_le_tenth_iff]
  omega

theorem nine_layer_not_strict_twentieth : ¬ plusOneFloor 8 < 1 / 20 := by
  rw [plusOneFloor_lt_twentieth_iff]
  omega

theorem nine_layer_not_inclusive_twentieth : ¬ plusOneFloor 8 ≤ 1 / 20 := by
  rw [plusOneFloor_le_twentieth_iff]
  omega

-- The minimal-count boundary cases, spelled out so a reader can see both
-- sides of each `iff` at the registered alphas.
example : plusOneFloor 10 < 1 / 10 := (plusOneFloor_lt_tenth_iff 10).mpr (by omega)
example : ¬ plusOneFloor 9 < 1 / 10 := by rw [plusOneFloor_lt_tenth_iff]; omega
example : plusOneFloor 9 ≤ 1 / 10 := (plusOneFloor_le_tenth_iff 9).mpr (by omega)
example : plusOneFloor 20 < 1 / 20 := (plusOneFloor_lt_twentieth_iff 20).mpr (by omega)
example : ¬ plusOneFloor 19 < 1 / 20 := by rw [plusOneFloor_lt_twentieth_iff]; omega
example : plusOneFloor 19 ≤ 1 / 20 := (plusOneFloor_le_twentieth_iff 19).mpr (by omega)

end ParsimoniaProofs
