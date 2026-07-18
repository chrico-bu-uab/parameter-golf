# Parsimonia Lean companion

**Status: `verified_pinned_build`.** A root-owned environment successfully ran
the fail-closed check with Lean and mathlib `v4.29.1` on 2026-07-18. Reproduce
it from the repository root with:

```sh
sh formal/check.sh
```

`check.sh` is fail-closed: a missing pin or manifest, a missing tool, a
`sorry`/`admit`/ad-hoc `axiom` in the sources, or a failed pinned
`lake build` each exits nonzero. No generated `.olean` file is evidence by
itself; the source theorems plus a successful pinned build are the reproducible
check.

## Layout

- `lean-toolchain` pins `leanprover/lean4:v4.29.1`.
- `lakefile.lean` pins mathlib at tag `v4.29.1`.
- `lake-manifest.json` locks the resolved dependency graph by commit.
- `ParsimoniaProofs.lean` is the aggregate library root required by Lake.
- `ParsimoniaProofs/NullResolution.lean` isolates the null-resolution
  arithmetic behind `parsimonia/statistical_design.py`, entirely over exact
  rationals (`ℚ`).

## What is checked

| Claim | Lean declaration |
|---|---|
| Plus-one floor is exactly `1/(m+1)` | `plusOneFloor_eq` |
| The floor bounds every plus-one p-value | `plusOneFloor_le_plusOneP` |
| More null samples never raise the floor | `plusOneFloor_antitone` |
| `p < 1/10` iff `m ≥ 10`; `p ≤ 1/10` iff `m ≥ 9` | `plusOneFloor_lt_tenth_iff`, `plusOneFloor_le_tenth_iff` |
| `p < 1/20` iff `m ≥ 20`; `p ≤ 1/20` iff `m ≥ 19` | `plusOneFloor_lt_twentieth_iff`, `plusOneFloor_le_twentieth_iff` |
| Eight shifts give floor `1/9`, infeasible for all four rule/alpha pairs | `nine_layer_floor`, `nine_layer_not_*` |

## What is deliberately not proved

The boundary is intentional and visible. This companion does **not** address:

- validity or exchangeability of the circular-shift (or any) null;
- statistical power, multiplicity control, or any confirmatory design claim;
- correctness of the Spearman/rank implementation in
  `parsimonia/prediction.py`;
- independence of the null statistics;
- a formal correspondence between the Lean definitions and the Python source;
- any claim of scientific value for the screening analysis.

It is resolution arithmetic only: with eight non-identity circular shifts the
minimum attainable plus-one p-value is `1/9`, which satisfies neither
`p < α` nor `p ≤ α` at `α = 1/10` or `α = 1/20`. The guard's proper
role is to block an infeasible confirmatory freeze or untouched-seed unlock; it
does not forbid descriptive discovery work.
