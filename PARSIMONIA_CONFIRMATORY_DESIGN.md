# Parsimonia confirmatory design — frozen 2026-07-19

This document freezes the confirmatory test of the Phase-0 exploratory
finding before any confirmatory checkpoint exists. After the freeze commit,
no element below may be revised in light of confirmatory data. The freeze
commit for this document is the design's timestamp; every confirmatory seed
was untouched (never trained, never captured, never analyzed) at that commit.

## Hypothesis (one-sided, pre-named)

Across untouched seed pairs trained under the registered contract, the frozen
feature `neighbor_rearrangement` (1 − adjacent k-NN neighbor retention,
k = 10, RMS-normalized rows) is positively rank-associated with the frozen
outcome `block_identity_bypass_mean_delta_nats_per_token` across the nine
transformer blocks.

Discovery evidence (seed 1337 only, never part of the confirmatory
statistic): per-arm Spearman +0.933 / +0.883; discovery pair-manifest sha256
`04f795817024280a651cb9bb6fe3a38949b27fd64ac96ad1e457d3170f8f98b4`.

## Units and seeds

Exactly **three** untouched pairs, trained by the registered runner under the
identical contract (256 steps, identical model shape, data shards, and arms):

- seed **20260718** (`parsimonia-untouched-pair-20260718`, registered 2026-07-18)
- seed **20260719** (`parsimonia-untouched-pair-20260719`, pre-registered at this freeze)
- seed **20260720** (`parsimonia-untouched-pair-20260720`, pre-registered at this freeze)

Reserve seeds, usable only under the replacement rule: 20260721, 20260722.

**Replacement rule (pre-named):** a seed may be relaunched only if its
provider run failed with **no recovered science artifacts** (pure
infrastructure failure). If any science artifact was recovered but the set
failed verification, that seed is burned: it is excluded and the next reserve
seed replaces it via an amendment committed **before** the replacement runs.
The joint test requires exactly three completed, strictly verified pairs.

## Frozen measurement pipeline (identical to the discovery analysis)

For each pair, both arms, in this exact configuration:

- Probe: the committed discovery probe — identical ordered rows for every
  layer, arm, and pair. Probe manifest sha256
  `d94595735633318d8efbd2f8b05d1cd058499f3f3866e82d6372eb3c6d6e1566`
  (64 × 1024-token training-only contexts, 512 rows, minimum position 64,
  probe seed 1337; validation data forbidden).
- Capture: CPU, float32, `compile_atlas` false, batch 8.
- Atlas analysis: CoPhy checkout `df8a534752fe795d0b36b3ca81667750145480aa`,
  k = 10, n_null = 1000, seed 1337.
- Ablation: identity bypass after decoder skip, cross-entropy nats, CPU
  float32, batch 8, 1000 context-bootstrap draws, bootstrap seed 1337.
- Per-arm join: the frozen P2 predictor (`neighbor_rearrangement`, positive
  direction, 8 sanity permutations, seed 1337).

## Statistic, null, and acceptance rule

Implemented in `parsimonia/confirmatory.py` (sha256
`7303708fbcf645be9af2e415af0aaf12a26dd5ae3f960c175200fe1fc3b8f0b4`), driven
by `scripts/parsimonia_confirmatory_test.py` (sha256
`5f42b58c0388c65a94f4ac27b179f7ee8d633771ded53d8a83fdce9bf2fcf61d`), with
companion tests `test_parsimonia_confirmatory.py` (sha256
`68fe66267fb9a53aa9004c7e0606cafbf41985e63e2604c9193e2e91e4d758c2`):

- Per-pair statistic: mean over the two arms of Spearman(feature, damage).
- Joint statistic **T**: mean of the three per-pair statistics.
- Null: exhaustive circular-shift product with the **same shift applied to
  both arms within a pair** (preserving serial structure within checkpoints
  and arm dependence within pairs): 9³ = 729 combinations, 728 non-identity
  null samples.
- p-value: one-sided plus-one in the positive direction,
  p = (#{null T ≥ real T} + 1) / 729. Attainable floor **1/729 ≈ 0.00137**.
- **Acceptance: confirmed if and only if p < 0.05 (strict inequality).**

Resolution feasibility is certified executably:
`python scripts/check_statistical_design.py --null-samples 728 --alpha 0.05
--require-feasible-under p_lt_alpha` exits 0 (floor 1/729 < 0.05).

## Rules of conduct

- No interim analyses: the joint test runs exactly once, after all three
  pairs pass strict artifact verification and the frozen per-arm pipeline
  completes for all six arm-checkpoints.
- The discovery pair never enters the confirmatory statistic.
- Single primary endpoint; no multiplicity correction is needed and no other
  quantity is decisional. Per-pair statistics, atlas curves, and ACN readout
  displacement are reported descriptively only.
- A non-confirmation is reported as prominently as a confirmation.
- Validation data remain untouched; all geometry stays on the training-only
  probe. Confirmation licenses the claim "the frozen geometry feature
  rank-predicts identity-bypass damage in this model family at 256 steps" —
  it licenses **nothing** about validation performance, ACN benefit, or
  converged models.
