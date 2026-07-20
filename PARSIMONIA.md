# Parsimonia

Parsimonia is the post-contest research line: small language models treated as
measured and eventually controlled dynamical systems.  The first question is
whether the geometry of intermediate representations predicts which block
states are useful to an ACN-style readout.  Dynamic routing and conducted
recurrence remain downstream hypotheses, not assumptions built into Phase 0.

The contest submission, ACN gate, cost packet, and record rules remain frozen
on their historical branch.  Nothing in Parsimonia is a leaderboard result or
a continuation of the unrun 20,000-step contest gate.

## Phase 0: hidden-state atlas contract

`GPT.forward_atlas()` exposes a separate inference-only trajectory with stages:

```text
embedding -> block_00 -> ... -> block_N -> readout
```

The ordinary training `forward()` uses the same factored state path, and tests
prove that its cross-entropy is identical to manually scoring the atlas
readout.  No hook, intrinsic-dimension estimator, NumPy conversion, or artifact
write runs in the compiled training loop.

The offline path is:

1. `scripts/make_atlas_probe.py` creates fixed, non-overlapping contexts and
   positions from a hash-bound `fineweb_train_*.bin` shard. Probe v2 stores
   `S+1` tokens: the first `S` are inputs and the last `S` shifted tokens are
   the aligned next-token targets. Validation data is forbidden.
2. `scripts/capture_atlas.py` loads a hash-bound checkpoint and captures only
   those positions. Its JSON config has no missing-key fallbacks.
3. `scripts/analyze_atlas.py` verifies the trace and an explicit CoPhy checkout,
   then reports RMS-normalized participation ratio, CoPhy's Levina-Bickel k-NN
   dimension, adjacent-layer neighborhood retention with row-permutation nulls,
   linear CKA to the final state, and ACN readout displacement.
4. `scripts/measure_layer_ablation.py` evaluates every block and applies a
   static boolean identity-bypass mask *after* decoder skip injection. It
   reports paired next-token NLL changes with a context-block bootstrap. This
   is a causal diagnostic, not a compute-saving claim.
5. `scripts/predict_layer_value.py` joins matching atlas and ablation artifacts.
   Its sole primary feature is frozen as `1 - adjacent neighbor retention`; it
   cannot search dimension, CKA, or other curves for the nicest result. The
   circular-shift null is screening/falsification only and is never confirmatory:
   its minimum attainable empirical p-value is `1 / len(x)`, which for the
   nine-layer model is `1/9 ≈ 0.1111` and exceeds both α = 0.10 and α = 0.05, so
   a single nine-element, one-checkpoint correlation cannot reach conventional
   significance by construction. The structured result exposes this floor and
   stamps the null `confirmatory: False`; a separate confirmatory estimand whose
   minimum p is below α is still required before any prediction can be claimed.

   The resolution arithmetic is executable and exact rather than entrusted to prose:

   ```bash
   python scripts/check_statistical_design.py \
     --null-samples 8 --alpha 0.10 --alpha 0.05 \
     --require-feasible-under p_le_alpha
   ```

   Here eight non-identity shifts plus the plus-one correction give denominator
   nine. The checker reports floor `1/9` and exits 2 because the registered
   screening design is not confirmatory under either `p < alpha` or
   `p <= alpha`. It reports both boundaries explicitly: the minimum null-sample
   counts are 10 and 20 for strict inequality, versus 9 and 19 for inclusive
   inequality. Any future gate must name its comparison rule rather than inherit a
   hidden convention.

   The fragile counting invariant also has a pinned Lean companion in
   `formal/`. Run `sh formal/check.sh` to kernel-check the exact rational
   lower bound and the strict/inclusive boundaries. Its proof boundary is narrow:
   it certifies resolution arithmetic, not null validity, exchangeability, power,
   multiplicity, the Python implementation, or scientific value.

Every layer and arm uses the same ordered `[context, position]` rows.  Atlas
measurements propose hypotheses; they never decide model graduation. Held-out
BPB remains the independent outcome.

Run the local contract tests with:

```sh
.venv/bin/python -m unittest -v \
  test_parsimonia_atlas.py \
  test_parsimonia_ablation.py \
  test_parsimonia_prediction.py
```

The historical ACN gate tests are branch-bound and should be run from
`submission/acn-output-accumulator`, not from `research/parsimonia`.

## Current evidence boundary

**Confirmed 2026-07-19 under the frozen design** (`PARSIMONIA_CONFIRMATORY_DESIGN.md`):
across three untouched seed pairs (20260718/19/20), the frozen
neighbor-rearrangement feature rank-predicts identity-bypass damage —
per-pair statistics 0.917/0.883/0.927, joint T = 0.909, exhaustive
728-sample shift-product null, p = 1/729 < 0.05 (the attainable floor;
`analysis/confirmatory-2026-07-19/joint-result.json`). The confirmation
licenses exactly the frozen claim for this model family at 256 steps; it
says nothing about validation performance, ACN benefit, converged models,
or any other feature. The discovery pair (seed 1337, Spearman
+0.933/+0.883) never entered the confirmatory statistic.

**Four-arm screen completed 2026-07-19** (`PARSIMONIA_SCREEN_DESIGN.md`): the
complete eight-checkpoint comparison was rerun together on one pinned RTX 3090
against the same sealed 2^24-token prefix after invalidating the incomplete local
MPS artifact. No arm met the pre-named two-seed survivor rule. Scalar ACN improved
seed 20260723 BPB by 0.001202 but worsened seed 20260724 by 0.000040; both router
arms were worse than baseline and ACN on both seeds. Therefore no arm advances to
P4 equal-clock confirmation, and the router variants stop under the frozen screen
contract. Raw CUDA results and the strict derived verdict are in
`analysis/screen-2026-07-19/*-runpod.*`. This negative screen does not alter the
separately confirmed geometry-predicts-ablation result.

Historical note (superseded): before 2026-07-19 there were no retained
paired baseline/ACN PyTorch checkpoints. The H100 work
preserved logs but not `final_model.pt`; the available MLX models are short,
differently configured smokes. Consequently Phase 0 currently establishes the
capture, ablation, and frozen prediction contracts only. Seventeen CPU semantic,
schema, reproducibility, and synthetic-geometry tests pass. They contain no
empirical claim about representation geometry, block value, or ACN.

## AtlasBudget continuation (design and tooling only)

The next research line uses the confirmed geometry predictor offline to choose a
**static** six-of-nine-block subnetwork; it does not revive ACN or either failed
router. `parsimonia/static_subnetwork.py` physically replaces omitted blocks with
parameter-free identities while preserving their depth slots and the registered
U-net skip schedule. Bounded tests prove exact agreement with the existing
identity-bypass semantics and verify that omitted block parameters disappear from
the state dict.

`scripts/build_atlasbudget_selectors.py` freezes deterministic geometry, PPL/block-
importance, uniform-depth, and fixed-random masks. `scripts/evaluate_atlasbudget_masks.py`
preserves per-context BPB vectors on an explicit sealed interval, and
`scripts/atlasbudget_a1_verdict.py` implements the pre-named five-seed exact sign
test plus separate kill/graduation gates. `scripts/train_atlasbudget_teacher.py`
reuses the proven Parsimonia training core but accepts only the registered A1 seeds,
exact teacher/optimizer contract, `cuda:0`, and a hash-bound validation-free payload.
These are implementation artifacts only:
no A1 teacher or outcome exists, no model-improvement claim is licensed, and no paid
launch is authorized. The paper/model program and A1 design live in Orchestration at
`specs/atlasbudget-program-2026-07-20.md` and
`specs/atlasselect-a1-design-2026-07-20.md`.

A future paired checkpoint campaign must use identical seeds, steps, data
order, probe rows, and model shape. Discovery geometry stays on training-only
probe tokens. Any publishable performance claim requires a newly sealed
holdout because the old contest validation split has already been inspected
repeatedly.

## Research order

1. Capture and validate the passive atlas on paired checkpoints.
2. On aligned checkpoints, test the frozen neighbor-rearrangement feature
   against independently measured layer-ablation value. A single checkpoint is
   descriptive; prediction requires untouched checkpoint seeds.
3. Freeze and execute a four-arm screen: baseline, scalar ACN, token-conditioned Atlas
   router, and router plus occupancy balance.
4. Confirm any equal-step survivor under equal clock.
5. Add passive recurrent orbit meters; build a smooth conductor only if those
   meters predict held-out failure.
6. Keep structured token embeddings and controlled-overlap adapters as
   separately gated moonshots.

Paid compute, a push/PR, publication, and employer contact each require their
own explicit authorization. Local implementation and synthetic tests do not
authorize any of them.

## Paired-checkpoint registration

The next evidence inputs are specified by the fail-closed
[paired-checkpoint protocol](PARSIMONIA_CHECKPOINT_PROTOCOL.md) and
`parsimonia_checkpoint_campaign.json`. It separates seed 1337 discovery from
an untouched seed, tracks all reservations under a central $10 campaign cap,
and proves that each planned Pod has an exact $0.995 worst-case envelope after
reserving a recovery-safe 195-minute hard deadline. The
validation-free checkpoint runner is implemented and hash-bound, but the
science registration still cannot launch on its own. Orchestration separately
binds the immutable image, live provider offer, watchdog, payload, recovery,
and owner authorization for seed 1337 only; the untouched seed stays locked.
