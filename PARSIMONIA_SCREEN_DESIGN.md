# Parsimonia four-arm screen — frozen 2026-07-19 (P3)

This document freezes the Atlas-ACN screen (charter phase P3) before any screen
checkpoint exists. It is a **screen**, not a confirmation: the pre-named
survivor rule selects arms for the later equal-clock confirmation (P4); no
performance claim graduates from this screen alone.

## Arms (registered in the campaign arm registry)

All arms share every parameter initialization draw (readout parameters are
zero-initialized raw tensors that consume no RNG — enforced by
`test_parsimonia_screen.py`), the same data order, tokenizer, model shape,
optimizer family, steps (256), and seeds. At initialization all four arms
compute the identical forward loss.

1. `baseline` — no readout accumulator.
2. `acn` — scalar per-layer readout accumulator (`output_scales`).
3. `router` — token-conditioned gates over the same readout candidates:
   `w(t) = x_final(t) · Wᵀ + b`, `W ∈ ℝ^{L×D}`, `b ∈ ℝ^L`, both zero-init;
   readout `x + Σ_i w_i(t)·h_i`. Parameter overhead 9·512+9 = 4,617
   (~0.03 % of the model) — reported as a limitation, no matched control at
   screen stage.
4. `router_balanced` — the identical architecture plus the aggregate
   occupancy-balance term with **λ = 0.01**:
   `occupancy_i = mean_t |w_i(t)| / Σ_j mean_t |w_j(t)|`,
   `balance = L·Σ_i occupancy_i² − 1` (0 at uniform, L−1 at collapse),
   `loss = CE + λ·balance`. Aggregate-only per the charter; per-token
   statistics remain diagnostics.

## Units and seeds

Two screen quads, seeds **20260723** and **20260724** (fresh; never used for
discovery, confirmation, or reserves). One pod per seed, four arms trained
sequentially inside the pod under the registered contract. Replacement rule as
in the confirmatory design: relaunch only on infrastructure failure with zero
recovered science artifacts; otherwise the seed is burned and a pre-registered
replacement (20260725, 20260726) is amended in before it runs.

## Outcome: sealed holdout BPB

- Holdout: `data/datasets/fineweb10B_sp1024/fineweb_train_000009.bin`
  (200,001,024 bytes, sha256
  `1e83ccea245bda9a3ed695d1d11abd24da8cb2b48808574a32bb1c0ff3c7bf35`),
  verified unreferenced by any code, registration, or git history at freeze
  time. At the original freeze it did not ship to a pod; `validation_access_allowed` stays false in
  the training contract, and the burned contest validation split stays burned.
- Evaluator: `scripts/evaluate_screen_holdout.py` (sha256
  `4047b63b62e8180aa3405a40bf7af3485798140d5fb60a0b738b09439049cf5d`),
  CPU float32, full-shard exact evaluation, byte accounting identical to
  `train_gpt.eval_val`. Companion tests `test_parsimonia_screen.py` (sha256
  `9ad491dda06fe53f0cd01ee2f2fe7f57329c6785efffa27e92ec870dec7ac4d7`).
- The evaluator runs exactly once per recovered arm checkpoint, after strict
  artifact verification, for all arms of both seeds together.

**Pre-observation amendment (2026-07-19, before any holdout number was
observed — no evaluator result file existed at the amendment commit):** the
original "CPU full-shard" evaluation is computationally infeasible locally
(100M tokens × 8 arms). Amended to a pre-named fixed prefix of the sealed
shard — the first **16,777,216 tokens (2^24)** — evaluated on a single device
(`mps` preferred, `cpu` fallback), identical device, prefix, batch size, and
arithmetic for all eight arms. The comparison is within-evaluation, so device
choice cannot favor any arm. Evaluator config carries `eval_device` and
`eval_token_limit` explicitly; the result records both.

**Post-observation execution-only amendment (2026-07-19):** the local MPS path
was terminated after it consumed hours and produced only the first seed result.
That partial result (`holdout-20260723.json`, sha256
`720d6bdc27eaeba4736945318bb004065bcf4c422ad3fc3e9c5bc2de6b8d48cf`)
is preserved but invalidated and must not determine the survivor verdict. The
complete eight-checkpoint comparison is rerun on one pinned RunPod RTX 3090 with
`eval_device = "cuda:0"`. This amendment changes only the execution device and
data location. It does not change the sealed shard, 2^24-token prefix, tokenizer,
checkpoints, float32 model arithmetic, batch size, BPB metric, arms, seeds, or
survivor rule. Both seeds and all four arms are rerun in the same remote job so
the observed partial local result cannot select what gets evaluated. The RunPod
payload and recovered outputs remain hash-bound, and the local partial result is
reported separately as invalidated operational evidence.

This amendment follows the portfolio's standing remote-compute rule: a frozen
local execution pin blocks material execution and requires an integrity-preserving
amendment; it never authorizes a long laptop run.

## Pre-named survivor rule (screening only, no p-values)

Let `BPB(arm, seed)` be the sealed-holdout bits per byte.

- `acn` **survives** iff `BPB(acn, s) < BPB(baseline, s)` for **both** seeds.
- `router` **survives** iff `BPB(router, s) < BPB(baseline, s)` **and**
  `BPB(router, s) < BPB(acn, s)` for **both** seeds (the charter's P3 gate:
  the router must beat both baseline and scalar ACN).
- `router_balanced` survives under the same double condition as `router`.
- Ties or mixed signs = non-survival. Non-survivors stop or simplify per the
  charter. Survivors advance to P4 (equal-clock confirmation with fresh seeds
  and a frozen clock budget) — **no claim is made from the screen itself**.

## Observed outcome (post-unseal, 2026-07-19)

The complete eight-checkpoint comparison ran together on one pinned RTX 3090 with
`eval_device = "cuda:0"`. The invalidated MPS artifact was not used. Strict recovery
verification bound every checkpoint and result to the registered manifest and
independently recomputed the pre-named survivor booleans.

| Seed | baseline | acn | router | router_balanced |
|---|---:|---:|---:|---:|
| 20260723 | 1.611368145543 | 1.610166178380 | 1.632592588826 | 1.629430464349 |
| 20260724 | 1.596138624638 | 1.596178960909 | 1.634826955871 | 1.651485378223 |

Survivors: `acn = false`, `router = false`, `router_balanced = false`. ACN has
mixed signs across seeds; both routers are worse than baseline and ACN on both
seeds. No arm advances to P4. The routers stop, and scalar ACN does not graduate
from this screen. These are screening results, not a language-modeling improvement
claim and not evidence against the separately confirmed geometry predictor.

Official recovered artifacts:

- `analysis/screen-2026-07-19/holdout-20260723-runpod.json`, sha256
  `19a2077e17806068e8f0f7afcb82c54c8e67d60d456e0bb143400cd462f0116c`;
- `analysis/screen-2026-07-19/holdout-20260724-runpod.json`, sha256
  `e565f2e7bd279b398655d40da80c035821943d250528f8a50ef7fb8dbd7ad13f`;
- `analysis/screen-2026-07-19/screen-verdict-runpod.json`, sha256
  `a8619d2c7b4bc3dfb9e72c969e1403f6bcf7a3f451d07b54b2cb69b569432a84`.

## Rules of conduct

- No arm receives tuning after any holdout number is observed; λ and all
  hyperparameters are frozen here, before any screen training.
- All four arms of both seeds are evaluated in one pass; results are reported
  in full (including non-survivals) with per-arm BPB and train losses.
- The screen result is exploratory ranking evidence only. Forbidden
  inferences: "arm X improves language modeling" (needs P4), any validation
  or converged-model claim, any claim about other scales or architectures.
