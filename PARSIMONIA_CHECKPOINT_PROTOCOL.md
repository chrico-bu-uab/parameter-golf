# Parsimonia paired-checkpoint protocol

This is a dry-run registration for the first paid Parsimonia evidence inputs.
It does not authorize provider contact or spend, and it contains no empirical
claim. The machine-readable authority is
`parsimonia_checkpoint_campaign.json`; the validator never launches anything.

## Scientific role separation

The campaign registers two paired baseline/ACN jobs:

| Role | Seed | Present state | Permitted use |
|---|---:|---|---|
| discovery | 1337 | registered, not run | develop the descriptive atlas and freeze the one-feature prediction check |
| untouched confirmation | 20260718 | locked | evaluate the already-frozen prediction; never tune or select features |

Each job contains both arms on the same Pod, source, training shards, tokenizer,
step count, batch, process initialization, and token order. The only registered
arm difference is `ACN_OUTPUT`. Each process starts from the same seed and the
start of the registered token stream. A partial pair is invalid.

The checkpoint is deliberately early: 256 optimizer steps at a global batch of
524,288 tokens, with no warmdown. This is enough to move the zero-initialized
block projections away from their initial identity behavior and can therefore
support hidden-state geometry and identity-bypass diagnostics. It is not a
converged-language-model or performance experiment.

Validation tokens are not allowed on the Pod. Only the two hash-bound
`fineweb_train_*.bin` shards and tokenizer may be staged. The existing
`train_gpt.py` unconditionally loads and finally evaluates its validation glob,
even when `VAL_LOSS_EVERY=0`; it therefore **cannot execute this registration**.
The separately implemented `scripts/train_parsimonia_checkpoints.py` runner is
tested and hash-bound by the campaign. It accepts only the two exact registered
training-shard paths, starts each arm in a fresh process, and emits raw
checkpoints plus provenance-bound result manifests. Renaming training data to
satisfy the validation glob remains forbidden because it would obscure the
evidence boundary.

The untouched job remains locked until the discovery artifacts exist and the
prediction configuration is frozen by SHA-256. The present registration keeps
both fields null and does not provide an unlock operation.

## Sub-dollar provider envelope

One scientifically useful discovery job can fit below one dollar in the
registered envelope:

```text
1 GPU × 3.00 hours × $0.30/hour + $0.02 ancillary = $0.92
```

The chosen candidate is one on-demand, non-interruptible Community Cloud
`NVIDIA RTX A5000` with 24 GB VRAM. RunPod publicly listed the A5000 Pod at
$0.27/hour on 2026-07-18, while the protocol admits an actual returned rate no
higher than $0.30/hour. RunPod documents per-second Pod compute and storage
billing; a 20 GB running container disk at $0.10/GB/month fits within the
ancillary allowance for three hours. No Pod volume or network volume is
allowed. See [RunPod pricing](https://www.runpod.io/pricing) and
[Pod billing semantics](https://docs.runpod.io/pods/pricing).

The model previously used about 10–11 GB per H100 rank. At world size one the
registered global batch becomes eight 65,536-token microsteps, preserving the
per-microstep batch shape and leaving a substantial nominal margin in 24 GB.
Runtime on an A5000 is not yet measured. If the pair cannot finish inside the
three-hour lifetime, it is invalid and receives no retry under this
registration.

Both registered reservations are $0.92, for $1.84 total. The central campaign
ledger has a hard cap of $10.00, zero recorded spend, and $8.16 uncommitted.
Rejected or failed Pods must be charged to the same ledger. Adding another job
requires updating the single ledger and passing the validator; no job may have
a worst-case charge equal to or above $1.00.

## Exact future offer and image requirements

The future pre-create check must query the RunPod GPU type
`NVIDIA RTX A5000` for one Community Cloud GPU and an on-demand
`uninterruptablePrice`. RunPod exposes GPU-type pricing and stock rather than a
stable machine-offer identifier before creation. Consequently:

1. the pre-create GPU-type quote must be at or below $0.30/hour;
2. the create response's `costPerHr` and `adjustedCostPerHr` must both be at or
   below $0.30/hour;
3. the returned Pod ID, machine ID, data-center ID, rate, GPU identity, and
   image identity must be recorded immediately;
4. any mismatch triggers immediate deletion, with the seconds charged to the
   campaign ledger.

The registered image tag is
`runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`, the exact tag used in the
current RunPod CLI documentation. A mutable tag is insufficient for launch:
its registry SHA-256 digest must be resolved and inserted into the registration
before authorization. The Pod must accept CUDA 12.8, have a 20 GB container
disk, no persistent volume, one `22/tcp` port, no restart, no retry, and a
provider-side `terminate-after` of three hours. Relevant provider references:
[Pod creation API](https://docs.runpod.io/api-reference/pods/POST/pods),
[GPU quote/stock query](https://docs.runpod.io/sdks/graphql/manage-pods), and
[runpodctl Pod timeouts](https://docs.runpod.io/runpodctl/reference/runpodctl-pod).

## Time, artifacts, and shutdown

All time is measured from accepted Pod creation:

| Deadline | Requirement |
|---:|---|
| 600 s | Pod ready or delete |
| 1,200 s | all allowlisted inputs staged and hash-verified |
| 3,600 s/arm | individual training command timeout |
| 8,400 s | both arms and remote manifests complete |
| 9,600 s | artifacts retrieved locally |
| 9,900 s | host requests Pod deletion |
| 10,200 s | host confirms `TERMINATED` |
| 10,800 s | provider-side permanent termination fail-safe |

Each job must yield two raw state dictionaries, two logs, a pair manifest, and
a checksum file. The pair manifest binds source, runner, seed, arm
environments, completed steps, tokenizer, shards, logs, and checkpoints. Files
are copied to local storage with SCP or rsync and rehashed before normal
deletion. The provider termination remains unconditional: if retrieval fails,
the artifacts may be destroyed, the pair is invalid, the charge is recorded,
and no retry is permitted. RunPod documents SCP and rsync as supported Pod
transfer paths: [transfer files](https://docs.runpod.io/pods/storage/transfer-files).

## Current local readiness

The non-network audit on 2026-07-18 found:

- a nonempty `RUNPOD_API_KEY` environment variable, not tested against RunPod;
- `curl`, Docker, SSH, SCP, and rsync installed;
- three SSH public keys, including a RunPod-named key;
- no `runpodctl` command and no RunPod Python package;
- no immutable image digest, provider quote/offer binding, artifact watchdog,
  or launch authorization.

Thus the credentials and REST tooling are materially capable of making a
provider request, but the campaign is **not launch-ready**. In particular, the
missing pinned `runpodctl` removes the registered independent termination
fail-safe. No credential validity, account balance, stock, offer, or image
digest was queried.

Run the offline checks with:

```sh
.venv/bin/python scripts/parsimonia_checkpoint_preflight.py \
  dry-run --campaign parsimonia_checkpoint_campaign.json

.venv/bin/python scripts/parsimonia_checkpoint_preflight.py \
  audit-local --campaign parsimonia_checkpoint_campaign.json
```

Both commands are read-only and perform no network requests. Even a fully
populated authorization record would not make this validator launch a Pod.
