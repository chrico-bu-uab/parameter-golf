# ACN launch/cost packet

This is a claim-neutral operational packet for the already frozen ACN
equal-step gate in `acn_no_cap_gate.json`. It does not launch anything, use
credentials, allocate hardware, or create evidence. The earlier one-seed probe
remains insufficient, and a cheap smoke run would not change that.

## Registered bound

The registered experiment has six planned runs: three seeds times baseline and
candidate. Each run has exactly one attempt, retries are zero, and runs are
serial. A run receives at most one billable hour on one 8xH100-SXM instance. If
it does not complete all 20,000 steps within that operational bound, its output
is invalid evidence and the process stops. Retrying requires a new packet and a
new authorization; it is never automatic.

The provider-agnostic worst-case calculation is:

```text
6 planned runs
* 1 attempt per run
* 8 GPUs per run
* 1.00 maximum billable hour per run
* $3.1250 maximum all-in price per GPU-hour
+ $15.00 maximum ancillary charges
= $165.00 maximum cumulative charge
```

The price is an offer-acceptance ceiling, not a claim about current market
pricing. A selected offer must fit below it and enforce a provider-side hard
spend cap. Any storage, egress, tax, or fee not included in the GPU-hour rate
must fit in the registered $15 ancillary allowance.

## Dry-run preflight

Run only the local, read-only preflight:

```sh
python3 scripts/acn_launch_preflight.py dry-run --packet acn_launch_packet.json
```

It rejects unknown or duplicate fields and verifies the exact branch, immutable
science commit, manifest hash and ID, training-source hash at both the commit and
working tree, and data-manifest hash. It also recomputes the run count and cost
cap from the frozen manifest and packet rather than accepting copied totals.
There is intentionally no launch subcommand and no cloud-provider integration.

## One decision still required

The `one_shot_authorization` object remains unarmed. The user must name the
literal provider, provider offer ID, and exact maximum cumulative amount. For
this packet, the amount must be exactly `165.00` USD; a different cap requires a
reviewed packet revision.

A precise authorization can be recorded as:

```text
Authorize one ACN equal-step gate using PROVIDER / OFFER_ID, with a hard
cumulative maximum of USD 165.00, retries 0.
```

Authorization does not turn this preflight into a launcher. A separate operator
step must still verify the selected offer satisfies every provider requirement,
install the hard cap, and obtain an explicit launch instruction. Until then,
the science gate remains `predeclared_not_run`.
