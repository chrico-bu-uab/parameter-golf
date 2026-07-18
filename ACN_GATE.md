# ACN output-accumulator next gate

The one-seed capped probe (about 1.2265 ACN versus 1.2262 baseline) is
insufficient: the late equal-step trace favored ACN by roughly 0.006 BPB, but
the candidate paid about 2.2% wall-clock overhead. No result from that probe is
a record claim.

`acn_no_cap_gate.json` freezes the next safe experiment without running it.
It requires the baseline and ACN arms to complete the same 20,000 optimizer
steps at three fixed seeds with `MAX_WALLCLOCK_SECONDS=0`. Graduation means
only “proceed to a matched ten-minute equal-clock gate”: it requires mean BPB
improvement >= 0.002, wins on at least two seeds, mean step-time ratio <= 1.03,
and every artifact below 16,000,000 bytes. A nonpositive mean improvement is a
negative result. The uncapped experiment cannot establish leaderboard
eligibility.

The evaluator never launches training. It first validates the exact manifest:

```sh
python3 scripts/acn_gate.py validate --manifest acn_no_cap_gate.json
```

After separately authorized runs produce six evidence JSON files and their
source logs, evaluate them with:

```sh
python3 scripts/acn_gate.py evaluate \
  --manifest acn_no_cap_gate.json \
  --evidence-dir path/to/acn-evidence \
  --output path/to/acn-gate-result.json
```

Each evidence record is fail-closed, binds the exact `train_gpt.py` and
seed/arm configuration by SHA-256, and binds its source log by path and hash.
Missing, extra, incomplete, or mismatched records reject the gate rather than
falling back to defaults.
