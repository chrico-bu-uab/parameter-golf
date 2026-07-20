# Four-arm screen artifacts — 2026-07-19

`holdout-20260723.json` is the incomplete local MPS execution artifact. It is
preserved at sha256
`720d6bdc27eaeba4736945318bb004065bcf4c422ad3fc3e9c5bc2de6b8d48cf`, but
is invalidated and was not used in the survivor verdict.

The official complete comparison is the single-device CUDA rerun:

- `holdout-20260723-runpod.json`;
- `holdout-20260724-runpod.json`;
- `screen-verdict-runpod.json`; and
- `sha256sums-runpod.txt`.

The checksum manifest retains the filenames used inside the recovered remote
`results/` directory; the tracked copies add `-runpod` so they cannot overwrite or
be confused with the invalidated local artifact. Their byte content is unchanged.

All eight checkpoints used the same sealed holdout prefix, evaluator, tokenizer,
batch size, float32 model arithmetic, and CUDA device. The strict verifier bound
the results to the launch manifest and recomputed the frozen survivor rule. No arm
survived, so none advances to P4.
