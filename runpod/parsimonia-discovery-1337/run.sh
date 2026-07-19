#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  'cf421797aeb3468fc38b764081ac49b327018fd936e3401574fe07a2aed59ee0' "$ENTRY" \
  '13f5d2f42480d46b7265db523c047a2fe2cc4741c5ca82a27ba14d333bf29865' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
