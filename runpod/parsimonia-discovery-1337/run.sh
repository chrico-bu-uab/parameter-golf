#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  'cf421797aeb3468fc38b764081ac49b327018fd936e3401574fe07a2aed59ee0' "$ENTRY" \
  '817699946269a8c32ef4342c880c2b9729864bd6a8312e62fda5fd0f9477ab3a' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
