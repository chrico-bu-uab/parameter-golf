#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  'cf421797aeb3468fc38b764081ac49b327018fd936e3401574fe07a2aed59ee0' "$ENTRY" \
  '8b7326914c0343f702b1aca3e12874678338fba53f451fa551e4680ae642e88f' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
