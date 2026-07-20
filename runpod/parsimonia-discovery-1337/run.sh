#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  'cf421797aeb3468fc38b764081ac49b327018fd936e3401574fe07a2aed59ee0' "$ENTRY" \
  'a7f63064d0865234f17ad6f78bee865a212bbbc735c39a6a07359828784347ea' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
