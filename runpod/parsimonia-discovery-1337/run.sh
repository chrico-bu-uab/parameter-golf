#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '8bdfe307979c1bdc9eb92101230b0d8f7ea3b4e3715cc70f95ca8b82cdf9473c' "$ENTRY" \
  'f2a864fd72943fad431826089aebd855f5748cd475e52a9377770b56ff5bf3a4' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
